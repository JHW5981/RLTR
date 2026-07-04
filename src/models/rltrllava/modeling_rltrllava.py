"""RLTR LLaVA: learned visual-token pruning via VisionTokenPruningAdaptor.

Subclass upstream ``transformers.models.llava`` and only override ``forward`` paths
needed for pruning, so base LLaVA weights load unchanged and ``pruning_adaptor`` is
an extra module trained with SFT / GRPO.

Design mirrors ``llava_random`` (HF LLaVA + Llama decoder) and ``rltrqwen3_vl``
(RLTR pruning adaptor + STAR-style policy attention).

* **Training** – dropped visual keys are down-weighted via ``softmax_with_policy``.
* **Inference (batch_size=1)** – prefill physically compacts the decoder sequence.
"""

from __future__ import annotations

import warnings
from typing import Callable, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.utils.generic import merge_with_config_defaults

from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaModel as _LlamaModel,
    LlamaRMSNorm,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
)
from transformers.models.llava.configuration_llava import LlavaConfig
from transformers.models.llava.modeling_llava import (
    LlavaForConditionalGeneration as _LlavaForConditionalGeneration,
    LlavaModel as _LlavaModel,
    LlavaModelOutputWithPast,
)

DEFAULT_KEEP_RATIO = 0.5


def pruning_importance_scores(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits)


def _importance_to_rank_logits(importance: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    return torch.logit(importance.clamp(min=eps, max=1 - eps))


def straight_through_topk_keep(logits: torch.Tensor, k: int) -> torch.Tensor:
    num_vis = logits.shape[0]
    k = max(1, min(k, num_vis))
    _, selected_indices = torch.topk(logits, k, dim=0)
    hard_keep = torch.zeros(num_vis, dtype=logits.dtype, device=logits.device)
    hard_keep.scatter_(0, selected_indices, 1.0)
    soft_keep = k * F.softmax(logits, dim=0)
    return hard_keep - soft_keep.detach() + soft_keep


def softmax_with_policy(
    attn_weights: torch.Tensor,
    policy: torch.Tensor,
    eps: float = 1e-6,
    valid_query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    batch_size, _, _, key_len = attn_weights.shape
    attn_policy = policy.reshape(batch_size, 1, 1, key_len).to(
        device=attn_weights.device, dtype=torch.float32
    )
    eye = torch.eye(key_len, dtype=attn_policy.dtype, device=attn_policy.device).view(1, 1, key_len, key_len)
    attn_policy = attn_policy + (1.0 - attn_policy) * eye

    scores = attn_weights.to(torch.float32)
    max_att = torch.max(scores, dim=-1, keepdim=True).values
    if valid_query_mask is not None:
        valid_query_mask = valid_query_mask.to(device=scores.device, dtype=torch.bool)
        max_att = torch.where(valid_query_mask, max_att, torch.zeros_like(max_att))
    max_att = torch.where(torch.isfinite(max_att), max_att, torch.zeros_like(max_att))
    attn = scores - max_att
    attn = attn.to(torch.float32).exp() * attn_policy
    if valid_query_mask is not None:
        attn = torch.where(valid_query_mask, attn, torch.zeros_like(attn))
    denom = attn.sum(dim=-1, keepdim=True)
    attn = (attn + eps / key_len) / (denom + eps)
    if valid_query_mask is not None:
        attn = torch.where(valid_query_mask, attn, torch.zeros_like(attn))
    return attn.to(dtype=attn_weights.dtype)


def rltr_eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    adaptive_keep_policy: torch.Tensor | None = None,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        if attention_mask.ndim == 2:
            raise ValueError(
                "RLTR policy attention expects a 4D additive causal mask, "
                f"but got a 2D padding mask with shape {tuple(attention_mask.shape)}."
            )
        valid_query_mask = (attention_mask == 0).any(dim=-1, keepdim=True)
        attn_weights = attn_weights + attention_mask
    else:
        valid_query_mask = None

    if adaptive_keep_policy is not None:
        key_len = key_states.shape[-2]
        policy = F.pad(
            adaptive_keep_policy,
            (0, max(0, key_len - adaptive_keep_policy.shape[-1])),
            value=1.0,
        )[..., :key_len]
        attn_weights = softmax_with_policy(attn_weights, policy, valid_query_mask=valid_query_mask)
        attn_output = torch.matmul(attn_weights, value_states)
    else:
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)

    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def _get_attr(obj, name: str, default):
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return val


def _create_causal_mask_for_pruning(config, inputs_embeds, attention_mask, past_key_values, position_ids):
    saved_impl = config._attn_implementation
    config._attn_implementation = "eager"
    try:
        mask = create_causal_mask(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
    finally:
        config._attn_implementation = saved_impl

    if mask is not None and getattr(mask, "ndim", 0) == 4:
        return mask

    raise RuntimeError(
        "RLTR pruning requires a 4D causal attention mask for eager policy attention, "
        f"but got shape {None if mask is None else tuple(mask.shape)}."
    )


def _should_physical_drop(
    *,
    training: bool,
    batch_size: int,
    seq_len: int,
    past_len: int,
    image_token_mask: Optional[torch.Tensor],
    visual_mask: Optional[torch.Tensor],
    enabled: bool = True,
) -> bool:
    if not enabled or training or batch_size != 1:
        return False
    if image_token_mask is None or visual_mask is None:
        return False
    if past_len != 0 or seq_len <= 1:
        return False
    return True


def _build_sequence_keep_mask(image_token_mask: torch.Tensor, visual_mask: torch.Tensor) -> torch.Tensor:
    return (~image_token_mask[0]) | visual_mask[0].to(dtype=torch.bool)


def _compact_prefill_for_inference(
    inputs_embeds: torch.Tensor,
    position_ids: Optional[torch.LongTensor],
    attention_mask: Optional[torch.Tensor],
    seq_keep: torch.Tensor,
) -> tuple[torch.Tensor, Optional[torch.LongTensor], Optional[torch.Tensor]]:
    if int(seq_keep.sum().item()) >= seq_keep.numel():
        return inputs_embeds, position_ids, attention_mask

    new_inputs_embeds = inputs_embeds[:, seq_keep, :]

    new_position_ids = position_ids
    if position_ids is not None:
        new_position_ids = position_ids[:, seq_keep]

    new_attention_mask = attention_mask
    if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[-1] == seq_keep.numel():
        new_attention_mask = attention_mask[:, seq_keep]

    return new_inputs_embeds, new_position_ids, new_attention_mask


class PruningAdaptorBlock(nn.Module):
    """Pre-RMSNorm vision self-attention + cross-attention to full input embeddings."""

    def __init__(self, hidden_size: int, num_heads: int, rms_norm_eps: float = 1e-6):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads}).")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.hidden_size = hidden_size
        self.scale = self.head_dim**-0.5

        self.norm_vis = LlamaRMSNorm(hidden_size, eps=rms_norm_eps)
        self.norm_full = LlamaRMSNorm(hidden_size, eps=rms_norm_eps)
        self.norm_cross_q = LlamaRMSNorm(hidden_size, eps=rms_norm_eps)
        self.norm_out = LlamaRMSNorm(hidden_size, eps=rms_norm_eps)

        self.self_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.self_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.self_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.cross_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.cross_v = nn.Linear(hidden_size, hidden_size, bias=False)

    def _attn(self, q: torch.Tensor, ctx_embeds: torch.Tensor, k_proj: nn.Linear, v_proj: nn.Linear) -> torch.Tensor:
        n_q, n_ctx = q.shape[0], ctx_embeds.shape[0]
        q = q.view(n_q, self.num_heads, self.head_dim).transpose(0, 1)
        k = k_proj(ctx_embeds).view(n_ctx, self.num_heads, self.head_dim).transpose(0, 1)
        v = v_proj(ctx_embeds).view(n_ctx, self.num_heads, self.head_dim).transpose(0, 1)
        attn_scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        attn = F.softmax(attn_scores, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v)
        return out.transpose(0, 1).contiguous().view(n_q, self.hidden_size)

    def forward(self, vision_feats: torch.Tensor, full_embeds: torch.Tensor) -> torch.Tensor:
        vis = self.norm_vis(vision_feats)
        self_out = self._attn(self.self_q(vis), vis, self.self_k, self.self_v)
        if full_embeds.shape[0] > 0:
            cross_out = self._attn(
                self.norm_cross_q(self_out),
                self.norm_full(full_embeds),
                self.cross_k,
                self.cross_v,
            )
        else:
            cross_out = torch.zeros_like(self_out)
        return self.norm_out(self_out + cross_out)


class VisionTokenPruningAdaptor(nn.Module):
    """Stacked blocks produce per-token importance; top-k selects tokens to keep."""

    def __init__(
        self,
        hidden_size: int,
        num_blocks: int = 2,
        num_heads: int = 4,
        bottleneck_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        if bottleneck_dim is not None:
            warnings.warn(
                "VisionTokenPruningAdaptor.bottleneck_dim is deprecated and ignored.",
                stacklevel=2,
            )
        self.num_blocks = num_blocks
        self.hidden_size = hidden_size
        self.num_heads = num_heads

        self.blocks = nn.ModuleList(
            [PruningAdaptorBlock(hidden_size, num_heads, rms_norm_eps=rms_norm_eps) for _ in range(num_blocks)]
        )
        self.out_proj = nn.Linear(hidden_size, 1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        image_token_mask: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        all_importances = []
        for b in range(inputs_embeds.shape[0]):
            vis_mask = image_token_mask[b]
            vision_embeds = inputs_embeds[b][vis_mask]
            if vision_embeds.shape[0] == 0:
                continue

            full_embeds = inputs_embeds[b]
            if attention_mask is not None:
                full_embeds = full_embeds[attention_mask[b].bool()]

            h = vision_embeds
            for block in self.blocks:
                h = h + 0.1 * block(h, full_embeds)

            importance = pruning_importance_scores(self.out_proj(h).squeeze(-1))
            all_importances.append(importance)

        return torch.cat(all_importances, dim=0)

    def compute_mask(
        self,
        importance: torch.Tensor,
        keep_ratio: float,
        num_vis_per_sample: list[int],
        training: bool = True,
        use_ste: bool = False,
        gumbel_rank_temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        importance_splits = torch.split(importance, num_vis_per_sample)

        all_masks, all_log_probs = [], []
        for importance_b in importance_splits:
            num_vis = importance_b.shape[0]
            k = max(1, int(round(num_vis * keep_ratio)))
            rank_logits_b = _importance_to_rank_logits(importance_b)

            if use_ste:
                mask_b = straight_through_topk_keep(rank_logits_b, k)
                log_prob_b = torch.tensor(0.0, device=importance_b.device)
            elif training:
                tau = max(float(gumbel_rank_temperature), 1e-8)
                rank_logits_scaled = rank_logits_b / tau
                gumbel_noise = -torch.log(-torch.log(torch.rand_like(rank_logits_b).clamp(min=1e-8)))
                perturbed = rank_logits_scaled + gumbel_noise
                _, selected_indices = torch.topk(perturbed, k, dim=0)
                selected_indices_sorted, _ = torch.sort(selected_indices)

                mask_b = torch.zeros(num_vis, dtype=torch.bool, device=importance_b.device)
                mask_b[selected_indices_sorted] = True
                log_prob_b = self._plackett_luce_log_prob(rank_logits_scaled, selected_indices_sorted)
            else:
                _, selected_indices = torch.topk(importance_b, k, dim=0)
                selected_indices_sorted, _ = torch.sort(selected_indices)

                mask_b = torch.zeros(num_vis, dtype=torch.bool, device=importance_b.device)
                mask_b[selected_indices_sorted] = True
                log_prob_b = torch.tensor(0.0, device=importance_b.device)

            all_masks.append(mask_b)
            all_log_probs.append(log_prob_b)

        return torch.cat(all_masks, dim=0), torch.stack(all_log_probs)

    @staticmethod
    def _plackett_luce_log_prob(logits: torch.Tensor, selected_indices: torch.Tensor) -> torch.Tensor:
        k = selected_indices.shape[0]
        all_indices = torch.arange(logits.shape[0], device=logits.device)
        unselected = all_indices[~torch.isin(all_indices, selected_indices)]
        reordered_indices = torch.cat([selected_indices, unselected])
        sorted_logits = logits[reordered_indices]
        reverse_lse = torch.logcumsumexp(sorted_logits.flip(0), dim=0).flip(0)
        return (sorted_logits[:k] - reverse_lse[:k]).sum()


class RLTRLlamaAttention(LlamaAttention):
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        adaptive_keep_policy: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        if adaptive_keep_policy is not None:
            attention_interface: Callable = rltr_eager_attention_forward
        else:
            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if adaptive_keep_policy is not None else (0.0 if not self.training else self.attention_dropout),
            scaling=self.scaling,
            adaptive_keep_policy=adaptive_keep_policy,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class RLTRLlamaDecoderLayer(LlamaDecoderLayer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        adaptive_keep_policy: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            position_embeddings=position_embeddings,
            adaptive_keep_policy=adaptive_keep_policy,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


def _patch_rltr_llama_decoder_layers(text_model: nn.Module) -> None:
    for layer in text_model.layers:
        layer.__class__ = RLTRLlamaDecoderLayer
        layer.self_attn.__class__ = RLTRLlamaAttention


class RLTRLlamaModel(_LlamaModel):
    @merge_with_config_defaults
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        visual_mask: Optional[torch.Tensor] = None,
        image_token_mask: Optional[torch.Tensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        needs_visual_drop = visual_mask is not None and image_token_mask is not None
        if needs_visual_drop:
            causal_mask = _create_causal_mask_for_pruning(
                self.config,
                inputs_embeds,
                attention_mask,
                past_key_values,
                position_ids,
            )
        else:
            causal_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )

        adaptive_keep_policy = None
        if needs_visual_drop:
            seq_len = int(inputs_embeds.shape[1])
            adaptive_keep_policy = self._build_adaptive_keep_policy(
                visual_mask, image_token_mask, seq_len
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                adaptive_keep_policy=adaptive_keep_policy,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

    @staticmethod
    def _align_visual_masks_for_attn(vm: torch.Tensor, im: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq_vm = vm.shape[1]
        if seq_vm < seq_len:
            pad = seq_len - seq_vm
            vm_pad = 0.0 if vm.dtype != torch.bool else False
            vm = F.pad(vm, (0, pad), value=vm_pad)
            im = F.pad(im, (0, pad), value=False)
        elif seq_vm > seq_len:
            vm, im = vm[:, :seq_len], im[:, :seq_len]
        return vm, im

    @staticmethod
    def _build_adaptive_keep_policy(
        visual_mask: torch.Tensor,
        image_token_mask: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        vm = visual_mask
        im = image_token_mask.to(dtype=torch.bool, device=visual_mask.device)
        vm, im = RLTRLlamaModel._align_visual_masks_for_attn(vm, im, seq_len)

        policy_dtype = torch.float32 if vm.dtype == torch.bool else vm.dtype
        policy = torch.ones(vm.shape[0], seq_len, device=vm.device, dtype=policy_dtype)
        keep = vm.to(dtype=policy_dtype)
        return torch.where(im, keep, policy)


class RLTRLlavaModel(_LlavaModel):
    """LLaVA backbone with RLTR pruning adaptor and mask / physical-drop paths."""

    def _compute_pruning_visual_mask(
        self,
        inputs_embeds: torch.Tensor,
        num_vis_per_sample: list[int],
        image_token_bool: torch.BoolTensor,
        training: bool,
    ) -> torch.Tensor:
        importance = self.pruning_adaptor(inputs_embeds, image_token_bool)
        keep_ratio = float(getattr(self, "keep_ratio", DEFAULT_KEEP_RATIO))
        use_ste = training and getattr(self, "_pruning_adaptor_sft_train", False)

        flat_mask, _ = self.pruning_adaptor.compute_mask(
            importance,
            keep_ratio,
            num_vis_per_sample,
            training=training,
            use_ste=use_ste,
        )

        mask_dtype = flat_mask.dtype
        visual_mask_rows = torch.zeros(
            image_token_bool.shape,
            dtype=mask_dtype,
            device=image_token_bool.device,
        )
        per_sample_masks = torch.split(flat_mask, num_vis_per_sample)
        for j in range(inputs_embeds.size(0)):
            visual_mask_rows[j, image_token_bool[j]] = per_sample_masks[j]
        return visual_mask_rows

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        pixel_values: torch.FloatTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        vision_feature_layer: int | list[int] | None = None,
        vision_feature_select_strategy: str | None = None,
        image_sizes: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, LlavaModelOutputWithPast]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_hidden_states = None
        visual_mask = None
        image_token_mask = None

        if pixel_values is not None:
            vision_output = self.get_image_features(
                pixel_values=pixel_values,
                vision_feature_layer=vision_feature_layer,
                vision_feature_select_strategy=vision_feature_select_strategy,
                image_sizes=image_sizes,
                return_dict=True,
                **kwargs,
            )
            embeds_per_image = vision_output.pooler_output
            image_embeds = torch.cat(embeds_per_image, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_hidden_states = image_embeds
            num_vis_per_sample = [int(emb.shape[0]) for emb in embeds_per_image]

            special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_embeds)

            image_token_bool = special_image_mask[..., 0]
            image_token_mask = image_token_bool
            self.image_token_mask = image_token_bool

            if getattr(self, "_pruning_masks_from_trainer", False):
                visual_mask = getattr(self, "visual_mask", None)
            elif self.training and getattr(self, "_pruning_adaptor_sft_train", False):
                visual_mask = self._compute_pruning_visual_mask(
                    inputs_embeds, num_vis_per_sample, image_token_bool, training=True
                )
            elif not self.training:
                visual_mask = self._compute_pruning_visual_mask(
                    inputs_embeds, num_vis_per_sample, image_token_bool, training=False
                )
            else:
                visual_mask = None
            self.visual_mask = visual_mask
        else:
            cache_len = past_key_values.get_seq_length() if past_key_values is not None else 0
            if cache_len == 0:
                self.visual_mask = None
                self.image_token_mask = None
            visual_mask = getattr(self, "visual_mask", None)
            image_token_mask = getattr(self, "image_token_mask", None)

        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        physical_drop = _should_physical_drop(
            training=self.training,
            batch_size=int(inputs_embeds.shape[0]),
            seq_len=int(inputs_embeds.shape[1]),
            past_len=int(past_len),
            image_token_mask=image_token_mask,
            visual_mask=visual_mask,
            enabled=bool(_get_attr(self, "rltr_physical_drop_inference", True)),
        )
        if physical_drop:
            if position_ids is None:
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
            seq_keep = _build_sequence_keep_mask(image_token_mask, visual_mask)
            old_len = int(inputs_embeds.shape[1])
            inputs_embeds, position_ids, attention_mask = _compact_prefill_for_inference(
                inputs_embeds,
                position_ids,
                attention_mask,
                seq_keep,
            )
            new_len = int(inputs_embeds.shape[1])
            if new_len < old_len and not getattr(self, "_rltr_physical_drop_logged", False):
                print(
                    f"[RLTR-LLaVA] physical prefill drop: seq {old_len} -> {new_len} "
                    f"(-{old_len - new_len} visual tokens)",
                    flush=True,
                )
                self._rltr_physical_drop_logged = True
            visual_mask = None
            image_token_mask = None
            self.visual_mask = None
            self.image_token_mask = None

        outputs = self.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            visual_mask=visual_mask,
            image_token_mask=image_token_mask,
            **kwargs,
        )

        return LlavaModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_hidden_states,
        )


class LlavaForConditionalGeneration(_LlavaForConditionalGeneration):
    """Drop-in ``LlavaForConditionalGeneration`` with RLTR visual-token pruning."""

    config_class = LlavaConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = RLTRLlavaModel
        self.model.language_model.__class__ = RLTRLlamaModel
        _patch_rltr_llama_decoder_layers(self.model.language_model)

        hidden_size = config.text_config.hidden_size
        rms_norm_eps = float(getattr(config.text_config, "rms_norm_eps", 1e-6))
        num_blocks = int(_get_attr(config, "pruning_adaptor_num_blocks", 2))

        if not hasattr(self.model, "pruning_adaptor"):
            self.model.pruning_adaptor = VisionTokenPruningAdaptor(
                hidden_size=hidden_size,
                num_blocks=num_blocks,
                num_heads=4,
                rms_norm_eps=rms_norm_eps,
            )

        self.model.keep_ratio = float(
            _get_attr(config, "vision_token_keep_ratio", _get_attr(config, "keep_ratio", DEFAULT_KEEP_RATIO))
        )
        self.model._pruning_masks_from_trainer = False
        self.model._pruning_adaptor_sft_train = False
        self.model.visual_mask = None
        self.model.image_token_mask = None
        self.model.rltr_physical_drop_inference = bool(
            _get_attr(config, "rltr_physical_drop_inference", True)
        )

    def set_vision_token_keep_ratio(self, keep_ratio: Optional[float] = None):
        if keep_ratio is not None:
            keep_ratio = float(keep_ratio)
            self.model.keep_ratio = keep_ratio
            self.config.vision_token_keep_ratio = keep_ratio


__all__ = [
    "LlavaForConditionalGeneration",
    "VisionTokenPruningAdaptor",
]
