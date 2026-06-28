"""RLTR Qwen3-VL: learned visual-token pruning via VisionTokenPruningAdaptor.

Subclass upstream ``transformers.models.qwen3_vl`` and only override ``forward`` paths
needed for pruning, so base Qwen3-VL weights load unchanged and ``pruning_adaptor`` is
an extra module trained with GRPO.

Core algorithm
--------------
* **VisionZip saliency** – last vision-layer attention received per merged token.
* **VisionTokenPruningAdaptor** – cross-attention delta on top of VisionZip logits;
  Gumbel top-k (train) / deterministic top-k (eval) with Plackett-Luce log-prob.
* **Training** – dropped visual tokens are masked as attention keys (sequence length unchanged).
* **Inference (batch_size=1)** – prefill physically compacts the decoder sequence
  (embeddings, M-RoPE ids, DeepStack features, KV length).
* **DeepStack** – enabled by default (same as random / visionzip); set
  ``rltr_disable_deepstack=True`` to turn off vision-side feature injection.
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.processing_utils import Unpack
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    BaseModelOutputWithDeepstackFeatures,
    Qwen3VLForConditionalGeneration as _Qwen3VLForConditionalGeneration,
    Qwen3VLModel as _Qwen3VLModel,
    Qwen3VLModelOutputWithPast,
    Qwen3VLTextModel as _Qwen3VLTextModel,
    Qwen3VLVisionModel as _Qwen3VLVisionModel,
    apply_rotary_pos_emb_vision,
)

from .configuration_rltrqwen3_vl import RLTRQwen3VLConfig

DEFAULT_KEEP_RATIO = 0.2
PRUNING_LOGIT_STRONG_AT = 0.8


def squash_pruning_logit_strength(
    x: torch.Tensor,
    strong_at: float = PRUNING_LOGIT_STRONG_AT,
) -> torch.Tensor:
    """Per-element map to (-strong_at, strong_at); large |x| saturates near ±strong_at."""
    return strong_at * torch.tanh(x)


def _get_attr(obj, name: str, default):
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return val


def _create_causal_mask_for_pruning(config, inputs_embeds, attention_mask, past_key_values, position_ids):
    """Materialize a 4-D causal mask when sdpa would otherwise return None."""
    mask = create_causal_mask(
        config=config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        position_ids=position_ids,
    )
    if mask is not None:
        return mask

    saved_impl = config._attn_implementation
    config._attn_implementation = "eager"
    try:
        return create_causal_mask(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
    finally:
        config._attn_implementation = saved_impl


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
    return (~image_token_mask[0]) | visual_mask[0]


def _compact_prefill_for_inference(
    inputs_embeds: torch.Tensor,
    position_ids: Optional[torch.LongTensor],
    attention_mask: Optional[torch.Tensor],
    visual_pos_masks: Optional[torch.Tensor],
    deepstack_visual_embeds: Optional[list[torch.Tensor]],
    seq_keep: torch.Tensor,
):
    if int(seq_keep.sum().item()) >= seq_keep.numel():
        return inputs_embeds, position_ids, attention_mask, visual_pos_masks, deepstack_visual_embeds

    new_inputs_embeds = inputs_embeds[:, seq_keep, :]

    new_position_ids = position_ids
    if position_ids is not None:
        if position_ids.ndim == 3:
            new_position_ids = position_ids[:, :, seq_keep]
        elif position_ids.ndim == 2:
            new_position_ids = position_ids[:, seq_keep]

    new_attention_mask = attention_mask
    if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[-1] == seq_keep.numel():
        new_attention_mask = attention_mask[:, seq_keep]

    new_visual_pos_masks = visual_pos_masks
    new_deepstack_visual_embeds = deepstack_visual_embeds
    if visual_pos_masks is not None:
        new_visual_pos_masks = visual_pos_masks[:, seq_keep]
        if deepstack_visual_embeds is not None:
            vis_keep = seq_keep[visual_pos_masks[0]]
            new_deepstack_visual_embeds = [emb[vis_keep] for emb in deepstack_visual_embeds]

    return (
        new_inputs_embeds,
        new_position_ids,
        new_attention_mask,
        new_visual_pos_masks,
        new_deepstack_visual_embeds,
    )


class VisionTokenPruningAdaptor(nn.Module):
    """
    Predict per-visual-token keep logits (adaptor_delta) from full multimodal embeddings.
    Final score = visionzip_logit + adaptor_delta; selection via Gumbel top-k (train) or top-k (eval).
    """

    def __init__(self, hidden_size: int, num_heads: int = 4, bottleneck_dim: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = bottleneck_dim // num_heads
        self.bottleneck_dim = self.head_dim * num_heads

        self.q_proj = nn.Linear(hidden_size, self.bottleneck_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.bottleneck_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.bottleneck_dim, bias=False)
        self.out_proj = nn.Linear(self.bottleneck_dim, 1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, inputs_embeds: torch.Tensor, image_token_mask: torch.Tensor) -> torch.Tensor:
        all_deltas = []
        for b in range(inputs_embeds.shape[0]):
            mask_b = image_token_mask[b]
            vision_embeds = inputs_embeds[b][mask_b]
            all_embeds = inputs_embeds[b]
            num_vis = vision_embeds.shape[0]
            if num_vis == 0:
                continue

            seq_len = all_embeds.shape[0]
            q = self.q_proj(vision_embeds).view(num_vis, self.num_heads, self.head_dim).transpose(0, 1)
            k = self.k_proj(all_embeds).view(seq_len, self.num_heads, self.head_dim).transpose(0, 1)
            v = self.v_proj(all_embeds).view(seq_len, self.num_heads, self.head_dim).transpose(0, 1)

            scale = self.head_dim**-0.5
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
            attn_weights = F.softmax(attn_weights, dim=-1)
            attn_out = torch.matmul(attn_weights, v)
            attn_out = attn_out.transpose(0, 1).contiguous().view(num_vis, self.bottleneck_dim)

            delta = squash_pruning_logit_strength(self.out_proj(attn_out).squeeze(-1))
            all_deltas.append(delta)

        return torch.cat(all_deltas, dim=0)

    def compute_mask(
        self,
        adaptor_delta: torch.Tensor,
        visionzip_logits: torch.Tensor,
        keep_ratio: float,
        num_vis_per_sample: list[int],
        training: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = visionzip_logits + adaptor_delta
        logit_splits = torch.split(logits, [i // 4 for i in num_vis_per_sample])

        all_masks, all_log_probs = [], []
        for logits_b in logit_splits:
            num_vis = logits_b.shape[0]
            k = max(1, int(num_vis * keep_ratio))

            if training:
                gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits_b).clamp(min=1e-8)))
                perturbed = logits_b + gumbel_noise
            else:
                perturbed = logits_b

            _, selected_indices = torch.topk(perturbed, k, dim=0)
            selected_indices_sorted, _ = torch.sort(selected_indices)

            mask_b = torch.zeros(num_vis, dtype=torch.bool, device=logits_b.device)
            mask_b[selected_indices_sorted] = True

            if training:
                log_prob_b = self._plackett_luce_log_prob(logits_b, selected_indices_sorted)
            else:
                log_prob_b = torch.tensor(0.0, device=logits_b.device)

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


class RLTRVisionModel(_Qwen3VLVisionModel):
    """Vision tower that can return last-layer attention-received saliency (VisionZip signal)."""

    @torch.no_grad()
    def _last_layer_attn_probs(self, blk, hidden_states, cu_seqlens, position_embeddings):
        attn = blk.attn
        h = blk.norm1(hidden_states)
        seq_length = h.shape[0]
        q, k, _ = attn.qkv(h).reshape(seq_length, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        probs = []
        for q_chunk, k_chunk in zip(torch.split(q, lengths, dim=2), torch.split(k, lengths, dim=2)):
            scores = torch.matmul(q_chunk, k_chunk.transpose(2, 3)) * attn.scaling
            probs.append(F.softmax(scores, dim=-1, dtype=torch.float32))
        return probs

    def forward(self, hidden_states, grid_thw, visionzip_add_out: bool = False, **kwargs):
        if not visionzip_add_out:
            return super().forward(hidden_states, grid_thw, **kwargs)

        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
        hidden_states = hidden_states + pos_embeds
        rotary_pos_emb = self.rot_pos_emb(grid_thw)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        deepstack_feature_lists = []
        last_attn_probs = None
        len_blocks = len(self.blocks)
        for layer_num, blk in enumerate(self.blocks):
            if layer_num == len_blocks - 1:
                last_attn_probs = self._last_layer_attn_probs(
                    blk, hidden_states, cu_seqlens, position_embeddings
                )
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)](
                    hidden_states
                )
                deepstack_feature_lists.append(deepstack_feature)

        merged_hidden_states = self.merger(hidden_states)

        attn_mean = None
        if last_attn_probs is not None:
            unit = self.spatial_merge_unit
            attn_mean = torch.cat([p[0].mean(dim=0).sum(dim=0) for p in last_attn_probs])
            if attn_mean.shape[0] % unit == 0:
                attn_mean = attn_mean.view(attn_mean.shape[0] // unit, unit).mean(dim=-1)

        output = BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
            deepstack_features=deepstack_feature_lists,
        )
        output.visonzip_attn_mean = attn_mean
        return output


class RLTRTextModel(_Qwen3VLTextModel):
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
        visual_mask: Optional[torch.Tensor] = None,
        image_token_mask: Optional[torch.Tensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[tuple, BaseModelOutputWithPast]:
        r"""
        visual_pos_masks (`torch.Tensor` of shape `(batch_size, seqlen)`, *optional*):
            True at visual placeholder positions (image / video tokens in the LLM sequence).
        deepstack_visual_embeds (`list[torch.Tensor]`, *optional*):
            DeepStack features from the vision tower; one tensor per injection layer,
            each of shape `(num_visual_tokens, hidden_size)`.
        visual_mask (`torch.BoolTensor` of shape `(batch_size, seqlen)`, *optional*):
            True at visual positions that are *kept*. During **training**, dropped visual
            positions are masked out as attention keys. During **inference** with
            batch_size=1, compaction happens in `RLTRQwen3VLModel.forward` instead.
        image_token_mask (`torch.BoolTensor` of shape `(batch_size, seqlen)`, *optional*):
            True at image placeholder positions.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # the hard coded `4` is for text, temporal, height and width.
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = None

        needs_visual_drop = visual_mask is not None and image_token_mask is not None
        if needs_visual_drop:
            attention_mask = _create_causal_mask_for_pruning(
                self.config, inputs_embeds, attention_mask, past_key_values, text_position_ids
            )
        else:
            attention_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=text_position_ids,
            )

        attention_mask = self._apply_rltr_drop(attention_mask, visual_mask, image_token_mask)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer_idx, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                **kwargs,
            )

            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states = self._deepstack_process(
                    hidden_states, visual_pos_masks, deepstack_visual_embeds[layer_idx]
                )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)

    @staticmethod
    def _apply_rltr_drop(attention_mask, visual_mask, image_token_mask):
        if visual_mask is None or image_token_mask is None or not isinstance(attention_mask, torch.Tensor):
            return attention_mask

        vm = visual_mask.to(device=attention_mask.device, dtype=torch.bool)
        im = image_token_mask.to(device=attention_mask.device, dtype=torch.bool)
        if vm.shape != im.shape or vm.shape[0] != attention_mask.shape[0]:
            return attention_mask

        if attention_mask.dim() == 4:
            seq_kv = attention_mask.shape[-1]
            seq_vm = vm.shape[1]
            if seq_vm < seq_kv:
                pad = seq_kv - seq_vm
                vm = F.pad(vm, (0, pad), value=False)
                im = F.pad(im, (0, pad), value=False)
            elif seq_vm > seq_kv:
                vm, im = vm[:, :seq_kv], im[:, :seq_kv]
            dropped_image_keys = im & (~vm)
            min_val = torch.finfo(attention_mask.dtype).min
            block_keys = dropped_image_keys[:, None, None, :].expand_as(attention_mask)
            return attention_mask.masked_fill(block_keys, min_val)

        if attention_mask.dim() == 2:
            seq_attn = attention_mask.shape[1]
            seq_vm = vm.shape[1]
            if seq_vm < seq_attn:
                pad = seq_attn - seq_vm
                vm = F.pad(vm, (0, pad), value=False)
                im = F.pad(im, (0, pad), value=False)
            elif seq_vm > seq_attn:
                vm, im = vm[:, :seq_attn], im[:, :seq_attn]
            image_token_keep_mask = im & vm
            return torch.where(im, image_token_keep_mask.to(attention_mask.dtype), attention_mask)

        return attention_mask


class RLTRQwen3VLModel(_Qwen3VLModel):
    """Qwen3-VL backbone with RLTR pruning adaptor and mask / physical-drop paths."""

    def build_inputs_embeds_for_pruning_policy(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.BoolTensor]:
        inputs_embeds = self.get_input_embeddings()(input_ids)
        with torch.no_grad():
            image_outputs: BaseModelOutputWithDeepstackFeatures = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True
            )
            image_vecs = torch.cat(image_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_vecs)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_vecs)
        return inputs_embeds, image_mask[..., 0]

    def compute_pruning_adaptor_delta(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.BoolTensor]:
        inputs_embeds, image_token_bool = self.build_inputs_embeds_for_pruning_policy(
            input_ids, pixel_values, image_grid_thw
        )
        return self.pruning_adaptor(inputs_embeds, image_token_bool), image_token_bool

    @torch.no_grad()
    def compute_visionzip_logits(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        image_outputs: BaseModelOutputWithDeepstackFeatures = self.get_image_features(
            pixel_values, image_grid_thw, return_dict=True, visionzip_add_out=True
        )
        return squash_pruning_logit_strength(image_outputs.visonzip_attn_mean)

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        visionzip_add_out: bool = False,
        **kwargs,
    ):
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_output: BaseModelOutputWithDeepstackFeatures = self.visual(
            pixel_values, grid_thw=image_grid_thw, visionzip_add_out=visionzip_add_out, **kwargs
        )
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        vision_output.pooler_output = torch.split(vision_output.pooler_output, split_sizes)
        return vision_output

    def _compute_inference_visual_mask(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor,
        image_token_bool: torch.BoolTensor,
    ) -> torch.Tensor:
        adaptor_delta, _ = self.compute_pruning_adaptor_delta(input_ids, pixel_values, image_grid_thw)
        visionzip_logits = self.compute_visionzip_logits(pixel_values, image_grid_thw)
        num_vis_full = torch.prod(image_grid_thw, dim=1).tolist()

        flat_mask, _ = self.pruning_adaptor.compute_mask(
            adaptor_delta,
            visionzip_logits,
            self.keep_ratio,
            num_vis_full,
            training=False,
        )
        visual_mask_rows = torch.zeros_like(image_token_bool, dtype=torch.bool)
        per_sample_masks = torch.split(flat_mask, [i // 4 for i in num_vis_full])
        for j in range(input_ids.size(0)):
            visual_mask_rows[j, image_token_bool[j]] = per_sample_masks[j]
        return visual_mask_rows

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        mm_token_type_ids: Optional[torch.IntTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[tuple, Qwen3VLModelOutputWithPast]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_mask = None
        video_mask = None
        deepstack_image_embeds = None
        deepstack_video_embeds = None

        if pixel_values is not None:
            image_outputs: BaseModelOutputWithDeepstackFeatures = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True
            )
            image_embeds = torch.cat(image_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            deepstack_image_embeds = image_outputs.deepstack_features
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            image_token_bool = image_mask[..., 0]
            self.image_token_mask = image_token_bool

            if getattr(self, "_pruning_masks_from_trainer", False):
                pass  # visual_mask already set by GRPO trainer
            elif not self.training:
                self.visual_mask = self._compute_inference_visual_mask(
                    input_ids, pixel_values, image_grid_thw, image_token_bool
                )
        else:
            cache_len = past_key_values.get_seq_length() if past_key_values is not None else 0
            if cache_len == 0:
                self.visual_mask = None
                self.image_token_mask = None

        if pixel_values_videos is not None:
            video_outputs: BaseModelOutputWithDeepstackFeatures = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True
            )
            video_embeds = torch.cat(video_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            deepstack_video_embeds = video_outputs.deepstack_features
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None and video_mask is not None:
            image_mask = image_mask[..., 0]
            video_mask = video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            visual_pos_masks = image_mask[..., 0]
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            visual_pos_masks = video_mask[..., 0]
            deepstack_visual_embeds = deepstack_video_embeds

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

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
            seq_keep = _build_sequence_keep_mask(image_token_mask, visual_mask)
            old_len = int(inputs_embeds.shape[1])
            (
                inputs_embeds,
                position_ids,
                attention_mask,
                visual_pos_masks,
                deepstack_visual_embeds,
            ) = _compact_prefill_for_inference(
                inputs_embeds,
                position_ids,
                attention_mask,
                visual_pos_masks,
                deepstack_visual_embeds,
                seq_keep,
            )
            new_len = int(inputs_embeds.shape[1])
            if new_len < old_len and not getattr(self, "_rltr_physical_drop_logged", False):
                print(
                    f"[RLTR-Qwen3VL] physical prefill drop: seq {old_len} -> {new_len} "
                    f"(-{old_len - new_len} visual tokens)",
                    flush=True,
                )
                self._rltr_physical_drop_logged = True
            visual_mask = None
            image_token_mask = None
            self.visual_mask = None
            self.image_token_mask = None

        if bool(_get_attr(self, "rltr_disable_deepstack", False)):
            deepstack_visual_embeds = None

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            visual_mask=visual_mask,
            image_token_mask=image_token_mask,
            **kwargs,
        )

        return Qwen3VLModelOutputWithPast(**outputs, rope_deltas=self.rope_deltas)


class RLTRQwen3VLForConditionalGeneration(_Qwen3VLForConditionalGeneration):
    config_class = RLTRQwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = RLTRQwen3VLModel
        self.model.visual.__class__ = RLTRVisionModel
        self.model.language_model.__class__ = RLTRTextModel

        if not hasattr(self.model, "pruning_adaptor"):
            self.model.pruning_adaptor = VisionTokenPruningAdaptor(
                hidden_size=config.text_config.hidden_size,
                num_heads=4,
                bottleneck_dim=256,
            )

        self.model.keep_ratio = float(_get_attr(config, "vision_token_keep_ratio", DEFAULT_KEEP_RATIO))
        self.model._pruning_masks_from_trainer = False
        self.model.visual_mask = None
        self.model.image_token_mask = None
        self.model.rltr_physical_drop_inference = bool(
            _get_attr(config, "rltr_physical_drop_inference", True)
        )
        self.model.rltr_disable_deepstack = bool(_get_attr(config, "rltr_disable_deepstack", False))


__all__ = [
    "RLTRQwen3VLForConditionalGeneration",
    "RLTRQwen3VLModel",
    "VisionTokenPruningAdaptor",
]
