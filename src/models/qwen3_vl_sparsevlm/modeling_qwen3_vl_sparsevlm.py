"""SparseVLM baseline for Qwen3-VL.

SparseVLM uses text-guided visual token selection: text raters (hidden-state
relevance) plus text-to-visual attention (optionally on priority heads), applied
in multiple decoder stages with keep ratios relative to the *original* visual
token count.

Design mirrors `qwen3_vl_random` / `qwen3_vl_visionzip` / `qwen3_vl_fastv`:
* Subclass upstream `transformers.models.qwen3_vl` and only override `forward`.
* **Training / batch_size>1**: after each stage layer, block dropped visual keys via attention mask.
* **Inference (batch_size=1)**: after each stage layer, physically shorten the sequence;
  on decode, rebuild attention masks when layer-specific KV caches are shorter than layer 0.

Requires ``attn_implementation='eager'`` so stage layers expose attention weights.

Hyperparameters (set via config or LMMS-Eval wrapper after load):
    config.sparsevlm_layers          (default [2, 6, 15])
    config.sparsevlm_ratio_list      (default [1.0, 0.794, 0.631, 0.5])
    config.sparsevlm_use_priority_heads (default True)
    config.sparsevlm_priority_heads  (default 14)
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn.functional as F

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import (
    ALL_MASK_ATTENTION_FUNCTIONS,
    _preprocess_mask_arguments,
    causal_mask_function,
    create_causal_mask,
)
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.processing_utils import Unpack
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    BaseModelOutputWithDeepstackFeatures,
    Qwen3VLForConditionalGeneration as _Qwen3VLForConditionalGeneration,
    Qwen3VLModel as _Qwen3VLModel,
    Qwen3VLModelOutputWithPast,
    Qwen3VLTextDecoderLayer as _Qwen3VLTextDecoderLayer,
    Qwen3VLTextModel as _Qwen3VLTextModel,
)


DEFAULT_SPARSEVLM_LAYERS = [2, 6, 15]
DEFAULT_SPARSEVLM_RATIO_LIST = [1.0, 0.794, 0.631, 0.5]


def _get_attr(obj, name: str, default):
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return val


# ---------------------------------------------------------------------------
# SparseVLM core token-selection algorithms (unchanged from the original port).
# ---------------------------------------------------------------------------
def _sparsevlm_select_text_raters(hidden_states: torch.Tensor, visual_pos_masks: torch.Tensor):
    """SparseVLM 3.2: pick text tokens with above-average visual relevance."""
    device = hidden_states.device
    visual_mask = visual_pos_masks[0].to(device=device, dtype=torch.bool)
    visual_indices = torch.nonzero(visual_mask, as_tuple=False).flatten()
    text_indices = torch.nonzero(~visual_mask, as_tuple=False).flatten()
    if visual_indices.numel() == 0 or text_indices.numel() == 0:
        return text_indices

    v_t = hidden_states[:, visual_indices, :]
    t_t = hidden_states[:, text_indices, :]
    m_v_t = (v_t @ t_t.transpose(1, 2)).softmax(dim=2).mean(dim=1)
    rater_mask = m_v_t > m_v_t.mean(dim=1, keepdim=True)
    rater_local = torch.nonzero(rater_mask[0], as_tuple=False).flatten()
    if rater_local.numel() == 0:
        return text_indices
    return text_indices[rater_local]


def _sparsevlm_select_attn_heads(
    attn_weights: torch.Tensor,
    text_rater_indices: torch.Tensor,
    visual_indices: torch.Tensor,
    num_heads: int = 14,
) -> torch.Tensor:
    """SparseVLM+ 4.3: keep attention heads with strongest text-to-visual mass."""
    each_head = attn_weights[0, :, text_rater_indices, :][:, :, visual_indices]
    sum_per_head = each_head.sum(dim=(1, 2))
    keep_heads = min(num_heads, attn_weights.shape[1])
    select_idx = sum_per_head.topk(keep_heads).indices
    return attn_weights[:, select_idx, :, :]


def _sparsevlm_score_visual_keep_mask(
    attn_weights: torch.Tensor,
    visual_indices: torch.Tensor,
    text_rater_indices: torch.Tensor,
    target_keep: int,
    use_priority_heads: bool,
    priority_head_count: int = 14,
):
    """Score visual tokens with text raters and return a keep mask over the visual span."""
    n_vis = int(visual_indices.numel())
    if n_vis == 0:
        return torch.zeros((1, 0), dtype=torch.bool, device=attn_weights.device)

    target_keep = max(1, min(int(target_keep), n_vis))
    if target_keep >= n_vis:
        return torch.ones((1, n_vis), dtype=torch.bool, device=attn_weights.device)

    attn_logits = attn_weights
    if use_priority_heads:
        attn_logits = _sparsevlm_select_attn_heads(
            attn_logits, text_rater_indices, visual_indices, num_heads=priority_head_count
        )

    attn_avg = attn_logits.mean(dim=1)
    relation_vis_text = attn_avg[:, text_rater_indices, :][:, :, visual_indices]
    relation_vis = relation_vis_text.mean(dim=1)

    keep_mask = torch.zeros((1, n_vis), dtype=torch.bool, device=attn_weights.device)
    _, indices = torch.topk(relation_vis, target_keep, dim=1)
    keep_mask.scatter_(1, indices, True)
    return keep_mask


def _create_causal_mask_for_pruning(config, inputs_embeds, attention_mask, past_key_values, position_ids):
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


def _create_causal_mask_for_layer(
    config,
    inputs_embeds,
    attention_mask,
    past_key_values,
    position_ids,
    layer_idx: int,
):
    """Like ``create_causal_mask`` but uses ``layer_idx`` for hybrid KV-cache lengths."""
    early_exit, attention_mask, packed_sequence_mask, q_length, kv_length, q_offset, kv_offset = (
        _preprocess_mask_arguments(
            config, inputs_embeds, attention_mask, past_key_values, position_ids, layer_idx
        )
    )
    if early_exit:
        return attention_mask

    batch_size, dtype, device = inputs_embeds.shape[0], inputs_embeds.dtype, inputs_embeds.device
    mask_factory_function = causal_mask_function
    attn_impl = config._attn_implementation
    if attn_impl not in ALL_MASK_ATTENTION_FUNCTIONS._global_mapping:
        attn_impl = "eager"
    mask_interface = ALL_MASK_ATTENTION_FUNCTIONS[attn_impl]

    if packed_sequence_mask is not None:
        from transformers.masking_utils import and_masks, packed_sequence_mask_function

        mask_factory_function = and_masks(mask_factory_function, packed_sequence_mask_function(packed_sequence_mask))

    return mask_interface(
        batch_size=batch_size,
        q_length=q_length,
        kv_length=kv_length,
        q_offset=q_offset,
        kv_offset=kv_offset,
        mask_function=mask_factory_function,
        attention_mask=attention_mask,
        allow_is_causal_skip=True,
        dtype=dtype,
        config=config,
        use_vmap=False,
        device=device,
    )


def _apply_sparsevlm_drop(attention_mask, visual_mask, image_token_mask):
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


# ---------------------------------------------------------------------------
# Decoder layer: optional attention-weight return for SparseVLM stage layers.
# ---------------------------------------------------------------------------
class SparseVLMDecoderLayer(_Qwen3VLTextDecoderLayer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        return_attn_weights: bool = False,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        if return_attn_weights:
            return hidden_states, attn_weights
        return hidden_states


# ---------------------------------------------------------------------------
# Text decoder: multi-stage SparseVLM pruning (mask path or physical path).
# ---------------------------------------------------------------------------
class SparseVLMTextModel(_Qwen3VLTextModel):
    def _init_sparsevlm_state(self):
        self.sparsevlm_layers = list(_get_attr(self, "sparsevlm_layers", DEFAULT_SPARSEVLM_LAYERS))
        self.sparsevlm_ratio_list = list(_get_attr(self, "sparsevlm_ratio_list", DEFAULT_SPARSEVLM_RATIO_LIST))
        self.sparsevlm_use_priority_heads = bool(_get_attr(self, "sparsevlm_use_priority_heads", True))
        self.sparsevlm_priority_heads = int(_get_attr(self, "sparsevlm_priority_heads", 14))
        self.sparsevlm_disable_deepstack = bool(_get_attr(self, "sparsevlm_disable_deepstack", True))
        self.sparsevlm_physical_drop_inference = bool(_get_attr(self, "sparsevlm_physical_drop_inference", True))
        self._sparsevlm_prefill_physically_pruned = False
        self._sparsevlm_use_mask_drop = False
        self._sparsevlm_visual_mask = None
        self._sparsevlm_image_token_mask = None

    def _sparsevlm_active(self) -> bool:
        ratio_list = [float(x) for x in getattr(self, "sparsevlm_ratio_list", DEFAULT_SPARSEVLM_RATIO_LIST)]
        return any(float(r) < 0.999 for r in ratio_list[1:])

    def _sparsevlm_use_physical_drop(self, batch_size: int) -> bool:
        return (
            not self.training
            and batch_size == 1
            and bool(getattr(self, "sparsevlm_physical_drop_inference", True))
        )

    def _sparsevlm_needs_layer_specific_mask(self, layer_idx: int, past_key_values: Optional[Cache]) -> bool:
        if past_key_values is None or layer_idx == 0:
            return False
        if layer_idx >= len(past_key_values.layers):
            return False
        full_len = past_key_values.get_seq_length(0)
        layer_len = past_key_values.layers[layer_idx].get_seq_length()
        return layer_len < full_len

    def _sparsevlm_rebuild_decode_mask_for_layer(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Cache,
        text_position_ids: Optional[torch.LongTensor],
        layer_idx: int,
    ):
        if past_key_values is None or layer_idx >= len(past_key_values.layers):
            return None

        pruned_kv_len = past_key_values.layers[layer_idx].get_seq_length()
        q_len = int(hidden_states.shape[1])
        pruned_attn_mask_2d = torch.ones(
            (hidden_states.shape[0], pruned_kv_len + q_len),
            dtype=torch.long,
            device=hidden_states.device,
        )
        return _create_causal_mask_for_layer(
            self.config,
            hidden_states,
            pruned_attn_mask_2d,
            past_key_values,
            text_position_ids,
            layer_idx,
        )

    def _sparsevlm_slice_kv_caches(
        self, past_key_values: Cache, keep_indices: torch.Tensor, from_layer: int
    ) -> None:
        keep_indices = keep_indices.to(dtype=torch.long)
        for layer_idx in range(from_layer, len(self.layers)):
            if layer_idx >= len(past_key_values.layers):
                continue
            layer = past_key_values.layers[layer_idx]
            if not getattr(layer, "is_initialized", False):
                continue
            if layer.get_seq_length() == 0:
                continue
            if layer.get_seq_length() <= keep_indices.numel():
                continue
            keep_indices_device = keep_indices.to(layer.keys.device)
            layer.keys = layer.keys.index_select(2, keep_indices_device).contiguous()
            layer.values = layer.values.index_select(2, keep_indices_device).contiguous()

    def _sparsevlm_compute_stage_keep_full(
        self,
        hidden_states: torch.Tensor,
        attn_weights: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        text_rater_indices: torch.Tensor,
        keep_ratio: float,
        original_visual_len: int,
        use_priority_heads: bool,
        priority_head_count: int,
    ) -> Optional[torch.Tensor]:
        device = hidden_states.device
        seq_len = int(hidden_states.shape[1])
        visual_mask = visual_pos_masks[0].to(device=device, dtype=torch.bool)
        visual_indices = torch.nonzero(visual_mask, as_tuple=False).flatten()
        if visual_indices.numel() == 0 or text_rater_indices.numel() == 0 or original_visual_len <= 0:
            return None

        current_n_vis = int(visual_indices.numel())
        target_keep = max(1, int(round(original_visual_len * float(keep_ratio))))
        target_keep = min(target_keep, current_n_vis)
        if target_keep >= current_n_vis:
            return None

        pred_score_vis = _sparsevlm_score_visual_keep_mask(
            attn_weights=attn_weights,
            visual_indices=visual_indices,
            text_rater_indices=text_rater_indices,
            target_keep=target_keep,
            use_priority_heads=use_priority_heads,
            priority_head_count=priority_head_count,
        )
        visual_keep_mask = pred_score_vis[0]

        keep_full = torch.ones(seq_len, dtype=torch.bool, device=device)
        keep_full[visual_indices] = visual_keep_mask
        return keep_full

    def _sparsevlm_prune_after_layer(
        self,
        hidden_states: torch.Tensor,
        attn_weights: torch.Tensor,
        position_ids: torch.LongTensor,
        visual_pos_masks: torch.Tensor,
        attention_mask_2d: Optional[torch.Tensor],
        text_rater_indices: torch.Tensor,
        stage_idx: int,
        keep_ratio: float,
        original_visual_len: int,
        use_priority_heads: bool,
        priority_head_count: int,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
    ):
        assert hidden_states.shape[0] == 1, "SparseVLM physical drop currently assumes batch_size=1."

        device = hidden_states.device
        bsz, seq_len, _ = hidden_states.shape
        keep_full = self._sparsevlm_compute_stage_keep_full(
            hidden_states=hidden_states,
            attn_weights=attn_weights,
            visual_pos_masks=visual_pos_masks,
            text_rater_indices=text_rater_indices,
            keep_ratio=keep_ratio,
            original_visual_len=original_visual_len,
            use_priority_heads=use_priority_heads,
            priority_head_count=priority_head_count,
        )
        if keep_full is None:
            return (
                hidden_states,
                position_ids,
                visual_pos_masks,
                attention_mask_2d,
                deepstack_visual_embeds,
                False,
            )

        new_hidden_states = hidden_states[:, keep_full, :]
        new_position_ids = position_ids[:, :, keep_full] if position_ids is not None else None
        new_visual_pos_masks = visual_pos_masks[:, keep_full] if visual_pos_masks is not None else None
        new_seq_len = int(new_hidden_states.shape[1])

        if attention_mask_2d is not None and attention_mask_2d.ndim == 2 and attention_mask_2d.shape[-1] == seq_len:
            new_attention_mask_2d = attention_mask_2d[:, keep_full]
        else:
            new_attention_mask_2d = torch.ones((bsz, new_seq_len), dtype=torch.long, device=device)

        new_deepstack_visual_embeds = deepstack_visual_embeds
        if deepstack_visual_embeds is not None and visual_pos_masks is not None:
            vis_keep = keep_full[visual_pos_masks[0]]
            new_deepstack_visual_embeds = [emb[vis_keep] for emb in deepstack_visual_embeds]

        visual_indices = torch.nonzero(visual_pos_masks[0].to(device), as_tuple=False).flatten()
        current_n_vis = int(visual_indices.numel())
        target_keep = int((keep_full[visual_indices]).sum().item()) if visual_indices.numel() else 0
        if not getattr(self, "_sparsevlm_debug_printed", False):
            print(
                f"[SparseVLM-Qwen3VL] stage={stage_idx}, keep_ratio={keep_ratio:.4f}, "
                f"orig_vis={original_visual_len}, current_vis={current_n_vis}, keep_vis={target_keep}, "
                f"seq {seq_len} -> {new_seq_len}, priority_heads={use_priority_heads}",
                flush=True,
            )
            self._sparsevlm_debug_printed = True

        return (
            new_hidden_states,
            new_position_ids,
            new_visual_pos_masks,
            new_attention_mask_2d,
            new_deepstack_visual_embeds,
            True,
        )

    def _sparsevlm_apply_mask_drop_after_layer(
        self,
        hidden_states: torch.Tensor,
        attn_weights: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        attention_mask,
        attention_mask_2d: Optional[torch.Tensor],
        text_position_ids: Optional[torch.LongTensor],
        past_key_values: Optional[Cache],
        text_rater_indices: torch.Tensor,
        keep_ratio: float,
        original_visual_len: int,
        use_priority_heads: bool,
        priority_head_count: int,
    ):
        keep_full = self._sparsevlm_compute_stage_keep_full(
            hidden_states=hidden_states,
            attn_weights=attn_weights,
            visual_pos_masks=visual_pos_masks,
            text_rater_indices=text_rater_indices,
            keep_ratio=keep_ratio,
            original_visual_len=original_visual_len,
            use_priority_heads=use_priority_heads,
            priority_head_count=priority_head_count,
        )
        if keep_full is None:
            return attention_mask, self._sparsevlm_visual_mask, self._sparsevlm_image_token_mask

        device = hidden_states.device
        image_token_mask = visual_pos_masks
        stage_visual_mask = torch.zeros_like(visual_pos_masks)
        keep_full_batch = keep_full.unsqueeze(0).expand_as(visual_pos_masks)
        stage_visual_mask[visual_pos_masks] = keep_full_batch[visual_pos_masks]

        if self._sparsevlm_visual_mask is None:
            visual_mask = stage_visual_mask
        else:
            visual_mask = self._sparsevlm_visual_mask & stage_visual_mask

        new_attention_mask = _create_causal_mask_for_pruning(
            self.config,
            hidden_states,
            attention_mask_2d,
            past_key_values,
            text_position_ids,
        )
        new_attention_mask = _apply_sparsevlm_drop(new_attention_mask, visual_mask, image_token_mask)
        return new_attention_mask, visual_mask, image_token_mask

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
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[tuple, BaseModelOutputWithPast]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if not hasattr(self, "sparsevlm_layers"):
            self._init_sparsevlm_state()

        sparsevlm_active = self._sparsevlm_active()
        sparsevlm_layers = [int(x) for x in getattr(self, "sparsevlm_layers", DEFAULT_SPARSEVLM_LAYERS)]
        sparsevlm_ratio_list = [float(x) for x in getattr(self, "sparsevlm_ratio_list", DEFAULT_SPARSEVLM_RATIO_LIST)]
        use_priority_heads = bool(getattr(self, "sparsevlm_use_priority_heads", True))
        priority_head_count = int(getattr(self, "sparsevlm_priority_heads", 14))

        if sparsevlm_active and getattr(self.config, "_attn_implementation", "eager") != "eager":
            raise ValueError(
                "SparseVLM requires attn_implementation='eager' to read stage-layer attention weights."
            )

        if sparsevlm_active and len(sparsevlm_ratio_list) != len(sparsevlm_layers) + 1:
            raise ValueError(
                f"sparsevlm_ratio_list length should be len(sparsevlm_layers)+1, "
                f"got layers={sparsevlm_layers}, ratios={sparsevlm_ratio_list}"
            )

        if sparsevlm_active and getattr(self, "sparsevlm_disable_deepstack", True):
            deepstack_visual_embeds = None

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        initial_past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        sparsevlm_prefill = bool(sparsevlm_active and initial_past_len == 0 and inputs_embeds.shape[1] > 1)
        sparsevlm_decode = bool(sparsevlm_active and initial_past_len > 0 and inputs_embeds.shape[1] == 1)
        use_physical_drop = self._sparsevlm_use_physical_drop(int(inputs_embeds.shape[0]))

        if sparsevlm_prefill:
            self._sparsevlm_prefill_physically_pruned = False
            self._sparsevlm_use_mask_drop = False
            self._sparsevlm_visual_mask = None
            self._sparsevlm_image_token_mask = None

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

        if attention_mask is not None and attention_mask.ndim == 2:
            sparsevlm_attention_mask_2d = attention_mask.to(device=inputs_embeds.device)
        else:
            sparsevlm_attention_mask_2d = torch.ones(
                (inputs_embeds.shape[0], inputs_embeds.shape[1]),
                dtype=torch.long,
                device=inputs_embeds.device,
            )

        attention_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=sparsevlm_attention_mask_2d,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )

        if (
            sparsevlm_decode
            and self._sparsevlm_use_mask_drop
            and self._sparsevlm_visual_mask is not None
            and self._sparsevlm_image_token_mask is not None
        ):
            attention_mask = _create_causal_mask_for_pruning(
                self.config,
                inputs_embeds,
                sparsevlm_attention_mask_2d,
                past_key_values,
                text_position_ids,
            )
            attention_mask = _apply_sparsevlm_drop(
                attention_mask, self._sparsevlm_visual_mask, self._sparsevlm_image_token_mask
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        sparsevlm_layer_to_stage = {layer_id: i for i, layer_id in enumerate(sparsevlm_layers)}
        sparsevlm_original_visual_len = None
        if sparsevlm_active and visual_pos_masks is not None:
            sparsevlm_original_visual_len = int(visual_pos_masks[0].sum().item())

        text_rater_indices = None
        if sparsevlm_prefill and visual_pos_masks is not None:
            text_rater_indices = _sparsevlm_select_text_raters(hidden_states, visual_pos_masks)

        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_text_position_ids = text_position_ids
            layer_position_embeddings = position_embeddings

            if (
                sparsevlm_decode
                and use_physical_drop
                and self._sparsevlm_prefill_physically_pruned
                and past_key_values is not None
                and self._sparsevlm_needs_layer_specific_mask(layer_idx, past_key_values)
            ):
                rebuilt = self._sparsevlm_rebuild_decode_mask_for_layer(
                    hidden_states=hidden_states,
                    past_key_values=past_key_values,
                    text_position_ids=layer_text_position_ids,
                    layer_idx=layer_idx,
                )
                if rebuilt is not None:
                    attention_mask = rebuilt

            need_sparsevlm_attn = (
                sparsevlm_active
                and layer_idx in sparsevlm_layer_to_stage
                and visual_pos_masks is not None
                and text_rater_indices is not None
                and (
                    sparsevlm_prefill
                    or (
                        sparsevlm_decode
                        and use_physical_drop
                        and not self._sparsevlm_prefill_physically_pruned
                        and not self._sparsevlm_use_mask_drop
                    )
                )
            )

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=layer_text_position_ids,
                past_key_values=past_key_values,
                position_embeddings=layer_position_embeddings,
                return_attn_weights=need_sparsevlm_attn,
                **kwargs,
            )
            if need_sparsevlm_attn:
                hidden_states, layer_attn_weights = layer_outputs
            else:
                hidden_states = layer_outputs
                layer_attn_weights = None

            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

            if (
                need_sparsevlm_attn
                and layer_attn_weights is not None
                and sparsevlm_original_visual_len is not None
            ):
                stage = sparsevlm_layer_to_stage[layer_idx]
                keep_ratio = sparsevlm_ratio_list[stage + 1]

                if use_physical_drop and sparsevlm_prefill:
                    (
                        hidden_states,
                        position_ids,
                        visual_pos_masks,
                        sparsevlm_attention_mask_2d,
                        deepstack_visual_embeds,
                        did_prune,
                    ) = self._sparsevlm_prune_after_layer(
                        hidden_states=hidden_states,
                        attn_weights=layer_attn_weights,
                        position_ids=position_ids,
                        visual_pos_masks=visual_pos_masks,
                        attention_mask_2d=sparsevlm_attention_mask_2d,
                        text_rater_indices=text_rater_indices,
                        stage_idx=stage,
                        keep_ratio=keep_ratio,
                        original_visual_len=sparsevlm_original_visual_len,
                        use_priority_heads=use_priority_heads,
                        priority_head_count=priority_head_count,
                        deepstack_visual_embeds=deepstack_visual_embeds,
                    )
                    if did_prune:
                        self._sparsevlm_prefill_physically_pruned = True
                        text_position_ids = position_ids[0] if position_ids is not None else None
                        attention_mask = create_causal_mask(
                            config=self.config,
                            inputs_embeds=hidden_states,
                            attention_mask=sparsevlm_attention_mask_2d,
                            past_key_values=None,
                            position_ids=text_position_ids,
                        )
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        layer_text_position_ids = text_position_ids
                        layer_position_embeddings = position_embeddings
                        text_rater_indices = _sparsevlm_select_text_raters(hidden_states, visual_pos_masks)
                elif use_physical_drop and sparsevlm_decode and not self._sparsevlm_prefill_physically_pruned:
                    keep_full = self._sparsevlm_compute_stage_keep_full(
                        hidden_states=hidden_states,
                        attn_weights=layer_attn_weights,
                        visual_pos_masks=visual_pos_masks,
                        text_rater_indices=text_rater_indices,
                        keep_ratio=keep_ratio,
                        original_visual_len=sparsevlm_original_visual_len,
                        use_priority_heads=use_priority_heads,
                        priority_head_count=priority_head_count,
                    )
                    if keep_full is not None:
                        keep_indices = torch.nonzero(keep_full, as_tuple=False).flatten()
                        self._sparsevlm_slice_kv_caches(
                            past_key_values, keep_indices, from_layer=layer_idx + 1
                        )
                        self._sparsevlm_prefill_physically_pruned = True
                elif not use_physical_drop or self.training or int(hidden_states.shape[0]) > 1:
                    attention_mask, visual_mask, image_token_mask = self._sparsevlm_apply_mask_drop_after_layer(
                        hidden_states=hidden_states,
                        attn_weights=layer_attn_weights,
                        visual_pos_masks=visual_pos_masks,
                        attention_mask=attention_mask,
                        attention_mask_2d=sparsevlm_attention_mask_2d,
                        text_position_ids=text_position_ids,
                        past_key_values=past_key_values,
                        text_rater_indices=text_rater_indices,
                        keep_ratio=keep_ratio,
                        original_visual_len=sparsevlm_original_visual_len,
                        use_priority_heads=use_priority_heads,
                        priority_head_count=priority_head_count,
                    )
                    if visual_mask is not None and image_token_mask is not None:
                        self._sparsevlm_use_mask_drop = True
                        self._sparsevlm_visual_mask = visual_mask
                        self._sparsevlm_image_token_mask = image_token_mask

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


# ---------------------------------------------------------------------------
# Top-level model: standard Qwen3-VL embed path; SparseVLM runs in the decoder.
# ---------------------------------------------------------------------------
class Qwen3VLSparseVLMModel(_Qwen3VLModel):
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
            image_embeds = image_outputs.pooler_output
            deepstack_image_embeds = image_outputs.deepstack_features
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_outputs: BaseModelOutputWithDeepstackFeatures = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True
            )
            video_embeds = video_outputs.pooler_output
            deepstack_video_embeds = video_outputs.deepstack_features
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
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
            image_mask = image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask = video_mask[..., 0]
            visual_pos_masks = video_mask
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

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )

        return Qwen3VLModelOutputWithPast(
            **outputs,
            rope_deltas=self.rope_deltas,
        )


class Qwen3VLForConditionalGeneration(_Qwen3VLForConditionalGeneration):
    """Drop-in `Qwen3VLForConditionalGeneration` with SparseVLM visual-token pruning."""

    config_class = Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = Qwen3VLSparseVLMModel
        self.model.language_model.__class__ = SparseVLMTextModel
        for layer in self.model.language_model.layers:
            layer.__class__ = SparseVLMDecoderLayer

        lm = self.model.language_model
        lm._init_sparsevlm_state()
        lm.sparsevlm_layers = list(_get_attr(config, "sparsevlm_layers", DEFAULT_SPARSEVLM_LAYERS))
        lm.sparsevlm_ratio_list = list(_get_attr(config, "sparsevlm_ratio_list", DEFAULT_SPARSEVLM_RATIO_LIST))
        lm.sparsevlm_use_priority_heads = bool(_get_attr(config, "sparsevlm_use_priority_heads", True))
        lm.sparsevlm_priority_heads = int(_get_attr(config, "sparsevlm_priority_heads", 14))
        lm.sparsevlm_disable_deepstack = bool(_get_attr(config, "sparsevlm_disable_deepstack", True))

    def set_sparsevlm_params(
        self,
        layers: Optional[list[int]] = None,
        ratio_list: Optional[list[float]] = None,
        use_priority_heads: Optional[bool] = None,
        priority_heads: Optional[int] = None,
    ):
        lm = self.model.language_model
        if layers is not None:
            layers = [int(x) for x in layers]
            lm.sparsevlm_layers = layers
            self.config.sparsevlm_layers = layers
        if ratio_list is not None:
            ratio_list = [float(x) for x in ratio_list]
            lm.sparsevlm_ratio_list = ratio_list
            self.config.sparsevlm_ratio_list = ratio_list
        if use_priority_heads is not None:
            lm.sparsevlm_use_priority_heads = bool(use_priority_heads)
            self.config.sparsevlm_use_priority_heads = bool(use_priority_heads)
        if priority_heads is not None:
            lm.sparsevlm_priority_heads = int(priority_heads)
            self.config.sparsevlm_priority_heads = int(priority_heads)


__all__ = ["Qwen3VLForConditionalGeneration"]
