"""PyramidDrop (PDrop) baseline for Qwen3-VL.

PDrop prunes visual tokens in multiple decoder stages. At each stage it scores
visual keys with a manual QK attention map from the last text query token (using
the next rank layer's projections), then keeps top tokens relative to the
*original* visual token count.

Design mirrors `qwen3_vl_random` / `qwen3_vl_visionzip` / `qwen3_vl_fastv` / `qwen3_vl_sparsevlm`:
* Subclass upstream `transformers.models.qwen3_vl` and only override `forward`.
* **Training / batch_size>1**: after each stage, block dropped visual keys via attention mask.
* **Inference (batch_size=1)**: after each stage, physically shorten the sequence;
  on decode, rebuild attention masks when layer-specific KV caches are shorter than layer 0.

PDrop computes its own QK scores, so ``attn_implementation=sdpa`` is fine.

Hyperparameters (set via config or LMMS-Eval wrapper after load):
    config.pdrop_layers      (default [8, 16, 24])
    config.pdrop_ratio_list  (default [1.0, 0.5, 0.25, 0.125])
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
    Qwen3VLTextModel as _Qwen3VLTextModel,
    apply_rotary_pos_emb,
    repeat_kv,
)


DEFAULT_PDROP_LAYERS = [8, 16, 24]
DEFAULT_PDROP_RATIO_LIST = [1.0, 0.5, 0.25, 0.125]


def _get_attr(obj, name: str, default):
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return val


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


def _apply_pdrop_drop(attention_mask, visual_mask, image_token_mask):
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
# Text decoder: multi-stage PDrop pruning (mask path or physical path).
# ---------------------------------------------------------------------------
class PDropTextModel(_Qwen3VLTextModel):
    def _init_pdrop_state(self):
        self.pdrop_layers = list(_get_attr(self, "pdrop_layers", DEFAULT_PDROP_LAYERS))
        self.pdrop_ratio_list = list(_get_attr(self, "pdrop_ratio_list", DEFAULT_PDROP_RATIO_LIST))
        self.pdrop_disable_deepstack = bool(_get_attr(self, "pdrop_disable_deepstack", True))
        self.pdrop_physical_drop_inference = bool(_get_attr(self, "pdrop_physical_drop_inference", True))
        self._pdrop_prefill_physically_pruned = False
        self._pdrop_use_mask_drop = False
        self._pdrop_visual_mask = None
        self._pdrop_image_token_mask = None

    def _pdrop_active(self) -> bool:
        ratio_list = [float(x) for x in getattr(self, "pdrop_ratio_list", DEFAULT_PDROP_RATIO_LIST)]
        return any(float(r) < 0.999 for r in ratio_list[1:])

    def _pdrop_use_physical_drop(self, batch_size: int) -> bool:
        return (
            not self.training
            and batch_size == 1
            and bool(getattr(self, "pdrop_physical_drop_inference", True))
        )

    def _pdrop_needs_layer_specific_mask(self, layer_idx: int, past_key_values: Optional[Cache]) -> bool:
        if past_key_values is None or layer_idx == 0:
            return False
        if layer_idx >= len(past_key_values.layers):
            return False
        full_len = past_key_values.get_seq_length(0)
        layer_len = past_key_values.layers[layer_idx].get_seq_length()
        return layer_len < full_len

    def _pdrop_rebuild_decode_mask_for_layer(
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

    def _pdrop_compute_keep_full(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        visual_pos_masks: torch.Tensor,
        causal_attention_mask: Optional[torch.Tensor],
        rank_layer_idx: int,
        target_keep_ratio: float,
        original_visual_len: int,
    ) -> Optional[torch.Tensor]:
        """PDrop QK scoring: last text query attends to visual keys; return full-seq keep mask."""
        device = hidden_states.device
        dtype = hidden_states.dtype
        seq_len = int(hidden_states.shape[1])
        visual_mask = visual_pos_masks[0].to(device)
        visual_indices = torch.nonzero(visual_mask, as_tuple=False).flatten()
        if visual_indices.numel() == 0:
            return None

        current_n_vis = int(visual_indices.numel())
        target_keep = max(1, int(round(original_visual_len * float(target_keep_ratio))))
        target_keep = min(target_keep, current_n_vis)
        if target_keep >= current_n_vis:
            return None

        non_visual_indices = torch.nonzero(~visual_mask, as_tuple=False).flatten()
        if non_visual_indices.numel() == 0:
            return None
        query_idx = int(non_visual_indices[-1].item())

        rank_layer_idx = min(max(int(rank_layer_idx), 0), len(self.layers) - 1)
        decoder_layer = self.layers[rank_layer_idx]
        self_attn = decoder_layer.self_attn

        hidden_norm = decoder_layer.input_layernorm(hidden_states)
        input_shape = hidden_norm.shape[:-1]
        hidden_shape = (*input_shape, -1, self_attn.head_dim)

        query_states = self_attn.q_norm(self_attn.q_proj(hidden_norm).view(hidden_shape)).transpose(1, 2)
        key_states = self_attn.k_norm(self_attn.k_proj(hidden_norm).view(hidden_shape)).transpose(1, 2)

        cos, sin = self.rotary_emb(hidden_norm, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        key_states = repeat_kv(key_states, self_attn.num_key_value_groups)

        q = query_states[:, :, query_idx : query_idx + 1, :]
        attn_logits = torch.matmul(q, key_states.transpose(2, 3)) * self_attn.scaling
        if causal_attention_mask is not None:
            mask_slice = causal_attention_mask[:, :, query_idx : query_idx + 1, : key_states.shape[-2]]
            attn_logits = attn_logits + mask_slice
        attn_weights = torch.softmax(attn_logits.float(), dim=-1).to(dtype)

        visual_scores = attn_weights[0, :, 0, visual_indices].mean(dim=0)
        keep_local = torch.topk(visual_scores, k=target_keep, largest=True).indices.sort().values
        visual_keep_mask = torch.zeros(current_n_vis, dtype=torch.bool, device=device)
        visual_keep_mask[keep_local] = True

        keep_full = torch.ones(seq_len, dtype=torch.bool, device=device)
        keep_full[visual_indices] = visual_keep_mask
        return keep_full

    def _pdrop_prune_after_rank_layer(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        visual_pos_masks: torch.Tensor,
        attention_mask_2d: Optional[torch.Tensor],
        causal_attention_mask: Optional[torch.Tensor],
        rank_layer_idx: int,
        target_keep_ratio: float,
        original_visual_len: int,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
    ):
        assert hidden_states.shape[0] == 1, "PDrop physical drop currently assumes batch_size=1."

        device = hidden_states.device
        bsz, seq_len, _ = hidden_states.shape
        keep_full = self._pdrop_compute_keep_full(
            hidden_states=hidden_states,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            causal_attention_mask=causal_attention_mask,
            rank_layer_idx=rank_layer_idx,
            target_keep_ratio=target_keep_ratio,
            original_visual_len=original_visual_len,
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
        if not getattr(self, "_pdrop_debug_printed", False):
            print(
                f"[PDrop-Qwen3VL] rank_layer={rank_layer_idx}, target_ratio={target_keep_ratio:.4f}, "
                f"orig_vis={original_visual_len}, current_vis={current_n_vis}, keep_vis={target_keep}, "
                f"seq {seq_len} -> {new_seq_len}",
                flush=True,
            )
            self._pdrop_debug_printed = True

        return (
            new_hidden_states,
            new_position_ids,
            new_visual_pos_masks,
            new_attention_mask_2d,
            new_deepstack_visual_embeds,
            True,
        )

    def _pdrop_apply_mask_drop_after_rank_layer(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        visual_pos_masks: torch.Tensor,
        attention_mask,
        attention_mask_2d: Optional[torch.Tensor],
        causal_attention_mask: Optional[torch.Tensor],
        text_position_ids: Optional[torch.LongTensor],
        past_key_values: Optional[Cache],
        rank_layer_idx: int,
        target_keep_ratio: float,
        original_visual_len: int,
    ):
        keep_full = self._pdrop_compute_keep_full(
            hidden_states=hidden_states,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            causal_attention_mask=causal_attention_mask,
            rank_layer_idx=rank_layer_idx,
            target_keep_ratio=target_keep_ratio,
            original_visual_len=original_visual_len,
        )
        if keep_full is None:
            return attention_mask, self._pdrop_visual_mask, self._pdrop_image_token_mask

        image_token_mask = visual_pos_masks
        stage_visual_mask = torch.zeros_like(visual_pos_masks)
        keep_full_batch = keep_full.unsqueeze(0).expand_as(visual_pos_masks)
        stage_visual_mask[visual_pos_masks] = keep_full_batch[visual_pos_masks]

        if self._pdrop_visual_mask is None:
            visual_mask = stage_visual_mask
        else:
            visual_mask = self._pdrop_visual_mask & stage_visual_mask

        new_attention_mask = _create_causal_mask_for_pruning(
            self.config,
            hidden_states,
            attention_mask_2d,
            past_key_values,
            text_position_ids,
        )
        new_attention_mask = _apply_pdrop_drop(new_attention_mask, visual_mask, image_token_mask)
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

        if not hasattr(self, "pdrop_layers"):
            self._init_pdrop_state()

        pdrop_active = self._pdrop_active()
        pdrop_layers = [int(x) for x in getattr(self, "pdrop_layers", DEFAULT_PDROP_LAYERS)]
        pdrop_ratio_list = [float(x) for x in getattr(self, "pdrop_ratio_list", DEFAULT_PDROP_RATIO_LIST)]

        if pdrop_active and len(pdrop_ratio_list) != len(pdrop_layers) + 1:
            raise ValueError(
                f"pdrop_ratio_list length should be len(pdrop_layers)+1, "
                f"got layers={pdrop_layers}, ratios={pdrop_ratio_list}"
            )

        if pdrop_active and getattr(self, "pdrop_disable_deepstack", True):
            deepstack_visual_embeds = None

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        initial_past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        pdrop_prefill = bool(pdrop_active and initial_past_len == 0 and inputs_embeds.shape[1] > 1)
        pdrop_decode = bool(pdrop_active and initial_past_len > 0 and inputs_embeds.shape[1] == 1)
        use_physical_drop = self._pdrop_use_physical_drop(int(inputs_embeds.shape[0]))

        if pdrop_prefill:
            self._pdrop_prefill_physically_pruned = False
            self._pdrop_use_mask_drop = False
            self._pdrop_visual_mask = None
            self._pdrop_image_token_mask = None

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
            pdrop_attention_mask_2d = attention_mask.to(device=inputs_embeds.device)
        else:
            pdrop_attention_mask_2d = torch.ones(
                (inputs_embeds.shape[0], inputs_embeds.shape[1]),
                dtype=torch.long,
                device=inputs_embeds.device,
            )

        attention_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=pdrop_attention_mask_2d,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )

        if (
            pdrop_decode
            and self._pdrop_use_mask_drop
            and self._pdrop_visual_mask is not None
            and self._pdrop_image_token_mask is not None
        ):
            attention_mask = _create_causal_mask_for_pruning(
                self.config,
                inputs_embeds,
                pdrop_attention_mask_2d,
                past_key_values,
                text_position_ids,
            )
            attention_mask = _apply_pdrop_drop(
                attention_mask, self._pdrop_visual_mask, self._pdrop_image_token_mask
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        pdrop_layer_to_stage = {layer_id: i for i, layer_id in enumerate(pdrop_layers)}
        pdrop_original_visual_len = None
        if pdrop_active and visual_pos_masks is not None:
            pdrop_original_visual_len = int(visual_pos_masks[0].sum().item())

        for layer_idx, decoder_layer in enumerate(self.layers):
            rank_layer_id = layer_idx + 1
            layer_text_position_ids = text_position_ids
            layer_position_embeddings = position_embeddings

            if (
                pdrop_decode
                and use_physical_drop
                and self._pdrop_prefill_physically_pruned
                and past_key_values is not None
                and self._pdrop_needs_layer_specific_mask(layer_idx, past_key_values)
            ):
                rebuilt = self._pdrop_rebuild_decode_mask_for_layer(
                    hidden_states=hidden_states,
                    past_key_values=past_key_values,
                    text_position_ids=layer_text_position_ids,
                    layer_idx=layer_idx,
                )
                if rebuilt is not None:
                    attention_mask = rebuilt

            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=layer_text_position_ids,
                past_key_values=past_key_values,
                position_embeddings=layer_position_embeddings,
                **kwargs,
            )

            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

            need_pdrop = (
                pdrop_active
                and rank_layer_id in pdrop_layer_to_stage
                and hidden_states.shape[1] > 1
                and visual_pos_masks is not None
                and pdrop_original_visual_len is not None
            )
            if need_pdrop:
                stage = pdrop_layer_to_stage[rank_layer_id]
                target_keep_ratio = pdrop_ratio_list[stage + 1]
                rank_layer_idx_for_score = min(rank_layer_id, len(self.layers) - 1)

                if use_physical_drop and pdrop_prefill:
                    (
                        hidden_states,
                        position_ids,
                        visual_pos_masks,
                        pdrop_attention_mask_2d,
                        deepstack_visual_embeds,
                        did_prune,
                    ) = self._pdrop_prune_after_rank_layer(
                        hidden_states=hidden_states,
                        position_ids=position_ids,
                        visual_pos_masks=visual_pos_masks,
                        attention_mask_2d=pdrop_attention_mask_2d,
                        causal_attention_mask=attention_mask,
                        rank_layer_idx=rank_layer_idx_for_score,
                        target_keep_ratio=target_keep_ratio,
                        original_visual_len=pdrop_original_visual_len,
                        deepstack_visual_embeds=deepstack_visual_embeds,
                    )
                    if did_prune:
                        self._pdrop_prefill_physically_pruned = True
                        text_position_ids = position_ids[0] if position_ids is not None else None
                        attention_mask = create_causal_mask(
                            config=self.config,
                            inputs_embeds=hidden_states,
                            attention_mask=pdrop_attention_mask_2d,
                            past_key_values=None,
                            position_ids=text_position_ids,
                        )
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        layer_text_position_ids = text_position_ids
                        layer_position_embeddings = position_embeddings
                elif not use_physical_drop or self.training or int(hidden_states.shape[0]) > 1:
                    attention_mask, visual_mask, image_token_mask = self._pdrop_apply_mask_drop_after_rank_layer(
                        hidden_states=hidden_states,
                        position_ids=position_ids,
                        visual_pos_masks=visual_pos_masks,
                        attention_mask=attention_mask,
                        attention_mask_2d=pdrop_attention_mask_2d,
                        causal_attention_mask=attention_mask,
                        text_position_ids=text_position_ids,
                        past_key_values=past_key_values,
                        rank_layer_idx=rank_layer_idx_for_score,
                        target_keep_ratio=target_keep_ratio,
                        original_visual_len=pdrop_original_visual_len,
                    )
                    if visual_mask is not None and image_token_mask is not None:
                        self._pdrop_use_mask_drop = True
                        self._pdrop_visual_mask = visual_mask
                        self._pdrop_image_token_mask = image_token_mask

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


# ---------------------------------------------------------------------------
# Top-level model: standard Qwen3-VL embed path; PDrop runs in the decoder.
# ---------------------------------------------------------------------------
class Qwen3VLPDropModel(_Qwen3VLModel):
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
    """Drop-in `Qwen3VLForConditionalGeneration` with PyramidDrop visual-token pruning."""

    config_class = Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = Qwen3VLPDropModel
        self.model.language_model.__class__ = PDropTextModel

        lm = self.model.language_model
        lm._init_pdrop_state()
        lm.pdrop_layers = list(_get_attr(config, "pdrop_layers", DEFAULT_PDROP_LAYERS))
        lm.pdrop_ratio_list = list(_get_attr(config, "pdrop_ratio_list", DEFAULT_PDROP_RATIO_LIST))
        lm.pdrop_disable_deepstack = bool(_get_attr(config, "pdrop_disable_deepstack", True))

    def set_pdrop_params(
        self,
        layers: Optional[list[int]] = None,
        ratio_list: Optional[list[float]] = None,
    ):
        lm = self.model.language_model
        if layers is not None:
            layers = [int(x) for x in layers]
            lm.pdrop_layers = layers
            self.config.pdrop_layers = layers
        if ratio_list is not None:
            ratio_list = [float(x) for x in ratio_list]
            lm.pdrop_ratio_list = ratio_list
            self.config.pdrop_ratio_list = ratio_list


__all__ = ["Qwen3VLForConditionalGeneration"]
