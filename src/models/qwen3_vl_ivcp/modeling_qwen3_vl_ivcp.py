"""IVCP baseline for Qwen3-VL.

IVCP prunes visual tokens once at decoder layer ``ivcp_k`` using value-state
similarity collected after layer ``ivcp_k - 1``:

* text-query / value-to-image similarity
* top-attention anchor tokens / value-to-image similarity
* priority position-encoding tokens from cos/sin statistics
* fill remaining budget to ~50% of image tokens

Design mirrors the other pruning baselines in this repo:
* Subclass upstream ``transformers.models.qwen3_vl`` and override ``forward``.
* **Training / batch_size>1**: block dropped visual keys via attention mask.
* **Inference (batch_size=1)**: physically shorten the sequence at ``ivcp_k`` and
  prune KV cache for layers ``< ivcp_k``.

Hyperparameters:
    config.ivcp_config["ivcp_k"]  – pruning layer index (default 16)
"""

from __future__ import annotations

import math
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
)


DEFAULT_IVCP_K = 16


def _get_attr(obj, name: str, default):
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        cfg = getattr(obj, "ivcp_config", None)
        if cfg is None:
            cfg = getattr(getattr(obj, "config", None), "ivcp_config", None)
        if isinstance(cfg, dict):
            val = cfg.get(name, None)
    if val is None:
        return default
    return val


def _normalize_ivcp_config(ivcp_config) -> Optional[dict]:
    if ivcp_config is None:
        return None
    if not isinstance(ivcp_config, dict):
        raise TypeError(f"ivcp_config must be dict/None, got {type(ivcp_config)}")
    merged = {"ivcp_k": int(DEFAULT_IVCP_K)}
    merged.update(ivcp_config)
    merged["ivcp_k"] = int(merged["ivcp_k"])
    return merged


def _get_ivcp_config(obj) -> Optional[dict]:
    cfg = getattr(obj, "ivcp_config", None)
    if cfg is None:
        cfg = getattr(getattr(obj, "config", None), "ivcp_config", None)
    return _normalize_ivcp_config(cfg)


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
        mask_factory_function=mask_factory_function,
        attention_mask=attention_mask,
        allow_is_causal_skip=True,
        dtype=dtype,
        config=config,
        use_vmap=False,
        device=device,
    )


def _apply_ivcp_drop(attention_mask, visual_mask, image_token_mask):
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
# Text decoder: single-stage IVCP pruning (mask path or physical path).
# ---------------------------------------------------------------------------
class IVCPTextModel(_Qwen3VLTextModel):
    def _init_ivcp_state(self):
        cfg = _get_ivcp_config(self)
        self.ivcp_k = int(_get_attr(self, "ivcp_k", cfg["ivcp_k"] if cfg else DEFAULT_IVCP_K))
        self.ivcp_disable_deepstack = bool(_get_attr(self, "ivcp_disable_deepstack", True))
        self.ivcp_physical_drop_inference = bool(_get_attr(self, "ivcp_physical_drop_inference", True))
        self.ivcp_debug = bool(_get_attr(self, "ivcp_debug", False))
        self._ivcp_prefill_physically_pruned = False
        self._ivcp_use_mask_drop = False
        self._ivcp_visual_mask = None
        self._ivcp_image_token_mask = None

    def _ivcp_active(self) -> bool:
        return _get_ivcp_config(self) is not None

    def _ivcp_use_physical_drop(self, batch_size: int) -> bool:
        return (
            not self.training
            and batch_size == 1
            and bool(getattr(self, "ivcp_physical_drop_inference", True))
        )

    def _ivcp_needs_layer_specific_mask(self, layer_idx: int, past_key_values: Optional[Cache]) -> bool:
        if past_key_values is None or layer_idx == 0:
            return False
        if layer_idx >= len(past_key_values.layers):
            return False
        full_len = past_key_values.get_seq_length(0)
        layer_len = past_key_values.layers[layer_idx].get_seq_length()
        return layer_len < full_len

    def _ivcp_rebuild_decode_mask_for_layer(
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

    def _ivcp_value_states_from_hidden(self, hidden_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        layer = self.layers[layer_idx]
        attn = layer.self_attn
        hidden_norm = layer.input_layernorm(hidden_states)
        hidden_shape = (*hidden_norm.shape[:-1], -1, attn.head_dim)
        return attn.v_proj(hidden_norm).view(hidden_shape).transpose(1, 2)

    def _ivcp_value_similarity(
        self,
        value_states: torch.Tensor,
        query_token_indices: torch.LongTensor,
        head_dim: int,
        img_start: int,
        img_len: int,
    ) -> torch.Tensor:
        if value_states.shape[0] != 1:
            raise NotImplementedError("IVCP currently supports batch_size=1 only")

        value_states_query = value_states[:, :, query_token_indices, :]
        value_states_t = value_states[:, :, img_start : img_start + img_len, :].transpose(2, 3)
        scale = math.sqrt(head_dim)
        sim_slice = torch.einsum("bhqd,bhdk->bhqk", value_states_query, value_states_t) / scale
        weights_slice = F.softmax(sim_slice, dim=-1, dtype=torch.float32).to(value_states.dtype)
        return torch.mean(weights_slice, dim=(0, 1))

    def _ivcp_compute_keep_full(
        self,
        critical_value_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        visual_pos_masks: torch.Tensor,
        seq_len: int,
        head_dim: int,
        layer_idx: int,
    ) -> Optional[torch.Tensor]:
        device = critical_value_states.device
        visual_mask = visual_pos_masks[0].to(device)
        visual_indices = torch.nonzero(visual_mask, as_tuple=False).flatten()
        image_token_length = int(visual_indices.numel())
        if image_token_length <= 0:
            return None

        image_token_start_index = int(visual_indices[0].item())
        text_query_indices = torch.arange(
            image_token_start_index + image_token_length + 2,
            seq_len,
            device=device,
        )
        if text_query_indices.numel() == 0:
            return None

        value_attn_text_to_img = self._ivcp_value_similarity(
            critical_value_states,
            text_query_indices,
            head_dim,
            img_start=image_token_start_index,
            img_len=image_token_length,
        )
        value_attn_text_to_img_mean = torch.mean(value_attn_text_to_img, dim=0)
        top_attention_rank_index = value_attn_text_to_img_mean.topk(
            max(1, round(image_token_length * 0.01))
        ).indices + image_token_start_index

        value_attn_a_to_img = self._ivcp_value_similarity(
            critical_value_states,
            top_attention_rank_index,
            head_dim,
            img_start=image_token_start_index,
            img_len=image_token_length,
        )

        img_scores_final = torch.cat((value_attn_text_to_img, value_attn_a_to_img), dim=0)
        img_scores_final_mean = torch.mean(img_scores_final, dim=0)

        cos, sin = position_embeddings
        cos_mean = cos[0, image_token_start_index : image_token_start_index + image_token_length, :].mean(dim=1)
        sin_mean = sin[0, image_token_start_index : image_token_start_index + image_token_length, :].mean(dim=1)
        topk_index_1 = cos_mean.topk(round(image_token_length * 0.1)).indices + image_token_start_index
        topk_index_2 = sin_mean.topk(round(image_token_length * 0.1)).indices + image_token_start_index
        pe_index = torch.cat((topk_index_1, topk_index_2))

        priority_indices = torch.cat((pe_index, top_attention_rank_index))
        priority_indices_unique = torch.unique(priority_indices)
        target_image_token_count = round(image_token_length * 0.5)
        remaining_count = target_image_token_count - len(priority_indices_unique)

        if remaining_count > 0:
            all_value_scores_indices = img_scores_final_mean.topk(image_token_length).indices + image_token_start_index
            mask = ~torch.isin(all_value_scores_indices, priority_indices_unique)
            additional_indices = all_value_scores_indices[mask][:remaining_count]
            selected_image_indices = torch.cat((priority_indices_unique, additional_indices))
        else:
            selected_image_indices = priority_indices_unique

        keep_indices = torch.cat(
            (
                torch.arange(image_token_start_index, device=device),
                selected_image_indices,
                torch.arange(image_token_start_index + image_token_length, seq_len, device=device),
            )
        )
        keep_indices = torch.unique(keep_indices, sorted=True)

        keep_full = torch.zeros(seq_len, dtype=torch.bool, device=device)
        keep_full[keep_indices] = True
        return keep_full

    def _ivcp_prune_past_key_values(self, past_key_values: Cache, keep_indices: torch.Tensor, current_layer_idx: int):
        if isinstance(past_key_values, DynamicCache):
            for layer_idx in range(len(past_key_values.layers)):
                if layer_idx >= current_layer_idx:
                    continue
                layer = past_key_values.layers[layer_idx]
                if not getattr(layer, "is_initialized", False):
                    continue
                keep = keep_indices.to(layer.keys.device)
                if layer.keys is not None:
                    layer.keys = layer.keys[:, :, keep, :]
                if layer.values is not None:
                    layer.values = layer.values[:, :, keep, :]
            if hasattr(past_key_values, "_seen_tokens"):
                past_key_values._seen_tokens = len(keep_indices)
            return

        new_past_key_values = []
        for layer_idx, (key_states, value_states) in enumerate(past_key_values):
            if layer_idx < current_layer_idx:
                keep = keep_indices.to(key_states.device)
                new_past_key_values.append(
                    (
                        key_states[:, :, keep, :],
                        value_states[:, :, keep, :],
                    )
                )
            else:
                new_past_key_values.append((key_states, value_states))
        past_key_values.clear()
        past_key_values.extend(new_past_key_values)

    def _ivcp_prune_after_collect(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        visual_pos_masks: torch.Tensor,
        attention_mask_2d: Optional[torch.Tensor],
        keep_full: torch.Tensor,
        ivcp_k: int,
        past_key_values: Optional[Cache],
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
    ):
        assert hidden_states.shape[0] == 1, "IVCP physical drop currently assumes batch_size=1."

        device = hidden_states.device
        bsz, seq_len, _ = hidden_states.shape
        keep_indices = torch.nonzero(keep_full, as_tuple=False).flatten()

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

        if past_key_values is not None:
            self._ivcp_prune_past_key_values(past_key_values, keep_indices, ivcp_k)

        if bool(getattr(self, "ivcp_debug", False)) and not getattr(self, "_ivcp_debug_printed", False):
            old_vis = int(visual_pos_masks[0].sum().item()) if visual_pos_masks is not None else 0
            new_vis = int(new_visual_pos_masks[0].sum().item()) if new_visual_pos_masks is not None else 0
            print(
                f"[IVCP-Qwen3VL] layer={ivcp_k}, image_tokens {old_vis} -> {new_vis}, "
                f"seq {seq_len} -> {new_seq_len}",
                flush=True,
            )
            self._ivcp_debug_printed = True

        return (
            new_hidden_states,
            new_position_ids,
            new_visual_pos_masks,
            new_attention_mask_2d,
            new_deepstack_visual_embeds,
        )

    def _ivcp_apply_mask_drop(
        self,
        visual_pos_masks: torch.Tensor,
        attention_mask,
        attention_mask_2d: Optional[torch.Tensor],
        text_position_ids: Optional[torch.LongTensor],
        past_key_values: Optional[Cache],
        keep_full: torch.Tensor,
        hidden_states: torch.Tensor,
    ):
        image_token_mask = visual_pos_masks
        stage_visual_mask = torch.zeros_like(visual_pos_masks)
        keep_full_batch = keep_full.unsqueeze(0).expand_as(visual_pos_masks)
        stage_visual_mask[visual_pos_masks] = keep_full_batch[visual_pos_masks]

        visual_mask = stage_visual_mask if self._ivcp_visual_mask is None else self._ivcp_visual_mask & stage_visual_mask

        new_attention_mask = _create_causal_mask_for_pruning(
            self.config,
            hidden_states,
            attention_mask_2d,
            past_key_values,
            text_position_ids,
        )
        new_attention_mask = _apply_ivcp_drop(new_attention_mask, visual_mask, image_token_mask)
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

        if not hasattr(self, "ivcp_k"):
            self._init_ivcp_state()

        ivcp_active = self._ivcp_active()
        ivcp_k = int(getattr(self, "ivcp_k", DEFAULT_IVCP_K))

        if ivcp_active and getattr(self, "ivcp_disable_deepstack", True):
            deepstack_visual_embeds = None

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        initial_past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        ivcp_prefill = bool(ivcp_active and initial_past_len == 0 and inputs_embeds.shape[1] > 1)
        ivcp_decode = bool(ivcp_active and initial_past_len > 0 and inputs_embeds.shape[1] == 1)
        use_physical_drop = self._ivcp_use_physical_drop(int(inputs_embeds.shape[0]))

        if ivcp_prefill:
            self._ivcp_prefill_physically_pruned = False
            self._ivcp_use_mask_drop = False
            self._ivcp_visual_mask = None
            self._ivcp_image_token_mask = None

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
            ivcp_attention_mask_2d = attention_mask.to(device=inputs_embeds.device)
        else:
            ivcp_attention_mask_2d = torch.ones(
                (inputs_embeds.shape[0], inputs_embeds.shape[1]),
                dtype=torch.long,
                device=inputs_embeds.device,
            )

        attention_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=ivcp_attention_mask_2d,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )

        if (
            ivcp_decode
            and self._ivcp_use_mask_drop
            and self._ivcp_visual_mask is not None
            and self._ivcp_image_token_mask is not None
        ):
            attention_mask = _create_causal_mask_for_pruning(
                self.config,
                inputs_embeds,
                ivcp_attention_mask_2d,
                past_key_values,
                text_position_ids,
            )
            attention_mask = _apply_ivcp_drop(
                attention_mask, self._ivcp_visual_mask, self._ivcp_image_token_mask
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        critical_value_states = None

        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_text_position_ids = text_position_ids
            layer_position_embeddings = position_embeddings

            if (
                ivcp_decode
                and use_physical_drop
                and self._ivcp_prefill_physically_pruned
                and past_key_values is not None
                and self._ivcp_needs_layer_specific_mask(layer_idx, past_key_values)
            ):
                rebuilt = self._ivcp_rebuild_decode_mask_for_layer(
                    hidden_states=hidden_states,
                    past_key_values=past_key_values,
                    text_position_ids=layer_text_position_ids,
                    layer_idx=layer_idx,
                )
                if rebuilt is not None:
                    attention_mask = rebuilt

            need_ivcp_prune = (
                ivcp_active
                and ivcp_prefill
                and layer_idx == ivcp_k
                and critical_value_states is not None
                and visual_pos_masks is not None
                and int(visual_pos_masks[0].sum().item()) > 0
            )

            if need_ivcp_prune:
                head_dim = int(self.layers[layer_idx].self_attn.head_dim)
                keep_full = self._ivcp_compute_keep_full(
                    critical_value_states=critical_value_states,
                    position_embeddings=position_embeddings,
                    visual_pos_masks=visual_pos_masks,
                    seq_len=int(hidden_states.shape[1]),
                    head_dim=head_dim,
                    layer_idx=layer_idx,
                )
                if keep_full is not None and int(keep_full.sum().item()) < int(keep_full.numel()):
                    if use_physical_drop:
                        (
                            hidden_states,
                            position_ids,
                            visual_pos_masks,
                            ivcp_attention_mask_2d,
                            deepstack_visual_embeds,
                        ) = self._ivcp_prune_after_collect(
                            hidden_states=hidden_states,
                            position_ids=position_ids,
                            visual_pos_masks=visual_pos_masks,
                            attention_mask_2d=ivcp_attention_mask_2d,
                            keep_full=keep_full,
                            ivcp_k=ivcp_k,
                            past_key_values=past_key_values,
                            deepstack_visual_embeds=deepstack_visual_embeds,
                        )
                        self._ivcp_prefill_physically_pruned = True
                        text_position_ids = (
                            position_ids[0]
                            if position_ids is not None and position_ids.shape[0] == 4
                            else None
                        )
                        attention_mask = create_causal_mask(
                            config=self.config,
                            inputs_embeds=hidden_states,
                            attention_mask=ivcp_attention_mask_2d,
                            past_key_values=None,
                            position_ids=text_position_ids,
                        )
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        layer_text_position_ids = text_position_ids
                        layer_position_embeddings = position_embeddings
                    elif not use_physical_drop or self.training or int(hidden_states.shape[0]) > 1:
                        attention_mask, visual_mask, image_token_mask = self._ivcp_apply_mask_drop(
                            visual_pos_masks=visual_pos_masks,
                            attention_mask=attention_mask,
                            attention_mask_2d=ivcp_attention_mask_2d,
                            text_position_ids=text_position_ids,
                            past_key_values=past_key_values,
                            keep_full=keep_full,
                            hidden_states=hidden_states,
                        )
                        self._ivcp_use_mask_drop = True
                        self._ivcp_visual_mask = visual_mask
                        self._ivcp_image_token_mask = image_token_mask

            layer_input = hidden_states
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

            if ivcp_active and ivcp_prefill and layer_idx == ivcp_k - 1:
                critical_value_states = self._ivcp_value_states_from_hidden(layer_input, ivcp_k - 1)

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


# ---------------------------------------------------------------------------
# Top-level model: standard Qwen3-VL embed path; IVCP runs in the decoder.
# ---------------------------------------------------------------------------
class Qwen3VLIVCPModel(_Qwen3VLModel):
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
        if not _get_ivcp_config(self):
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                **kwargs,
            )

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

        if visual_pos_masks is not None and visual_pos_masks.shape[0] == 1 and visual_pos_masks[0].any():
            vis_idx = torch.nonzero(visual_pos_masks[0], as_tuple=False).flatten()
            self.language_model.image_start_index = int(vis_idx[0].item())
            self.language_model.n_image_tokens = int(vis_idx.numel())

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
    """Drop-in ``Qwen3VLForConditionalGeneration`` with IVCP visual-token pruning."""

    config_class = Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = Qwen3VLIVCPModel
        self.model.language_model.__class__ = IVCPTextModel

        normalized = _normalize_ivcp_config(getattr(config, "ivcp_config", None))
        if normalized is not None:
            self.set_ivcp_config(normalized)
        else:
            self.model.language_model._init_ivcp_state()

    def set_ivcp_config(self, ivcp_config: Optional[dict] = None, **kwargs):
        if ivcp_config is None and kwargs:
            ivcp_config = kwargs
        normalized = _normalize_ivcp_config(ivcp_config)
        self.config.ivcp_config = normalized
        self.model.ivcp_config = normalized
        self.model.language_model.ivcp_config = normalized
        if normalized is not None:
            self.model.language_model.ivcp_k = int(normalized["ivcp_k"])
        if hasattr(self.model, "config"):
            self.model.config.ivcp_config = normalized
        if hasattr(self.model.language_model, "config"):
            self.model.language_model.config.ivcp_config = normalized
        return normalized


__all__ = ["Qwen3VLForConditionalGeneration"]
