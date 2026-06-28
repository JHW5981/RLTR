"""Faithful IVCP baseline for HuggingFace LLaVA (IVC-Prune LLaMA path).

Matches the original IVC-Prune LLaVA implementation:
* Collect a full value-state similarity matrix (V×V softmax) at decoder layer ``ivcp_k - 1``.
* At layer ``ivcp_k``, keep the union of:
  - top 1% image tokens ranked by text-query value similarity (seed)
  - top 20% image tokens from seed+text anchors
  - top 5% cos-PE and top 5% sin-PE priority tokens
* No fixed 50% budget; keep ratio follows the original union rule.

Integration uses subclassing (not forking transformers) with dynamic ``visual_pos_masks``
from ``get_placeholder_mask``, equivalent to the original hard-coded
``image_token_start_index`` / ``image_token_length`` when the prompt layout is standard.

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
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.utils.generic import merge_with_config_defaults

from transformers.models.llama.modeling_llama import LlamaModel as _LlamaModel
from transformers.models.llava.configuration_llava import LlavaConfig
from transformers.models.llava.modeling_llava import (
    LlavaForConditionalGeneration as _LlavaForConditionalGeneration,
    LlavaModel as _LlavaModel,
    LlavaModelOutputWithPast,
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


class IVCPLlamaModel(_LlamaModel):
    def _init_ivcp_state(self):
        cfg = _get_ivcp_config(self)
        self.ivcp_k = int(_get_attr(self, "ivcp_k", cfg["ivcp_k"] if cfg else DEFAULT_IVCP_K))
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
        position_ids: Optional[torch.LongTensor],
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
            position_ids,
            layer_idx,
        )

    def _ivcp_compute_value_weights(self, hidden_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """V×V value similarity matrix at layer ``layer_idx`` (original IVC-Prune LLaVA path)."""
        layer = self.layers[layer_idx]
        attn = layer.self_attn
        bsz, q_len, _ = hidden_states.shape
        value_states = attn.v_proj(hidden_states)
        num_kv_heads = attn.k_proj.out_features // attn.head_dim
        value_states = value_states.view(bsz, q_len, num_kv_heads, attn.head_dim).transpose(1, 2)
        value_weights = torch.matmul(value_states, value_states.transpose(2, 3)) / math.sqrt(attn.head_dim)
        return F.softmax(value_weights, dim=-1, dtype=torch.float32).to(value_states.dtype)

    def _ivcp_resolve_image_span(
        self,
        visual_pos_masks: torch.Tensor,
    ) -> Optional[tuple[int, int]]:
        visual_mask = visual_pos_masks[0].to(dtype=torch.bool)
        visual_indices = torch.nonzero(visual_mask, as_tuple=False).flatten()
        if visual_indices.numel() == 0:
            return None
        return int(visual_indices[0].item()), int(visual_indices.numel())

    def _ivcp_compute_keep_full(
        self,
        critical_value_weights: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        visual_pos_masks: torch.Tensor,
        seq_len: int,
    ) -> Optional[torch.Tensor]:
        """Original IVC-Prune LLaVA token selection (union, no fixed keep ratio)."""
        device = critical_value_weights.device
        span = self._ivcp_resolve_image_span(visual_pos_masks)
        if span is None:
            return None

        image_token_start_index, image_token_length = span
        text_query_start = image_token_start_index + image_token_length + 2
        if text_query_start >= seq_len:
            return None

        value_sim_avg = torch.mean(critical_value_weights, dim=1)[0]

        value_attn_question = torch.mean(value_sim_avg[text_query_start:], dim=0)
        value_attn_img = value_attn_question[
            image_token_start_index : image_token_start_index + image_token_length
        ]
        top_seed_index = value_attn_img.topk(max(1, round(image_token_length * 0.01))).indices + image_token_start_index

        anchor_dim = torch.cat(
            (
                top_seed_index,
                torch.arange(text_query_start, seq_len, device=device),
            )
        )
        value_related_attn = torch.mean(value_sim_avg[anchor_dim], dim=0)
        value_related_img = value_related_attn[
            image_token_start_index : image_token_start_index + image_token_length
        ]
        top_value_index = (
            value_related_img.topk(round(image_token_length * 0.2)).indices + image_token_start_index
        )

        cos_pe, sin_pe = position_embeddings
        cos_mean = cos_pe[0, image_token_start_index : image_token_start_index + image_token_length].mean(dim=1)
        sin_mean = sin_pe[0, image_token_start_index : image_token_start_index + image_token_length].mean(dim=1)
        pe_index = torch.cat(
            (
                cos_mean.topk(round(image_token_length * 0.05)).indices + image_token_start_index,
                sin_mean.topk(round(image_token_length * 0.05)).indices + image_token_start_index,
            )
        )

        keep_indices = torch.unique(
            torch.cat(
                (
                    torch.arange(image_token_start_index, device=device),
                    top_value_index,
                    top_seed_index,
                    pe_index,
                    torch.arange(image_token_start_index + image_token_length, seq_len, device=device),
                )
            ),
            sorted=True,
        )

        keep_full = torch.zeros(seq_len, dtype=torch.bool, device=device)
        keep_full[keep_indices] = True
        return keep_full

    def _ivcp_prune_past_key_values(self, past_key_values: Cache, keep_indices: torch.Tensor, current_layer_idx: int):
        if isinstance(past_key_values, DynamicCache):
            for layer_idx in range(len(past_key_values.layers)):
                if layer_idx >= current_layer_idx or layer_idx == 0:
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
            if layer_idx < current_layer_idx and layer_idx > 0:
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
        position_ids: Optional[torch.LongTensor],
        visual_pos_masks: torch.Tensor,
        attention_mask_2d: Optional[torch.Tensor],
        keep_full: torch.Tensor,
        ivcp_k: int,
        past_key_values: Optional[Cache],
    ):
        assert hidden_states.shape[0] == 1, "IVCP physical drop currently assumes batch_size=1."

        device = hidden_states.device
        bsz, seq_len, _ = hidden_states.shape
        keep_indices = torch.nonzero(keep_full, as_tuple=False).flatten()

        new_hidden_states = hidden_states[:, keep_full, :]
        new_position_ids = position_ids[:, keep_full] if position_ids is not None else None
        new_visual_pos_masks = visual_pos_masks[:, keep_full]
        new_seq_len = int(new_hidden_states.shape[1])

        if attention_mask_2d is not None and attention_mask_2d.ndim == 2 and attention_mask_2d.shape[-1] == seq_len:
            new_attention_mask_2d = attention_mask_2d[:, keep_full]
        else:
            new_attention_mask_2d = torch.ones((bsz, new_seq_len), dtype=torch.long, device=device)

        if past_key_values is not None:
            self._ivcp_prune_past_key_values(past_key_values, keep_indices, ivcp_k)

        self.keep_indexs = keep_indices

        if not getattr(self, "_ivcp_debug_printed", False):
            old_vis = int(visual_pos_masks[0].sum().item())
            new_vis = int(new_visual_pos_masks[0].sum().item())
            print(
                f"[IVCP-LLaVA] layer={ivcp_k}, image_tokens {old_vis} -> {new_vis}, "
                f"seq {seq_len} -> {new_seq_len}",
                flush=True,
            )
            self._ivcp_debug_printed = True

        return new_hidden_states, new_position_ids, new_visual_pos_masks, new_attention_mask_2d

    def _ivcp_apply_mask_drop(
        self,
        visual_pos_masks: torch.Tensor,
        attention_mask,
        attention_mask_2d: Optional[torch.Tensor],
        position_ids: Optional[torch.LongTensor],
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
            position_ids,
        )
        new_attention_mask = _apply_ivcp_drop(new_attention_mask, visual_mask, image_token_mask)
        return new_attention_mask, visual_mask, image_token_mask

    @merge_with_config_defaults
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if not hasattr(self, "ivcp_k"):
            self._init_ivcp_state()

        ivcp_active = self._ivcp_active()
        ivcp_k = int(getattr(self, "ivcp_k", DEFAULT_IVCP_K))

        if use_cache and past_key_values is None:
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
            self.keep_indexs = None

        if ivcp_decode and use_physical_drop and getattr(self, "keep_indexs", None) is not None:
            new_index = torch.tensor(
                [self.keep_indexs[-1] + 1],
                dtype=self.keep_indexs.dtype,
                device=self.keep_indexs.device,
            )
            self.keep_indexs = torch.cat((self.keep_indexs, new_index))

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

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
            position_ids=position_ids,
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
                position_ids,
            )
            attention_mask = _apply_ivcp_drop(
                attention_mask, self._ivcp_visual_mask, self._ivcp_image_token_mask
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        critical_value_weights = None
        critical_position_embedding = None

        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_position_ids = position_ids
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
                    position_ids=layer_position_ids,
                    layer_idx=layer_idx,
                )
                if rebuilt is not None:
                    attention_mask = rebuilt

            need_ivcp_prune = (
                ivcp_active
                and ivcp_prefill
                and layer_idx == ivcp_k
                and critical_value_weights is not None
                and visual_pos_masks is not None
                and int(visual_pos_masks[0].sum().item()) > 0
            )

            if need_ivcp_prune:
                keep_full = self._ivcp_compute_keep_full(
                    critical_value_weights=critical_value_weights,
                    position_embeddings=critical_position_embedding or position_embeddings,
                    visual_pos_masks=visual_pos_masks,
                    seq_len=int(hidden_states.shape[1]),
                )
                if keep_full is not None and int(keep_full.sum().item()) < int(keep_full.numel()):
                    if use_physical_drop:
                        (
                            hidden_states,
                            position_ids,
                            visual_pos_masks,
                            ivcp_attention_mask_2d,
                        ) = self._ivcp_prune_after_collect(
                            hidden_states=hidden_states,
                            position_ids=position_ids,
                            visual_pos_masks=visual_pos_masks,
                            attention_mask_2d=ivcp_attention_mask_2d,
                            keep_full=keep_full,
                            ivcp_k=ivcp_k,
                            past_key_values=past_key_values,
                        )
                        self._ivcp_prefill_physically_pruned = True
                        attention_mask = create_causal_mask(
                            config=self.config,
                            inputs_embeds=hidden_states,
                            attention_mask=ivcp_attention_mask_2d,
                            past_key_values=None,
                            position_ids=position_ids,
                        )
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        layer_position_ids = position_ids
                        layer_position_embeddings = position_embeddings
                    elif not use_physical_drop or self.training or int(hidden_states.shape[0]) > 1:
                        attention_mask, visual_mask, image_token_mask = self._ivcp_apply_mask_drop(
                            visual_pos_masks=visual_pos_masks,
                            attention_mask=attention_mask,
                            attention_mask_2d=ivcp_attention_mask_2d,
                            position_ids=position_ids,
                            past_key_values=past_key_values,
                            keep_full=keep_full,
                            hidden_states=hidden_states,
                        )
                        self._ivcp_use_mask_drop = True
                        self._ivcp_visual_mask = visual_mask
                        self._ivcp_image_token_mask = image_token_mask

            if ivcp_active and ivcp_prefill and layer_idx == ivcp_k - 1:
                normalized_hs = decoder_layer.input_layernorm(hidden_states)
                critical_value_weights = self._ivcp_compute_value_weights(normalized_hs, ivcp_k - 1)
                critical_position_embedding = position_embeddings

            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=layer_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=layer_position_embeddings,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class LlavaIVCPModel(_LlavaModel):
    """`LlavaModel` with IVCP visual-token pruning inside the Llama decoder."""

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
        if not _get_ivcp_config(self):
            return super().forward(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                vision_feature_layer=vision_feature_layer,
                vision_feature_select_strategy=vision_feature_select_strategy,
                image_sizes=image_sizes,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_hidden_states = None
        visual_pos_masks = None

        if pixel_values is not None:
            image_features = self.get_image_features(
                pixel_values=pixel_values,
                vision_feature_layer=vision_feature_layer,
                vision_feature_select_strategy=vision_feature_select_strategy,
                image_sizes=image_sizes,
                return_dict=True,
            ).pooler_output
            image_features = torch.cat(image_features, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_hidden_states = image_features

            special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)
            visual_pos_masks = special_image_mask[..., 0]

        if visual_pos_masks is not None and visual_pos_masks.shape[0] == 1 and visual_pos_masks[0].any():
            vis_idx = torch.nonzero(visual_pos_masks[0], as_tuple=False).flatten()
            self.language_model.image_start_index = int(vis_idx[0].item())
            self.language_model.n_image_tokens = int(vis_idx.numel())

        outputs = self.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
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
    """Drop-in `LlavaForConditionalGeneration` with IVCP visual-token pruning."""

    config_class = LlavaConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = LlavaIVCPModel
        self.model.language_model.__class__ = IVCPLlamaModel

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


__all__ = ["LlavaForConditionalGeneration"]
