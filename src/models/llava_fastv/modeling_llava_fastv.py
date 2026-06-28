"""FastV baseline for HuggingFace LLaVA.

FastV ranks visual tokens using the raw attention map from decoder layer (K-1)
(last query token), then drops low-scoring visual keys from layer K onward.

Design mirrors `llava_random` / `llava_visionzip`:
* Subclass upstream `transformers.models.llava` and only override `forward`.
* **Training / batch_size>1**: after layer K-1, block dropped visual keys via mask.
* **Inference (batch_size=1)**: at layer K entry, physically shorten the sequence
  and slice layer-K+ KV caches on the first decode step.

Requires ``attn_implementation='eager'`` so layer (K-1) exposes attention weights.

Hyperparameters:
    config.fastv_k   (default 3)   – prune at this decoder layer index
    config.fastv_r   (default 0.5) – drop ratio among *visual* tokens only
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
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.utils.generic import merge_with_config_defaults

from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer as _LlamaDecoderLayer,
    LlamaModel as _LlamaModel,
)
from transformers.models.llava.configuration_llava import LlavaConfig
from transformers.models.llava.modeling_llava import (
    LlavaForConditionalGeneration as _LlavaForConditionalGeneration,
    LlavaModel as _LlavaModel,
    LlavaModelOutputWithPast,
)


DEFAULT_FASTV_K = 3
DEFAULT_FASTV_R = 0.5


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


def _apply_fastv_drop(attention_mask, visual_mask, image_token_mask):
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


class FastVLlamaDecoderLayer(_LlamaDecoderLayer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        return_attn_weights: bool = False,
        **kwargs: Unpack[TransformersKwargs],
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


class FastVLlamaModel(_LlamaModel):
    def _init_fastv_state(self):
        self.fastv_k = int(_get_attr(self, "fastv_k", DEFAULT_FASTV_K))
        self.fastv_r = float(_get_attr(self, "fastv_r", DEFAULT_FASTV_R))
        self.fastv_physical_drop_inference = bool(_get_attr(self, "fastv_physical_drop_inference", True))
        self._fastv_decode_kv_sliced = False
        self._fastv_prefill_physically_pruned = False
        self._fastv_use_mask_drop = False
        self._fastv_visual_mask = None
        self._fastv_image_token_mask = None

    def _fastv_active(self) -> bool:
        return float(getattr(self, "fastv_r", DEFAULT_FASTV_R)) > 1e-8

    def _fastv_use_physical_drop(self, batch_size: int) -> bool:
        return (
            not self.training
            and batch_size == 1
            and bool(getattr(self, "fastv_physical_drop_inference", True))
        )

    def _fastv_compute_keep_indices(
        self,
        attn_weights: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        fastv_r: float,
        seq_len: int,
    ) -> torch.Tensor:
        device = attn_weights.device
        visual_mask = visual_pos_masks[0].to(device)
        visual_indices = torch.nonzero(visual_mask, as_tuple=False).flatten()
        if visual_indices.numel() == 0:
            return torch.arange(seq_len, device=device, dtype=torch.long)

        n_vis = int(visual_indices.numel())
        keep_vis = max(1, int(round(n_vis * (1.0 - float(fastv_r)))))
        keep_vis = min(keep_vis, n_vis)
        if keep_vis >= n_vis:
            return torch.arange(seq_len, device=device, dtype=torch.long)

        attn_avg = torch.mean(attn_weights, dim=1)[0]
        last_query_attn = attn_avg[-1]
        if last_query_attn.shape[0] < int(seq_len):
            raise RuntimeError(
                f"FastV attention length {last_query_attn.shape[0]} < expected seq_len {seq_len}."
            )
        visual_scores = last_query_attn[visual_indices].float()
        topk_local = torch.topk(visual_scores, k=keep_vis, largest=True).indices
        visual_keep_mask = torch.zeros(n_vis, dtype=torch.bool, device=device)
        visual_keep_mask[topk_local] = True

        keep_full = torch.ones(seq_len, dtype=torch.bool, device=device)
        keep_full[visual_indices] = visual_keep_mask
        return torch.nonzero(keep_full, as_tuple=False).flatten()

    def _fastv_slice_kv_caches(self, past_key_values: Cache, keep_indices: torch.Tensor, from_layer: int) -> None:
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

    def _fastv_rebuild_decode_mask_for_pruned_layers(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Cache,
        position_ids: Optional[torch.LongTensor],
        fastv_k: int,
    ):
        if past_key_values is None or fastv_k >= len(past_key_values.layers):
            return None

        pruned_kv_len = past_key_values.layers[fastv_k].get_seq_length()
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
            fastv_k,
        )

    def _fastv_prune_at_k_entry(
        self,
        hidden_states: torch.Tensor,
        attn_weights: torch.Tensor,
        position_ids: Optional[torch.LongTensor],
        visual_pos_masks: torch.Tensor,
        attention_mask_2d: Optional[torch.Tensor],
        fastv_r: float,
    ):
        assert hidden_states.shape[0] == 1, "FastV physical drop currently assumes batch_size=1."

        device = hidden_states.device
        bsz, seq_len, _ = hidden_states.shape
        keep_indices = self._fastv_compute_keep_indices(
            attn_weights=attn_weights,
            visual_pos_masks=visual_pos_masks,
            fastv_r=fastv_r,
            seq_len=seq_len,
        )
        keep_full = torch.zeros(seq_len, dtype=torch.bool, device=device)
        keep_full[keep_indices.to(device)] = True

        if int(keep_full.sum().item()) >= seq_len:
            return hidden_states, position_ids, visual_pos_masks, attention_mask_2d

        new_hidden_states = hidden_states[:, keep_full, :]
        new_position_ids = position_ids[:, keep_full] if position_ids is not None else None
        new_visual_pos_masks = visual_pos_masks[:, keep_full]
        new_seq_len = int(new_hidden_states.shape[1])

        if attention_mask_2d is not None and attention_mask_2d.ndim == 2 and attention_mask_2d.shape[-1] == seq_len:
            new_attention_mask_2d = attention_mask_2d[:, keep_full]
        else:
            new_attention_mask_2d = torch.ones((bsz, new_seq_len), dtype=torch.long, device=device)

        if not getattr(self, "_fastv_debug_printed", False):
            visual_indices = torch.nonzero(visual_pos_masks[0].to(device), as_tuple=False).flatten()
            keep_vis = int((keep_full[visual_indices]).sum().item()) if visual_indices.numel() else 0
            print(
                f"[FastV-LLaVA] physical drop at layer {self.fastv_k}: "
                f"seq {seq_len} -> {new_seq_len}, keep_vis={keep_vis}, r={fastv_r}",
                flush=True,
            )
            self._fastv_debug_printed = True

        return new_hidden_states, new_position_ids, new_visual_pos_masks, new_attention_mask_2d

    def _fastv_apply_mask_drop_at_k_entry(
        self,
        hidden_states: torch.Tensor,
        attn_weights: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        attention_mask,
        attention_mask_2d: Optional[torch.Tensor],
        position_ids: Optional[torch.LongTensor],
        past_key_values: Optional[Cache],
        fastv_r: float,
    ):
        seq_len = int(hidden_states.shape[1])
        keep_indices = self._fastv_compute_keep_indices(
            attn_weights=attn_weights,
            visual_pos_masks=visual_pos_masks,
            fastv_r=fastv_r,
            seq_len=seq_len,
        )
        if int(keep_indices.numel()) >= seq_len:
            return attention_mask, None, None

        device = hidden_states.device
        keep_full = torch.zeros(seq_len, dtype=torch.bool, device=device)
        keep_full[keep_indices.to(device)] = True

        image_token_mask = visual_pos_masks
        visual_mask = torch.zeros_like(visual_pos_masks)
        keep_full_batch = keep_full.unsqueeze(0).expand_as(visual_pos_masks)
        visual_mask[visual_pos_masks] = keep_full_batch[visual_pos_masks]

        new_attention_mask = _create_causal_mask_for_pruning(
            self.config,
            hidden_states,
            attention_mask_2d,
            past_key_values,
            position_ids,
        )
        new_attention_mask = _apply_fastv_drop(new_attention_mask, visual_mask, image_token_mask)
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

        if not hasattr(self, "fastv_k"):
            self._init_fastv_state()

        fastv_active = self._fastv_active()
        fastv_k = int(getattr(self, "fastv_k", DEFAULT_FASTV_K))
        fastv_r = float(getattr(self, "fastv_r", DEFAULT_FASTV_R))

        if fastv_active and getattr(self.config, "_attn_implementation", "eager") != "eager":
            raise ValueError(
                "FastV requires attn_implementation='eager' to read layer (K-1) attention weights."
            )

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        initial_past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        fastv_prefill = bool(fastv_active and initial_past_len == 0 and inputs_embeds.shape[1] > 1)
        fastv_decode = bool(fastv_active and initial_past_len > 0 and inputs_embeds.shape[1] == 1)
        use_physical_drop = self._fastv_use_physical_drop(int(inputs_embeds.shape[0]))

        if fastv_prefill:
            self._fastv_decode_kv_sliced = False
            self._fastv_prefill_physically_pruned = False
            self._fastv_use_mask_drop = False
            self._fastv_visual_mask = None
            self._fastv_image_token_mask = None

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if attention_mask is not None and attention_mask.ndim == 2:
            fastv_attention_mask_2d = attention_mask.to(device=inputs_embeds.device)
        else:
            fastv_attention_mask_2d = torch.ones(
                (inputs_embeds.shape[0], inputs_embeds.shape[1]),
                dtype=torch.long,
                device=inputs_embeds.device,
            )

        attention_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=fastv_attention_mask_2d,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        if (
            fastv_decode
            and self._fastv_use_mask_drop
            and self._fastv_visual_mask is not None
            and self._fastv_image_token_mask is not None
        ):
            attention_mask = _create_causal_mask_for_pruning(
                self.config,
                inputs_embeds,
                fastv_attention_mask_2d,
                past_key_values,
                position_ids,
            )
            attention_mask = _apply_fastv_drop(
                attention_mask, self._fastv_visual_mask, self._fastv_image_token_mask
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        fastv_km1_attn = None

        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_position_ids = position_ids
            layer_position_embeddings = position_embeddings

            if fastv_active and layer_idx == fastv_k:
                if (
                    use_physical_drop
                    and fastv_decode
                    and self._fastv_prefill_physically_pruned
                    and past_key_values is not None
                ):
                    attention_mask = self._fastv_rebuild_decode_mask_for_pruned_layers(
                        hidden_states=hidden_states,
                        past_key_values=past_key_values,
                        position_ids=layer_position_ids,
                        fastv_k=fastv_k,
                    )
                elif fastv_km1_attn is not None and visual_pos_masks is not None:
                    if use_physical_drop and fastv_prefill and hidden_states.shape[1] > 1:
                        (
                            hidden_states,
                            position_ids,
                            visual_pos_masks,
                            fastv_attention_mask_2d,
                        ) = self._fastv_prune_at_k_entry(
                            hidden_states=hidden_states,
                            attn_weights=fastv_km1_attn,
                            position_ids=position_ids,
                            visual_pos_masks=visual_pos_masks,
                            attention_mask_2d=fastv_attention_mask_2d,
                            fastv_r=fastv_r,
                        )
                        attention_mask = create_causal_mask(
                            config=self.config,
                            inputs_embeds=hidden_states,
                            attention_mask=fastv_attention_mask_2d,
                            past_key_values=None,
                            position_ids=position_ids,
                        )
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        layer_position_ids = position_ids
                        layer_position_embeddings = position_embeddings
                        self._fastv_use_mask_drop = False
                        self._fastv_prefill_physically_pruned = True
                        fastv_km1_attn = None
                    elif (
                        use_physical_drop
                        and fastv_decode
                        and not self._fastv_decode_kv_sliced
                        and past_key_values is not None
                    ):
                        keep_indices = self._fastv_compute_keep_indices(
                            attn_weights=fastv_km1_attn,
                            visual_pos_masks=visual_pos_masks,
                            fastv_r=fastv_r,
                            seq_len=int(initial_past_len),
                        )
                        self._fastv_slice_kv_caches(past_key_values, keep_indices, from_layer=fastv_k)
                        self._fastv_decode_kv_sliced = True
                        attention_mask = self._fastv_rebuild_decode_mask_for_pruned_layers(
                            hidden_states=hidden_states,
                            past_key_values=past_key_values,
                            position_ids=layer_position_ids,
                            fastv_k=fastv_k,
                        )
                        fastv_km1_attn = None
                    elif fastv_prefill and hidden_states.shape[1] > 1:
                        attention_mask, visual_mask, image_token_mask = self._fastv_apply_mask_drop_at_k_entry(
                            hidden_states=hidden_states,
                            attn_weights=fastv_km1_attn,
                            visual_pos_masks=visual_pos_masks,
                            attention_mask=attention_mask,
                            attention_mask_2d=fastv_attention_mask_2d,
                            position_ids=position_ids,
                            past_key_values=past_key_values,
                            fastv_r=fastv_r,
                        )
                        if visual_mask is not None and image_token_mask is not None:
                            self._fastv_use_mask_drop = True
                            self._fastv_visual_mask = visual_mask
                            self._fastv_image_token_mask = image_token_mask
                        fastv_km1_attn = None

            need_fastv_attn = (
                fastv_active
                and layer_idx == fastv_k - 1
                and visual_pos_masks is not None
                and (
                    (fastv_prefill and hidden_states.shape[1] > 1)
                    or (
                        fastv_decode
                        and use_physical_drop
                        and not self._fastv_decode_kv_sliced
                        and not self._fastv_use_mask_drop
                    )
                )
            )

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=layer_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=layer_position_embeddings,
                return_attn_weights=need_fastv_attn,
                **kwargs,
            )
            if need_fastv_attn:
                hidden_states, fastv_km1_attn = layer_outputs
            else:
                hidden_states = layer_outputs

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class LlavaFastVModel(_LlavaModel):
    """`LlavaModel` with FastV visual-token pruning inside the Llama decoder."""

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
    """Drop-in `LlavaForConditionalGeneration` with FastV visual-token pruning."""

    config_class = LlavaConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = LlavaFastVModel
        self.model.language_model.__class__ = FastVLlamaModel
        for layer in self.model.language_model.layers:
            layer.__class__ = FastVLlamaDecoderLayer

        lm = self.model.language_model
        lm._init_fastv_state()
        lm._fastv_k = int(_get_attr(config, "fastv_k", DEFAULT_FASTV_K))
        lm._fastv_r = float(_get_attr(config, "fastv_r", DEFAULT_FASTV_R))
        lm.fastv_k = lm._fastv_k
        lm.fastv_r = lm._fastv_r

    def set_fastv_params(self, k: Optional[int] = None, r: Optional[float] = None):
        lm = self.model.language_model
        if k is not None:
            k = int(k)
            lm.fastv_k = k
            lm._fastv_k = k
            self.config.fastv_k = k
        if r is not None:
            r = float(r)
            lm.fastv_r = r
            lm._fastv_r = r
            self.config.fastv_r = r


__all__ = ["LlavaForConditionalGeneration"]
