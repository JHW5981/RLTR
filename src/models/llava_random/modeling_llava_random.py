"""Random visual-token pruning baseline for HuggingFace LLaVA.

Control baseline for importance-based selectors (VisionZip / FastV / PDrop / …):
keep a uniformly random subset of projected visual tokens per image at a target
keep ratio. Subclasses upstream `transformers.models.llava` and only overrides
`forward`, so weights / state_dict keys are unchanged and `from_pretrained` works.

* **Training**: dropped visual tokens are masked out as attention keys.
* **Inference (batch_size=1)**: on prefill we physically remove dropped visual
  positions from the decoder sequence (embeddings, position ids, KV cache length).

Hyperparameters (set on config or via `set_random_keep_ratio` after load):
    config.random_keep_ratio   (default 0.5)
    config.random_seed         (optional int for reproducible masks)
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn.functional as F

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask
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


DEFAULT_KEEP_RATIO = 0.5


def _get_attr(obj, name: str, default):
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return val


def _create_causal_mask_for_pruning(config, inputs_embeds, attention_mask, past_key_values, position_ids):
    """Materialize a 4-D additive mask when SDPA would return None."""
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


class RandomLlamaModel(_LlamaModel):
    """Llama decoder with optional key blocking for dropped visual tokens."""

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

        causal_mask = self._apply_random_drop(causal_mask, visual_mask, image_token_mask)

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
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

    @staticmethod
    def _apply_random_drop(attention_mask, visual_mask, image_token_mask):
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


class LlavaRandomModel(_LlavaModel):
    """`LlavaModel` that keeps a uniformly random subset of image tokens."""

    @torch.no_grad()
    def _random_keep_mask(self, num_tokens: int, device) -> torch.Tensor:
        keep_ratio = float(_get_attr(self, "random_keep_ratio", getattr(self, "_rand_keep_ratio", DEFAULT_KEEP_RATIO)))
        keep_ratio = max(0.0, min(1.0, keep_ratio))
        keep_n = min(num_tokens, max(1, int(round(keep_ratio * num_tokens))))

        seed = _get_attr(self, "random_seed", getattr(self, "_rand_seed", None))
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(seed))

        perm = torch.randperm(num_tokens, generator=generator)
        keep_idx = perm[:keep_n].to(device)
        keep_mask = torch.zeros(num_tokens, dtype=torch.bool, device=device)
        keep_mask[keep_idx] = True
        return keep_mask

    @torch.no_grad()
    def get_image_features_random(
        self,
        pixel_values: torch.FloatTensor,
        vision_feature_layer=None,
        vision_feature_select_strategy=None,
        image_sizes=None,
        **kwargs,
    ):
        """Vision features (unchanged) + per-image random keep-mask."""
        vision_output = self.get_image_features(
            pixel_values=pixel_values,
            vision_feature_layer=vision_feature_layer,
            vision_feature_select_strategy=vision_feature_select_strategy,
            image_sizes=image_sizes,
            return_dict=True,
            **kwargs,
        )
        embeds_per_image = vision_output.pooler_output

        out_embeds, out_keep = [], []
        for emb_i in embeds_per_image:
            out_embeds.append(emb_i)
            out_keep.append(self._random_keep_mask(emb_i.shape[0], emb_i.device))

        image_embeds = torch.cat(out_embeds, dim=0)
        keep_mask = torch.cat(out_keep, dim=0)
        return image_embeds, keep_mask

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
            image_embeds, keep_mask = self.get_image_features_random(
                pixel_values=pixel_values,
                vision_feature_layer=vision_feature_layer,
                vision_feature_select_strategy=vision_feature_select_strategy,
                image_sizes=image_sizes,
            )
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_hidden_states = image_embeds

            special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_embeds)

            image_token_bool = special_image_mask[..., 0]
            visual_keep_rows = torch.zeros_like(image_token_bool)
            visual_keep_rows[image_token_bool] = keep_mask.to(visual_keep_rows.device)
            image_token_mask = image_token_bool
            visual_mask = visual_keep_rows
        else:
            cache_len = past_key_values.get_seq_length() if past_key_values is not None else 0
            if cache_len == 0:
                image_token_mask = None
                visual_mask = None

        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        physical_drop = _should_physical_drop(
            training=self.training,
            batch_size=int(inputs_embeds.shape[0]),
            seq_len=int(inputs_embeds.shape[1]),
            past_len=int(past_len),
            image_token_mask=image_token_mask,
            visual_mask=visual_mask,
            enabled=bool(_get_attr(self, "random_physical_drop_inference", True)),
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
            if new_len < old_len and not getattr(self, "_random_physical_drop_logged", False):
                print(
                    f"[Random-LLaVA] physical prefill drop: seq {old_len} -> {new_len} "
                    f"(-{old_len - new_len} visual tokens)",
                    flush=True,
                )
                self._random_physical_drop_logged = True
            visual_mask = None
            image_token_mask = None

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
    """Drop-in `LlavaForConditionalGeneration` with random image-token pruning."""

    config_class = LlavaConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = LlavaRandomModel
        self.model.language_model.__class__ = RandomLlamaModel

        self.model.visual_mask = None
        self.model.image_token_mask = None
        self.model._rand_keep_ratio = float(_get_attr(config, "random_keep_ratio", DEFAULT_KEEP_RATIO))
        self.model._rand_seed = _get_attr(config, "random_seed", None)
        self.model.random_physical_drop_inference = bool(
            _get_attr(config, "random_physical_drop_inference", True)
        )

    def set_random_keep_ratio(self, keep_ratio: Optional[float] = None, seed: Optional[int] = None):
        if keep_ratio is not None:
            keep_ratio = float(keep_ratio)
            self.model._rand_keep_ratio = keep_ratio
            self.model.random_keep_ratio = keep_ratio
            self.config.random_keep_ratio = keep_ratio
        if seed is not None:
            seed = int(seed)
            self.model._rand_seed = seed
            self.model.random_seed = seed
            self.config.random_seed = seed


__all__ = ["LlavaForConditionalGeneration"]
