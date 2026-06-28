"""Random visual-token pruning baseline for Qwen3-VL.

This is the trivial control baseline for VisionZip / FastV / PDrop / VScan: instead of
choosing *which* visual tokens to keep by any importance signal, we keep a uniformly
**random** subset of the merged visual tokens (per image), at a target keep ratio.
Comparing a smart selector against this baseline isolates how much of the score comes
from the selection strategy versus simply "having N tokens".

Design mirrors `qwen3_vl_visionzip`:
* We subclass the upstream `transformers.models.qwen3_vl` classes and only override
  `forward`, so weights / state_dict keys are unchanged and `from_pretrained` loads as-is.
* **Training**: dropped visual tokens are masked out as attention keys (positions stay in
  the sequence; no wall-clock speed-up, but gradients / DeepStack / M-RoPE stay simple).
* **Inference (batch_size=1)**: on prefill we physically remove dropped visual positions
  from the decoder sequence (embeddings, M-RoPE ids, DeepStack features, KV cache length).
  Decode steps reuse the shortened cache; accuracy matches the mask-only path.

The keep ratio is read at call time so the LMMS-Eval wrapper can set it after loading:
    config.random_keep_ratio   (default 0.5)
    config.random_seed         (optional int; fixes the RNG for reproducible masks)
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn.functional as F

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask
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


DEFAULT_KEEP_RATIO = 0.5


def _get_attr(obj, name: str, default):
    """Read a value from an object attribute or its config."""
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return val


def _create_causal_mask_for_pruning(config, inputs_embeds, attention_mask, past_key_values, position_ids):
    """Build a causal mask that supports post-hoc key blocking for visual-token drop.

    Under ``attn_implementation=sdpa`` (and some other backends) ``create_causal_mask``
    returns ``None`` and relies on ``is_causal=True`` inside the attention kernel.
    Our random-pruning baseline blocks *specific* key columns, so we need a materialized
    additive 4-D mask. Re-run mask creation with ``eager`` only when the first call
    returns ``None``; decoder layers still execute with the original attention backend.
    """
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
    """True when we should compact the prefill sequence instead of masking keys."""
    if not enabled or training or batch_size != 1:
        return False
    if image_token_mask is None or visual_mask is None:
        return False
    if past_len != 0 or seq_len <= 1:
        return False
    return True


def _build_sequence_keep_mask(image_token_mask: torch.Tensor, visual_mask: torch.Tensor) -> torch.Tensor:
    """Return `(L,)` bool: keep all non-image tokens and randomly kept image tokens."""
    return (~image_token_mask[0]) | visual_mask[0]


def _compact_prefill_for_inference(
    inputs_embeds: torch.Tensor,
    position_ids: Optional[torch.LongTensor],
    attention_mask: Optional[torch.Tensor],
    visual_pos_masks: Optional[torch.Tensor],
    deepstack_visual_embeds: Optional[list[torch.Tensor]],
    seq_keep: torch.Tensor,
) -> tuple[
    torch.Tensor,
    Optional[torch.LongTensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[list[torch.Tensor]],
]:
    """Physically drop pruned positions on batch_size=1 prefill; preserve M-RoPE ids."""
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


# ---------------------------------------------------------------------------
# Text decoder: identical forward, plus masking of dropped visual key positions.
# (Same logic as the VisionZip baseline; kept self-contained here.)
# ---------------------------------------------------------------------------
class RandomTextModel(_Qwen3VLTextModel):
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
        visual_mask (`torch.BoolTensor` of shape `(batch_size, seqlen)`, *optional*):
            True at visual positions that are *kept*. During **training**, dropped visual
            positions are masked out as attention keys. During **inference** with
            batch_size=1, compaction happens in `Qwen3VLRandomModel.forward` instead.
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
                self.config,
                inputs_embeds,
                attention_mask,
                past_key_values,
                text_position_ids,
            )
        else:
            attention_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=text_position_ids,
            )

        # Drop keys for pruned visual tokens: no query may attend to those positions.
        attention_mask = self._apply_random_drop(attention_mask, visual_mask, image_token_mask)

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
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

    @staticmethod
    def _apply_random_drop(attention_mask, visual_mask, image_token_mask):
        """Block dropped image keys in either a 4-D (eager/sdpa) or 2-D (FA) mask."""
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
            dropped_image_keys = im & (~vm)  # image placeholder but not kept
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
# Top-level model: runs the vision tower, randomly selects tokens, masks rest.
# ---------------------------------------------------------------------------
class Qwen3VLRandomModel(_Qwen3VLModel):
    """`Qwen3VLModel` that keeps a uniformly random subset of image tokens."""

    @torch.no_grad()
    def _random_keep_mask(self, num_tokens: int, device) -> torch.Tensor:
        """Boolean keep-mask of length `num_tokens` with ~keep_ratio True entries."""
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
    def get_image_features_random(self, pixel_values, image_grid_thw):
        """Vision features (unchanged) + a per-image random keep-mask.

        Returns:
            image_embeds: (sum_T, H) concatenated visual embeddings (not modified).
            keep_mask: (sum_T,) bool, randomly selected tokens to keep.
            deepstack_features: list of deepstack feature tensors (unchanged).
        """
        vision_output: BaseModelOutputWithDeepstackFeatures = self.get_image_features(
            pixel_values, image_grid_thw, return_dict=True
        )
        embeds_per_image = vision_output.pooler_output  # tuple of (T_i, H)

        out_embeds, out_keep = [], []
        for emb_i in embeds_per_image:
            out_embeds.append(emb_i)
            out_keep.append(self._random_keep_mask(emb_i.shape[0], emb_i.device))

        image_embeds = torch.cat(out_embeds, dim=0)
        keep_mask = torch.cat(out_keep, dim=0)
        return image_embeds, keep_mask, vision_output.deepstack_features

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
            image_embeds, keep_mask, deepstack_image_embeds = self.get_image_features_random(
                pixel_values, image_grid_thw
            )
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            # Build sequence-level keep / placeholder masks for the text decoder.
            image_token_bool = image_mask[..., 0]  # (B, L) image placeholder positions
            visual_keep_rows = torch.zeros_like(image_token_bool)
            visual_keep_rows[image_token_bool] = keep_mask.to(visual_keep_rows.device)
            self.image_token_mask = image_token_bool
            self.visual_mask = visual_keep_rows
        else:
            cache_len = past_key_values.get_seq_length() if past_key_values is not None else 0
            if cache_len == 0:
                self.image_token_mask = None
                self.visual_mask = None
            # After physical prefill the KV cache is already shortened; masks stay None.

        if pixel_values_videos is not None:
            video_outputs: BaseModelOutputWithDeepstackFeatures = self.get_image_features(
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
            enabled=bool(_get_attr(self, "random_physical_drop_inference", True)),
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
            if new_len < old_len and not getattr(self, "_random_physical_drop_logged", False):
                print(
                    f"[Random-Qwen3VL] physical prefill drop: seq {old_len} -> {new_len} "
                    f"(-{old_len - new_len} visual tokens)",
                    flush=True,
                )
                self._random_physical_drop_logged = True
            visual_mask = None
            image_token_mask = None
            self.visual_mask = None
            self.image_token_mask = None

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

        return Qwen3VLModelOutputWithPast(
            **outputs,
            rope_deltas=self.rope_deltas,
        )


class Qwen3VLForConditionalGeneration(_Qwen3VLForConditionalGeneration):
    """Drop-in `Qwen3VLForConditionalGeneration` with random image-token pruning."""

    config_class = Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        # Re-tag the already-constructed submodules to our subclasses. The subclasses
        # add no parameters and only override `forward`, so weights / state_dict keys
        # are unchanged and `from_pretrained` loads normally.
        self.model.__class__ = Qwen3VLRandomModel
        self.model.language_model.__class__ = RandomTextModel

        # Pruning state and ratio (the LMMS-Eval wrapper may overwrite these after load).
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
            if hasattr(self.model, "config"):
                self.model.config.random_keep_ratio = keep_ratio
        if seed is not None:
            seed = int(seed)
            self.model._rand_seed = seed
            self.model.random_seed = seed
            self.config.random_seed = seed
            if hasattr(self.model, "config"):
                self.model.config.random_seed = seed


__all__ = ["Qwen3VLForConditionalGeneration"]
