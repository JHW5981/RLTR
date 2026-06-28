"""VisionZip baseline for Qwen3-VL.

This module implements `VisionZip` (Yang et al., CVPR 2025, https://arxiv.org/abs/2412.04467)
on top of the *native* transformers Qwen3-VL implementation. The official repository only
ships a LLaVA and a Qwen2.5-VL port; this file ports the same idea to Qwen3-VL.

Design
------
We subclass the upstream `transformers.models.qwen3_vl` classes and only override
`forward`, so the modules carry **exactly** the same parameters/weight names as the
original checkpoint and load via `from_pretrained` with no surgery.

VisionZip keeps two groups of visual tokens (per image / per video frame group):

* **Dominant tokens** – the top-`k` merged visual tokens that *receive* the most
  attention in the last layer of the vision encoder (text-agnostic importance).
* **Contextual tokens** – the remaining tokens are clustered into a small number of
  evenly-spaced representative tokens; every non-selected token is merged (mean) into
  its most similar representative so its information is not entirely lost.

Unlike the official Qwen2.5-VL port (which physically removes tokens and rewrites the
placeholder positions), we originally dropped tokens **logically via the attention mask**.
This repository now uses a hybrid:

* **Training**: dropped visual tokens are masked out as attention keys (positions stay in
  the sequence; gradients / DeepStack / M-RoPE stay simple).
* **Inference (batch_size=1)**: on prefill we physically remove dropped visual positions
  from the decoder sequence (embeddings, M-RoPE ids, KV cache length). DeepStack is
  disabled in this baseline (same as before); if enabled later, compaction filters it too.

The keep ratios are read at call time from the model config / attributes:
    config.visionzip_dominant_ratio    (default 0.45)
    config.visionzip_contextual_ratio  (default 0.05)
so the LMMS-Eval wrapper can set them after loading.
"""

from __future__ import annotations

from typing import Callable, Optional, Union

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
    Qwen3VLVisionModel as _Qwen3VLVisionModel,
    apply_rotary_pos_emb_vision,
)


DEFAULT_DOMINANT_RATIO = 0.45
DEFAULT_CONTEXTUAL_RATIO = 0.05


def _get_ratio(obj, name: str, default: float) -> float:
    """Read a VisionZip ratio from an object attribute or its config."""
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return float(val)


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
    VisionZip blocks *specific* key columns, so we need a materialized additive 4-D mask.
    Re-run mask creation with ``eager`` only when the first call returns ``None``; decoder
    layers still execute with the original attention backend.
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
    """Return `(L,)` bool: keep all non-image tokens and VisionZip-kept image tokens."""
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
# Vision encoder: identical forward, plus last-layer attention importance.
# ---------------------------------------------------------------------------
class VisionZipVisionModel(_Qwen3VLVisionModel):
    """Qwen3-VL vision tower that additionally returns per-merged-token importance.

    `visonzip_attn_mean[i]` is the total attention *received* by merged visual token
    `i` in the last encoder layer (mean over heads, summed over queries), which is the
    text-agnostic saliency signal VisionZip uses to pick dominant tokens.
    """

    @torch.no_grad()
    def _last_layer_attn_probs(self, blk, hidden_states, cu_seqlens, position_embeddings):
        """Recompute softmax attention of the last vision block (per-image chunk)."""
        attn = blk.attn
        h = blk.norm1(hidden_states)
        seq_length = h.shape[0]
        q, k, _ = attn.qkv(h).reshape(seq_length, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q = q.transpose(0, 1).unsqueeze(0)  # [1, H, T, D]
        k = k.transpose(0, 1).unsqueeze(0)  # [1, H, T, D]
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        probs = []
        for q_chunk, k_chunk in zip(torch.split(q, lengths, dim=2), torch.split(k, lengths, dim=2)):
            scores = torch.matmul(q_chunk, k_chunk.transpose(2, 3)) * attn.scaling
            probs.append(F.softmax(scores, dim=-1, dtype=torch.float32))
        return probs

    def forward(self, hidden_states, grid_thw, visionzip_add_out: bool = False, **kwargs):
        if not visionzip_add_out:
            return super().forward(hidden_states, grid_thw, **kwargs)

        # --- replica of the upstream forward, capturing last-layer attention ---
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
            with torch.no_grad():
                unit = self.spatial_merge_unit
                # per chunk: mean over heads, sum over queries -> attention received per key token
                attn_mean = torch.cat([p[0].mean(dim=0).sum(dim=0) for p in last_attn_probs])
                if attn_mean.shape[0] % unit == 0:
                    attn_mean = attn_mean.view(attn_mean.shape[0] // unit, unit).mean(dim=-1)

        output = BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
            deepstack_features=deepstack_feature_lists,
        )
        # Carry the saliency scores on the output object (extra attribute is fine).
        output.visonzip_attn_mean = attn_mean
        return output


# ---------------------------------------------------------------------------
# Text decoder: identical forward, plus masking of dropped visual key positions.
# ---------------------------------------------------------------------------
class VisionZipTextModel(_Qwen3VLTextModel):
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
            batch_size=1, compaction happens in `Qwen3VLVisionZipModel.forward` instead.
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
        attention_mask = self._apply_visionzip_drop(attention_mask, visual_mask, image_token_mask)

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
    def _apply_visionzip_drop(attention_mask, visual_mask, image_token_mask):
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
# Top-level model: runs the vision tower, selects VisionZip tokens, masks rest.
# ---------------------------------------------------------------------------
class Qwen3VLVisionZipModel(_Qwen3VLModel):
    """`Qwen3VLModel` with VisionZip token pruning applied to image tokens."""

    @torch.no_grad()
    def _visionzip_select(self, embeds: torch.Tensor, scores: torch.Tensor):
        """Run VisionZip selection for a single image's merged visual tokens.

        Args:
            embeds: (T, H) merged visual-token embeddings for one image.
            scores: (T,) attention-received importance for each token.

        Returns:
            (embeds, keep_mask) where `embeds` has contextual representatives updated
            in place with merged neighbour information and `keep_mask` is a (T,) bool
            tensor marking the tokens to keep (dominant + contextual representatives).
        """
        T = embeds.shape[0]
        device = embeds.device
        # Read ratios dynamically so the LMMS-Eval wrapper can set them (on the model
        # attribute or on `config`) after `from_pretrained`.
        dom_ratio = _get_ratio(self, "visionzip_dominant_ratio", getattr(self, "_vz_dominant_ratio", DEFAULT_DOMINANT_RATIO))
        ctx_ratio = _get_ratio(self, "visionzip_contextual_ratio", getattr(self, "_vz_contextual_ratio", DEFAULT_CONTEXTUAL_RATIO))

        keep_mask = torch.zeros(T, dtype=torch.bool, device=device)

        dom_num = min(T, max(1, int(dom_ratio * T)))
        dom_idx = torch.topk(scores, dom_num).indices
        keep_mask[dom_idx] = True

        if ctx_ratio <= 0:
            return embeds, keep_mask

        ctx_pool = (~keep_mask).nonzero(as_tuple=True)[0]  # indices of non-dominant tokens
        n_ctx = ctx_pool.numel()
        if n_ctx == 0:
            return embeds, keep_mask

        ctx_num = min(n_ctx, max(1, int(ctx_ratio * T)))
        feats = embeds[ctx_pool]  # (n_ctx, H)
        normed = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        step = max(1, n_ctx // ctx_num)
        target_local = torch.arange(0, n_ctx, step, device=device)[:ctx_num]  # positions within ctx_pool
        is_target = torch.zeros(n_ctx, dtype=torch.bool, device=device)
        is_target[target_local] = True
        merge_local = (~is_target).nonzero(as_tuple=True)[0]

        targets_normed = normed[target_local]  # (C, H)
        new_ctx = feats[target_local].clone()  # (C, H)
        if merge_local.numel() > 0:
            sim = normed[merge_local] @ targets_normed.t()  # (M, C)
            assign = sim.argmax(dim=1)  # (M,)
            one_hot = F.one_hot(assign, num_classes=target_local.numel()).to(feats.dtype)  # (M, C)
            counts = one_hot.sum(dim=0).clamp_min(1.0)  # (C,)
            aggregated = (one_hot.t() @ feats[merge_local]) / counts.unsqueeze(1)  # (C, H)
            new_ctx = new_ctx + aggregated

        ctx_global = ctx_pool[target_local]
        embeds = embeds.clone()
        embeds[ctx_global] = new_ctx.to(embeds.dtype)
        keep_mask[ctx_global] = True
        return embeds, keep_mask

    @torch.no_grad()
    def get_image_features_visionzip(self, pixel_values, image_grid_thw):
        """Vision features + per-image VisionZip keep-mask, with contextual merge applied.

        Returns:
            image_embeds: (sum_T, H) concatenated, contextual-merged visual embeddings.
            keep_mask: (sum_T,) bool, tokens to keep.
            deepstack_features: list of deepstack feature tensors (unchanged).
        """
        vision_output: BaseModelOutputWithDeepstackFeatures = self.visual(
            pixel_values.type(self.visual.dtype),
            grid_thw=image_grid_thw,
            return_dict=True,
            visionzip_add_out=True,
        )
        merged = vision_output.pooler_output  # (sum_T, H)
        scores = vision_output.visonzip_attn_mean  # (sum_T,)
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()

        embeds_per_image = torch.split(merged, split_sizes)
        scores_per_image = torch.split(scores, split_sizes)

        out_embeds, out_keep = [], []
        for emb_i, sc_i in zip(embeds_per_image, scores_per_image):
            emb_i, keep_i = self._visionzip_select(emb_i, sc_i)
            out_embeds.append(emb_i)
            out_keep.append(keep_i)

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
            image_embeds, keep_mask, deepstack_image_embeds = self.get_image_features_visionzip(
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

        # DeepStack disabled in this baseline (matches FastV / Random no-DeepStack setup).
        deepstack_visual_embeds = None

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
            enabled=bool(_get_attr(self, "visionzip_physical_drop_inference", True)),
        )
        if physical_drop:
            seq_keep = _build_sequence_keep_mask(image_token_mask, visual_mask)
            old_len = int(inputs_embeds.shape[1])
            (
                inputs_embeds,
                position_ids,
                attention_mask,
                visual_pos_masks,
                _,
            ) = _compact_prefill_for_inference(
                inputs_embeds,
                position_ids,
                attention_mask,
                visual_pos_masks,
                deepstack_visual_embeds,
                seq_keep,
            )
            new_len = int(inputs_embeds.shape[1])
            if new_len < old_len and not getattr(self, "_visionzip_physical_drop_logged", False):
                print(
                    f"[VisionZip-Qwen3VL] physical prefill drop: seq {old_len} -> {new_len} "
                    f"(-{old_len - new_len} visual tokens)",
                    flush=True,
                )
                self._visionzip_physical_drop_logged = True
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
    """Drop-in `Qwen3VLForConditionalGeneration` with VisionZip image-token pruning."""

    config_class = Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        # Re-tag the already-constructed submodules to our subclasses. The subclasses
        # add no parameters and only override `forward`, so weights / state_dict keys
        # are unchanged and `from_pretrained` loads normally.
        self.model.__class__ = Qwen3VLVisionZipModel
        self.model.visual.__class__ = VisionZipVisionModel
        self.model.language_model.__class__ = VisionZipTextModel

        # Pruning state and ratios (the LMMS-Eval wrapper may overwrite these after load).
        self.model.visual_mask = None
        self.model.image_token_mask = None
        self.model._vz_dominant_ratio = _get_ratio(config, "visionzip_dominant_ratio", DEFAULT_DOMINANT_RATIO)
        self.model._vz_contextual_ratio = _get_ratio(config, "visionzip_contextual_ratio", DEFAULT_CONTEXTUAL_RATIO)
        self.model.visionzip_physical_drop_inference = bool(
            _get_attr(config, "visionzip_physical_drop_inference", True)
        )

    # Keep ratios in sync if they are set on the config/model after construction.
    def set_visionzip_ratios(self, dominant: Optional[float] = None, contextual: Optional[float] = None):
        if dominant is not None:
            self.model._vz_dominant_ratio = float(dominant)
        if contextual is not None:
            self.model._vz_contextual_ratio = float(contextual)


__all__ = ["Qwen3VLForConditionalGeneration"]
