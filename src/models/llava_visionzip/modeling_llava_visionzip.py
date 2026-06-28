"""Faithful VisionZip baseline for HuggingFace LLaVA (VisionZip LLaVA path).

Matches the original VisionZip implementation (clip_encoder.py + llava_arch.py):
* Run CLIP encoder layers until the penultimate block (layer -2).
* Dominant tokens: CLS->patch attention at layer -2, keep CLS + top patch tokens.
* Contextual tokens: key-state metric clustering/merge on remaining patches.
* Return the shortened CLIP hidden sequence **before** the last encoder layer.
* Apply ``mm_projector`` on the shortened sequence, then insert into LLM placeholders
  and physically drop unused image slots (original shortens the LM sequence directly).

Default keep budget on 576 LLaVA patches (50% total, paper-style split):
    dominant patches = round(0.45 * 576)  (+ CLS inside CLIP zip)
    contextual       = round(0.05 * 576)
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs

from transformers.models.clip.modeling_clip import CLIPVisionModel as _CLIPVisionModel
from transformers.models.llava.configuration_llava import LlavaConfig
from transformers.models.llava.modeling_llava import (
    LlavaForConditionalGeneration as _LlavaForConditionalGeneration,
    LlavaModel as _LlavaModel,
    LlavaModelOutputWithPast,
)


DEFAULT_DOMINANT_RATIO = 0.45
DEFAULT_CONTEXTUAL_RATIO = 0.05
DEFAULT_NUM_PATCHES = 576


def _get_ratio(obj, name: str, default: float) -> float:
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return float(val)


def _get_attr(obj, name: str, default):
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return val


def _resolve_zip_counts(obj, num_patches: int) -> tuple[int, int]:
    """Return (dominant_num, contextual_num) patch counts for VisionZip."""
    dom_abs = getattr(obj, "visionzip_dominant_num", None)
    ctx_abs = getattr(obj, "visionzip_contextual_num", None)
    if dom_abs is None:
        dom_abs = getattr(getattr(obj, "config", None), "visionzip_dominant_num", None)
    if ctx_abs is None:
        ctx_abs = getattr(getattr(obj, "config", None), "visionzip_contextual_num", None)

    if dom_abs is not None and ctx_abs is not None:
        return int(dom_abs), int(ctx_abs)

    dom_ratio = _get_ratio(obj, "visionzip_dominant_ratio", DEFAULT_DOMINANT_RATIO)
    ctx_ratio = _get_ratio(obj, "visionzip_contextual_ratio", DEFAULT_CONTEXTUAL_RATIO)
    dominant_num = max(1, round(dom_ratio * num_patches))
    contextual_num = max(1, round(ctx_ratio * num_patches))
    return dominant_num, contextual_num


def _clip_self_attn_with_metric(attn: nn.Module, hidden_states: torch.Tensor):
    """CLIP self-attention forward that also returns probs and key metric (original VisionZip)."""
    bsz, seq_len, _ = hidden_states.shape
    head_dim = attn.head_dim
    num_heads = attn.num_heads

    q = attn.q_proj(hidden_states).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
    k = attn.k_proj(hidden_states).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
    v = attn.v_proj(hidden_states).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
    metric = k.mean(dim=1)

    scale = head_dim**-0.5
    attn_weights = torch.matmul(q, k.transpose(2, 3)) * scale
    attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_probs = F.dropout(attn_probs, p=getattr(attn, "dropout", 0.0), training=attn.training)

    attn_output = torch.matmul(attn_probs, v)
    attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
    attn_output = attn.out_proj(attn_output)
    return attn_output, attn_probs, metric


def _clip_encoder_layer_with_metric(layer: nn.Module, hidden_states: torch.Tensor):
    residual = hidden_states
    normed = layer.layer_norm1(hidden_states)
    attn_output, attn_probs, metric = _clip_self_attn_with_metric(layer.self_attn, normed)
    hidden_states = residual + attn_output
    residual = hidden_states
    hidden_states = residual + layer.mlp(layer.layer_norm2(hidden_states))
    return hidden_states, attn_probs, metric


@torch.no_grad()
def _apply_visionzip_clip(
    hidden_states: torch.Tensor,
    attn_weights: torch.Tensor,
    metric: torch.Tensor,
    dominant_num: int,
    contextual_num: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Faithful port of VisionZip/visionzip/clip_encoder.py forward body."""
    cls_idx = 0
    cls_attention = attn_weights[:, :, cls_idx, cls_idx + 1 :]
    cls_attention_sum = cls_attention.sum(dim=1)
    topk_indices = cls_attention_sum.topk(dominant_num, dim=1).indices + 1
    all_indices = torch.cat(
        [
            torch.zeros((hidden_states.shape[0], 1), dtype=topk_indices.dtype, device=topk_indices.device),
            topk_indices,
        ],
        dim=1,
    )

    keep_mask = torch.ones_like(hidden_states[:, :, 0], dtype=torch.bool, device=metric.device).scatter_(
        1, all_indices, False
    )
    dominant_tokens = hidden_states.masked_select(~keep_mask.unsqueeze(-1)).view(
        hidden_states.shape[0], dominant_num + 1, hidden_states.shape[2]
    )

    metric_filtered = metric[keep_mask].view(
        hidden_states.shape[0], hidden_states.shape[1] - (dominant_num + 1), metric.shape[2]
    )
    hidden_states_filtered = hidden_states.masked_select(keep_mask.unsqueeze(-1)).view(
        hidden_states.shape[0], hidden_states.shape[1] - (dominant_num + 1), hidden_states.shape[2]
    )

    metric_normalized = metric_filtered / metric_filtered.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    step = max(1, metric_normalized.shape[1] // contextual_num)
    target_indices = torch.arange(0, metric_normalized.shape[1], step, device=metric_normalized.device)[
        :contextual_num
    ]
    target_tokens = metric_normalized[:, target_indices, :]

    merge_range = torch.arange(metric_normalized.shape[1], device=metric_normalized.device)
    merge_mask = ~torch.isin(merge_range, target_indices)
    tokens_to_merge = metric_normalized[:, merge_mask, :]
    similarity = torch.bmm(tokens_to_merge, target_tokens.transpose(1, 2))
    assign_one_hot = torch.zeros(
        tokens_to_merge.shape[0],
        tokens_to_merge.shape[1],
        contextual_num,
        dtype=hidden_states_filtered.dtype,
        device=metric_normalized.device,
    )
    assign_one_hot.scatter_(2, similarity.argmax(dim=2).unsqueeze(-1), 1)
    counts = assign_one_hot.sum(dim=1).clamp(min=1).unsqueeze(-1)
    hidden_to_merge = hidden_states_filtered[:, merge_mask, :]
    aggregated_hidden = torch.bmm(assign_one_hot.transpose(1, 2), hidden_to_merge) / counts
    target_hidden = hidden_states_filtered[:, target_indices, :]
    contextual_tokens = target_hidden + aggregated_hidden

    hidden_states_save = torch.cat([dominant_tokens, contextual_tokens], dim=1)
    return hidden_states_save, all_indices


class VisionZipCLIPVisionModel(_CLIPVisionModel):
    """CLIP vision tower with faithful VisionZip pruning at penultimate layer (-2)."""

    @torch.no_grad()
    def forward_visionzip(
        self,
        pixel_values: torch.FloatTensor,
        dominant_num: int,
        contextual_num: int,
        interpolate_pos_encoding: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states = self.embeddings(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        hidden_states = self.pre_layrnorm(hidden_states)

        layers = self.encoder.layers
        zip_layer_idx = len(layers) - 2

        for layer_idx, layer in enumerate(layers):
            if layer_idx == zip_layer_idx:
                hidden_states, attn_probs, metric = _clip_encoder_layer_with_metric(layer, hidden_states)
                hidden_states, all_indices = _apply_visionzip_clip(
                    hidden_states, attn_probs, metric, dominant_num, contextual_num
                )
                return hidden_states, all_indices
            hidden_states = layer(hidden_states, attention_mask=None, **kwargs)

        raise RuntimeError("VisionZip zip layer index out of range.")

    def forward(
        self,
        pixel_values: torch.FloatTensor | None = None,
        visionzip: bool = False,
        visionzip_dominant_num: int | None = None,
        visionzip_contextual_num: int | None = None,
        interpolate_pos_encoding: bool | None = False,
        **kwargs: Unpack[TransformersKwargs],
    ):
        if not visionzip:
            return super().forward(
                pixel_values=pixel_values,
                interpolate_pos_encoding=interpolate_pos_encoding,
                **kwargs,
            )
        if pixel_values is None:
            raise ValueError("pixel_values required for VisionZip forward.")
        if visionzip_dominant_num is None or visionzip_contextual_num is None:
            raise ValueError("visionzip_dominant_num and visionzip_contextual_num are required.")
        hidden_states, all_indices = self.forward_visionzip(
            pixel_values,
            dominant_num=int(visionzip_dominant_num),
            contextual_num=int(visionzip_contextual_num),
            interpolate_pos_encoding=bool(interpolate_pos_encoding),
            **kwargs,
        )
        return hidden_states, all_indices


def _insert_pruned_image_features(
    inputs_embeds: torch.Tensor,
    image_token_bool: torch.Tensor,
    image_features: torch.Tensor,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Insert fewer VisionZip features than placeholders and drop unused image slots."""
    device = inputs_embeds.device
    vis_indices = torch.nonzero(image_token_bool[0], as_tuple=False).flatten()
    n_placeholder = int(vis_indices.numel())
    n_kept = int(image_features.shape[0])
    if n_kept > n_placeholder:
        raise ValueError(
            f"VisionZip kept {n_kept} tokens but sequence has {n_placeholder} image placeholders."
        )

    out = inputs_embeds.clone()
    kept_vis = vis_indices[:n_kept]
    out[0, kept_vis] = image_features.to(out.dtype)

    if n_kept < n_placeholder:
        seq_len = int(out.shape[1])
        drop_vis = vis_indices[n_kept:]
        seq_keep = torch.ones(seq_len, dtype=torch.bool, device=device)
        seq_keep[drop_vis] = False
        out = out[:, seq_keep, :]
        return out, seq_keep
    return out, None


class LlavaVisionZipModel(_LlavaModel):
    """`LlavaModel` with faithful VisionZip pruning inside CLIP (before projector)."""

    @torch.no_grad()
    def get_image_features_visionzip(
        self,
        pixel_values: torch.FloatTensor,
        image_sizes=None,
        **kwargs,
    ) -> list[torch.Tensor]:
        num_patches = DEFAULT_NUM_PATCHES
        if pixel_values.ndim == 4 and pixel_values.shape[0] == 1:
            pass
        dominant_num, contextual_num = _resolve_zip_counts(self, num_patches)

        if pixel_values.ndim == 5:
            pixel_values = pixel_values.squeeze(0)

        outputs = []
        for b in range(pixel_values.shape[0]):
            pv = pixel_values[b : b + 1]
            pruned_hidden, _ = self.vision_tower(
                pv,
                visionzip=True,
                visionzip_dominant_num=dominant_num,
                visionzip_contextual_num=contextual_num,
                **kwargs,
            )
            projected = self.multi_modal_projector(pruned_hidden).squeeze(0)
            outputs.append(projected)
        return outputs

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
        old_seq_len = int(inputs_embeds.shape[1])

        if pixel_values is not None:
            image_feature_list = self.get_image_features_visionzip(
                pixel_values=pixel_values,
                image_sizes=image_sizes,
            )
            image_features = torch.cat(image_feature_list, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_hidden_states = image_features

            image_token_bool = (input_ids == self.config.image_token_index) if input_ids is not None else None
            if image_token_bool is None or not image_token_bool.any():
                special_image_mask = self.get_placeholder_mask(
                    input_ids, inputs_embeds=inputs_embeds, image_features=image_features
                )
                image_token_bool = special_image_mask[..., 0]

            inputs_embeds, seq_keep = _insert_pruned_image_features(inputs_embeds, image_token_bool, image_features)
            if seq_keep is not None:
                if position_ids is not None:
                    position_ids = position_ids[:, seq_keep]
                if attention_mask is not None and attention_mask.ndim == 2:
                    attention_mask = attention_mask[:, seq_keep]

            if not getattr(self, "_visionzip_debug_printed", False):
                new_seq = int(inputs_embeds.shape[1])
                n_vis_in = int(image_token_bool.sum().item())
                n_vis_kept = int(image_features.shape[0])
                print(
                    f"[VisionZip-LLaVA] CLIP zip: image_tokens {n_vis_in} -> {n_vis_kept}, "
                    f"seq {old_seq_len} -> {new_seq}",
                    flush=True,
                )
                self._visionzip_debug_printed = True

        outputs = self.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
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
    """Drop-in `LlavaForConditionalGeneration` with faithful VisionZip image-token pruning."""

    config_class = LlavaConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = LlavaVisionZipModel
        self.model.vision_tower.__class__ = VisionZipCLIPVisionModel

        self.model.visionzip_dominant_ratio = _get_ratio(config, "visionzip_dominant_ratio", DEFAULT_DOMINANT_RATIO)
        self.model.visionzip_contextual_ratio = _get_ratio(
            config, "visionzip_contextual_ratio", DEFAULT_CONTEXTUAL_RATIO
        )

    def set_visionzip_ratios(self, dominant: Optional[float] = None, contextual: Optional[float] = None):
        if dominant is not None:
            dominant = float(dominant)
            self.model.visionzip_dominant_ratio = dominant
            self.config.visionzip_dominant_ratio = dominant
            self.model.visionzip_dominant_num = None
        if contextual is not None:
            contextual = float(contextual)
            self.model.visionzip_contextual_ratio = contextual
            self.config.visionzip_contextual_ratio = contextual
            self.model.visionzip_contextual_num = None

    def set_visionzip_counts(self, dominant_num: int, contextual_num: int):
        """Set absolute patch counts (original VisionZip API: dominant_num excludes CLS)."""
        self.model.visionzip_dominant_num = int(dominant_num)
        self.model.visionzip_contextual_num = int(contextual_num)
        self.config.visionzip_dominant_num = int(dominant_num)
        self.config.visionzip_contextual_num = int(contextual_num)


__all__ = ["LlavaForConditionalGeneration"]
