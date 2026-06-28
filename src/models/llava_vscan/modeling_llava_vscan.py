"""VScan baseline for HuggingFace LLaVA.

Faithful port of the original VScan LLaVA path (``llava_arch.encode_images`` +
``modeling_llama_x.forward_x`` / ``layer_prune``):

* **Stage 1 (vision)**: CLS->patch scores at CLIP layer 5 (local window top-k) and
  layer -2 (global top-k), optional token merging, then physical shortening before LLM.
* **Stage 2 (decoder)**: optional rank-and-drop after ``vscan_layer_list`` using manual
  QK from the last text query token.

Hyperparameters (config or LMMS-Eval wrapper):
    config.vscan_image_token_ratio       – stage-1 keep ratio (default 0.5)
    config.vscan_layer_list              – decoder rank layers (default [8])
    config.vscan_decoder_ratio_list      – per-stage decoder keep ratios (default [0.5])
    config.vscan_use_merge               – token merging after vision stage (default True)
    config.vscan_window_size             – local window size (default 6, original LLaVA)
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn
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
    LlamaModel as _LlamaModel,
    apply_rotary_pos_emb,
    repeat_kv,
)
from transformers.models.llava.configuration_llava import LlavaConfig
from transformers.models.llava.modeling_llava import (
    LlavaForConditionalGeneration as _LlavaForConditionalGeneration,
    LlavaModel as _LlavaModel,
    LlavaModelOutputWithPast,
)


DEFAULT_NUM_PATCHES = 576
DEFAULT_VSCAN_IMAGE_TOKEN_RATIO = 0.5
DEFAULT_VSCAN_LAYER_LIST = [8]
DEFAULT_VSCAN_DECODER_RATIO_LIST = [0.5]
DEFAULT_VSCAN_WINDOW_SIZE = 6


def _get_attr(obj, name: str, default):
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return val


def _get_ratio(obj, name: str, default: float) -> float:
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return float(val)


def _resolve_vision_layer(config, vision_feature_layer):
    if vision_feature_layer is None:
        vision_feature_layer = getattr(config, "vision_feature_layer", -2)
    if isinstance(vision_feature_layer, (list, tuple)):
        vision_feature_layer = vision_feature_layer[0]
    return vision_feature_layer


def _resolve_visual_token_num(obj, num_patches: int) -> int:
    abs_num = getattr(obj, "vscan_visual_token_num", None)
    if abs_num is None:
        abs_num = getattr(getattr(obj, "config", None), "vscan_visual_token_num", None)
    if abs_num is not None:
        return min(int(abs_num), num_patches)
    ratio = _get_ratio(obj, "vscan_image_token_ratio", DEFAULT_VSCAN_IMAGE_TOKEN_RATIO)
    if ratio >= 0.999:
        return num_patches
    return max(1, int(round(ratio * num_patches)))


# ---------------------------------------------------------------------------
# VScan stage-1 helpers (faithful port of llava_arch.py).
# ---------------------------------------------------------------------------
def vscan_window_cls_selection(
    image_attentions: torch.Tensor,
    visual_token_num: int,
    window_size: int = 6,
) -> torch.Tensor:
    """Local window top-k on a 24x24 patch grid (original VScan LLaVA)."""
    bsz, num_patches = image_attentions.shape
    assert num_patches == 24 * 24, "image_attentions must be (B, 576)"
    height = width = 24

    attn_map = image_attentions.view(bsz, height, width)
    num_windows_h = height // window_size
    num_windows_w = width // window_size
    total_windows = num_windows_h * num_windows_w
    k = max(1, visual_token_num // total_windows)

    token_indices = []
    for b in range(bsz):
        indices_b = []
        for i in range(num_windows_h):
            for j in range(num_windows_w):
                window = attn_map[b, i * window_size : (i + 1) * window_size, j * window_size : (j + 1) * window_size]
                window_flat = window.reshape(-1)
                _, topk_indices = torch.topk(window_flat, k)
                for idx in topk_indices:
                    dy, dx = divmod(int(idx.item()), window_size)
                    global_y = i * window_size + dy
                    global_x = j * window_size + dx
                    indices_b.append(global_y * width + global_x)
        token_indices.append(indices_b)

    return torch.tensor(token_indices, device=image_attentions.device, dtype=torch.long)


def vscan_token_merging(
    image_features: torch.Tensor,
    index_mask: torch.Tensor,
    scaling: float = 1.0,
) -> torch.Tensor:
    """Merge non-retained patch tokens into nearest retained tokens (original VScan)."""
    bsz, num_tokens, dim = image_features.shape
    kept_counts = index_mask.sum(dim=1)
    retained_tokens = []
    non_retained_tokens = []
    for b in range(bsz):
        retained_tokens.append(image_features[b][index_mask[b]])
        non_retained_tokens.append(image_features[b][~index_mask[b]])

    retained_tokens = torch.stack(retained_tokens, dim=0)
    non_retained_tokens = torch.stack(non_retained_tokens, dim=0)
    if non_retained_tokens.shape[1] == 0:
        return image_features

    cosine_sim = F.cosine_similarity(non_retained_tokens.unsqueeze(2), retained_tokens.unsqueeze(1), dim=3)
    nearest_token_indices = cosine_sim.argmax(dim=2)
    merge_count = torch.zeros(bsz, int(kept_counts[0].item()), device=image_features.device, dtype=torch.int)
    merged_features = torch.zeros_like(retained_tokens)
    merged_features += retained_tokens * scaling
    merged_features.scatter_add_(
        1,
        nearest_token_indices.unsqueeze(-1).expand(-1, -1, dim),
        non_retained_tokens,
    )
    merge_count.scatter_add_(1, nearest_token_indices, torch.ones_like(nearest_token_indices, dtype=merge_count.dtype))
    merged_features /= (scaling + merge_count.unsqueeze(2))

    for b in range(bsz):
        image_features[b, index_mask[b]] = merged_features[b]
    return image_features


def _clip_self_attn_with_metric(attn: nn.Module, hidden_states: torch.Tensor):
    """CLIP self-attention forward that also returns attention probs."""
    bsz, seq_len, _ = hidden_states.shape
    head_dim = attn.head_dim
    num_heads = attn.num_heads

    q = attn.q_proj(hidden_states).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
    k = attn.k_proj(hidden_states).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
    v = attn.v_proj(hidden_states).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)

    scale = head_dim**-0.5
    attn_weights = torch.matmul(q, k.transpose(2, 3)) * scale
    attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_probs = F.dropout(attn_probs, p=getattr(attn, "dropout", 0.0), training=attn.training)

    attn_output = torch.matmul(attn_probs, v)
    attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
    attn_output = attn.out_proj(attn_output)
    return attn_output, attn_probs


def _clip_encoder_layer_with_metric(layer: nn.Module, hidden_states: torch.Tensor):
    residual = hidden_states
    normed = layer.layer_norm1(hidden_states)
    attn_output, attn_probs = _clip_self_attn_with_metric(layer.self_attn, normed)
    hidden_states = residual + attn_output
    residual = hidden_states
    hidden_states = residual + layer.mlp(layer.layer_norm2(hidden_states))
    return hidden_states, attn_probs


def _clip_layer_forward(layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    layer_out = layer(hidden_states, attention_mask=None)
    return layer_out[0] if isinstance(layer_out, tuple) else layer_out


def _resolve_select_layer_index(num_layers: int, vision_feature_layer) -> int:
    select_layer = vision_feature_layer
    if select_layer >= 0:
        return int(select_layer)
    return int(num_layers + select_layer)


@torch.no_grad()
def _encode_images_vscan(
    vision_tower: nn.Module,
    projector: nn.Module,
    pixel_values: torch.Tensor,
    visual_token_num: int,
    vision_feature_layer,
    window_size: int = 6,
    use_merge: bool = True,
) -> torch.Tensor:
    """Run VScan vision stage on a single-image batch (B=1). Returns (T, D)."""
    hidden_states = vision_tower.embeddings(pixel_values)
    hidden_states = vision_tower.pre_layrnorm(hidden_states)

    layers = vision_tower.encoder.layers
    num_layers = len(layers)
    select_idx = _resolve_select_layer_index(num_layers, vision_feature_layer)
    shallow_idx = 5
    deep_idx = num_layers - 2
    stop_idx = max(select_idx, shallow_idx, deep_idx)

    shallow_attn = None
    deep_attn = None
    patch_hidden = None

    for layer_idx, layer in enumerate(layers):
        if layer_idx in (shallow_idx, deep_idx):
            hidden_states, attn_probs = _clip_encoder_layer_with_metric(layer, hidden_states)
            cls_patch = attn_probs[:, :, 0, 1:].mean(dim=1)
            if layer_idx == shallow_idx:
                shallow_attn = cls_patch
            if layer_idx == deep_idx:
                deep_attn = cls_patch.clone()
        else:
            hidden_states = _clip_layer_forward(layer, hidden_states)

        if layer_idx == select_idx:
            patch_hidden = hidden_states[:, 1:, :]

        if layer_idx >= stop_idx:
            break

    if patch_hidden is None:
        raise RuntimeError("Failed to collect patch hidden states from CLIP encoder.")
    if shallow_attn is None or deep_attn is None:
        raise RuntimeError("Failed to collect VScan CLS->patch attention scores.")

    bsz, num_patches, _ = patch_hidden.shape
    if visual_token_num >= num_patches:
        return projector(patch_hidden).squeeze(0)

    global_ratio = 0.5
    local_ratio = 1.0 - global_ratio
    local_count = int(visual_token_num * local_ratio)
    global_count = visual_token_num - local_count

    local_indices = vscan_window_cls_selection(shallow_attn, local_count, window_size=window_size)
    for b in range(bsz):
        deep_attn[b, local_indices[b]] = 0
    global_indices = torch.topk(deep_attn, k=global_count, dim=1)[1]
    token_indices = torch.cat((local_indices, global_indices), dim=1)

    index_mask = torch.zeros(bsz, num_patches, dtype=torch.bool, device=patch_hidden.device)
    index_mask.scatter_(1, token_indices, True)

    image_features = projector(patch_hidden)
    if use_merge:
        image_features = vscan_token_merging(image_features, index_mask, scaling=1.0)

    return image_features[0][index_mask[0]]


def _insert_pruned_image_features(
    inputs_embeds: torch.Tensor,
    image_token_bool: torch.Tensor,
    image_features: torch.Tensor,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Insert fewer VScan features than placeholders and drop unused image slots."""
    device = inputs_embeds.device
    vis_indices = torch.nonzero(image_token_bool[0], as_tuple=False).flatten()
    n_placeholder = int(vis_indices.numel())
    n_kept = int(image_features.shape[0])
    if n_kept > n_placeholder:
        raise ValueError(
            f"VScan kept {n_kept} tokens but sequence has {n_placeholder} image placeholders."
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


def _apply_vscan_drop(attention_mask, visual_mask, image_token_mask):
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
# Llama decoder: VScan stage-2 pruning (mask path or physical path).
# ---------------------------------------------------------------------------
class VScanLlamaModel(_LlamaModel):
    def _init_vscan_state(self):
        self.vscan_layer_list = list(_get_attr(self, "vscan_layer_list", DEFAULT_VSCAN_LAYER_LIST))
        self.vscan_decoder_ratio_list = list(
            _get_attr(self, "vscan_decoder_ratio_list", DEFAULT_VSCAN_DECODER_RATIO_LIST)
        )
        self.vscan_physical_drop_inference = bool(_get_attr(self, "vscan_physical_drop_inference", True))
        self._vscan_prefill_physically_pruned = False
        self._vscan_use_mask_drop = False
        self._vscan_visual_mask = None
        self._vscan_image_token_mask = None

    def _vscan_decoder_active(self) -> bool:
        ratio_list = [float(x) for x in getattr(self, "vscan_decoder_ratio_list", DEFAULT_VSCAN_DECODER_RATIO_LIST)]
        return any(float(r) < 0.999 for r in ratio_list)

    def _vscan_use_physical_drop(self, batch_size: int) -> bool:
        return (
            not self.training
            and batch_size == 1
            and bool(getattr(self, "vscan_physical_drop_inference", True))
        )

    def _vscan_needs_layer_specific_mask(self, layer_idx: int, past_key_values: Optional[Cache]) -> bool:
        if past_key_values is None or layer_idx == 0:
            return False
        if layer_idx >= len(past_key_values.layers):
            return False
        full_len = past_key_values.get_seq_length(0)
        layer_len = past_key_values.layers[layer_idx].get_seq_length()
        return layer_len < full_len

    def _vscan_rebuild_decode_mask_for_layer(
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

    def _vscan_compute_keep_full(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        visual_pos_masks: torch.Tensor,
        causal_attention_mask: Optional[torch.Tensor],
        rank_layer_idx: int,
        target_keep_ratio: float,
        original_visual_len: int,
    ) -> Optional[torch.Tensor]:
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
        bsz, q_len, _ = hidden_norm.shape
        head_dim = self_attn.head_dim
        num_heads = self_attn.q_proj.out_features // head_dim
        num_key_value_heads = self_attn.k_proj.out_features // head_dim
        position_embeddings = self.rotary_emb(hidden_norm, position_ids)

        query_states = self_attn.q_proj(hidden_norm).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
        key_states = self_attn.k_proj(hidden_norm).view(bsz, q_len, num_key_value_heads, head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        key_states = repeat_kv(key_states, self_attn.num_key_value_groups)

        q = query_states[:, :, query_idx : query_idx + 1, :]
        scaling = getattr(self_attn, "scaling", head_dim**-0.5)
        attn_logits = torch.matmul(q, key_states.transpose(2, 3)) * scaling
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

    def _vscan_prune_after_rank_layer(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        visual_pos_masks: torch.Tensor,
        attention_mask_2d: Optional[torch.Tensor],
        causal_attention_mask: Optional[torch.Tensor],
        rank_layer_idx: int,
        target_keep_ratio: float,
        original_visual_len: int,
    ):
        assert hidden_states.shape[0] == 1, "VScan physical drop currently assumes batch_size=1."

        device = hidden_states.device
        bsz, seq_len, _ = hidden_states.shape
        keep_full = self._vscan_compute_keep_full(
            hidden_states=hidden_states,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            causal_attention_mask=causal_attention_mask,
            rank_layer_idx=rank_layer_idx,
            target_keep_ratio=target_keep_ratio,
            original_visual_len=original_visual_len,
        )
        if keep_full is None:
            return hidden_states, position_ids, visual_pos_masks, attention_mask_2d, False

        new_hidden_states = hidden_states[:, keep_full, :]
        new_position_ids = position_ids[:, keep_full] if position_ids is not None else None
        new_visual_pos_masks = visual_pos_masks[:, keep_full] if visual_pos_masks is not None else None
        new_seq_len = int(new_hidden_states.shape[1])

        if attention_mask_2d is not None and attention_mask_2d.ndim == 2 and attention_mask_2d.shape[-1] == seq_len:
            new_attention_mask_2d = attention_mask_2d[:, keep_full]
        else:
            new_attention_mask_2d = torch.ones((bsz, new_seq_len), dtype=torch.long, device=device)

        visual_indices = torch.nonzero(visual_pos_masks[0].to(device), as_tuple=False).flatten()
        current_n_vis = int(visual_indices.numel())
        target_keep = int((keep_full[visual_indices]).sum().item()) if visual_indices.numel() else 0
        if not getattr(self, "_vscan_debug_printed", False):
            print(
                f"[VScan-LLaVA] decoder rank_layer={rank_layer_idx}, target_ratio={target_keep_ratio:.4f}, "
                f"orig_vis={original_visual_len}, current_vis={current_n_vis}, keep_vis={target_keep}, "
                f"seq {seq_len} -> {new_seq_len}",
                flush=True,
            )
            self._vscan_debug_printed = True

        return (
            new_hidden_states,
            new_position_ids,
            new_visual_pos_masks,
            new_attention_mask_2d,
            True,
        )

    def _vscan_apply_mask_drop_after_rank_layer(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        visual_pos_masks: torch.Tensor,
        attention_mask,
        attention_mask_2d: Optional[torch.Tensor],
        causal_attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
        rank_layer_idx: int,
        target_keep_ratio: float,
        original_visual_len: int,
    ):
        keep_full = self._vscan_compute_keep_full(
            hidden_states=hidden_states,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            causal_attention_mask=causal_attention_mask,
            rank_layer_idx=rank_layer_idx,
            target_keep_ratio=target_keep_ratio,
            original_visual_len=original_visual_len,
        )
        if keep_full is None:
            return attention_mask, self._vscan_visual_mask, self._vscan_image_token_mask

        image_token_mask = visual_pos_masks
        stage_visual_mask = torch.zeros_like(visual_pos_masks)
        keep_full_batch = keep_full.unsqueeze(0).expand_as(visual_pos_masks)
        stage_visual_mask[visual_pos_masks] = keep_full_batch[visual_pos_masks]

        if self._vscan_visual_mask is None:
            visual_mask = stage_visual_mask
        else:
            visual_mask = self._vscan_visual_mask & stage_visual_mask

        new_attention_mask = _create_causal_mask_for_pruning(
            self.config,
            hidden_states,
            attention_mask_2d,
            past_key_values,
            position_ids,
        )
        new_attention_mask = _apply_vscan_drop(new_attention_mask, visual_mask, image_token_mask)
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
    ) -> Union[tuple, BaseModelOutputWithPast]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if not hasattr(self, "vscan_layer_list"):
            self._init_vscan_state()

        vscan_decoder_active = self._vscan_decoder_active()
        vscan_layer_list = [int(x) for x in getattr(self, "vscan_layer_list", DEFAULT_VSCAN_LAYER_LIST)]
        vscan_decoder_ratio_list = [
            float(x) for x in getattr(self, "vscan_decoder_ratio_list", DEFAULT_VSCAN_DECODER_RATIO_LIST)
        ]

        if vscan_decoder_active and len(vscan_decoder_ratio_list) != len(vscan_layer_list):
            raise ValueError(
                f"vscan_decoder_ratio_list length should match vscan_layer_list, "
                f"got layers={vscan_layer_list}, ratios={vscan_decoder_ratio_list}"
            )

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        initial_past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        vscan_prefill = bool(vscan_decoder_active and initial_past_len == 0 and inputs_embeds.shape[1] > 1)
        vscan_decode = bool(vscan_decoder_active and initial_past_len > 0 and inputs_embeds.shape[1] == 1)
        use_physical_drop = self._vscan_use_physical_drop(int(inputs_embeds.shape[0]))

        if vscan_prefill:
            self._vscan_prefill_physically_pruned = False
            self._vscan_use_mask_drop = False
            self._vscan_visual_mask = None
            self._vscan_image_token_mask = None

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if attention_mask is not None and attention_mask.ndim == 2:
            vscan_attention_mask_2d = attention_mask.to(device=inputs_embeds.device)
        else:
            vscan_attention_mask_2d = torch.ones(
                (inputs_embeds.shape[0], inputs_embeds.shape[1]),
                dtype=torch.long,
                device=inputs_embeds.device,
            )

        attention_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=vscan_attention_mask_2d,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        if (
            vscan_decode
            and self._vscan_use_mask_drop
            and self._vscan_visual_mask is not None
            and self._vscan_image_token_mask is not None
        ):
            attention_mask = _create_causal_mask_for_pruning(
                self.config,
                inputs_embeds,
                vscan_attention_mask_2d,
                past_key_values,
                position_ids,
            )
            attention_mask = _apply_vscan_drop(
                attention_mask, self._vscan_visual_mask, self._vscan_image_token_mask
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        vscan_layer_to_stage = {layer_id: i for i, layer_id in enumerate(vscan_layer_list)}
        vscan_original_visual_len = None
        if vscan_decoder_active and visual_pos_masks is not None:
            vscan_original_visual_len = int(visual_pos_masks[0].sum().item())

        for layer_idx, decoder_layer in enumerate(self.layers):
            rank_layer_id = layer_idx + 1
            layer_position_ids = position_ids
            layer_position_embeddings = position_embeddings

            if (
                vscan_decode
                and use_physical_drop
                and self._vscan_prefill_physically_pruned
                and past_key_values is not None
                and self._vscan_needs_layer_specific_mask(layer_idx, past_key_values)
            ):
                rebuilt = self._vscan_rebuild_decode_mask_for_layer(
                    hidden_states=hidden_states,
                    past_key_values=past_key_values,
                    position_ids=layer_position_ids,
                    layer_idx=layer_idx,
                )
                if rebuilt is not None:
                    attention_mask = rebuilt

            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=layer_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=layer_position_embeddings,
                **kwargs,
            )

            need_vscan = (
                vscan_decoder_active
                and rank_layer_id in vscan_layer_to_stage
                and hidden_states.shape[1] > 1
                and visual_pos_masks is not None
                and vscan_original_visual_len is not None
            )
            if need_vscan:
                stage = vscan_layer_to_stage[rank_layer_id]
                target_keep_ratio = vscan_decoder_ratio_list[stage]
                rank_layer_idx_for_score = min(rank_layer_id, len(self.layers) - 1)

                if use_physical_drop and vscan_prefill:
                    (
                        hidden_states,
                        position_ids,
                        visual_pos_masks,
                        vscan_attention_mask_2d,
                        did_prune,
                    ) = self._vscan_prune_after_rank_layer(
                        hidden_states=hidden_states,
                        position_ids=position_ids,
                        visual_pos_masks=visual_pos_masks,
                        attention_mask_2d=vscan_attention_mask_2d,
                        causal_attention_mask=attention_mask,
                        rank_layer_idx=rank_layer_idx_for_score,
                        target_keep_ratio=target_keep_ratio,
                        original_visual_len=vscan_original_visual_len,
                    )
                    if did_prune:
                        self._vscan_prefill_physically_pruned = True
                        attention_mask = create_causal_mask(
                            config=self.config,
                            inputs_embeds=hidden_states,
                            attention_mask=vscan_attention_mask_2d,
                            past_key_values=None,
                            position_ids=position_ids,
                        )
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        layer_position_ids = position_ids
                        layer_position_embeddings = position_embeddings
                elif not use_physical_drop or self.training or int(hidden_states.shape[0]) > 1:
                    attention_mask, visual_mask, image_token_mask = self._vscan_apply_mask_drop_after_rank_layer(
                        hidden_states=hidden_states,
                        position_ids=position_ids,
                        visual_pos_masks=visual_pos_masks,
                        attention_mask=attention_mask,
                        attention_mask_2d=vscan_attention_mask_2d,
                        causal_attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        rank_layer_idx=rank_layer_idx_for_score,
                        target_keep_ratio=target_keep_ratio,
                        original_visual_len=vscan_original_visual_len,
                    )
                    if visual_mask is not None and image_token_mask is not None:
                        self._vscan_use_mask_drop = True
                        self._vscan_visual_mask = visual_mask
                        self._vscan_image_token_mask = image_token_mask

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


# ---------------------------------------------------------------------------
# Top-level model: VScan vision stage + optional decoder stage.
# ---------------------------------------------------------------------------
class LlavaVScanModel(_LlavaModel):
    """`LlavaModel` with faithful VScan two-stage visual-token compression."""

    @torch.no_grad()
    def get_image_features_vscan(
        self,
        pixel_values: torch.FloatTensor,
        vision_feature_layer: int | list[int] | None = None,
        **kwargs,
    ) -> list[torch.Tensor]:
        num_patches = DEFAULT_NUM_PATCHES
        visual_token_num = _resolve_visual_token_num(self, num_patches)
        window_size = int(_get_attr(self, "vscan_window_size", DEFAULT_VSCAN_WINDOW_SIZE))
        use_merge = bool(_get_attr(self, "vscan_use_merge", True))
        select_layer = _resolve_vision_layer(self.config, vision_feature_layer)

        if pixel_values.ndim == 5:
            pixel_values = pixel_values.squeeze(0)

        outputs = []
        for b in range(pixel_values.shape[0]):
            pv = pixel_values[b : b + 1]
            kept = _encode_images_vscan(
                vision_tower=self.vision_tower,
                projector=self.multi_modal_projector,
                pixel_values=pv,
                visual_token_num=visual_token_num,
                vision_feature_layer=select_layer,
                window_size=window_size,
                use_merge=use_merge,
            )
            outputs.append(kept)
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
        visual_pos_masks = None
        old_seq_len = int(inputs_embeds.shape[1])

        if pixel_values is not None:
            image_feature_list = self.get_image_features_vscan(
                pixel_values=pixel_values,
                vision_feature_layer=vision_feature_layer,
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

            vis_indices = torch.nonzero(image_token_bool[0], as_tuple=False).flatten()
            kept_vis_old = vis_indices[: image_features.shape[0]]
            special_image_mask = torch.zeros(
                inputs_embeds.shape[:2], dtype=torch.bool, device=inputs_embeds.device
            )
            if seq_keep is not None:
                cum = seq_keep.cumsum(dim=0) - 1
                kept_vis_new = cum[kept_vis_old]
                special_image_mask[0, kept_vis_new] = True
            else:
                special_image_mask[0, kept_vis_old] = True
            visual_pos_masks = special_image_mask

            if not getattr(self, "_vscan_vision_debug_printed", False):
                new_seq = int(inputs_embeds.shape[1])
                n_vis_in = int(image_token_bool.sum().item())
                n_vis_kept = int(image_features.shape[0])
                print(
                    f"[VScan-LLaVA] after_vision: image_tokens {n_vis_in} -> {n_vis_kept}, "
                    f"seq {old_seq_len} -> {new_seq}",
                    flush=True,
                )
                self._vscan_vision_debug_printed = True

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
    """Drop-in `LlavaForConditionalGeneration` with VScan visual-token compression."""

    config_class = LlavaConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = LlavaVScanModel
        self.model.language_model.__class__ = VScanLlamaModel

        lm = self.model.language_model
        lm._init_vscan_state()
        lm.vscan_layer_list = list(_get_attr(config, "vscan_layer_list", DEFAULT_VSCAN_LAYER_LIST))
        lm.vscan_decoder_ratio_list = list(
            _get_attr(config, "vscan_decoder_ratio_list", DEFAULT_VSCAN_DECODER_RATIO_LIST)
        )

    def set_vscan_params(
        self,
        image_token_ratio: Optional[float] = None,
        visual_token_num: Optional[int] = None,
        layer_list: Optional[list[int]] = None,
        decoder_ratio_list: Optional[list[float]] = None,
        use_merge: Optional[bool] = None,
        window_size: Optional[int] = None,
    ):
        if image_token_ratio is not None:
            ratio = float(image_token_ratio)
            self.model.vscan_image_token_ratio = ratio
            self.config.vscan_image_token_ratio = ratio
            self.model.vscan_visual_token_num = None
        if visual_token_num is not None:
            num = int(visual_token_num)
            self.model.vscan_visual_token_num = num
            self.config.vscan_visual_token_num = num
        if use_merge is not None:
            self.model.vscan_use_merge = bool(use_merge)
            self.config.vscan_use_merge = bool(use_merge)
        if window_size is not None:
            self.model.vscan_window_size = int(window_size)
            self.config.vscan_window_size = int(window_size)

        lm = self.model.language_model
        if layer_list is not None:
            layer_list = [int(x) for x in layer_list]
            lm.vscan_layer_list = layer_list
            self.config.vscan_layer_list = layer_list
        if decoder_ratio_list is not None:
            decoder_ratio_list = [float(x) for x in decoder_ratio_list]
            lm.vscan_decoder_ratio_list = decoder_ratio_list
            self.config.vscan_decoder_ratio_list = decoder_ratio_list


__all__ = ["LlavaForConditionalGeneration"]
