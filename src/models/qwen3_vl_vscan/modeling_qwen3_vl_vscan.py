"""VScan baseline for Qwen3-VL.

VScan is a two-stage visual-token compression method:
* **Stage 1 (vision encoder)**: local/global window selection on patch scores from the
  first and last vision blocks, plus optional token merging before the LLM.
* **Stage 2 (decoder)**: optional rank-and-drop after selected decoder layers using
  manual QK attention from the last sequence token (official Qwen2.5-VL VScan style).

Design mirrors the other pruning baselines in this repo:
* Subclass upstream `transformers.models.qwen3_vl` and override `forward`.
* **Training / batch_size>1**: decoder stage blocks dropped visual keys via attention mask.
* **Inference (batch_size=1)**: vision + decoder stages physically shorten the sequence;
  decode rebuilds attention masks when layer-specific KV caches are shorter than layer 0.

VScan computes its own QK scores, so ``attn_implementation=sdpa`` is fine.

Hyperparameters:
    config.vscan_image_token_ratio          – stage-1 keep ratio (default 0.167)
    config.vscan_layer_list                 – decoder rank layers (default [14])
    config.vscan_image_token_ratio_list     – per-stage decoder keep ratios
    config.vscan_use_merge                  – token merging after vision stage (default True)
    config.vscan_window_size                – window size for local selection (default 4)
"""

from __future__ import annotations

from typing import Callable, Optional, Union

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
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.processing_utils import Unpack
from transformers.utils.generic import is_flash_attention_requested, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    BaseModelOutputWithDeepstackFeatures,
    Qwen3VLForConditionalGeneration as _Qwen3VLForConditionalGeneration,
    Qwen3VLModel as _Qwen3VLModel,
    Qwen3VLModelOutputWithPast,
    Qwen3VLTextModel as _Qwen3VLTextModel,
    Qwen3VLVisionAttention as _Qwen3VLVisionAttention,
    Qwen3VLVisionBlock as _Qwen3VLVisionBlock,
    Qwen3VLVisionModel as _Qwen3VLVisionModel,
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_vision,
    eager_attention_forward,
    repeat_kv,
)


DEFAULT_VSCAN_IMAGE_TOKEN_RATIO = 0.167
DEFAULT_VSCAN_LAYER_LIST = [14]
DEFAULT_VSCAN_DECODER_RATIO_LIST = [0.333]


def _get_attr(obj, name: str, default):
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return val


# ---------------------------------------------------------------------------
# VScan stage-1 helpers (vision encoder selection + merging).
# ---------------------------------------------------------------------------
def vscan_token_merging(image_embeds: torch.Tensor, keep_indices: torch.Tensor, scaling: float = 1.0) -> torch.Tensor:
    n_vis, dim = image_embeds.shape
    keep_indices = keep_indices.to(device=image_embeds.device, dtype=torch.long)
    keep_index_mask = torch.zeros(n_vis, dtype=torch.bool, device=image_embeds.device)
    keep_index_mask[keep_indices] = True

    retained_tokens = image_embeds[keep_index_mask, :]
    non_retained_tokens = image_embeds[~keep_index_mask, :]
    if non_retained_tokens.numel() == 0:
        return retained_tokens

    cosine_sim = F.cosine_similarity(non_retained_tokens.unsqueeze(1), retained_tokens.unsqueeze(0), dim=2)
    nearest_token_indices = cosine_sim.argmax(dim=1)

    merged_features = torch.zeros_like(retained_tokens)
    merged_features += retained_tokens * scaling
    expanded_indices = nearest_token_indices
    merged_features.scatter_add_(0, expanded_indices.unsqueeze(-1).expand(-1, dim), non_retained_tokens)

    merge_count = torch.zeros(int(keep_indices.numel()), device=image_embeds.device, dtype=torch.int)
    merge_count.scatter_add_(0, expanded_indices, torch.ones_like(expanded_indices, dtype=merge_count.dtype))
    merged_features /= (scaling + merge_count.unsqueeze(1))
    return merged_features


def vscan_window_selection(
    scores: torch.Tensor,
    num_keep_tokens: int,
    grid_thw_one: torch.Tensor,
    spatial_merge_size: int = 2,
    window_size: int = 4,
) -> torch.Tensor:
    attn_weights = scores.flatten()
    num_keep_tokens = int(num_keep_tokens)
    if num_keep_tokens <= 0:
        return torch.empty(0, dtype=torch.long, device=attn_weights.device)

    grid = grid_thw_one[0] if grid_thw_one.ndim == 2 else grid_thw_one
    token_h = grid[1] // int(spatial_merge_size)
    token_w = grid[2] // int(spatial_merge_size)

    num_windows_h = torch.floor(token_h / window_size).int()
    num_windows_w = torch.floor(token_w / window_size).int()
    limit = torch.ceil(
        torch.as_tensor(num_keep_tokens, device=attn_weights.device, dtype=torch.float32) / (num_windows_h * num_windows_w)
    ).int()

    sorted_indices = torch.argsort(attn_weights, dim=0, descending=True)
    window_counter = torch.zeros(token_h, token_w, device=attn_weights.device, dtype=torch.int)
    keep_indices = torch.zeros(num_keep_tokens, device=attn_weights.device, dtype=torch.int)
    total_counter = 0

    for index in sorted_indices:
        x = (index // token_w) // window_size
        y = (index % token_w) // window_size
        if x == num_windows_h:
            x = num_windows_h - 1
        if y == num_windows_w:
            y = num_windows_w - 1
        x = x.int()
        y = y.int()
        if window_counter[x, y] < limit:
            window_counter[x, y] += 1
            keep_indices[total_counter] = index
            total_counter += 1
        if total_counter >= num_keep_tokens:
            break

    return keep_indices.long()


def _vscan_scores_from_attn(attn_weights: Optional[torch.Tensor], spatial_merge_unit: int) -> Optional[torch.Tensor]:
    if attn_weights is None:
        return None
    if attn_weights.ndim == 1:
        scores = attn_weights.float()
        n = int(scores.numel())
        if n % int(spatial_merge_unit) != 0:
            return scores
        return scores.view(-1, int(spatial_merge_unit)).mean(dim=1)

    if attn_weights.ndim == 4:
        attn_weights = attn_weights[0]
    if attn_weights.ndim != 3:
        return None

    scores = attn_weights.float().mean(dim=0).mean(dim=0)
    n = int(scores.numel())
    if n % int(spatial_merge_unit) != 0:
        return scores
    return scores.view(-1, int(spatial_merge_unit)).mean(dim=1)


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
# Vision encoder: memory-safe attention scores for stage-1 selection.
# ---------------------------------------------------------------------------
class VScanVisionAttention(_Qwen3VLVisionAttention):
    def _manual_attention_weights(self, q: torch.Tensor, k: torch.Tensor, cu_seqlens: torch.Tensor) -> Optional[torch.Tensor]:
        q0, _ = q[0], k[0]
        num_heads, seq_len, _ = q0.shape
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        max_seg_len = int(lengths.max().item()) if int(lengths.numel()) > 0 else int(seq_len)

        max_vscan_attn_tokens = int(getattr(self, "vscan_max_attn_tokens", 16384))
        chunk_size = int(getattr(self, "vscan_attn_chunk_size", 128))
        if max_seg_len > max_vscan_attn_tokens:
            return None

        scores = torch.zeros(seq_len, device=q0.device, dtype=torch.float32)
        denom_total = max(int(num_heads) * int(seq_len), 1)

        with torch.no_grad():
            for i in range(1, len(cu_seqlens)):
                s = int(cu_seqlens[i - 1].item())
                e = int(cu_seqlens[i].item())
                length = e - s
                if length <= 0:
                    continue

                k_seg = k[0, :, s:e, :]
                acc = torch.zeros(length, device=q0.device, dtype=torch.float32)
                for qs in range(s, e, chunk_size):
                    qe = min(qs + chunk_size, e)
                    q_chunk = q0[:, qs:qe, :]
                    logits = torch.matmul(q_chunk, k_seg.transpose(-2, -1)) * self.scaling
                    probs = torch.softmax(logits.float(), dim=-1)
                    acc += probs.sum(dim=(0, 1))
                scores[s:e] = acc / denom_total

        return scores.to(q0.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        output_attentions: bool = False,
        **kwargs,
    ):
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        if is_flash_attention_requested(self.config):
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2) for tensor in (query_states, key_states, value_states)
            ]
            attn_outputs = [
                attention_interface(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)

        vscan_attn_weights = self._manual_attention_weights(query_states, key_states, cu_seqlens) if output_attentions else None
        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        if output_attentions:
            return attn_output, vscan_attn_weights
        return attn_output


class VScanVisionBlock(_Qwen3VLVisionBlock):
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        output_attentions: bool = False,
        **kwargs,
    ):
        attn_out = self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
            position_embeddings=position_embeddings,
            output_attentions=output_attentions,
            **kwargs,
        )
        if output_attentions:
            attn_output, attn_weights = attn_out
        else:
            attn_output, attn_weights = attn_out, None
        hidden_states = hidden_states + attn_output
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        if output_attentions:
            return hidden_states, attn_weights
        return hidden_states


class VScanVisionModel(_Qwen3VLVisionModel):
    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, return_vscan_scores: bool = False, **kwargs):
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
        attn_weights_local = None
        attn_weights_global = None
        selected_layer_local = 0
        selected_layer_global = len(self.blocks) - 1

        for layer_num, blk in enumerate(self.blocks):
            want_attn = bool(return_vscan_scores and (layer_num == selected_layer_local or layer_num == selected_layer_global))
            out = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                output_attentions=want_attn,
                **kwargs,
            )
            if want_attn:
                hidden_states, attn_weights = out
                if layer_num == selected_layer_local:
                    attn_weights_local = attn_weights
                if layer_num == selected_layer_global:
                    attn_weights_global = attn_weights
            else:
                hidden_states = out

            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)](
                    hidden_states
                )
                deepstack_feature_lists.append(deepstack_feature)

        hidden_states = self.merger(hidden_states)
        if return_vscan_scores:
            spatial_merge_unit = int(self.config.spatial_merge_size) ** 2
            vscan_scores = {
                "local": _vscan_scores_from_attn(attn_weights_local, spatial_merge_unit),
                "global": _vscan_scores_from_attn(attn_weights_global, spatial_merge_unit),
            }
            return hidden_states, deepstack_feature_lists, vscan_scores
        return hidden_states, deepstack_feature_lists


# ---------------------------------------------------------------------------
# Text decoder: optional stage-2 VScan pruning.
# ---------------------------------------------------------------------------
class VScanTextModel(_Qwen3VLTextModel):
    def _init_vscan_state(self):
        self.vscan_enable = bool(_get_attr(self, "vscan_enable", True))
        self.vscan_layer_list = list(_get_attr(self, "vscan_layer_list", DEFAULT_VSCAN_LAYER_LIST))
        self.vscan_image_token_ratio_list = list(
            _get_attr(self, "vscan_image_token_ratio_list", DEFAULT_VSCAN_DECODER_RATIO_LIST)
        )
        self.vscan_physical_drop_inference = bool(_get_attr(self, "vscan_physical_drop_inference", True))
        self.vscan_debug = bool(_get_attr(self, "vscan_debug", False))
        self._vscan_prefill_physically_pruned = False
        self._vscan_use_mask_drop = False
        self._vscan_visual_mask = None
        self._vscan_image_token_mask = None
        self.image_start_index = None
        self.n_image_tokens = None

    def _vscan_decoder_active(self) -> bool:
        return bool(getattr(self, "vscan_enable", True)) and len(getattr(self, "vscan_layer_list", [])) > 0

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
        return past_key_values.layers[layer_idx].get_seq_length() < past_key_values.get_seq_length(0)

    def _vscan_rebuild_decode_mask_for_layer(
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

    def _vscan_decoder_compute_keep_indexs(
        self,
        hidden_states: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        rank_layer_idx: int,
        keep_ratio: float,
    ) -> Optional[torch.Tensor]:
        device = hidden_states.device
        dtype = hidden_states.dtype
        bsz, seq_len, _ = hidden_states.shape
        visual_mask = visual_pos_masks[0].to(device)
        visual_indices = torch.nonzero(visual_mask, as_tuple=False).flatten()
        current_n_vis = int(visual_indices.numel())
        if current_n_vis <= 0:
            return None

        target_keep = max(1, int(float(keep_ratio) * current_n_vis))
        target_keep = min(target_keep, current_n_vis)
        if target_keep >= current_n_vis:
            return None

        image_start_index = getattr(self, "image_start_index", None)
        if image_start_index is None:
            image_start_index = int(visual_indices[0].item())
        else:
            image_start_index = int(image_start_index)
        image_end_index = image_start_index + current_n_vis
        contiguous = (
            image_end_index <= seq_len
            and torch.equal(
                visual_indices,
                torch.arange(image_start_index, image_end_index, device=device, dtype=visual_indices.dtype),
            )
        )

        score_layer_idx = min(max(int(rank_layer_idx), 0), len(self.layers) - 1)
        decoder_layer = self.layers[score_layer_idx]
        self_attn = decoder_layer.self_attn

        hidden_norm = decoder_layer.input_layernorm(hidden_states.detach())
        hidden_shape = (*hidden_norm.shape[:-1], -1, self_attn.head_dim)
        query_states = self_attn.q_norm(self_attn.q_proj(hidden_norm).view(hidden_shape)).transpose(1, 2)
        key_states = self_attn.k_norm(self_attn.k_proj(hidden_norm).view(hidden_shape)).transpose(1, 2)
        key_states = repeat_kv(key_states, self_attn.num_key_value_groups)

        query_idx = seq_len - 1
        q = query_states[:, :, query_idx : query_idx + 1, :]
        attn_logits = torch.matmul(q, key_states.transpose(2, 3)) / (float(self_attn.head_dim) ** 0.5)
        if q.dtype == torch.float16:
            attn_logits = torch.where(torch.isinf(attn_logits), torch.zeros_like(attn_logits), attn_logits)
        attn_weights = torch.softmax(attn_logits.float(), dim=-1).to(dtype)

        if contiguous:
            image_key_indices = torch.arange(image_start_index, image_end_index, device=device, dtype=torch.long)
        else:
            image_key_indices = visual_indices.to(dtype=torch.long)

        attention_avg_head = attn_weights[0].mean(dim=0)
        attention_avg_text = attention_avg_head[:, image_key_indices].mean(dim=0)
        top_rank_index_local = attention_avg_text.topk(target_keep).indices
        top_rank_index_global = image_key_indices[top_rank_index_local].sort().values

        if contiguous:
            keep_indexs = torch.cat(
                [
                    torch.arange(0, image_start_index, device=device, dtype=torch.long),
                    top_rank_index_global,
                    torch.arange(image_end_index, seq_len, device=device, dtype=torch.long),
                ],
                dim=0,
            )
        else:
            keep_indexs = torch.cat(
                [torch.nonzero(~visual_mask, as_tuple=False).flatten().to(torch.long), top_rank_index_global],
                dim=0,
            ).sort().values

        return keep_indexs.to(torch.long)

    def _vscan_decoder_prune_after_rank_layer(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        visual_pos_masks: torch.Tensor,
        rank_layer_idx: int,
        keep_ratio: float,
    ):
        keep_indexs = self._vscan_decoder_compute_keep_indexs(
            hidden_states=hidden_states,
            visual_pos_masks=visual_pos_masks,
            rank_layer_idx=rank_layer_idx,
            keep_ratio=keep_ratio,
        )
        if keep_indexs is None:
            return hidden_states, position_ids, visual_pos_masks, None

        new_hidden_states = hidden_states[:, keep_indexs, :]
        new_position_ids = position_ids[:, :, keep_indexs] if position_ids is not None else None
        new_visual_pos_masks = visual_pos_masks[:, keep_indexs] if visual_pos_masks is not None else None

        if new_visual_pos_masks is not None and new_visual_pos_masks[0].any():
            new_vis = torch.nonzero(new_visual_pos_masks[0], as_tuple=False).flatten()
            self.image_start_index = int(new_vis[0].item())
            self.n_image_tokens = int(new_vis.numel())

        if bool(getattr(self, "vscan_debug", False)) and not hasattr(self, "_vscan_decoder_debug_printed"):
            print(
                f"[VScan-Qwen3VL] decoder rank_layer={rank_layer_idx}, ratio={keep_ratio:.4f}, "
                f"seq {hidden_states.shape[1]} -> {new_hidden_states.shape[1]}",
                flush=True,
            )
            self._vscan_decoder_debug_printed = True

        return new_hidden_states, new_position_ids, new_visual_pos_masks, keep_indexs

    def _vscan_decoder_apply_mask_after_rank_layer(
        self,
        hidden_states: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        attention_mask,
        attention_mask_2d: Optional[torch.Tensor],
        text_position_ids: Optional[torch.LongTensor],
        past_key_values: Optional[Cache],
        rank_layer_idx: int,
        keep_ratio: float,
    ):
        keep_indexs = self._vscan_decoder_compute_keep_indexs(
            hidden_states=hidden_states,
            visual_pos_masks=visual_pos_masks,
            rank_layer_idx=rank_layer_idx,
            keep_ratio=keep_ratio,
        )
        if keep_indexs is None:
            return attention_mask, self._vscan_visual_mask, self._vscan_image_token_mask

        seq_len = int(hidden_states.shape[1])
        keep_full = torch.zeros(seq_len, dtype=torch.bool, device=hidden_states.device)
        keep_full[keep_indexs.to(keep_full.device)] = True

        image_token_mask = visual_pos_masks
        stage_visual_mask = torch.zeros_like(visual_pos_masks)
        keep_full_batch = keep_full.unsqueeze(0).expand_as(visual_pos_masks)
        stage_visual_mask[visual_pos_masks] = keep_full_batch[visual_pos_masks]

        visual_mask = stage_visual_mask if self._vscan_visual_mask is None else self._vscan_visual_mask & stage_visual_mask

        new_attention_mask = _create_causal_mask_for_pruning(
            self.config,
            hidden_states,
            attention_mask_2d,
            past_key_values,
            text_position_ids,
        )
        new_attention_mask = _apply_vscan_drop(new_attention_mask, visual_mask, image_token_mask)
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

        if not hasattr(self, "vscan_layer_list"):
            self._init_vscan_state()

        vscan_decoder_active = self._vscan_decoder_active()
        vscan_layer_list = [int(x) for x in getattr(self, "vscan_layer_list", DEFAULT_VSCAN_LAYER_LIST)]
        vscan_ratio_list = [float(x) for x in getattr(self, "vscan_image_token_ratio_list", DEFAULT_VSCAN_DECODER_RATIO_LIST)]

        if vscan_decoder_active and len(vscan_ratio_list) != len(vscan_layer_list):
            raise ValueError(
                f"vscan_image_token_ratio_list length should equal vscan_layer_list length, "
                f"got layers={vscan_layer_list}, ratios={vscan_ratio_list}"
            )

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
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
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = None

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
            position_ids=text_position_ids,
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
                text_position_ids,
            )
            attention_mask = _apply_vscan_drop(
                attention_mask, self._vscan_visual_mask, self._vscan_image_token_mask
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        vscan_layer_to_stage = {layer_id: i for i, layer_id in enumerate(vscan_layer_list)}

        for layer_idx, decoder_layer in enumerate(self.layers):
            rank_layer_id = layer_idx + 1
            layer_text_position_ids = text_position_ids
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

            need_vscan_decoder = (
                vscan_decoder_active
                and rank_layer_id in vscan_layer_to_stage
                and hidden_states.shape[1] > 1
                and visual_pos_masks is not None
            )
            if need_vscan_decoder:
                stage = vscan_layer_to_stage[rank_layer_id]
                keep_ratio = float(vscan_ratio_list[stage])
                if keep_ratio >= 0.999:
                    continue

                rank_layer_idx_for_score = min(rank_layer_id, len(self.layers) - 1)
                if use_physical_drop and vscan_prefill:
                    hidden_states, position_ids, visual_pos_masks, keep_indexs = self._vscan_decoder_prune_after_rank_layer(
                        hidden_states=hidden_states,
                        position_ids=position_ids,
                        visual_pos_masks=visual_pos_masks,
                        rank_layer_idx=rank_layer_idx_for_score,
                        keep_ratio=keep_ratio,
                    )
                    if keep_indexs is not None:
                        self._vscan_prefill_physically_pruned = True
                        vscan_attention_mask_2d = vscan_attention_mask_2d.index_select(
                            1, keep_indexs.to(vscan_attention_mask_2d.device)
                        )
                        text_position_ids = (
                            position_ids[0]
                            if position_ids is not None and position_ids.shape[0] == 4
                            else None
                        )
                        attention_mask = create_causal_mask(
                            config=self.config,
                            inputs_embeds=hidden_states,
                            attention_mask=vscan_attention_mask_2d,
                            past_key_values=None,
                            position_ids=text_position_ids,
                        )
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        layer_text_position_ids = text_position_ids
                        layer_position_embeddings = position_embeddings
                elif not use_physical_drop or self.training or int(hidden_states.shape[0]) > 1:
                    attention_mask, visual_mask, image_token_mask = self._vscan_decoder_apply_mask_after_rank_layer(
                        hidden_states=hidden_states,
                        visual_pos_masks=visual_pos_masks,
                        attention_mask=attention_mask,
                        attention_mask_2d=vscan_attention_mask_2d,
                        text_position_ids=text_position_ids,
                        past_key_values=past_key_values,
                        rank_layer_idx=rank_layer_idx_for_score,
                        keep_ratio=keep_ratio,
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
# Top-level model: stage-1 vision pruning + standard embed path.
# ---------------------------------------------------------------------------
class Qwen3VLVScanModel(_Qwen3VLModel):
    def _init_vscan_state(self):
        self.vscan_enable = bool(_get_attr(self, "vscan_enable", True))
        self.vscan_image_token_ratio = float(_get_attr(self, "vscan_image_token_ratio", DEFAULT_VSCAN_IMAGE_TOKEN_RATIO))
        self.vscan_use_merge = bool(_get_attr(self, "vscan_use_merge", True))
        self.vscan_window_size = int(_get_attr(self, "vscan_window_size", 4))
        self.vscan_debug = bool(_get_attr(self, "vscan_debug", False))

    def _vscan_select_keep_indices_for_one(
        self,
        image_embeds_one: torch.Tensor,
        local_scores_one: Optional[torch.Tensor],
        global_scores_one: Optional[torch.Tensor],
        grid_thw_one: torch.Tensor,
        keep_ratio: float,
    ) -> torch.Tensor:
        n_vis = int(image_embeds_one.shape[0])
        keep_num = max(1, min(n_vis, int(float(keep_ratio) * n_vis)))
        if keep_num >= n_vis:
            return torch.arange(n_vis, dtype=torch.long, device=image_embeds_one.device)

        if local_scores_one is None or local_scores_one.numel() != n_vis:
            local_scores_one = image_embeds_one.float().norm(dim=-1)
        else:
            local_scores_one = local_scores_one.to(image_embeds_one.device)
        if global_scores_one is None or global_scores_one.numel() != n_vis:
            global_scores_one = image_embeds_one.float().norm(dim=-1)
        else:
            global_scores_one = global_scores_one.to(image_embeds_one.device)

        local_keep_num = keep_num // 2
        global_keep_num = keep_num - local_keep_num
        local_keep = vscan_window_selection(
            local_scores_one,
            local_keep_num,
            grid_thw_one,
            spatial_merge_size=int(self.visual.spatial_merge_size),
            window_size=int(getattr(self, "vscan_window_size", 4)),
        )
        global_scores = global_scores_one.clone()
        if local_keep.numel() > 0:
            global_scores[local_keep] = torch.finfo(global_scores.dtype).min
        global_keep = (
            torch.topk(global_scores, k=global_keep_num, largest=True).indices
            if global_keep_num > 0
            else torch.empty(0, dtype=torch.long, device=image_embeds_one.device)
        )
        keep = torch.cat([local_keep.to(image_embeds_one.device), global_keep.to(image_embeds_one.device)], dim=0)
        return torch.sort(keep, dim=0)[0].long()

    def _vscan_after_vision_prune(
        self,
        image_embeds_tuple,
        deepstack_image_embeds,
        vscan_scores,
        image_grid_thw: torch.Tensor,
    ):
        keep_ratio = float(getattr(self, "vscan_image_token_ratio", 1.0))
        if (not bool(getattr(self, "vscan_enable", True))) or keep_ratio >= 0.999:
            total = sum(x.shape[0] for x in image_embeds_tuple)
            device = image_embeds_tuple[0].device
            return image_embeds_tuple, deepstack_image_embeds, torch.arange(total, device=device), total, total

        flat = torch.cat(list(image_embeds_tuple), dim=0)
        device = flat.device
        split_sizes = [int(x.shape[0]) for x in image_embeds_tuple]
        old_n = int(sum(split_sizes))
        local_scores = None if vscan_scores is None else vscan_scores.get("local")
        global_scores = None if vscan_scores is None else vscan_scores.get("global")
        if local_scores is not None:
            local_scores = local_scores.to(device)
        if global_scores is not None:
            global_scores = global_scores.to(device)

        keep_full_parts, pruned_parts = [], []
        offset = 0
        for img_i, n_i in enumerate(split_sizes):
            img_embed = flat[offset : offset + n_i]
            loc = None if local_scores is None else local_scores[offset : offset + n_i]
            glob = None if global_scores is None else global_scores[offset : offset + n_i]
            keep_local = self._vscan_select_keep_indices_for_one(
                img_embed, loc, glob, image_grid_thw[img_i], keep_ratio
            )
            if bool(getattr(self, "vscan_use_merge", True)):
                pruned = vscan_token_merging(img_embed, keep_local, scaling=1.0)
            else:
                pruned = img_embed[keep_local]
            pruned_parts.append(pruned)
            keep_full_parts.append(keep_local + offset)
            offset += n_i

        keep_full = torch.cat(keep_full_parts, dim=0).long().sort().values
        new_n = int(keep_full.numel())
        pruned_image_embeds_tuple = tuple(pruned_parts)

        pruned_deepstack = deepstack_image_embeds
        if deepstack_image_embeds is not None:
            pruned_deepstack = []
            for ds in deepstack_image_embeds:
                ds = ds.to(device)
                if bool(getattr(self, "vscan_use_merge", True)):
                    ds_parts = []
                    offset = 0
                    for img_i, n_i in enumerate(split_sizes):
                        keep_local = keep_full_parts[img_i] - offset
                        ds_parts.append(vscan_token_merging(ds[offset : offset + n_i], keep_local, scaling=1.0))
                        offset += n_i
                    pruned_deepstack.append(torch.cat(ds_parts, dim=0))
                else:
                    pruned_deepstack.append(ds[keep_full])

        if bool(getattr(self, "vscan_debug", False)):
            print(
                f"[VScan-Qwen3VL] after_vision image_tokens_before={old_n}, image_tokens_after={new_n}, "
                f"keep_ratio={keep_ratio}, merge={bool(getattr(self, 'vscan_use_merge', True))}",
                flush=True,
            )
        return pruned_image_embeds_tuple, pruned_deepstack, keep_full, old_n, new_n

    def _vscan_prune_input_ids_for_images(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        keep_full_indices: torch.Tensor,
    ):
        if input_ids.shape[0] != 1:
            raise ValueError("VScan after-vision physical token pruning currently assumes batch_size=1.")

        device = input_ids.device
        image_positions = torch.nonzero(input_ids[0] == self.config.image_token_id, as_tuple=False).flatten()
        if image_positions.numel() == 0:
            keep_seq = torch.ones(input_ids.shape[1], dtype=torch.bool, device=device)
            return input_ids, attention_mask, keep_seq

        keep_full_indices = keep_full_indices.to(device=device, dtype=torch.long)
        keep_image_positions = image_positions[keep_full_indices]
        keep_seq = torch.ones(input_ids.shape[1], dtype=torch.bool, device=device)
        keep_img_mask = torch.zeros_like(keep_seq)
        keep_img_mask[keep_image_positions] = True
        keep_seq[image_positions] = keep_img_mask[image_positions]
        new_input_ids = input_ids[:, keep_seq]
        new_attention_mask = (
            attention_mask[:, keep_seq]
            if attention_mask is not None and attention_mask.ndim == 2
            else attention_mask
        )
        return new_input_ids, new_attention_mask, keep_seq

    def get_image_features(self, pixel_values: torch.FloatTensor, image_grid_thw: Optional[torch.LongTensor] = None):
        pixel_values = pixel_values.type(self.visual.dtype)
        return_scores = bool(getattr(self, "vscan_enable", True)) and float(
            getattr(self, "vscan_image_token_ratio", 1.0)
        ) < 0.999
        if return_scores:
            image_embeds, deepstack_image_embeds, vscan_scores = self.visual(
                pixel_values, grid_thw=image_grid_thw, return_vscan_scores=True
            )
        else:
            image_embeds, deepstack_image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
            vscan_scores = None
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        image_embeds = torch.split(image_embeds, split_sizes)
        return image_embeds, deepstack_image_embeds, vscan_scores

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
            image_embeds, deepstack_image_embeds, vscan_scores = self.get_image_features(pixel_values, image_grid_thw)
            if bool(getattr(self, "vscan_enable", True)) and float(getattr(self, "vscan_image_token_ratio", 1.0)) < 0.999:
                vscan_pre_prune_position_ids = position_ids
                if vscan_pre_prune_position_ids is None and input_ids is not None:
                    vscan_attn_for_rope = (
                        attention_mask if (attention_mask is not None and attention_mask.ndim == 2) else None
                    )
                    vscan_pre_prune_position_ids = self.compute_3d_position_ids(
                        input_ids=input_ids,
                        image_grid_thw=image_grid_thw,
                        video_grid_thw=video_grid_thw,
                        inputs_embeds=inputs_embeds,
                        attention_mask=vscan_attn_for_rope,
                        past_key_values=past_key_values,
                        mm_token_type_ids=mm_token_type_ids,
                    )
                image_embeds, deepstack_image_embeds, keep_full_indices, _, _ = self._vscan_after_vision_prune(
                    image_embeds, deepstack_image_embeds, vscan_scores, image_grid_thw
                )
                input_ids, attention_mask, vscan_keep_seq = self._vscan_prune_input_ids_for_images(
                    input_ids, attention_mask, keep_full_indices
                )
                if mm_token_type_ids is not None:
                    mm_token_type_ids = mm_token_type_ids[:, vscan_keep_seq.to(mm_token_type_ids.device)]
                if vscan_pre_prune_position_ids is not None:
                    keep_on_device = vscan_keep_seq.to(vscan_pre_prune_position_ids.device)
                    if vscan_pre_prune_position_ids.ndim == 3:
                        position_ids = vscan_pre_prune_position_ids[:, :, keep_on_device]
                    elif vscan_pre_prune_position_ids.ndim == 2:
                        position_ids = vscan_pre_prune_position_ids[:, keep_on_device]
                    else:
                        position_ids = vscan_pre_prune_position_ids
                    if self.rope_deltas is not None and position_ids is not None:
                        pruned_len = int(position_ids.shape[-1])
                        max_pos = int(position_ids.max().item())
                        self.rope_deltas = torch.tensor(
                            [[max_pos + 1 - pruned_len]],
                            dtype=self.rope_deltas.dtype,
                            device=self.rope_deltas.device,
                        )
                inputs_embeds = self.get_input_embeddings()(input_ids)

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
    """Drop-in `Qwen3VLForConditionalGeneration` with VScan visual-token compression."""

    config_class = Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = Qwen3VLVScanModel
        self.model.language_model.__class__ = VScanTextModel
        self.model.visual.__class__ = VScanVisionModel
        for block in self.model.visual.blocks:
            block.__class__ = VScanVisionBlock
            block.attn.__class__ = VScanVisionAttention

        self.model._init_vscan_state()
        self.model.language_model._init_vscan_state()
        self.model.vscan_enable = bool(_get_attr(config, "vscan_enable", True))
        self.model.language_model.vscan_enable = self.model.vscan_enable
        self.model.vscan_image_token_ratio = float(
            _get_attr(config, "vscan_image_token_ratio", DEFAULT_VSCAN_IMAGE_TOKEN_RATIO)
        )
        self.model.vscan_use_merge = bool(_get_attr(config, "vscan_use_merge", True))
        self.model.vscan_window_size = int(_get_attr(config, "vscan_window_size", 4))
        self.model.language_model.vscan_layer_list = list(
            _get_attr(config, "vscan_layer_list", DEFAULT_VSCAN_LAYER_LIST)
        )
        self.model.language_model.vscan_image_token_ratio_list = list(
            _get_attr(config, "vscan_image_token_ratio_list", DEFAULT_VSCAN_DECODER_RATIO_LIST)
        )

    def set_vscan_params(
        self,
        image_token_ratio: Optional[float] = None,
        layer_list: Optional[list[int]] = None,
        decoder_ratio_list: Optional[list[float]] = None,
        use_merge: Optional[bool] = None,
        window_size: Optional[int] = None,
    ):
        model = self.model
        lm = model.language_model
        if image_token_ratio is not None:
            model.vscan_image_token_ratio = float(image_token_ratio)
            self.config.vscan_image_token_ratio = float(image_token_ratio)
        if layer_list is not None:
            layer_list = [int(x) for x in layer_list]
            lm.vscan_layer_list = layer_list
            self.config.vscan_layer_list = layer_list
        if decoder_ratio_list is not None:
            decoder_ratio_list = [float(x) for x in decoder_ratio_list]
            lm.vscan_image_token_ratio_list = decoder_ratio_list
            self.config.vscan_image_token_ratio_list = decoder_ratio_list
        if use_merge is not None:
            model.vscan_use_merge = bool(use_merge)
            self.config.vscan_use_merge = bool(use_merge)
        if window_size is not None:
            model.vscan_window_size = int(window_size)
            self.config.vscan_window_size = int(window_size)


__all__ = ["Qwen3VLForConditionalGeneration"]
