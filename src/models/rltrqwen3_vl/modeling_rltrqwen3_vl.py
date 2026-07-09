"""RLTR Qwen3-VL: learned visual-token pruning via VisionTokenPruningAdaptor.

Subclass upstream ``transformers.models.qwen3_vl`` and only override ``forward`` paths
needed for pruning, so base Qwen3-VL weights load unchanged and ``pruning_adaptor`` is
an extra module trained with GRPO.

Core algorithm
--------------
* **VisionTokenPruningAdaptor** – stacked blocks produce per-token importance in ``(0, 1)`` via sigmoid;
  Gumbel top-k (train) / deterministic top-k (eval) select tokens to keep.
* **Training** – dropped visual keys are down-weighted via ``softmax_with_policy`` on attention
  weights (STAR-style), preserving STE gradients through the pruning adaptor.
* **Inference (batch_size=1)** – prefill physically compacts the decoder sequence
  (embeddings, M-RoPE ids, DeepStack features, KV length).
* **DeepStack** – enabled by default (same as random / visionzip); set
  ``rltr_disable_deepstack=True`` to turn off vision-side feature injection.
"""

from __future__ import annotations

import math

import warnings
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.processing_utils import Unpack
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    BaseModelOutputWithDeepstackFeatures,
    Qwen3VLForConditionalGeneration as _Qwen3VLForConditionalGeneration,
    Qwen3VLModel as _Qwen3VLModel,
    Qwen3VLModelOutputWithPast,
    Qwen3VLTextAttention,
    Qwen3VLTextDecoderLayer,
    Qwen3VLTextModel as _Qwen3VLTextModel,
    Qwen3VLTextRMSNorm,
    Qwen3VLVisionModel as _Qwen3VLVisionModel,
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_vision,
    repeat_kv,
)

from .configuration_rltrqwen3_vl import RLTRQwen3VLConfig

DEFAULT_KEEP_RATIO = 0.2


def pruning_importance_scores(logits: torch.Tensor) -> torch.Tensor:
    """Map adaptor logits to per-token keep importance in ``(0, 1)`` (higher = more important)."""
    return torch.sigmoid(logits)


def _importance_to_rank_logits(importance: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Invert sigmoid for Plackett-Luce / STE paths that expect unbounded ranking scores."""
    return torch.logit(importance.clamp(min=eps, max=1 - eps))


def straight_through_topk_keep(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Hard top-k keep mask with STE gradient through relaxed ``k * softmax(logits)``."""
    num_vis = logits.shape[0]
    k = max(1, min(k, num_vis))
    _, selected_indices = torch.topk(logits, k, dim=0)
    hard_keep = torch.zeros(num_vis, dtype=logits.dtype, device=logits.device)
    hard_keep.scatter_(0, selected_indices, 1.0)
    soft_keep = k * F.softmax(logits, dim=0)
    return hard_keep - soft_keep.detach() + soft_keep


def softmax_with_policy(attn_weights: torch.Tensor, policy: torch.Tensor, eps: float = 1e-6, valid_query_mask: torch.Tensor | None = None,) -> torch.Tensor:
    """Apply per-key keep policy on attention weights before softmax (STAR-style).

    attn_weights: [batch, heads, q_len, key_len]
    policy:       [batch, key_len]

    Important: during generation decode, q_len can be 1 while key_len is the
    full KV-cache length. The identity protection mask must therefore have
    shape [1, 1, q_len, key_len], not [1, 1, key_len, key_len], otherwise
    broadcasting expands q_len to key_len.
    """
    batch_size, _, q_len, key_len = attn_weights.shape
    attn_policy = policy.reshape(batch_size, 1, 1, key_len).to(
        device=attn_weights.device, dtype=torch.float32
    )

    eye = torch.eye(key_len, dtype=attn_policy.dtype, device=attn_policy.device)
    eye = eye[-q_len:].view(1, 1, q_len, key_len)
    attn_policy = attn_policy + (1.0 - attn_policy) * eye

    scores = attn_weights.to(torch.float32)
    max_att = torch.max(scores, dim=-1, keepdim=True).values
    if valid_query_mask is not None:
        valid_query_mask = valid_query_mask.to(device=scores.device, dtype=torch.bool)
        max_att = torch.where(valid_query_mask, max_att, torch.zeros_like(max_att))
    max_att = torch.where(torch.isfinite(max_att), max_att, torch.zeros_like(max_att))
    attn = scores - max_att
    attn = attn.to(torch.float32).exp() * attn_policy
    if valid_query_mask is not None:
        attn = torch.where(valid_query_mask, attn, torch.zeros_like(attn))
    denom = attn.sum(dim=-1, keepdim=True)
    attn = (attn + eps / key_len) / (denom + eps)
    if valid_query_mask is not None:
        attn = torch.where(valid_query_mask, attn, torch.zeros_like(attn))
    return attn.to(dtype=attn_weights.dtype)


def rltr_eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    adaptive_keep_policy: torch.Tensor | None = None,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        if attention_mask.ndim == 2:
            raise ValueError(
                "RLTR policy attention expects a 4D additive causal mask, "
                f"but got a 2D padding mask with shape {tuple(attention_mask.shape)}. "
                "Ensure `_create_causal_mask_for_pruning` is used when visual pruning is active."
            )
        valid_query_mask = (attention_mask == 0).any(dim=-1, keepdim=True)
        attn_weights = attn_weights + attention_mask
    else:
        valid_query_mask = None

    if adaptive_keep_policy is not None:
        key_len = key_states.shape[-2]
        # Always pad+slice (no Python branch) so checkpoint recompute matches forward.
        policy = F.pad(
            adaptive_keep_policy,
            (0, max(0, key_len - adaptive_keep_policy.shape[-1])),
            value=1.0,
        )[..., :key_len]
        attn_weights = softmax_with_policy(attn_weights, policy, valid_query_mask=valid_query_mask)
        # Dropout breaks gradient checkpointing (random mask); skip on policy path.
        attn_output = torch.matmul(attn_weights, value_states)
    else:
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)

    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


class RLTRTextAttention(Qwen3VLTextAttention):
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        adaptive_keep_policy: torch.Tensor | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        if adaptive_keep_policy is not None:
            attention_interface = rltr_eager_attention_forward
        else:
            from transformers.models.qwen3_vl.modeling_qwen3_vl import eager_attention_forward

            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if adaptive_keep_policy is not None else (0.0 if not self.training else self.attention_dropout),
            scaling=self.scaling,
            adaptive_keep_policy=adaptive_keep_policy,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class RLTRTextDecoderLayer(Qwen3VLTextDecoderLayer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        adaptive_keep_policy: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            adaptive_keep_policy=adaptive_keep_policy,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


def _patch_rltr_text_decoder_layers(text_model: nn.Module) -> None:
    for layer in text_model.layers:
        layer.__class__ = RLTRTextDecoderLayer
        layer.self_attn.__class__ = RLTRTextAttention


def _get_attr(obj, name: str, default):
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return val


def _create_causal_mask_for_pruning(config, inputs_embeds, attention_mask, past_key_values, position_ids):
    """Materialize a 4-D additive causal mask for eager policy attention.

    With ``flash_attention_2``, ``create_causal_mask`` may return a 2-D padding
    mask (for FA2 seq_lens) instead of a 4-D additive mask. Policy attention
    always uses eager matmul, so we must build the eager 4-D mask here.
    """
    saved_impl = config._attn_implementation
    config._attn_implementation = "eager"
    try:
        mask = create_causal_mask(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
    finally:
        config._attn_implementation = saved_impl

    if mask is not None and getattr(mask, "ndim", 0) == 4:
        return mask

    raise RuntimeError(
        "RLTR pruning requires a 4D causal attention mask for eager policy attention, "
        f"but got shape {None if mask is None else tuple(mask.shape)}."
    )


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
    visual_pos_masks: Optional[torch.Tensor],
    deepstack_visual_embeds: Optional[list[torch.Tensor]],
    seq_keep: torch.Tensor,
):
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



def _infer_merged_grid_hw(grid_thw_b: torch.Tensor, num_vis: int) -> tuple[int, int, int]:
    """Infer merged visual-token grid (T, H, W) from Qwen-style image_grid_thw."""
    t, h, w = [int(x) for x in grid_thw_b.detach().cpu().tolist()]

    for merge in (2, 4, 1, 8):
        if h % merge == 0 and w % merge == 0:
            gh, gw = h // merge, w // merge
            if t * gh * gw == num_vis:
                return t, gh, gw

    # Fallback for unexpected grids: choose a factorization close to the raw aspect.
    best = None
    target_aspect = w / max(h, 1)
    for gh in range(1, int(math.sqrt(max(num_vis, 1))) + 2):
        if num_vis % gh != 0:
            continue
        gw = num_vis // gh
        err = abs((gw / max(gh, 1)) - target_aspect)
        if best is None or err < best[0]:
            best = (err, gh, gw)
    if best is None:
        return 1, 1, max(1, num_vis)
    return 1, int(best[1]), int(best[2])


def _build_region_pool_mask(
    importance_b: torch.Tensor,
    grid_thw_b: torch.Tensor,
    pool_ratio: float = 0.25,
    max_regions_per_side: int = 4,
    candidates_per_region: int = 2,
) -> torch.Tensor:
    """Build a spatial candidate pool by selecting high-score tokens per grid region.

    This is a candidate pool, not a hard keep mask. compute_mask() samples from it.
    """
    device = importance_b.device
    num_vis = int(importance_b.numel())
    t, gh, gw = _infer_merged_grid_hw(grid_thw_b, num_vis)

    pool_ratio = max(0.0, min(1.0, float(pool_ratio)))
    pool_budget = max(1, int(round(num_vis * pool_ratio))) if pool_ratio > 0 else 0
    mask = torch.zeros(num_vis, dtype=torch.bool, device=device)
    if pool_budget <= 0 or num_vis <= 0:
        return mask

    score = importance_b.detach()
    r_side = max(1, min(int(max_regions_per_side), gh, gw))
    rh, rw = r_side, r_side
    picks = []

    for ti in range(t):
        offset = ti * gh * gw
        for ry in range(rh):
            y0 = int(round(ry * gh / rh))
            y1 = int(round((ry + 1) * gh / rh))
            y1 = max(y0 + 1, y1)
            for rx in range(rw):
                x0 = int(round(rx * gw / rw))
                x1 = int(round((rx + 1) * gw / rw))
                x1 = max(x0 + 1, x1)

                idxs = []
                for y in range(y0, y1):
                    for x in range(x0, x1):
                        if y < gh and x < gw:
                            idx = offset + y * gw + x
                            if idx < num_vis:
                                idxs.append(idx)

                if not idxs:
                    continue

                idx = torch.tensor(idxs, dtype=torch.long, device=device)
                kk = min(max(1, int(candidates_per_region)), idx.numel())
                local = idx[torch.topk(score[idx], kk).indices]
                picks.append(local)

    if picks:
        picks = torch.cat(picks)
        if picks.numel() > pool_budget:
            picks = picks[torch.topk(score[picks], pool_budget).indices]
        mask[picks] = True

    return mask


def _build_region_pool_masks(
    importance: torch.Tensor,
    image_grid_thw: torch.Tensor,
    num_vis_per_sample: list[int],
    pool_ratio: float = 0.25,
    max_regions_per_side: int = 4,
    candidates_per_region: int = 2,
) -> list[torch.Tensor]:
    splits = torch.split(importance, [i // 4 for i in num_vis_per_sample])
    return [
        _build_region_pool_mask(
            imp_b,
            grid_b,
            pool_ratio=pool_ratio,
            max_regions_per_side=max_regions_per_side,
            candidates_per_region=candidates_per_region,
        )
        for imp_b, grid_b in zip(splits, image_grid_thw)
    ]


def _group_image_chunks_by_sample(
    split_sizes: list[int],
    image_token_sums: list[int] | None,
) -> list[list[int]]:
    if image_token_sums is None:
        return [[i] for i in range(len(split_sizes))]

    groups: list[list[int]] = []
    ptr = 0
    for expected in image_token_sums:
        expected = int(expected)
        cur: list[int] = []
        total = 0
        while ptr < len(split_sizes) and total < expected:
            cur.append(ptr)
            total += int(split_sizes[ptr])
            ptr += 1
        if total != expected:
            raise RuntimeError(
                "[RLTR-C] image-grid regroup failed: "
                f"expected={expected}, collected={total}, "
                f"split_sizes={split_sizes}, image_token_sums={image_token_sums}"
            )
        groups.append(cur)

    if ptr != len(split_sizes):
        raise RuntimeError(
            "[RLTR-C] unused image chunks after regroup: "
            f"ptr={ptr}, num_chunks={len(split_sizes)}, "
            f"split_sizes={split_sizes}, image_token_sums={image_token_sums}"
        )

    return groups


def _allocate_by_weights_with_capacity(
    weights: torch.Tensor,
    capacity: list[int],
    total: int,
) -> list[int]:
    total = int(total)
    if total <= 0:
        return [0 for _ in capacity]

    device = weights.device
    cap = torch.tensor(capacity, dtype=torch.long, device=device)
    if int(cap.sum().item()) <= total:
        return cap.cpu().tolist()

    w = weights.float().clamp_min(0)
    if float(w.sum().item()) <= 0:
        w = torch.ones_like(w)
    w = w / w.sum()

    raw = w * total
    out = torch.minimum(torch.floor(raw).long(), cap)
    remain = total - int(out.sum().item())
    frac = raw - torch.floor(raw)

    while remain > 0:
        valid = out < cap
        if not bool(valid.any()):
            break
        score = frac.masked_fill(~valid, -1e9)
        idx = int(torch.argmax(score).item())
        out[idx] += 1
        frac[idx] = 0.0
        remain -= 1

    return out.cpu().tolist()


def _allocate_multi_image_keep_counts_C_global_min(
    importance_splits: list[torch.Tensor],
    split_sizes: list[int],
    image_token_sums: list[int] | None,
    keep_ratio: float,
    min_image_ratio: float = 0.05,
    image_score_top_m: int = 8,
    image_score_tau: float = 1.0,
) -> list[int]:
    if image_token_sums is None:
        return [max(1, min(int(n), int(int(n) * keep_ratio))) for n in split_sizes]

    groups = _group_image_chunks_by_sample(split_sizes, image_token_sums)
    keep_counts = [0 for _ in split_sizes]

    for group in groups:
        ns = [int(split_sizes[i]) for i in group]
        n_total = int(sum(ns))
        k_total = max(1, min(n_total, int(n_total * keep_ratio)))

        mins = [max(1, min(n, int(n * float(min_image_ratio)))) for n in ns]

        if sum(mins) > k_total:
            vals = []
            for i in group:
                imp = importance_splits[i].detach().float()
                kk = min(max(1, int(image_score_top_m)), int(imp.numel()))
                vals.append(torch.topk(imp, kk).values.mean())
            scores = torch.stack(vals)
            weights = torch.softmax(scores / max(float(image_score_tau), 1e-6), dim=0)
            alloc = _allocate_by_weights_with_capacity(weights, ns, k_total)
            for idx, k in zip(group, alloc):
                keep_counts[idx] = max(1, min(int(split_sizes[idx]), int(k)))
            continue

        remain = int(k_total - sum(mins))
        extra = [0 for _ in group]
        capacity = [n - m for n, m in zip(ns, mins)]
        candidates: list[tuple[float, int]] = []

        for local_i, global_i in enumerate(group):
            imp = importance_splits[global_i].detach().float()
            m = int(mins[local_i])
            if int(imp.numel()) <= m:
                continue
            vals = torch.sort(imp, descending=True).values[m:]
            candidates.extend((float(v.item()), local_i) for v in vals)

        candidates.sort(key=lambda x: x[0], reverse=True)
        for _, local_i in candidates:
            if remain <= 0:
                break
            if extra[local_i] < capacity[local_i]:
                extra[local_i] += 1
                remain -= 1

        alloc = [m + e for m, e in zip(mins, extra)]
        for idx, k in zip(group, alloc):
            keep_counts[idx] = max(1, min(int(split_sizes[idx]), int(k)))

    return keep_counts

class PruningAdaptorBlock(nn.Module):
    """Pre-RMSNorm vision self-attention + cross-attention to full input embeddings."""

    def __init__(self, hidden_size: int, num_heads: int, rms_norm_eps: float = 1e-6):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads}).")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.hidden_size = hidden_size
        self.scale = self.head_dim**-0.5

        self.norm_vis = Qwen3VLTextRMSNorm(hidden_size, eps=rms_norm_eps)
        self.norm_full = Qwen3VLTextRMSNorm(hidden_size, eps=rms_norm_eps)
        self.norm_cross_q = Qwen3VLTextRMSNorm(hidden_size, eps=rms_norm_eps)
        self.norm_out = Qwen3VLTextRMSNorm(hidden_size, eps=rms_norm_eps)

        self.self_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.self_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.self_v = nn.Linear(hidden_size, hidden_size, bias=False)

        self.cross_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.cross_v = nn.Linear(hidden_size, hidden_size, bias=False)

    def _attn(self, q: torch.Tensor, ctx_embeds: torch.Tensor, k_proj: nn.Linear, v_proj: nn.Linear) -> torch.Tensor:
        n_q, n_ctx = q.shape[0], ctx_embeds.shape[0]
        q = q.view(n_q, self.num_heads, self.head_dim).transpose(0, 1)
        k = k_proj(ctx_embeds).view(n_ctx, self.num_heads, self.head_dim).transpose(0, 1)
        v = v_proj(ctx_embeds).view(n_ctx, self.num_heads, self.head_dim).transpose(0, 1)
        attn_scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        attn = F.softmax(attn_scores, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v)
        return out.transpose(0, 1).contiguous().view(n_q, self.hidden_size)

    def forward(self, vision_feats: torch.Tensor, full_embeds: torch.Tensor) -> torch.Tensor:
        vis = self.norm_vis(vision_feats)
        self_out = self._attn(self.self_q(vis), vis, self.self_k, self.self_v)
        if full_embeds.shape[0] > 0:
            cross_out = self._attn(
                self.norm_cross_q(self_out),
                self.norm_full(full_embeds),
                self.cross_k,
                self.cross_v,
            )
        else:
            cross_out = torch.zeros_like(self_out)
        return self.norm_out(self_out + cross_out)


class VisionTokenPruningAdaptor(nn.Module):
    """
    堆叠 BLOCK 的文本引导剪枝 adaptor。

    每个 BLOCK（视觉特征 ``I``、完整序列 embedding ``S``）::

        vis = RMSNorm(I)
        self_out = SelfAttn(vis)
        cross_out = CrossAttn(Q=RMSNorm(self_out), KV=RMSNorm(S))
        block_out = RMSNorm(self_out + cross_out)

    多个 BLOCK 之间使用残差：``h <- h + block(h, S)``。
    """

    def __init__(
        self,
        hidden_size: int,
        num_blocks: int = 2,
        num_heads: int = 4,
        bottleneck_dim: int | None = None,
    ):
        super().__init__()
        if bottleneck_dim is not None:
            warnings.warn(
                "VisionTokenPruningAdaptor.bottleneck_dim is deprecated and ignored; blocks now operate at hidden_size.",
                stacklevel=2,
            )
        self.num_blocks = num_blocks
        self.hidden_size = hidden_size
        self.num_heads = num_heads

        self.blocks = nn.ModuleList(
            [PruningAdaptorBlock(hidden_size, num_heads) for _ in range(num_blocks)]
        )

        self.out_proj = nn.Linear(hidden_size, 1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        image_token_mask: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        all_importances = []
        for b in range(inputs_embeds.shape[0]):
            vis_mask = image_token_mask[b]
            vision_embeds = inputs_embeds[b][vis_mask]
            if vision_embeds.shape[0] == 0:
                continue

            full_embeds = inputs_embeds[b]
            if attention_mask is not None:
                full_embeds = full_embeds[attention_mask[b].bool()]

            h = vision_embeds
            for block in self.blocks:
                h = h + 0.1 * block(h, full_embeds)

            importance = pruning_importance_scores(self.out_proj(h).squeeze(-1))
            all_importances.append(importance)

        return torch.cat(all_importances, dim=0)

    def compute_mask(
        self,
        importance: torch.Tensor,
        keep_ratio: float,
        num_vis_per_sample: list[int],
        training: bool = True,
        use_ste: bool = False,
        gumbel_rank_temperature: float = 1.0,
        spatial_pool_masks: list[torch.Tensor] | None = None,
        spatial_quota: float = 0.25,
        spatial_prior_alpha: float = 1.0,
        spatial_prior_bias: float = 1.0,
        image_token_sums: list[int] | None = None,
        min_image_ratio: float = 0.05,
        image_score_top_m: int = 8,
        image_score_tau: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        split_sizes = [i // 4 for i in num_vis_per_sample]
        importance_splits = list(torch.split(importance, split_sizes))
        keep_counts = _allocate_multi_image_keep_counts_C_global_min(
            importance_splits=importance_splits,
            split_sizes=split_sizes,
            image_token_sums=image_token_sums,
            keep_ratio=keep_ratio,
            min_image_ratio=min_image_ratio,
            image_score_top_m=image_score_top_m,
            image_score_tau=image_score_tau,
        )

        all_masks, all_log_probs = [], []

        for b, importance_b in enumerate(importance_splits):
            device = importance_b.device
            num_vis = importance_b.shape[0]
            k = max(1, min(num_vis, int(keep_counts[b])))
            rank_logits_b = _importance_to_rank_logits(importance_b)

            spatial_pool = (
                spatial_pool_masks[b].to(device=device).bool()
                if spatial_pool_masks is not None
                else torch.zeros(num_vis, dtype=torch.bool, device=device)
            )
            if spatial_pool.numel() != num_vis:
                raise ValueError(
                    f"spatial_pool_masks[{b}] has {spatial_pool.numel()} tokens, "
                    f"but importance split has {num_vis} tokens."
                )

            k_spatial = int(round(k * float(spatial_quota))) if spatial_pool.any() else 0
            k_spatial = max(0, min(k_spatial, int(spatial_pool.sum().item()), k))

            selected_parts = []
            log_probs = []

            prior_bias = torch.zeros(num_vis, device=device, dtype=rank_logits_b.dtype)
            if spatial_pool.any() and float(spatial_prior_alpha) > 0:
                prior_bias[spatial_pool] = float(spatial_prior_alpha) * float(spatial_prior_bias)

            def sample_from_candidates(
                candidate_idx: torch.Tensor,
                kk: int,
                extra_bias: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                if kk <= 0 or candidate_idx.numel() == 0:
                    return (
                        torch.empty(0, dtype=torch.long, device=device),
                        torch.tensor(0.0, device=device, dtype=importance_b.dtype),
                    )

                kk = min(int(kk), int(candidate_idx.numel()))
                logits = rank_logits_b[candidate_idx]
                if extra_bias is not None:
                    logits = logits + extra_bias[candidate_idx].to(logits.dtype)

                if use_ste:
                    local_pick = torch.topk(logits, kk, dim=0).indices
                    return candidate_idx[local_pick], torch.tensor(0.0, device=device, dtype=importance_b.dtype)

                if training:
                    tau = max(float(gumbel_rank_temperature), 1e-8)
                    logits_scaled = logits / tau
                    gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits).clamp(min=1e-8)))
                    local_pick = torch.topk(logits_scaled + gumbel_noise, kk, dim=0).indices
                    log_prob = self._plackett_luce_log_prob(logits_scaled, local_pick)
                    return candidate_idx[local_pick], log_prob

                local_pick = torch.topk(logits, kk, dim=0).indices
                return candidate_idx[local_pick], torch.tensor(0.0, device=device, dtype=importance_b.dtype)

            # 1. Spatial quota path: sample from spatial pool, not hard keep.
            if k_spatial > 0:
                spatial_idx = torch.nonzero(spatial_pool, as_tuple=False).flatten()
                picked_spatial, logp_spatial = sample_from_candidates(
                    spatial_idx,
                    k_spatial,
                    extra_bias=prior_bias,
                )
                selected_parts.append(picked_spatial)
                log_probs.append(logp_spatial)

            selected_so_far = (
                torch.cat(selected_parts)
                if selected_parts
                else torch.empty(0, dtype=torch.long, device=device)
            )
            selected_mask = torch.zeros(num_vis, dtype=torch.bool, device=device)
            selected_mask[selected_so_far] = True

            # 2. Remaining budget: sample from all not-yet-selected tokens.
            k_rest = k - int(selected_mask.sum().item())
            rest_idx = torch.nonzero(~selected_mask, as_tuple=False).flatten()
            picked_rest, logp_rest = sample_from_candidates(
                rest_idx,
                k_rest,
                extra_bias=prior_bias,
            )
            selected_parts.append(picked_rest)
            log_probs.append(logp_rest)

            selected = torch.cat(selected_parts) if selected_parts else selected_so_far
            selected = selected[:k]

            mask_b = torch.zeros(num_vis, dtype=torch.bool, device=device)
            mask_b[selected] = True

            all_masks.append(mask_b)
            all_log_probs.append(torch.stack(log_probs).sum())

        return torch.cat(all_masks, dim=0), torch.stack(all_log_probs)

    @staticmethod
    def _plackett_luce_log_prob(logits: torch.Tensor, selected_indices: torch.Tensor) -> torch.Tensor:
        k = selected_indices.shape[0]
        all_indices = torch.arange(logits.shape[0], device=logits.device)
        unselected = all_indices[~torch.isin(all_indices, selected_indices)]
        reordered_indices = torch.cat([selected_indices, unselected])
        sorted_logits = logits[reordered_indices]
        reverse_lse = torch.logcumsumexp(sorted_logits.flip(0), dim=0).flip(0)
        return (sorted_logits[:k] - reverse_lse[:k]).sum()


class RLTRVisionModel(_Qwen3VLVisionModel):
    """Vision tower that can return last-layer attention-received saliency (VisionZip signal)."""

    @torch.no_grad()
    def _last_layer_attn_probs(self, blk, hidden_states, cu_seqlens, position_embeddings):
        attn = blk.attn
        h = blk.norm1(hidden_states)
        seq_length = h.shape[0]
        q, k, _ = attn.qkv(h).reshape(seq_length, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        probs = []
        for q_chunk, k_chunk in zip(torch.split(q, lengths, dim=2), torch.split(k, lengths, dim=2)):
            scores = torch.matmul(q_chunk, k_chunk.transpose(2, 3)) * attn.scaling
            probs.append(F.softmax(scores, dim=-1, dtype=torch.float32))
        return probs

    def forward(self, hidden_states, grid_thw, visionzip_add_out: bool = False, **kwargs):
        if not visionzip_add_out:
            return super().forward(hidden_states, grid_thw, **kwargs)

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
            unit = self.spatial_merge_unit
            attn_mean = torch.cat([p[0].mean(dim=0).sum(dim=0) for p in last_attn_probs])
            if attn_mean.shape[0] % unit == 0:
                attn_mean = attn_mean.view(attn_mean.shape[0] // unit, unit).mean(dim=-1)

        output = BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
            deepstack_features=deepstack_feature_lists,
        )
        output.visonzip_attn_mean = attn_mean
        return output


class RLTRTextModel(_Qwen3VLTextModel):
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
        visual_pos_masks (`torch.Tensor` of shape `(batch_size, seqlen)`, *optional*):
            True at visual placeholder positions (image / video tokens in the LLM sequence).
        deepstack_visual_embeds (`list[torch.Tensor]`, *optional*):
            DeepStack features from the vision tower; one tensor per injection layer,
            each of shape `(num_visual_tokens, hidden_size)`.
        visual_mask (`torch.BoolTensor` or float STE tensor of shape `(batch_size, seqlen)`, *optional*):
            Per-position keep strength for visual tokens. Non-visual positions are ignored.
            During training, converted to an adaptive keep policy and applied on attention
            weights (STAR-style ``softmax_with_policy``).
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
                self.config, inputs_embeds, attention_mask, past_key_values, text_position_ids
            )
        else:
            attention_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=text_position_ids,
            )

        adaptive_keep_policy = None
        if needs_visual_drop:
            seq_len = int(inputs_embeds.shape[1])
            adaptive_keep_policy = self._build_adaptive_keep_policy(
                visual_mask, image_token_mask, seq_len
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer_idx, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                adaptive_keep_policy=adaptive_keep_policy,
                **kwargs,
            )

            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states = self._deepstack_process(
                    hidden_states, visual_pos_masks, deepstack_visual_embeds[layer_idx]
                )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)

    @staticmethod
    def _align_visual_masks_for_attn(vm: torch.Tensor, im: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq_vm = vm.shape[1]
        if seq_vm < seq_len:
            pad = seq_len - seq_vm
            vm_pad = 0.0 if vm.dtype != torch.bool else False
            vm = F.pad(vm, (0, pad), value=vm_pad)
            im = F.pad(im, (0, pad), value=False)
        elif seq_vm > seq_len:
            vm, im = vm[:, :seq_len], im[:, :seq_len]
        return vm, im

    @staticmethod
    def _build_adaptive_keep_policy(
        visual_mask: torch.Tensor,
        image_token_mask: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        """Map visual keep mask to per-key policy in [0, 1]; non-visual keys stay at 1."""
        vm = visual_mask
        im = image_token_mask.to(dtype=torch.bool, device=visual_mask.device)
        vm, im = RLTRTextModel._align_visual_masks_for_attn(vm, im, seq_len)

        policy_dtype = torch.float32 if vm.dtype == torch.bool else vm.dtype
        policy = torch.ones(vm.shape[0], seq_len, device=vm.device, dtype=policy_dtype)
        keep = vm.to(dtype=policy_dtype)
        return torch.where(im, keep, policy)


class RLTRQwen3VLModel(_Qwen3VLModel):
    """Qwen3-VL backbone with RLTR pruning adaptor and mask / physical-drop paths."""

    def build_inputs_embeds_for_pruning_policy(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.BoolTensor]:
        inputs_embeds = self.get_input_embeddings()(input_ids)
        with torch.no_grad():
            image_outputs: BaseModelOutputWithDeepstackFeatures = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True
            )
            image_vecs = torch.cat(image_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_vecs)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_vecs)
        return inputs_embeds, image_mask[..., 0]

    def compute_pruning_importance(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.BoolTensor]:
        """Build multimodal embeddings and run the pruning adaptor (used outside ``forward``, e.g. GRPO)."""
        inputs_embeds, image_token_bool = self.build_inputs_embeds_for_pruning_policy(
            input_ids, pixel_values, image_grid_thw
        )
        return self.pruning_adaptor(inputs_embeds, image_token_bool), image_token_bool

    def compute_pruning_adaptor_delta(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.BoolTensor]:
        """Deprecated alias for :meth:`compute_pruning_importance`."""
        return self.compute_pruning_importance(input_ids, pixel_values, image_grid_thw)

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        visionzip_add_out: bool = False,
        **kwargs,
    ):
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_output: BaseModelOutputWithDeepstackFeatures = self.visual(
            pixel_values, grid_thw=image_grid_thw, visionzip_add_out=visionzip_add_out, **kwargs
        )
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        vision_output.pooler_output = torch.split(vision_output.pooler_output, split_sizes)
        return vision_output

    def _compute_pruning_visual_mask(
        self,
        inputs_embeds: torch.Tensor,
        image_grid_thw: torch.LongTensor,
        image_token_bool: torch.BoolTensor,
        training: bool,
    ) -> torch.Tensor:
        importance = self.pruning_adaptor(inputs_embeds, image_token_bool)
        with torch.no_grad():
            finite = torch.isfinite(importance)
            finite_importance = importance[finite]
            if finite_importance.numel() > 0:
                self._rltr_last_pruning_stats = {
                    "importance_finite_ratio": float(finite.float().mean().item()),
                    "importance_min": float(finite_importance.min().item()),
                    "importance_max": float(finite_importance.max().item()),
                    "importance_mean": float(finite_importance.mean().item()),
                    "importance_std": float(finite_importance.std(unbiased=False).item()),
                }
            else:
                self._rltr_last_pruning_stats = {
                    "importance_finite_ratio": 0.0,
                    "importance_min": float("nan"),
                    "importance_max": float("nan"),
                    "importance_mean": float("nan"),
                    "importance_std": float("nan"),
                }
        num_vis_full = torch.prod(image_grid_thw, dim=1).tolist()
        use_ste = training and getattr(self, "_pruning_adaptor_sft_train", False)

        spatial_pool = _build_region_pool_masks(
            importance,
            image_grid_thw,
            num_vis_full,
            pool_ratio=float(_get_attr(self, "spatial_pool_ratio", 0.25)),
            max_regions_per_side=int(_get_attr(self, "spatial_max_regions_per_side", 4)),
            candidates_per_region=int(_get_attr(self, "spatial_candidates_per_region", 2)),
        )

        flat_mask, _ = self.pruning_adaptor.compute_mask(
            importance,
            self.keep_ratio,
            num_vis_full,
            training=training,
            use_ste=use_ste,
            spatial_pool_masks=spatial_pool,
            spatial_quota=float(_get_attr(self, "spatial_quota", 0.25)),
            spatial_prior_alpha=float(_get_attr(self, "spatial_prior_alpha", 1.0)),
            spatial_prior_bias=float(_get_attr(self, "spatial_prior_bias", 1.0)),
            image_token_sums=[int(x.item()) for x in image_token_bool.sum(dim=1)],
            min_image_ratio=float(_get_attr(self, "min_image_ratio", 0.05)),
            image_score_top_m=int(_get_attr(self, "image_score_top_m", 8)),
            image_score_tau=float(_get_attr(self, "image_score_tau", 1.0)),
        )
        device = inputs_embeds.device
        flat_mask = flat_mask.to(device=device)
        mask_dtype = flat_mask.dtype
        visual_mask_rows = torch.zeros(
            image_token_bool.shape,
            dtype=mask_dtype,
            device=device,
        )
        image_token_bool = image_token_bool.to(device=device)
<<<<<<< HEAD
        per_image_masks = list(torch.split(flat_mask, [i // 4 for i in num_vis_full]))

        img_ptr = 0
        for j in range(inputs_embeds.size(0)):
            expected_n = int(image_token_bool[j].sum().item())

            chunks = []
            total = 0
            while img_ptr < len(per_image_masks) and total < expected_n:
                chunks.append(per_image_masks[img_ptr])
                total += int(per_image_masks[img_ptr].numel())
                img_ptr += 1

            sample_mask = torch.cat(chunks, dim=0)
            visual_mask_rows[j, image_token_bool[j]] = sample_mask
=======
        # image_grid_thw is per image, while image_token_bool is per batch sample.
        # For multi-image samples such as NLVR2, regroup image-level mask chunks
        # back into sample-level masks before assignment.
        image_split_sizes = [int(i) // 4 for i in num_vis_full]
        sample_token_sizes = [int(x.item()) for x in image_token_bool.sum(dim=1)]

        if sum(image_split_sizes) != int(flat_mask.numel()):
            raise RuntimeError(
                "[RLTR multi-image mask regroup] flat_mask length mismatch: "
                f"flat_mask={int(flat_mask.numel())}, "
                f"sum(image_split_sizes)={sum(image_split_sizes)}, "
                f"image_split_sizes={image_split_sizes}, "
                f"sample_token_sizes={sample_token_sizes}, "
                f"image_grid_thw={image_grid_thw.detach().cpu().tolist() if image_grid_thw is not None else None}"
            )

        image_level_masks = list(torch.split(flat_mask, image_split_sizes))
        per_sample_masks = []
        ptr = 0

        for sample_idx, expected in enumerate(sample_token_sizes):
            cur_masks = []
            cur_total = 0

            while ptr < len(image_level_masks) and cur_total < expected:
                cur_masks.append(image_level_masks[ptr])
                cur_total += int(image_level_masks[ptr].numel())
                ptr += 1

            if cur_total != expected:
                raise RuntimeError(
                    "[RLTR multi-image mask regroup] sample length mismatch: "
                    f"sample_idx={sample_idx}, expected={expected}, collected={cur_total}, "
                    f"ptr={ptr}, image_split_sizes={image_split_sizes}, "
                    f"sample_token_sizes={sample_token_sizes}, "
                    f"image_grid_thw={image_grid_thw.detach().cpu().tolist() if image_grid_thw is not None else None}"
                )

            per_sample_masks.append(torch.cat(cur_masks, dim=0))

        if ptr != len(image_level_masks):
            raise RuntimeError(
                "[RLTR multi-image mask regroup] unused image chunks: "
                f"ptr={ptr}, num_image_chunks={len(image_level_masks)}, "
                f"image_split_sizes={image_split_sizes}, "
                f"sample_token_sizes={sample_token_sizes}, "
                f"image_grid_thw={image_grid_thw.detach().cpu().tolist() if image_grid_thw is not None else None}"
            )

        for j in range(inputs_embeds.size(0)):
            target_len = int(image_token_bool[j].sum().item())
            mask_len = int(per_sample_masks[j].numel())
            if mask_len != target_len:
                raise RuntimeError(
                    "[RLTR multi-image mask assignment] length mismatch: "
                    f"sample={j}, target_len={target_len}, mask_len={mask_len}, "
                    f"image_split_sizes={image_split_sizes}, "
                    f"sample_token_sizes={sample_token_sizes}, "
                    f"image_grid_thw={image_grid_thw.detach().cpu().tolist() if image_grid_thw is not None else None}"
                )
            visual_mask_rows[j, image_token_bool[j]] = per_sample_masks[j]
>>>>>>> 9f5c2c4 (Add NLVR2 multi-image support for full mix training)
        with torch.no_grad():
            selected = visual_mask_rows[image_token_bool].detach().float()
            stats = getattr(self, "_rltr_last_pruning_stats", {})
            if selected.numel() > 0:
                stats.update(
                    {
                        "mask_min": float(selected.min().item()),
                        "mask_max": float(selected.max().item()),
                        "mask_mean": float(selected.mean().item()),
                        "mask_std": float(selected.std(unbiased=False).item()),
                    }
                )
            self._rltr_last_pruning_stats = stats
        return visual_mask_rows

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
        disable_physical_drop = kwargs.pop("rltr_disable_physical_drop", False)
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            if input_ids is not None and input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(-1)
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_mask = None
        video_mask = None
        deepstack_image_embeds = None
        deepstack_video_embeds = None

        if pixel_values is not None:
            image_outputs: BaseModelOutputWithDeepstackFeatures = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True
            )
            image_embeds = torch.cat(image_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            deepstack_image_embeds = image_outputs.deepstack_features
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            image_token_bool = image_mask[..., 0]
            self.image_token_mask = image_token_bool

            if getattr(self, "_pruning_masks_from_trainer", False):
                pass  # visual_mask already set by GRPO trainer
            elif self.training and getattr(self, "_pruning_adaptor_sft_train", False):
                self.visual_mask = self._compute_pruning_visual_mask(
                    inputs_embeds, image_grid_thw, image_token_bool, training=True
                )
            elif not self.training:
                self.visual_mask = self._compute_pruning_visual_mask(
                    inputs_embeds, image_grid_thw, image_token_bool, training=False
                )
        else:
            cache_len = past_key_values.get_seq_length() if past_key_values is not None else 0
            if cache_len == 0:
                self.visual_mask = None
                self.image_token_mask = None

        if pixel_values_videos is not None:
            video_outputs: BaseModelOutputWithDeepstackFeatures = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True
            )
            video_embeds = torch.cat(video_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            deepstack_video_embeds = video_outputs.deepstack_features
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
            visual_pos_masks = image_mask[..., 0]
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            visual_pos_masks = video_mask[..., 0]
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
            enabled=bool(_get_attr(self, "rltr_physical_drop_inference", True)) and not disable_physical_drop,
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
            if new_len < old_len and not getattr(self, "_rltr_physical_drop_logged", False):
                print(
                    f"[RLTR-Qwen3VL] physical prefill drop: seq {old_len} -> {new_len} "
                    f"(-{old_len - new_len} visual tokens)",
                    flush=True,
                )
                self._rltr_physical_drop_logged = True
            visual_mask = None
            image_token_mask = None
            self.visual_mask = None
            self.image_token_mask = None

        if bool(_get_attr(self, "rltr_disable_deepstack", False)):
            deepstack_visual_embeds = None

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

        return Qwen3VLModelOutputWithPast(**outputs, rope_deltas=self.rope_deltas)


class RLTRQwen3VLForConditionalGeneration(_Qwen3VLForConditionalGeneration):
    config_class = RLTRQwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = RLTRQwen3VLModel
        self.model.visual.__class__ = RLTRVisionModel
        self.model.language_model.__class__ = RLTRTextModel
        _patch_rltr_text_decoder_layers(self.model.language_model)

        if not hasattr(self.model, "pruning_adaptor"):
            self.model.pruning_adaptor = VisionTokenPruningAdaptor(
                hidden_size=config.text_config.hidden_size,
                num_blocks=int(_get_attr(config, "pruning_adaptor_num_blocks", 2)),
                num_heads=4,
                bottleneck_dim=256,
            )

        self.model.keep_ratio = float(_get_attr(config, "vision_token_keep_ratio", DEFAULT_KEEP_RATIO))
        self.model._pruning_masks_from_trainer = False
        self.model._pruning_adaptor_sft_train = False
        self.model.visual_mask = None
        self.model.image_token_mask = None
        self.model.spatial_pool_ratio = float(_get_attr(config, "spatial_pool_ratio", 0.25))
        self.model.spatial_quota = float(_get_attr(config, "spatial_quota", 0.25))
        self.model.spatial_prior_alpha = float(_get_attr(config, "spatial_prior_alpha", 1.0))
        self.model.spatial_prior_bias = float(_get_attr(config, "spatial_prior_bias", 1.0))
        self.model.spatial_max_regions_per_side = int(_get_attr(config, "spatial_max_regions_per_side", 4))
        self.model.spatial_candidates_per_region = int(_get_attr(config, "spatial_candidates_per_region", 2))
        self.model.min_image_ratio = float(_get_attr(config, "min_image_ratio", 0.05))
        self.model.image_score_top_m = int(_get_attr(config, "image_score_top_m", 8))
        self.model.image_score_tau = float(_get_attr(config, "image_score_tau", 1.0))
        self.model.rltr_physical_drop_inference = bool(
            _get_attr(config, "rltr_physical_drop_inference", True)
        )
        self.model.rltr_disable_deepstack = bool(_get_attr(config, "rltr_disable_deepstack", False))


__all__ = [
    "RLTRQwen3VLForConditionalGeneration",
    "RLTRQwen3VLModel",
    "PruningAdaptorBlock",
    "VisionTokenPruningAdaptor",
]
