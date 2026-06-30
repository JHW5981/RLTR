"""Faithful CDPruner baseline for HuggingFace LLaVA.

Conditional DPP visual-token pruning after mm_projector, driven by the user question
(texts) via CLIP text/vision projection relevance and projected-feature diversity.
Prunes before the LLM and physically shortens the input sequence (original CDPruner path).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn

from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast

from transformers.models.clip.modeling_clip import CLIPVisionModel as _CLIPVisionModel
from transformers.models.llava.configuration_llava import LlavaConfig
from transformers.models.llava.modeling_llava import (
    LlavaForConditionalGeneration as _LlavaForConditionalGeneration,
    LlavaModel as _LlavaModel,
    LlavaModelOutputWithPast,
)

DEFAULT_VISUAL_TOKEN_NUM = 576
DEFAULT_NUM_PATCHES = 576
DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14-336"

CLIP_MODEL_BY_LLAVA = {
    "llava-hf/llava-1.5-7b-hf": "openai/clip-vit-large-patch14-336",
    "llava-hf/llava-1.5-13b-hf": "openai/clip-vit-large-patch14-336",
}


def _hub_cache_dirs() -> list[Path]:
    dirs: list[Path] = []
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(key)
        if val:
            dirs.append(Path(val))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        dirs.append(Path(hf_home) / "hub")
    dirs.extend(
        [
            Path("/mnt/inaisfs/home/hbysci/sci_9/.cache/huggingface/hub"),
            Path("/mnt/inaisfs/home/hbysci/sci_9/hf_cache/hub"),
        ]
    )
    seen = set()
    unique: list[Path] = []
    for d in dirs:
        resolved = str(d.resolve())
        if resolved not in seen:
            seen.add(resolved)
            unique.append(d)
    return unique


def _is_complete_clip_snapshot(path: Path) -> bool:
    return (path / "vocab.json").is_file() or (path / "tokenizer.json").is_file()


def _resolve_local_clip_snapshot(repo_id: str) -> Optional[str]:
    repo_folder = "models--" + repo_id.replace("/", "--")
    for cache_dir in _hub_cache_dirs():
        snap_dir = cache_dir / repo_folder / "snapshots"
        if not snap_dir.is_dir():
            continue
        snaps = sorted([p for p in snap_dir.iterdir() if p.is_dir()])
        for snap in reversed(snaps):
            if _is_complete_clip_snapshot(snap):
                return str(snap)
    return None


def _resolve_clip_model_name(config, pretrained_name: Optional[str] = None) -> str:
    explicit = _get_attr(config, "cdpruner_clip_model", None)
    if explicit:
        explicit = str(explicit)
        local = _resolve_local_clip_snapshot(explicit)
        return local or explicit

    vision_name = getattr(getattr(config, "vision_config", None), "_name_or_path", None)
    if vision_name:
        local = _resolve_local_clip_snapshot(str(vision_name))
        return local or str(vision_name)

    llava_name = pretrained_name or getattr(config, "_name_or_path", None)
    if llava_name and llava_name in CLIP_MODEL_BY_LLAVA:
        repo_id = CLIP_MODEL_BY_LLAVA[llava_name]
        local = _resolve_local_clip_snapshot(repo_id)
        return local or repo_id

    vision_cfg = getattr(config, "vision_config", None)
    if vision_cfg is not None:
        if getattr(vision_cfg, "hidden_size", None) == 1024 and getattr(vision_cfg, "image_size", None) == 336:
            local = _resolve_local_clip_snapshot(DEFAULT_CLIP_MODEL)
            return local or DEFAULT_CLIP_MODEL

    local = _resolve_local_clip_snapshot(DEFAULT_CLIP_MODEL)
    return local or DEFAULT_CLIP_MODEL

def _get_attr(obj, name: str, default):
    val = getattr(obj, name, None)
    if val is None:
        val = getattr(getattr(obj, "config", None), name, None)
    if val is None:
        return default
    return val


def _image_token_id(config) -> int:
    """HF LLaVA uses ``image_token_index``; newer configs also alias ``image_token_id``."""
    token_id = getattr(config, "image_token_index", None)
    if token_id is None:
        token_id = getattr(config, "image_token_id", None)
    if token_id is None:
        raise AttributeError("LlavaConfig missing image_token_index/image_token_id")
    return int(token_id)


@torch.no_grad()
def _conditional_dpp_select(
    image_features: torch.Tensor,
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    visual_token_num: int,
) -> torch.Tensor:
    """Fast MAP inference of conditional DPP (faithful CDPruner kernel)."""
    B, N, _ = image_features.shape
    device = image_features.device
    T = min(int(visual_token_num), N)

    image_normalized = image_features / image_features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    image_normalized = image_normalized.float()
    similarity = torch.matmul(image_normalized, image_normalized.transpose(1, 2))

    image_embeds_norm = image_embeds / image_embeds.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    text_embeds_norm = text_embeds / text_embeds.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    relevance = torch.matmul(image_embeds_norm, text_embeds_norm.t())
    relevance = (-relevance).mean(dim=-1)
    relevance = (relevance - relevance.min(dim=-1, keepdim=True).values + 1e-6) / (
        relevance.max(dim=-1, keepdim=True).values - relevance.min(dim=-1, keepdim=True).values + 1e-6
    )

    kernel = relevance.unsqueeze(2) * similarity * relevance.unsqueeze(1)

    cis = torch.zeros((T, B, N), device=device)
    di2s = torch.diagonal(kernel, dim1=1, dim2=2).clone()
    select_idx = torch.empty((T, B), dtype=torch.long, device=device)
    for i in range(T):
        j = torch.argmax(di2s, dim=-1)
        select_idx[i] = j

        if i > 0:
            prev_cis = cis[:i, torch.arange(B), j]
            eis = (kernel[torch.arange(B), j] - torch.einsum("tb,tbn->bn", prev_cis, cis[:i])) / (
                torch.sqrt(di2s[torch.arange(B), j]).unsqueeze(-1).clamp_min(1e-6)
            )
        else:
            eis = kernel[torch.arange(B), j] / torch.sqrt(di2s[torch.arange(B), j]).unsqueeze(-1).clamp_min(1e-6)
        cis[i, :, :] = eis
        di2s -= torch.square(eis)
        di2s[torch.arange(B), j] = -float("inf")

    select_idx = torch.sort(select_idx.t()).values
    index_masks = torch.zeros(B, N, dtype=torch.bool, device=device)
    index_masks.scatter_(1, select_idx, True)
    return index_masks


def _insert_pruned_image_features(
    inputs_embeds: torch.Tensor,
    image_token_bool: torch.Tensor,
    image_features: torch.Tensor,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Insert fewer CDPruner features than placeholders and drop unused image slots."""
    device = inputs_embeds.device
    vis_indices = torch.nonzero(image_token_bool[0], as_tuple=False).flatten()
    n_placeholder = int(vis_indices.numel())
    n_kept = int(image_features.shape[0])
    if n_kept > n_placeholder:
        raise ValueError(
            f"CDPruner kept {n_kept} tokens but sequence has {n_placeholder} image placeholders."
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


def _clip_encoder_layer_forward(layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    layer_outputs = layer(hidden_states, attention_mask=None)
    return layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs


class CDPrunerCLIPVisionModel(_CLIPVisionModel):
    """CLIP vision tower with optional text tower for CDPruner relevance."""

    def _extract_patch_hidden_states(
        self,
        pixel_values: torch.Tensor,
        vision_feature_layer: int,
        vision_feature_select_strategy: str,
    ) -> torch.Tensor:
        """Manual CLIP encoder forward (transformers 5.x no longer returns hidden_states on vision forward)."""
        hidden_states = self.embeddings(pixel_values)
        hidden_states = self.pre_layrnorm(hidden_states)
        all_hidden_states = [hidden_states]
        for layer in self.encoder.layers:
            hidden_states = _clip_encoder_layer_forward(layer, hidden_states)
            all_hidden_states.append(hidden_states)

        selected = all_hidden_states[vision_feature_layer]
        if vision_feature_select_strategy == "default":
            selected = selected[:, 1:]
        return selected.to(dtype=self.dtype)

    def load_text_tower(self, model_name: Optional[str] = None):
        if getattr(self, "_cdpruner_text_loaded", False):
            return

        from transformers import CLIPModel, CLIPTokenizerFast

        name = model_name or getattr(self.config, "_name_or_path", None)
        if name is None:
            raise ValueError("Cannot resolve CLIP model name for CDPruner text tower.")

        clip_model = CLIPModel.from_pretrained(
            name,
            torch_dtype=self.dtype,
            local_files_only=True,
        )
        clip_model.to(device=self.device)
        clip_model.eval()

        self.clip_model = clip_model
        self.visual_projection = clip_model.visual_projection
        self.text_tower = clip_model.text_model
        self.text_projection = clip_model.text_projection
        self.text_tokenizer = CLIPTokenizerFast.from_pretrained(name, local_files_only=True)
        self.max_position_embeddings = self.text_tower.config.max_position_embeddings
        self._cdpruner_text_loaded = True

    @torch.no_grad()
    def encode_for_cdpruner(
        self,
        pixel_values: torch.FloatTensor,
        texts: str,
        vision_feature_layer: int,
        vision_feature_select_strategy: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not getattr(self, "_cdpruner_text_loaded", False):
            raise RuntimeError("CDPruner text tower not loaded. Call load_text_tower() first.")
        if texts is None:
            raise ValueError("texts is required for CDPruner encoding.")

        patch_features = self._extract_patch_hidden_states(
            pixel_values, vision_feature_layer, vision_feature_select_strategy
        )

        text_inputs = self.text_tokenizer(text=texts, return_tensors="pt")
        text_segment = (text_inputs.input_ids.shape[1] - 1) // self.max_position_embeddings + 1
        text_padding = self.max_position_embeddings * text_segment - text_inputs.input_ids.shape[1]
        text_inputs = {
            k: torch.cat([v, v.new_zeros((v.shape[0], text_padding))], dim=1)
            .reshape(-1, self.max_position_embeddings)
            .to(device=self.device)
            for k, v in text_inputs.items()
        }
        text_out = self.clip_model.get_text_features(**text_inputs)
        text_embeds = text_out.pooler_output if hasattr(text_out, "pooler_output") else text_out

        ln_dtype = self.post_layernorm.weight.dtype
        image_embeds = self.post_layernorm(patch_features.to(dtype=ln_dtype))
        proj_dtype = self.visual_projection.weight.dtype
        image_embeds = self.visual_projection(image_embeds.to(dtype=proj_dtype)).to(patch_features.dtype)
        return patch_features, image_embeds, text_embeds


class LlavaCDPrunerModel(_LlavaModel):
    """`LlavaModel` with faithful CDPruner pruning after mm_projector."""

    @torch.no_grad()
    def get_image_features_cdpruner(
        self,
        pixel_values: torch.FloatTensor,
        texts: str,
        visual_token_num: int,
        vision_feature_layer: int | list[int] | None = None,
        vision_feature_select_strategy: str | None = None,
        **kwargs,
    ) -> list[torch.Tensor]:
        vision_feature_layer = (
            vision_feature_layer if vision_feature_layer is not None else self.config.vision_feature_layer
        )
        vision_feature_select_strategy = (
            vision_feature_select_strategy
            if vision_feature_select_strategy is not None
            else self.config.vision_feature_select_strategy
        )
        if isinstance(vision_feature_layer, list):
            raise ValueError("CDPruner LLaVA baseline supports a single vision_feature_layer only.")

        if pixel_values.ndim == 5:
            pixel_values = pixel_values.squeeze(0)

        outputs: list[torch.Tensor] = []
        for b in range(pixel_values.shape[0]):
            pv = pixel_values[b : b + 1]
            patch_features, image_embeds, text_embeds = self.vision_tower.encode_for_cdpruner(
                pv,
                texts=texts,
                vision_feature_layer=int(vision_feature_layer),
                vision_feature_select_strategy=vision_feature_select_strategy,
            )
            projected = self.multi_modal_projector(patch_features)
            index_masks = _conditional_dpp_select(projected, image_embeds, text_embeds, visual_token_num)
            pruned = projected[b, index_masks[b]]
            outputs.append(pruned)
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
        texts: Optional[str] = None,
        **kwargs,
    ) -> Union[tuple, LlavaModelOutputWithPast]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if texts is None:
            texts = getattr(self, "_cdpruner_texts", None)

        image_hidden_states = None
        old_seq_len = int(inputs_embeds.shape[1])
        is_prefill = input_ids is None or int(input_ids.shape[1]) > 1

        if pixel_values is not None and texts is not None and is_prefill:
            visual_token_num = _get_attr(self, "cdpruner_visual_token_num", DEFAULT_VISUAL_TOKEN_NUM)
            image_feature_list = self.get_image_features_cdpruner(
                pixel_values=pixel_values,
                texts=texts,
                visual_token_num=visual_token_num,
                vision_feature_layer=vision_feature_layer,
                vision_feature_select_strategy=vision_feature_select_strategy,
            )
            image_features = torch.cat(image_feature_list, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_hidden_states = image_features

            image_token_bool = (input_ids == _image_token_id(self.config)) if input_ids is not None else None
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
                cache_position = kwargs.get("cache_position")
                if cache_position is not None and int(cache_position.shape[-1]) == int(seq_keep.shape[0]):
                    kwargs["cache_position"] = cache_position[seq_keep]

            if not getattr(self, "_cdpruner_debug_printed", False):
                new_seq = int(inputs_embeds.shape[1])
                n_vis_in = int(image_token_bool.sum().item())
                n_vis_kept = int(image_features.shape[0])
                print(
                    f"[CDPruner-LLaVA] DPP prune: image_tokens {n_vis_in} -> {n_vis_kept}, "
                    f"seq {old_seq_len} -> {new_seq}",
                    flush=True,
                )
                self._cdpruner_debug_printed = True

            pixel_values = None
        elif pixel_values is not None and is_prefill:
            image_features = self.get_image_features(
                pixel_values=pixel_values,
                vision_feature_layer=vision_feature_layer,
                vision_feature_select_strategy=vision_feature_select_strategy,
                image_sizes=image_sizes,
            )
            image_features = torch.cat(image_features, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_hidden_states = image_features
            special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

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
    """Drop-in `LlavaForConditionalGeneration` with faithful CDPruner visual-token pruning."""

    config_class = LlavaConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.__class__ = LlavaCDPrunerModel
        self.model.vision_tower.__class__ = CDPrunerCLIPVisionModel

        visual_token_num = _get_attr(config, "cdpruner_visual_token_num", DEFAULT_VISUAL_TOKEN_NUM)
        self.set_cdpruner_params(visual_token_num=visual_token_num)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        config = kwargs.get("config")
        if config is None:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(
                pretrained_model_name_or_path,
                cache_dir=kwargs.get("cache_dir"),
                revision=kwargs.get("revision"),
                trust_remote_code=kwargs.get("trust_remote_code", False),
            )
            kwargs["config"] = config

        clip_name = _resolve_clip_model_name(config, str(pretrained_model_name_or_path))
        config.cdpruner_clip_model = clip_name
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        clip_name = _resolve_clip_model_name(model.config, str(pretrained_model_name_or_path))
        model.model.vision_tower.load_text_tower(model_name=clip_name)
        return model

    def get_visual_token_num(self) -> int:
        return int(_get_attr(self.model, "cdpruner_visual_token_num", DEFAULT_VISUAL_TOKEN_NUM))

    def set_cdpruner_params(
        self,
        visual_token_num: Optional[int] = None,
        clip_model: Optional[str] = None,
    ):
        if visual_token_num is not None:
            visual_token_num = int(visual_token_num)
            self.model.cdpruner_visual_token_num = visual_token_num
            self.config.cdpruner_visual_token_num = visual_token_num
        if clip_model is not None:
            self.config.cdpruner_clip_model = str(clip_model)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        vision_feature_layer: Optional[Union[int, list[int]]] = None,
        vision_feature_select_strategy: Optional[str] = None,
        labels: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        texts: Optional[str] = None,
        **kwargs,
    ) -> Union[tuple, CausalLMOutputWithPast]:
        if texts is not None:
            self.model._cdpruner_texts = texts
        try:
            return super().forward(
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                vision_feature_layer=vision_feature_layer,
                vision_feature_select_strategy=vision_feature_select_strategy,
                labels=labels,
                cache_position=cache_position,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        finally:
            if texts is not None and hasattr(self.model, "_cdpruner_texts"):
                del self.model._cdpruner_texts

    def generate(self, *args, texts=None, **kwargs):
        """Stash question text for CDPruner DPP without overriding LLaVA prepare_inputs."""
        if texts is not None:
            self.model._cdpruner_texts = texts
        try:
            return super().generate(*args, **kwargs)
        finally:
            if hasattr(self.model, "_cdpruner_texts"):
                del self.model._cdpruner_texts


__all__ = ["LlavaForConditionalGeneration"]
