import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm
from transformers import AutoTokenizer

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.imports import optional_import

from src.models.rltrqwen3_vl.processing_rltrqwen3_vl import RLTRQwen3VLProcessor
from src.models.rltrqwen3_vl.modeling_rltrqwen3_vl import RLTRQwen3VLForConditionalGeneration


process_vision_info, _has_qwen_vl = optional_import("qwen_vl_utils", "process_vision_info")
if not _has_qwen_vl:
    eval_logger.warning("Failed to import qwen_vl_utils; Please install it via `pip install qwen-vl-utils`")


def _rltr_flatten_visuals(x):
    """Flatten nested lmms visual containers and keep PIL images only."""
    if x is None:
        return []
    if isinstance(x, Image.Image):
        return [x]
    if isinstance(x, dict):
        out = []
        for key in ("image", "images", "visual", "visuals"):
            if key in x:
                out.extend(_rltr_flatten_visuals(x[key]))
        return out
    if isinstance(x, (list, tuple)):
        out = []
        for y in x:
            out.extend(_rltr_flatten_visuals(y))
        return out
    return []


def _rltr_norm(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    xmin = float(np.nanmin(x))
    xmax = float(np.nanmax(x))
    if abs(xmax - xmin) < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return (x - xmin) / (xmax - xmin + 1e-6)


def _rltr_to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _rltr_vec_to_map(vec, image_grid_thw, merge_size=2):
    """
    Convert flattened merged visual-token vector to a 2D map.

    For Qwen3-VL single-image inputs:
        raw grid = T * H * W
        merged token grid = T * (H / merge_size) by (W / merge_size)
    """
    vec = np.asarray(vec).reshape(-1)

    if torch.is_tensor(image_grid_thw):
        grid = image_grid_thw.detach().cpu().numpy()
    else:
        grid = np.asarray(image_grid_thw)

    if grid.ndim == 2:
        t, h, w = grid[0].tolist()
    else:
        t, h, w = grid.tolist()

    t, h, w = int(t), int(h), int(w)
    gh = t * max(1, h // merge_size)
    gw = max(1, w // merge_size)

    if gh * gw == len(vec):
        return vec.reshape(gh, gw)

    # Fallback for square-ish grids.
    side = int(np.sqrt(len(vec)))
    if side * side == len(vec):
        return vec.reshape(side, side)

    raise RuntimeError(
        f"Cannot reshape pruning vector len={len(vec)} with image_grid_thw={grid.tolist()} and merge_size={merge_size}"
    )


def _rltr_overlay(img, token_map, alpha=0.50):
    token_map = _rltr_norm(token_map)
    small = np.asarray(img.resize((token_map.shape[1], token_map.shape[0]))).astype(np.float32) / 255.0
    heat = plt.cm.jet(token_map)[..., :3]
    out = (1.0 - alpha) * small + alpha * heat
    return Image.fromarray(np.uint8(np.clip(out * 255, 0, 255))).resize(img.size)


def _rltr_get_inner_model(model):
    """Return RLTRQwen3VLModel from wrappers/DDP/ForConditionalGeneration."""
    if hasattr(model, "module"):
        model = model.module
    return getattr(model, "model", model)


def _rltr_enable_pruning_debug(model):
    inner = _rltr_get_inner_model(model)
    inner.debug_pruning = True
    if hasattr(inner, "config"):
        inner.config.debug_pruning = True
    inner._pruning_masks_from_trainer = False
    return inner


def _rltr_save_pruning_vis(model, visuals, context, pred, out_dir, idx):
    """
    Save one MME pruning visualization panel from the model's latest _debug_pruning_cache.
    Intended for batch_size=1. Returns True iff a PNG is actually written.
    """
    inner = _rltr_get_inner_model(model)
    cache = getattr(inner, "_debug_pruning_cache", None)
    if cache is None:
        eval_logger.warning(
            f"[RLTR_VIS] cache is None; model_type={type(model)}, inner_type={type(inner)}, "
            f"has_model_attr={hasattr(model, 'model')}, "
            f"inner_debug={getattr(inner, 'debug_pruning', None)}, "
            f"config_debug={getattr(getattr(inner, 'config', None), 'debug_pruning', None)}"
        )
        return False

    required_keys = ["image_grid_thw", "flat_mask", "final_score", "visionzip_logits", "adaptor_delta"]
    missing = [k for k in required_keys if k not in cache]
    if missing:
        eval_logger.warning(f"[RLTR_VIS] pruning cache missing keys={missing}; available_keys={list(cache.keys())}")
        return False

    pil_list = _rltr_flatten_visuals(visuals)
    if len(pil_list) == 0:
        eval_logger.warning(
            f"[RLTR_VIS] no PIL image found; visuals_type={type(visuals)}, "
            f"visuals_preview={str(visuals)[:300]}"
        )
        return False

    img = pil_list[0].convert("RGB")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = cache["image_grid_thw"]
    keep_vec = _rltr_to_numpy(cache["flat_mask"])
    score_vec = _rltr_to_numpy(cache["final_score"])
    vzip_vec = _rltr_to_numpy(cache["visionzip_logits"])
    delta_vec = _rltr_to_numpy(cache["adaptor_delta"])

    keep_map = _rltr_vec_to_map(keep_vec, grid)
    score_map = _rltr_vec_to_map(score_vec, grid)
    vzip_map = _rltr_vec_to_map(vzip_vec, grid)
    delta_map = _rltr_vec_to_map(delta_vec, grid)

    fig, axes = plt.subplots(1, 5, figsize=(25, 5))

    axes[0].imshow(img)
    axes[0].set_title("MME image")
    axes[0].axis("off")

    axes[1].imshow(_rltr_overlay(img, keep_map))
    axes[1].set_title(f"kept tokens {int(keep_map.sum())}/{keep_map.size}")
    axes[1].axis("off")

    axes[2].imshow(_rltr_overlay(img, score_map))
    axes[2].set_title("final score")
    axes[2].axis("off")

    axes[3].imshow(_rltr_norm(vzip_map), cmap="viridis")
    axes[3].set_title("VisionZip logits")
    axes[3].axis("off")

    axes[4].imshow(_rltr_norm(delta_map), cmap="coolwarm")
    axes[4].set_title("adaptor delta")
    axes[4].axis("off")

    context = str(context).replace("\n", " ")[:180]
    pred = str(pred).replace("\n", " ")[:100]
    fig.suptitle(f"Q: {context}\nPred: {pred}", fontsize=11)
    plt.tight_layout()

    out_path = out_dir / f"mme_{idx:06d}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    eval_logger.info(f"[RLTR_VIS] saved {out_path}")
    return True



def _resolve_model_class(pretrained: str, is_moe: bool):
    model_cls = RLTRQwen3VLForConditionalGeneration
    dtype_key = "dtype"
    return model_cls, dtype_key

# 根据pretrain的名字解析ratio然后指定
def _resolve_ratio(pretrained: str) -> Optional[float]:
    name_list = pretrained.split("_")
    ratio_str = name_list[-1]
    if ratio_str.startswith("ratio"):
        ratio = float(ratio_str.lstrip("ratio"))
    else:
        ratio = 0.2
        print(f"Warning: Could not parse keep ratio from pretrained name '{pretrained}', defaulting to {ratio}")
    return ratio

@register_model("rltrqwen3_vl")
class RLTRQwen3_VL(lmms):
    DEFAULT_GEN_KWARGS = {
        "max_new_tokens": 128,
        "temperature": 0.0,
        "top_p": None,
        "num_beams": 1,
    }

    def __init__(
        self,
        pretrained: str = "/home/jihuawei/storage/workspace/RLTR/data/RLTR_Qwen3VL_2B-GRPO_lr1e-4_ep5_ratio0.2",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache=True,
        attn_implementation: Optional[str] = None,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1605632,
        total_pixels: Optional[int] = None,
        max_num_frames: int = 32,
        fps: Optional[float] = None,
        system_prompt: Optional[str] = "You are a helpful assistant.",
        interleave_visuals: Optional[bool] = False,
        enable_thinking: Optional[bool] = None,
        reasoning_prompt: Optional[str] = None,
        ratio: Optional[float] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        valid_attn_implementations = [None, "flash_attention_2", "sdpa", "eager"]
        if attn_implementation not in valid_attn_implementations:
            raise ValueError(f"attn_implementation must be one of {valid_attn_implementations}, got {attn_implementation}")

        accelerator = Accelerator()
        self.accelerator = accelerator
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        else:
            self._device = torch.device(device)
            self.device_map = device_map if device_map else device

        # Auto-detect model variant and load the appropriate HF class
        is_moe = bool(re.search(r"A\d+B", pretrained))
        model_cls, dtype_key = _resolve_model_class(pretrained, is_moe)

        model_kwargs = {
            dtype_key: "bfloat16",
            "device_map": self.device_map,
        }
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        self._model = model_cls.from_pretrained(pretrained, **model_kwargs).eval()
        ratio = _resolve_ratio(pretrained) if ratio is None else ratio
        self._model.model.keep_ratio = ratio

        # Optional MME pruning visualization. Enabled by environment variables:
        #   export RLTR_VIS_DIR=/path/to/save/pngs
        #   export RLTR_VIS_LIMIT=64
        self._rltr_vis_dir = os.environ.get("RLTR_VIS_DIR", "")
        self._rltr_vis_limit = int(os.environ.get("RLTR_VIS_LIMIT", "0"))
        self._rltr_vis_count = 0
        if self._rltr_vis_dir and self._rltr_vis_limit > 0:
            _inner = _rltr_enable_pruning_debug(self._model)
            eval_logger.info(
                f"[RLTR_VIS] enabled: dir={self._rltr_vis_dir}, limit={self._rltr_vis_limit}, "
                f"inner_type={type(_inner)}, keep_ratio={getattr(_inner, 'keep_ratio', None)}"
            )
            if int(batch_size) != 1:
                eval_logger.warning(f"[RLTR_VIS] visualization is designed for batch_size=1; current batch_size={batch_size}")

        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.total_pixels = total_pixels
        self.max_num_frames = max_num_frames
        self.fps = fps
        self.enable_thinking = enable_thinking

        if reasoning_prompt:
            self.reasoning_prompt = reasoning_prompt.replace("\\n", "\n")
        else:
            self.reasoning_prompt = None

        self.processor = RLTRQwen3VLProcessor.from_pretrained(pretrained, max_pixels=max_pixels, min_pixels=min_pixels)
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained)
        self.system_prompt = system_prompt
        self.interleave_visuals = interleave_visuals

        self._config = self.model.config
        self._max_length = 2048
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

        # Re-enable after accelerator wrapping, so self.model points to the same debug-enabled inner module.
        if self._rltr_vis_dir and self._rltr_vis_limit > 0:
            _inner = _rltr_enable_pruning_debug(self.model)
            eval_logger.info(
                f"[RLTR_VIS] debug flags after prepare: inner_debug={getattr(_inner, 'debug_pruning', None)}, "
                f"config_debug={getattr(getattr(_inner, 'config', None), 'debug_pruning', None)}, "
                f"trainer_masks={getattr(_inner, '_pruning_masks_from_trainer', None)}"
            )

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for RLTRQwen3 VL models")

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def _build_video_kwargs(self):
        """Build video processing kwargs based on model configuration."""
        video_kwargs = {"min_pixels": self.min_pixels}

        if self.fps is not None:
            video_kwargs["fps"] = self.fps
            video_kwargs["max_frames"] = self.max_num_frames
        elif self.total_pixels is not None:
            video_kwargs["max_frames"] = self.max_num_frames
        else:
            video_kwargs["nframes"] = self.max_num_frames

        if self.total_pixels is not None:
            video_kwargs["total_pixels"] = self.total_pixels
        else:
            video_kwargs["max_pixels"] = self.max_pixels

        return video_kwargs

    def _apply_chat_template(self, batched_messages, **kwargs):
        """Apply chat template with optional enable_thinking support."""
        template_kwargs = {}
        if self.enable_thinking is not None:
            template_kwargs["enable_thinking"] = self.enable_thinking
        template_kwargs.update(kwargs)
        return self.processor.apply_chat_template(batched_messages, tokenize=False, add_generation_prompt=True, **template_kwargs)

    def _build_generate_kwargs(self, gen_kwargs):
        """Build model.generate() kwargs from user gen_kwargs merged with defaults."""
        current = {**self.DEFAULT_GEN_KWARGS, **gen_kwargs}
        pad_token_id = self.tokenizer.pad_token_id

        if current.get("temperature", 0) > 0:
            current["do_sample"] = True
        else:
            current["do_sample"] = False
            current["temperature"] = None
            current["top_p"] = None
            current.pop("top_k", None)

        generate_kwargs = {
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": pad_token_id,
            "max_new_tokens": current["max_new_tokens"],
            "use_cache": self.use_cache,
            "do_sample": current["do_sample"],
        }
        for key in ("temperature", "top_p", "top_k", "num_beams"):
            val = current.get(key)
            if val is not None:
                generate_kwargs[key] = val

        return generate_kwargs

    def _strip_thinking(self, answer):
        """Strip <think>...</think> content from model output if enable_thinking is set."""
        if self.enable_thinking:
            _, _, remaining = answer.partition("</think>")
            return remaining.strip()
        return answer

    def _preprocess_chunk(self, chunk):
        """Preprocess a batch chunk on CPU: message building, video decoding, tokenization.

        Returns (inputs, contexts, gen_kwargs, until, visual_list) with inputs still on CPU.
        """
        contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
        visual_list = [doc_to_visual[0](self.task_dict[t][s][i]) for t, s, i in zip(task, split, doc_id)]
        gen_kwargs = all_gen_kwargs[0]

        until = gen_kwargs.get("until", [self.tokenizer.decode(self.eot_token_id)])
        if isinstance(until, str):
            until = [until]
        elif not isinstance(until, list):
            raise ValueError(f"Expected `gen_kwargs['until']` to be of type Union[str, list], but got {type(until)}")
        until = [item for item in until if item != "\n\n"]

        if isinstance(contexts, tuple):
            contexts = list(contexts)

        for i in range(len(contexts)):
            if "<image>" in contexts[i]:
                contexts[i] = contexts[i].replace("<image>", "")

        video_kwargs = self._build_video_kwargs()

        batched_messages = []
        for i, context in enumerate(contexts):
            if "<image>" in context:
                context = context.replace("<image>", "")

            message = [{"role": "system", "content": self.system_prompt}]

            if self.reasoning_prompt:
                context = context.strip() + self.reasoning_prompt
                contexts[i] = context

            processed_visuals = []
            if visual_list[i] is not None:
                for visual in visual_list[i]:
                    if isinstance(visual, str) and visual.endswith((".mp4", ".avi", ".mov")):
                        processed_visuals.append(
                            {
                                "type": "video",
                                "video": visual,
                                **video_kwargs,
                            }
                        )
                    elif isinstance(visual, Image.Image):
                        processed_visuals.append(
                            {
                                "type": "image",
                                "image": visual,
                                "max_pixels": self.max_pixels,
                                "min_pixels": self.min_pixels,
                            }
                        )

            if self.interleave_visuals is False:
                message.append(
                    {
                        "role": "user",
                        "content": processed_visuals + [{"type": "text", "text": context}],
                    }
                )
            else:
                image_placeholders = re.findall(r"<image \d+>", context)
                content_parts = []
                text_parts = re.split(r"<image \d+>", context)
                if text_parts[0]:
                    content_parts.append({"type": "text", "text": text_parts[0]})

                for placeholder_idx, placeholder in enumerate(image_placeholders):
                    img_idx = int(re.search(r"<image (\d+)>", placeholder).group(1)) - 1
                    image_idx = min(img_idx, len(processed_visuals) - 1) if processed_visuals else 0
                    if processed_visuals and image_idx < len(processed_visuals):
                        content_parts.append(processed_visuals[image_idx])
                    if placeholder_idx + 1 < len(text_parts) and text_parts[placeholder_idx + 1]:
                        content_parts.append({"type": "text", "text": text_parts[placeholder_idx + 1]})

                message.append(
                    {
                        "role": "user",
                        "content": content_parts,
                    }
                )

            batched_messages.append(message)

        texts = self._apply_chat_template(batched_messages)
        image_inputs, video_inputs, processed_video_kwargs = process_vision_info(
            batched_messages,
            return_video_kwargs=True,
            image_patch_size=16,
            return_video_metadata=True,
        )
        video_metadata_list = None
        if video_inputs is not None:
            video_inputs, video_metadata_list = map(list, zip(*video_inputs))

        if self.batch_size > 1:
            inputs = self.processor(
                text=texts,
                images=image_inputs,
                videos=video_inputs,
                video_metadata=video_metadata_list,
                **processed_video_kwargs,
                do_resize=False,
                padding=True,
                padding_side="left",
                return_tensors="pt",
            )
        else:
            inputs = self.processor(
                text=texts,
                images=image_inputs,
                videos=video_inputs,
                video_metadata=video_metadata_list,
                **processed_video_kwargs,
                do_resize=False,
                return_tensors="pt",
            )

        return inputs, contexts, gen_kwargs, until, visual_list

    def generate_until(self, requests: List[Instance]) -> List[str]:
        raise RuntimeError("[RLTR_DEBUG] patched RLTRQwen3_VL.generate_until is called")
        print("[RLTR_VIS_PRINT] ENTER generate_until", flush=True)
        if getattr(self, "_rltr_vis_dir", ""):
            Path(self._rltr_vis_dir).mkdir(parents=True, exist_ok=True)
            with open(Path(self._rltr_vis_dir) / "enter_generate_until.txt", "a") as f:
                f.write(f"ENTER generate_until, num_requests={len(requests)}\n")
        res = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = list(re_ords.get_batched(n=self.batch_size, batch_fn=None))

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self._preprocess_chunk, chunks[0]) if chunks else None

            for idx in range(len(chunks)):
                inputs, contexts, gen_kwargs, until, visual_list = future.result()

                if idx + 1 < len(chunks):
                    future = executor.submit(self._preprocess_chunk, chunks[idx + 1])

                if self.device_map == "auto":
                    inputs = inputs.to("cuda")
                else:
                    inputs = inputs.to(self.device)

                generate_kwargs = self._build_generate_kwargs(gen_kwargs)

                # HARD DEBUG: prove that generate_until reaches this point.
                if self._rltr_vis_dir:
                    Path(self._rltr_vis_dir).mkdir(parents=True, exist_ok=True)
                    with open(Path(self._rltr_vis_dir) / "generate_until_marker.txt", "a") as f:
                        f.write(f"BEFORE_GENERATE chunk={idx}, count={self._rltr_vis_count}, limit={self._rltr_vis_limit}\n")

                print(
                    f"[RLTR_VIS_PRINT] BEFORE generate chunk={idx}, "
                    f"dir={self._rltr_vis_dir}, count={self._rltr_vis_count}, limit={self._rltr_vis_limit}",
                    flush=True,
                )

                cont = self.model.generate(**inputs, **generate_kwargs)

                if self._rltr_vis_dir:
                    try:
                        Path(self._rltr_vis_dir).mkdir(parents=True, exist_ok=True)

                        _inner_dbg = _rltr_get_inner_model(self.model)
                        _cache_dbg = getattr(_inner_dbg, "_debug_pruning_cache", None)

                        with open(Path(self._rltr_vis_dir) / "generate_until_marker.txt", "a") as f:
                            f.write(
                                f"AFTER_GENERATE chunk={idx}, "
                                f"cache_exists={_cache_dbg is not None}, "
                                f"input_keys={list(inputs.keys()) if hasattr(inputs, 'keys') else 'NA'}, "
                                f"visual_list_len={len(visual_list) if 'visual_list' in locals() else 'NA'}\n"
                            )

                        print(
                            f"[RLTR_VIS_PRINT] AFTER generate chunk={idx}, "
                            f"cache_exists={_cache_dbg is not None}, "
                            f"input_keys={list(inputs.keys()) if hasattr(inputs, 'keys') else 'NA'}, "
                            f"visual_list_len={len(visual_list) if 'visual_list' in locals() else 'NA'}",
                            flush=True,
                        )

                        if _cache_dbg is not None:
                            print(f"[RLTR_VIS_PRINT] cache_keys={list(_cache_dbg.keys())}", flush=True)
                    except Exception as e:
                        print(f"[RLTR_VIS_PRINT] after-generate marker failed: {repr(e)}", flush=True)

                # Strong diagnostics: use print + marker file, not only eval_logger.
                print(
                    f"[RLTR_VIS_PRINT] after generate reached: "
                    f"dir={self._rltr_vis_dir}, count={self._rltr_vis_count}, limit={self._rltr_vis_limit}",
                    flush=True,
                )

                if self._rltr_vis_dir:
                    try:
                        Path(self._rltr_vis_dir).mkdir(parents=True, exist_ok=True)
                        with open(Path(self._rltr_vis_dir) / "after_generate_reached.txt", "a") as f:
                            f.write(
                                f"chunk={idx}, count={self._rltr_vis_count}, "
                                f"limit={self._rltr_vis_limit}\n"
                            )

                        _inner_dbg = _rltr_get_inner_model(self.model)
                        _cache_dbg = getattr(_inner_dbg, "_debug_pruning_cache", None)

                        print(
                            f"[RLTR_VIS_PRINT] cache_exists={_cache_dbg is not None}, "
                            f"input_keys={list(inputs.keys()) if hasattr(inputs, 'keys') else 'NA'}, "
                            f"visual_list_len={len(visual_list)}",
                            flush=True,
                        )
                        eval_logger.info(
                            f"[RLTR_VIS] after generate: cache_exists={_cache_dbg is not None}, "
                            f"input_keys={list(inputs.keys()) if hasattr(inputs, 'keys') else 'NA'}, "
                            f"visual_list_len={len(visual_list)}"
                        )

                        if _cache_dbg is not None:
                            print(
                                f"[RLTR_VIS_PRINT] cache_keys={list(_cache_dbg.keys())}",
                                flush=True,
                            )
                            eval_logger.info(f"[RLTR_VIS] cache keys={list(_cache_dbg.keys())}")
                    except Exception as e:
                        print(f"[RLTR_VIS_PRINT] after-generate diagnostic failed: {repr(e)}", flush=True)
                        eval_logger.warning(f"[RLTR_VIS] after-generate diagnostic failed: {repr(e)}")

                generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)]
                answers = self.processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                for i, ans in enumerate(answers):
                    for term in until:
                        if len(term) > 0:
                            ans = ans.split(term)[0]
                    answers[i] = ans

                for ans, context, visuals in zip(answers, contexts, visual_list):
                    ans = self._strip_thinking(ans)

                    if self._rltr_vis_dir and self._rltr_vis_count < self._rltr_vis_limit:
                        try:
                            ok = _rltr_save_pruning_vis(
                                self.model,
                                visuals,
                                context,
                                ans,
                                self._rltr_vis_dir,
                                self._rltr_vis_count,
                            )
                            eval_logger.info(
                                f"[RLTR_VIS] save idx={self._rltr_vis_count}, ok={ok}, "
                                f"dir={self._rltr_vis_dir}, visuals_type={type(visuals)}"
                            )
                            if ok:
                                self._rltr_vis_count += 1
                        except Exception as e:
                            eval_logger.warning(f"[RLTR_VIS] failed to save pruning visualization: {repr(e)}")
                    else:
                        eval_logger.info(
                            f"[RLTR_VIS] skipped: dir={self._rltr_vis_dir}, "
                            f"count={self._rltr_vis_count}, limit={self._rltr_vis_limit}"
                        )

                    res.append(ans)
                    self.cache_hook.add_partial("generate_until", (context, gen_kwargs), ans)
                    pbar.update(1)

        res = re_ords.get_original(res)
        pbar.close()
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")
