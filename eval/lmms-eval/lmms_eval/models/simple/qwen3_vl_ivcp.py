import os
import sys
from pathlib import Path

_RLTR_ROOT = str(Path(__file__).resolve().parents[5])
if _RLTR_ROOT not in sys.path:
    sys.path.insert(0, _RLTR_ROOT)

import re
import importlib
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple, Union

import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.imports import optional_import

process_vision_info, _has_qwen_vl = optional_import("qwen_vl_utils", "process_vision_info")
if not _has_qwen_vl:
    eval_logger.warning("Failed to import qwen_vl_utils; Please install it via `pip install qwen-vl-utils`")

_BASELINE_MODEL_NAME = "qwen3_vl_ivcp"
_BASELINE_LOCAL_MODULE = "src.models.qwen3_vl_ivcp.modeling_qwen3_vl_ivcp"


def _baseline_to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ["1", "true", "yes", "y", "on"]


def _resolve_model_class(pretrained: str, is_moe: bool):
    if is_moe:
        raise NotImplementedError(
            f"{_BASELINE_MODEL_NAME} currently supports dense Qwen3VL only. "
            "Add a local Qwen3VLMoeForConditionalGeneration class if you need MoE."
        )
    module = importlib.import_module(_BASELINE_LOCAL_MODULE)
    model_cls = getattr(module, "Qwen3VLForConditionalGeneration")
    return model_cls, "dtype"


def _build_ivcp_config(ivcp_k):
    return {
        "ivcp_k": int(ivcp_k),
    }


@register_model("qwen3_vl_ivcp")
class Qwen3_VL_IVCP(lmms):
    DEFAULT_GEN_KWARGS = {
        "max_new_tokens": 128,
        "temperature": 0.0,
        "top_p": None,
        "num_beams": 1,
    }

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen3-VL-4B-Instruct",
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
        ivcp_k: int = 16,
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

        is_moe = bool(re.search(r"A\d+B", pretrained))
        model_cls, dtype_key = _resolve_model_class(pretrained, is_moe)

        model_kwargs = {
            dtype_key: "bfloat16",
            "device_map": self.device_map,
        }
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        self._model = model_cls.from_pretrained(pretrained, **model_kwargs).eval()
        self._ivcp_config = _build_ivcp_config(ivcp_k)
        self._model.set_ivcp_config(self._ivcp_config)
        eval_logger.info(
            f"Loaded {_BASELINE_MODEL_NAME} from {_BASELINE_LOCAL_MODULE}; ivcp_config={self._ivcp_config}"
        )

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

        self.processor = AutoProcessor.from_pretrained(pretrained, max_pixels=max_pixels, min_pixels=min_pixels)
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
        raise NotImplementedError("Loglikelihood is not implemented for Qwen3 VL models")

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def _build_video_kwargs(self):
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

    def _create_message_content(self, contexts, doc_to_visual, doc_id, task, split):
        visuals = [doc_to_visual(self.task_dict[task][split][doc_id])]
        visuals = self.flatten(visuals)
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        content = []
        if self.interleave_visuals:
            text_segments = [seg for seg in contexts.split("<image>") if seg or seg == ""]
            for idx, visual in enumerate(visuals):
                if idx < len(text_segments) and text_segments[idx]:
                    content.append({"type": "text", "text": text_segments[idx]})
                if isinstance(visual, str):
                    content.append({"type": "video", "video": visual, **self._build_video_kwargs()})
                elif isinstance(visual, Image.Image):
                    content.append({"type": "image", "image": visual})
                else:
                    raise NotImplementedError(f"Visual type {type(visual)} not supported")
            if len(text_segments) > len(visuals) and text_segments[-1]:
                content.append({"type": "text", "text": text_segments[-1]})
        else:
            for visual in visuals:
                if isinstance(visual, str):
                    content.append({"type": "video", "video": visual, **self._build_video_kwargs()})
                elif isinstance(visual, Image.Image):
                    content.append({"type": "image", "image": visual})
                else:
                    raise NotImplementedError(f"Visual type {type(visual)} not supported")
            content.append({"type": "text", "text": contexts})

        messages.append({"role": "user", "content": content})
        return messages, visuals

    def _apply_chat_template(self, messages, **kwargs):
        template_kwargs = {}
        if self.enable_thinking is not None:
            template_kwargs["enable_thinking"] = self.enable_thinking
        template_kwargs.update(kwargs)
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_kwargs)

    def _build_generate_kwargs(self, gen_kwargs):
        current = {**self.DEFAULT_GEN_KWARGS, **gen_kwargs}
        current.pop("until", None)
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
        if self.enable_thinking:
            _, _, remaining = answer.partition("</think>")
            return remaining.strip()
        return answer

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")

        chunks = utils.chunks(requests, self.batch_size)
        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*[reg.args for reg in chunk])
            tasks = task
            splits = split
            visuals_per_doc = []
            messages = []
            for ctx, doc_to_visual_fn, did, task_name, split_name in zip(contexts, doc_to_visual, doc_id, tasks, splits):
                msg, visuals = self._create_message_content(ctx, doc_to_visual_fn, did, task_name, split_name)
                messages.append(msg)
                visuals_per_doc.append(visuals)

            image_inputs = []
            video_inputs = []
            video_kwargs = []
            for msg in messages:
                imgs, vids, vid_kwargs = process_vision_info(msg, return_video_kwargs=True)
                image_inputs.append(imgs)
                video_inputs.append(vids)
                video_kwargs.append(vid_kwargs)

            prompts = [
                self._apply_chat_template(msg)
                for msg in messages
            ]

            prepared_video_inputs = video_inputs if any(vids for vids in video_inputs) else None

            processor_kwargs = {}
            if prepared_video_inputs is not None:
                normalized_fps = []
                has_valid_fps = False
                for vids, vk in zip(video_inputs, video_kwargs):
                    fps_value = None
                    if vids and vk and isinstance(vk, dict):
                        candidate = vk.get("fps")
                        if isinstance(candidate, (int, float)):
                            fps_value = candidate
                            has_valid_fps = True
                    normalized_fps.append(fps_value)
                if has_valid_fps:
                    processor_kwargs["fps"] = normalized_fps

            inputs = self.processor(
                text=prompts,
                images=image_inputs,
                videos=prepared_video_inputs,
                padding=True,
                return_tensors="pt",
                **processor_kwargs,
            )
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

            gen_kwargs = dict(all_gen_kwargs[0])
            until = gen_kwargs.get("until", [self.tokenizer.decode(self.eot_token_id)])
            if isinstance(until, str):
                until = [until]
            elif not isinstance(until, list):
                raise ValueError(f"Expected `gen_kwargs['until']` to be Union[str, list], got {type(until)}")
            until = [item for item in until if item != "\n\n"]

            generate_kwargs = self._build_generate_kwargs(gen_kwargs)
            if self.enable_thinking is not None:
                generate_kwargs.setdefault("enable_thinking", self.enable_thinking)
            if self.reasoning_prompt:
                generate_kwargs.setdefault("thinking_budget", self.reasoning_prompt)

            cont = self.model.generate(**inputs, **generate_kwargs)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], cont)
            ]
            decoded = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for ans in decoded:
                for term in until:
                    if len(term) > 0:
                        ans = ans.split(term)[0]
                ans = self._strip_thinking(ans)
                res.append(ans)
            pbar.update(len(chunk))

        pbar.close()
        return res

    def generate_until_multi_round(self, requests: List[Instance]) -> List[str]:
        raise NotImplementedError("Multi-round generation is not implemented for Qwen3 VL models")