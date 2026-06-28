import importlib
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Tuple, Union

_RLTR_ROOT = str(Path(__file__).resolve().parents[5])
if _RLTR_ROOT not in sys.path:
    sys.path.insert(0, _RLTR_ROOT)

import numpy as np
import PIL
import torch
from accelerate import Accelerator, DistributedType
from accelerate.state import AcceleratorState
from loguru import logger as eval_logger
from tqdm import tqdm
from transformers import AutoConfig, AutoProcessor

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.imports import optional_import

warnings.filterwarnings("ignore")

VideoReader, _has_decord = optional_import("decord", "VideoReader")
cpu, _ = optional_import("decord", "cpu")
if not _has_decord:
    eval_logger.warning("Failed to import decord; video tasks will not work. pip install decord")

DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"

_BASELINE_MODEL_NAME = "llava_sparsevlm"
_BASELINE_LOCAL_MODULE = "src.models.llava_sparsevlm.modeling_llava_sparsevlm"


def _split_list_value(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    text = str(value).strip()
    if text.lower() in ["", "none", "null"]:
        return None
    for sep in [";", "|", ","]:
        if sep in text:
            return [x.strip() for x in text.split(sep) if x.strip() != ""]
    return [text]


def _parse_int_list(value):
    parts = _split_list_value(value)
    if parts is None:
        return None
    return [int(x) for x in parts]


def _parse_float_list(value):
    parts = _split_list_value(value)
    if parts is None:
        return None
    return [float(x) for x in parts]


def _resolve_model_class():
    module = importlib.import_module(_BASELINE_LOCAL_MODULE)
    return getattr(module, "LlavaForConditionalGeneration")


@register_model("llava_sparsevlm")
class LlavaSparseVLM(lmms):
    """HuggingFace LLaVA with SparseVLM text-guided multi-stage visual-token pruning.

    Uses text raters + text-to-visual attention at decoder stages [2, 6, 15] by default.
    Requires eager attention to expose stage-layer attention weights.
    """

    def __init__(
        self,
        pretrained: str = "llava-hf/llava-1.5-7b-hf",
        revision: str = "main",
        device: str = "cuda",
        dtype: Optional[Union[str, torch.dtype]] = "auto",
        batch_size: int = 1,
        trust_remote_code: Optional[bool] = False,
        attn_implementation: Optional[str] = None,
        device_map: str = "",
        chat_template: Optional[str] = None,
        use_cache: bool = True,
        max_frames_num: Optional[int] = 32,
        sparsevlm_layers: Optional[Union[str, List[int]]] = None,
        sparsevlm_ratio_list: Optional[Union[str, List[float]]] = None,
        sparsevlm_keep_ratio: Optional[float] = None,
        sparsevlm_use_priority_heads: Optional[bool] = True,
        sparsevlm_priority_heads: int = 14,
        **kwargs,
    ) -> None:
        super().__init__()
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        parsed_ratio_list = _parse_float_list(sparsevlm_ratio_list)
        if parsed_ratio_list is None and sparsevlm_keep_ratio is not None:
            keep = float(sparsevlm_keep_ratio)
            parsed_ratio_list = [1.0, keep ** (1.0 / 3.0), keep ** (2.0 / 3.0), keep]

        if attn_implementation in (None, "sdpa", "flash_attention_2"):
            if attn_implementation is not None:
                eval_logger.warning(
                    f"SparseVLM requires eager attention to read stage-layer attention weights; "
                    f"overriding attn_implementation={attn_implementation} -> 'eager'."
                )
            attn_implementation = "eager"

        accelerator = Accelerator()
        if accelerator.num_processes > 1 and device_map == "":
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        else:
            self._device = torch.device(device)
            self.device_map = device_map
        if isinstance(dtype, str) and dtype != "auto":
            dtype = getattr(torch, dtype)

        config = AutoConfig.from_pretrained(pretrained)
        if getattr(config, "model_type", "llava") != "llava":
            raise ValueError(
                f"{_BASELINE_MODEL_NAME} supports HF LLaVA checkpoints only (model_type=llava), "
                f"got model_type={getattr(config, 'model_type', None)}"
            )

        model_cls = _resolve_model_class()
        model_kwargs = {
            "revision": revision,
            "torch_dtype": dtype,
            "trust_remote_code": trust_remote_code,
            "attn_implementation": attn_implementation,
        }
        if self.device_map:
            model_kwargs["device_map"] = self.device_map

        self._model = model_cls.from_pretrained(pretrained, **model_kwargs).eval()
        self._model.set_sparsevlm_params(
            layers=_parse_int_list(sparsevlm_layers),
            ratio_list=parsed_ratio_list,
            use_priority_heads=sparsevlm_use_priority_heads,
            priority_heads=int(sparsevlm_priority_heads),
        )

        eval_logger.warning(
            f"[SPARSEVLM CONFIG] layers={_parse_int_list(sparsevlm_layers)}, "
            f"ratio_list={parsed_ratio_list}, priority_heads={sparsevlm_use_priority_heads}, "
            f"attn={attn_implementation}, model={_BASELINE_MODEL_NAME}"
        )

        self.pretrained = pretrained
        self.max_frames_num = max_frames_num
        self._image_processor = AutoProcessor.from_pretrained(
            pretrained, revision=revision, trust_remote_code=trust_remote_code
        )
        self._image_processor.tokenizer.padding_side = "left"
        self._tokenizer = self._image_processor.tokenizer
        self._config = self._model.config
        self.batch_size_per_gpu = int(batch_size)
        self.chat_template = chat_template
        self.use_cache = use_cache

        if accelerator.num_processes > 1 and device_map == "":
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
                DistributedType.DEEPSPEED,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.DEEPSPEED:
                ds_kwargs = {
                    "train_micro_batch_size_per_gpu": self.batch_size_per_gpu,
                    "train_batch_size": self.batch_size_per_gpu * accelerator.num_processes,
                }
                AcceleratorState().deepspeed_plugin.deepspeed_config_process(must_match=True, **ds_kwargs)
            if accelerator.distributed_type in (DistributedType.FSDP, DistributedType.DEEPSPEED):
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._rank = 0
            self._world_size = 1
        else:
            self.model.to(self._device)
            self._rank = 0
            self._world_size = 1
        self.accelerator = accelerator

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
        return getattr(self, "_max_length", 4096)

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

    def tok_encode(self, string: str, left_truncate_len=None, add_special_tokens=None) -> List[int]:
        add_special_tokens = False if add_special_tokens is None else add_special_tokens
        encoding = self.tokenizer.encode(string, add_special_tokens=add_special_tokens)
        if left_truncate_len:
            encoding = encoding[-left_truncate_len:]
        return encoding

    def tok_decode(self, tokens):
        return self.tokenizer.decode(tokens)

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for LLaVA SparseVLM baseline")

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def load_video(self, video_path, max_frames_num):
        if not _has_decord:
            raise ImportError("decord is required for video tasks")
        if type(video_path) == str:
            vr = VideoReader(video_path, ctx=cpu(0))
        else:
            vr = VideoReader(video_path[0], ctx=cpu(0))
        total_frame_num = len(vr)
        uniform_sampled_frames = np.linspace(0, total_frame_num - 1, max_frames_num, dtype=int)
        frame_idx = uniform_sampled_frames.tolist()
        return vr.get_batch(frame_idx).asnumpy()

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            toks = self.tok_encode(x[0])
            return -len(toks), x[0]

        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        num_iters = len(requests) // self.batch_size if len(requests) % self.batch_size == 0 else len(requests) // self.batch_size + 1
        pbar = tqdm(total=num_iters, disable=(self.rank != 0), desc="Model Responding")

        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task = task[0]
            split = split[0]
            visuals = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]
            visuals = self.flatten(visuals)
            if len(visuals) == 0:
                task_type = "text"
            elif isinstance(visuals[0], PIL.Image.Image):
                task_type = "image"
            elif isinstance(visuals[0], str):
                task_type = "video"
            gen_kwargs = all_gen_kwargs[0]
            until = [self.tok_decode(self.eot_token_id)]
            if "until" in gen_kwargs:
                until = gen_kwargs.pop("until")
                if isinstance(until, str):
                    until = [until]
                elif not isinstance(until, list):
                    raise ValueError(f"Expected `gen_kwargs['until']` to be of type Union[str,list] but got {type(until)}")

            assert self.batch_size_per_gpu == 1, "Do not support batch_size_per_gpu > 1 for now"
            context = contexts[0].replace(DEFAULT_IMAGE_TOKEN, "").replace(DEFAULT_VIDEO_TOKEN, "").strip()

            content_parts = []
            if task_type in ("image", "video") and visuals:
                content_parts.extend({"type": "image"} for _ in visuals)
            content_parts.append({"type": "text", "text": context})

            messages = [{"role": "user", "content": content_parts}]
            if self.chat_template is not None:
                self.tokenizer.chat_template = self.chat_template
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            elif self.tokenizer.chat_template is not None:
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                image_prefix = " ".join([DEFAULT_IMAGE_TOKEN] * len(visuals)) if visuals else ""
                text = f"USER: {image_prefix}\n{context} ASSISTANT:" if image_prefix else f"USER: {context} ASSISTANT:"

            if task_type == "video":
                try:
                    visuals = [self.load_video(visuals, self.max_frames_num)]
                except Exception as e:
                    res.append("")
                    eval_logger.info(f"Error {e} when loading video : {visuals}")
                    pbar.update(1)
                    continue

            if task_type == "image":
                inputs = self._image_processor(images=visuals, text=text, return_tensors="pt").to(
                    self._device, self.model.dtype
                )
            elif task_type == "video":
                inputs = self._image_processor(videos=visuals, text=text, return_tensors="pt").to(
                    self._device, self.model.dtype
                )
            else:
                inputs = self._image_processor(text=text, return_tensors="pt").to(self._device, self.model.dtype)

            if "max_new_tokens" not in gen_kwargs:
                gen_kwargs["max_new_tokens"] = 1024
            if "temperature" not in gen_kwargs:
                gen_kwargs["temperature"] = 0
            if "top_p" not in gen_kwargs:
                gen_kwargs["top_p"] = None
            if "num_beams" not in gen_kwargs:
                gen_kwargs["num_beams"] = 1
            do_sample = gen_kwargs["temperature"] > 0
            try:
                cont = self.model.generate(
                    **inputs,
                    do_sample=do_sample,
                    temperature=gen_kwargs["temperature"] if do_sample else None,
                    top_p=gen_kwargs["top_p"],
                    num_beams=gen_kwargs["num_beams"],
                    max_new_tokens=gen_kwargs["max_new_tokens"],
                    use_cache=self.use_cache,
                    pad_token_id=self.eot_token_id,
                    eos_token_id=self.eot_token_id,
                )
                cont = cont[:, inputs["input_ids"].shape[-1] :]
            except Exception as e:
                eval_logger.error(f"Error {e} in generating")
                cont = ""
            text_outputs = self.tokenizer.batch_decode(cont, skip_special_tokens=True)[0] if cont != "" else ""

            res.append(text_outputs)
            self.cache_hook.add_partial("generate_until", (context, gen_kwargs), text_outputs)
            pbar.update(1)

        res = re_ords.get_original(res)
        pbar.close()
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation for LLaVA SparseVLM baseline")
