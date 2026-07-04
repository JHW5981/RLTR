import json
import logging
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

from trl import ModelConfig, get_kbit_device_map, get_quantization_config

from ..configs import GRPOConfig, SFTConfig

logger = logging.getLogger(__name__)


def set_vision_token_keep_ratio_on_policy(unwrapped_model: object, ratio: float) -> bool:
    """
    Set Qwen3-VL visual `keep_ratio` on an already accelerator-unwrapped policy (handles PEFT).

    Plain `*ForConditionalGeneration`: `unwrapped_model.model.keep_ratio`.
    PEFT causal LM: `unwrapped_model.base_model.model.model.keep_ratio` when structured as LoRA + Qwen3-VL.
    """
    root = unwrapped_model
    inner = getattr(root, "model", None)
    if inner is not None and hasattr(inner, "keep_ratio"):
        inner.keep_ratio = float(ratio)
        return True
    bm = getattr(root, "base_model", None)
    if bm is None:
        return False
    hosted = getattr(bm, "model", None)
    if hosted is None:
        return False
    vl = getattr(hosted, "model", None)
    if vl is not None and hasattr(vl, "keep_ratio"):
        vl.keep_ratio.data = float(ratio)
        return True
    if hasattr(hosted, "keep_ratio"):
        hosted.keep_ratio.data = float(ratio)
        return True
    return False


_PRUNING_ADAPTOR_KEY_MARKER = "pruning_adaptor"


def _safetensors_has_pruning_adaptor(path: str) -> bool:
    try:
        from safetensors import safe_open

        with safe_open(path, framework="pt") as handle:
            return any(_PRUNING_ADAPTOR_KEY_MARKER in key for key in handle.keys())
    except Exception:
        logger.warning("Failed to inspect safetensors checkpoint: %s", path, exc_info=True)
        return False


def checkpoint_has_pruning_adaptor_weights(model_path: str) -> bool:
    """Return True when ``model_path`` contains saved ``pruning_adaptor`` weights."""
    if not model_path or not os.path.isdir(model_path):
        return False

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as handle:
            weight_map = json.load(handle).get("weight_map", {})
        return any(_PRUNING_ADAPTOR_KEY_MARKER in key for key in weight_map)

    single_path = os.path.join(model_path, "model.safetensors")
    if os.path.isfile(single_path):
        return _safetensors_has_pruning_adaptor(single_path)

    for name in sorted(os.listdir(model_path)):
        if name.endswith(".safetensors") and name.startswith("model-"):
            if _safetensors_has_pruning_adaptor(os.path.join(model_path, name)):
                return True

    bin_path = os.path.join(model_path, "pytorch_model.bin")
    if os.path.isfile(bin_path):
        try:
            state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
            return any(_PRUNING_ADAPTOR_KEY_MARKER in key for key in state_dict)
        except Exception:
            logger.warning("Failed to inspect pytorch checkpoint: %s", bin_path, exc_info=True)

    return False


def reset_pruning_adaptor(model: object) -> None:
    """Randomly initialize ``pruning_adaptor`` for training from a base checkpoint."""
    core = getattr(model, "model", None)
    pruning_adaptor = getattr(core, "pruning_adaptor", None)
    if pruning_adaptor is None:
        return

    with torch.no_grad():
        for block in pruning_adaptor.blocks:
            for proj in (block.self_q, block.self_k, block.self_v, block.cross_k, block.cross_v):
                torch.nn.init.xavier_uniform_(proj.weight)

        torch.nn.init.zeros_(pruning_adaptor.out_proj.weight)
        torch.nn.init.zeros_(pruning_adaptor.out_proj.bias)


def maybe_init_pruning_adaptor(
    model: object,
    model_path: str,
    init_pruning_adaptor: bool | None = None,
) -> None:
    """
    Initialize ``pruning_adaptor`` unless loading trained weights from SFT/GRPO checkpoints.

    ``init_pruning_adaptor``:
      - ``True``: always reinitialize
      - ``False``: keep loaded weights
      - ``None``: auto-detect from checkpoint contents
    """
    if init_pruning_adaptor is False:
        logger.info("Skipping pruning_adaptor reinitialization (init_pruning_adaptor=False).")
        return

    has_trained_weights = checkpoint_has_pruning_adaptor_weights(model_path)
    if init_pruning_adaptor is None and has_trained_weights:
        logger.info(
            "Detected pruning_adaptor weights in %s; keeping loaded checkpoint weights.",
            model_path,
        )
        return

    if init_pruning_adaptor is None:
        logger.info(
            "No pruning_adaptor weights found in %s; reinitializing pruning_adaptor.",
            model_path,
        )
    else:
        logger.info("Reinitializing pruning_adaptor (init_pruning_adaptor=True).")

    reset_pruning_adaptor(model)


def configure_pruning_adaptor_only_training(model: object, enabled: bool = True) -> bool:
    """Freeze backbone and train only ``pruning_adaptor`` (same policy as GRPOTrainer)."""
    if not enabled:
        return False

    core = getattr(model, "model", None)
    if core is None or getattr(core, "pruning_adaptor", None) is None:
        return False

    trainable = 0
    frozen = 0
    for name, param in model.named_parameters():
        train_adaptor = "pruning_adaptor" in name
        param.requires_grad = train_adaptor
        if train_adaptor:
            trainable += param.numel()
        else:
            frozen += param.numel()

    core._pruning_adaptor_sft_train = True
    logger.info(
        "Pruning-adaptor-only training: trainable=%s frozen=%s parameters.",
        f"{trainable:,}",
        f"{frozen:,}",
    )
    return True


def _maybe_set_vision_token_keep_ratio(model: object, model_args: ModelConfig) -> None:
    """Override `keep_ratio` on the inner multimodal backbone when configuring from YAML."""
    kr = getattr(model_args, "vision_token_keep_ratio", None)
    if kr is None:
        return
    set_vision_token_keep_ratio_on_policy(model, float(kr))


def _adjust_liger_config_for_local_qwen3vl(training_args: SFTConfig | GRPOConfig) -> None:
    """
    Liger's Qwen3-VL patch does strict isinstance checks against transformers classes.
    Our local `models.qwen3_vl.*` classes fail that check, so disable only rms_norm patch.
    """
    if not getattr(training_args, "use_liger_kernel", False):
        return
    if getattr(training_args, "mode", None) != "from_local_qwen3vl":
        return

    liger_cfg = dict(getattr(training_args, "liger_kernel_config", None) or {})
    if liger_cfg.get("rms_norm", True):
        liger_cfg["rms_norm"] = False
        training_args.liger_kernel_config = liger_cfg
        logger.warning(
            "Detected local Qwen3-VL class path with Liger enabled; set "
            "`liger_kernel_config.rms_norm=False` to avoid class identity mismatch."
        )


def get_tokenizer(model_args: ModelConfig, training_args: SFTConfig | GRPOConfig) -> PreTrainedTokenizer:
    """Get the tokenizer for the model."""
    if training_args.mode == "from_auto":
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            revision=model_args.model_revision,
            trust_remote_code=model_args.trust_remote_code,
        )
        if training_args.chat_template is not None:
            tokenizer.chat_template = training_args.chat_template
    elif training_args.mode == "from_local_qwen3_5":
        from models.qwen3_5.tokenization_qwen3_5 import Qwen3_5Tokenizer
        tokenizer = Qwen3_5Tokenizer.from_pretrained(model_args.model_name_or_path)
        if training_args.chat_template is not None:
            tokenizer.chat_template = training_args.chat_template
    elif training_args.mode == "from_local_qwen3vl": # 模型从我们自己的模型文件导入，Qwen3.5模型
        from models.rltrqwen3_vl.processing_rltrqwen3_vl import RLTRQwen3VLProcessor
        tokenizer = RLTRQwen3VLProcessor.from_pretrained(model_args.model_name_or_path, max_pixels=model_args.max_pixels, min_pixels=model_args.min_pixels)
        if training_args.chat_template is not None:
            tokenizer.tokenizer.chat_template = training_args.chat_template
    elif training_args.mode == "from_local_llava":
        from transformers import AutoProcessor

        tokenizer = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
            revision=model_args.model_revision,
            trust_remote_code=model_args.trust_remote_code,
        )
        if training_args.chat_template is not None:
            tokenizer.tokenizer.chat_template = training_args.chat_template
    else:
        raise ValueError(f"Cannot import tokenizer from invalid mode: {training_args.mode}")
    return tokenizer


def get_model(model_args: ModelConfig, training_args: SFTConfig | GRPOConfig) -> AutoModelForCausalLM:
    """Get the model"""
    _adjust_liger_config_for_local_qwen3vl(training_args)

    if training_args.mode == "from_auto": # 保持原来的模式，默认从huggingface的Auto里面导入
        torch_dtype = (
            model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
        )
        quantization_config = get_quantization_config(model_args)
        model_kwargs = dict(
            revision=model_args.model_revision,
            trust_remote_code=model_args.trust_remote_code,
            attn_implementation=model_args.attn_implementation,
            torch_dtype=torch_dtype,
            device_map=get_kbit_device_map() if quantization_config is not None else None,
            quantization_config=quantization_config,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            **model_kwargs,
        )
        model.config.use_cache = False if training_args.gradient_checkpointing else True,

    elif training_args.mode == "from_local_qwen3_5": # 模型从我们自己的模型文件导入，Qwen3.5模型
        from models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
        torch_dtype = (
            model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
        )
        quantization_config = get_quantization_config(model_args)
        model_kwargs = dict(
            attn_implementation=model_args.attn_implementation,
            torch_dtype=torch_dtype,
            device_map=get_kbit_device_map() if quantization_config is not None else None,
            quantization_config=quantization_config,
        )
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            **model_kwargs,
        )
        model.config.text_config.use_cache = False if training_args.gradient_checkpointing else True
    elif training_args.mode == "from_local_qwen3vl": # 模型从我们自己的模型文件导入，Qwen3模型
        from models.rltrqwen3_vl.configuration_rltrqwen3_vl import RLTRQwen3VLConfig
        from models.rltrqwen3_vl.modeling_rltrqwen3_vl import RLTRQwen3VLForConditionalGeneration
        torch_dtype = (
            model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
        )
        quantization_config = get_quantization_config(model_args)
        model_kwargs = dict(
            attn_implementation=model_args.attn_implementation,
            torch_dtype=torch_dtype,
            device_map=get_kbit_device_map() if quantization_config is not None else None,
            quantization_config=quantization_config,
        )
        config = RLTRQwen3VLConfig.from_pretrained(
            model_args.model_name_or_path,
            trust_remote_code=model_args.trust_remote_code,
        )
        num_blocks = getattr(model_args, "pruning_adaptor_num_blocks", None)
        if num_blocks is not None:
            config.pruning_adaptor_num_blocks = int(num_blocks)
        model = RLTRQwen3VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            config=config,
            **model_kwargs,
        )
    elif training_args.mode == "from_local_llava":
        from transformers.models.llava.configuration_llava import LlavaConfig

        from models.rltrllava.modeling_rltrllava import LlavaForConditionalGeneration

        torch_dtype = (
            model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
        )
        quantization_config = get_quantization_config(model_args)
        model_kwargs = dict(
            attn_implementation=model_args.attn_implementation,
            torch_dtype=torch_dtype,
            device_map=get_kbit_device_map() if quantization_config is not None else None,
            quantization_config=quantization_config,
        )
        config = LlavaConfig.from_pretrained(
            model_args.model_name_or_path,
            trust_remote_code=model_args.trust_remote_code,
        )
        num_blocks = getattr(model_args, "pruning_adaptor_num_blocks", None)
        if num_blocks is not None:
            config.pruning_adaptor_num_blocks = int(num_blocks)
        keep_ratio = getattr(model_args, "vision_token_keep_ratio", None)
        if keep_ratio is not None:
            config.vision_token_keep_ratio = float(keep_ratio)
        model = LlavaForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            config=config,
            **model_kwargs,
        )
        model.config.use_cache = False if training_args.gradient_checkpointing else True
    else:
        raise ValueError(f"Cannot import model from invalid mode: {training_args.mode}")
    _maybe_set_vision_token_keep_ratio(model, model_args)
    return model
