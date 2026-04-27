import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

from trl import ModelConfig, get_kbit_device_map, get_quantization_config

from ..configs import GRPOConfig, SFTConfig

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
    else:
        raise ValueError(f"Cannot import tokenizer from invalid mode: {training_args.mode}")
    return tokenizer


def get_model(model_args: ModelConfig, training_args: SFTConfig | GRPOConfig) -> AutoModelForCausalLM:
    """Get the model"""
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
            model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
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
    else:
        raise ValueError(f"Cannot import model from invalid mode: {training_args.mode}")
    return model
