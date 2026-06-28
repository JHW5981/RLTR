
import torch
import torch.nn as nn

from transformers.activations import ACT2FN
from transformers.modeling_utils import PreTrainedModel
from .configuration_qwen2_5_vl import Qwen2_5_VLConfig


class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Qwen2RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Qwen2_5_VLPreTrainedModel(PreTrainedModel):
    config_class = Qwen2_5_VLConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen2_5_VLDecoderLayer", "Qwen2_5_VLVisionBlock"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_cache_class = True
    _supports_static_cache = True
    _supports_attention_backend = True

    def _init_weights(self, module):
        std = self.config.get_text_config().initializer_range
        if isinstance(module, (nn.Linear, nn.Conv3d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, Qwen2RMSNorm):
            module.weight.data.fill_(1.0)


def select_hidden_states(hidden_states: torch.Tensor, mask: torch.Tensor):
    """
    根据 mask 从 hidden_states 中筛选，保持 batch 维度。仅支持 batch=1。
    hidden_states: (1, T, D), mask: (1, T), 1 表示保留
    返回: (1, T', D)
    """
    indices = mask[0].nonzero(as_tuple=True)[0]
    return hidden_states[0, indices, :].unsqueeze(0)


def select_position_ids(position_ids: torch.Tensor, mask: torch.Tensor):
    """
    根据 mask 从 position_ids 中筛选，保持 batch 维度。仅支持 batch=1。
    position_ids: (1, T) 或 (3, 1, T), mask: (1, T)
    返回: (1, T') 或 (3, 1, T')。被丢弃 token 的位置编码值不会被复用，
    保留 token 仍保持其原始位置编码（如 1,2,3,4 丢 2,3 -> 1,4）。
    """
    indices = mask[0].nonzero(as_tuple=True)[0]
    if position_ids.dim() == 3:
        return position_ids[:, 0, indices].unsqueeze(1)
    return position_ids[0, indices].unsqueeze(0)


def select_causal_mask(causal_mask: torch.Tensor, mask: torch.Tensor):
    """
    根据 mask 从 causal_mask 中筛选，保持 batch 维度。仅支持 batch=1。
    causal_mask: (1, 1, T, T)，第二维为 head 广播维，mask: (1, T)
    返回: (1, 1, T', T')
    """
    indices = mask[0].nonzero(as_tuple=True)[0]
    return causal_mask[0, :, indices, :][:, :, indices].unsqueeze(0)


def select_position_embeddings(position_embeddings: tuple[torch.Tensor, torch.Tensor], mask: torch.Tensor):
    """
    根据 mask 从 position_embeddings 中筛选，保持 batch 维度。仅支持 batch=1。
    position_embeddings: (cos, sin)，每个形状为 (3, 1, T, D), mask: (1, T)
    返回: (cos_selected, sin_selected)，每个形状为 (3, 1, T', D)
    """
    cos, sin = position_embeddings
    indices = mask[0].nonzero(as_tuple=True)[0]
    return cos[:, :, indices, :], sin[:, :, indices, :]

