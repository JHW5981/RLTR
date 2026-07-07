import math
import os
import textwrap
import warnings
from collections import defaultdict, deque
from collections.abc import Sized
from contextlib import nullcontext
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Optional, Union

import datasets
from PIL import Image as PILImage
import torch
import torch.utils.data
import torch.nn.functional as F
import transformers
from accelerate.utils import broadcast_object_list, gather, gather_object, is_peft_model, set_seed
from datasets import Dataset, IterableDataset
from packaging import version
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import DataLoader, Sampler, SequentialSampler
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.trainer_utils import seed_worker
from transformers.utils import is_datasets_available, is_peft_available, is_rich_available

from trl.data_utils import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.extras.profiling import profiling_context, profiling_decorator
from trl.generation.vllm_client import VLLMClient
from trl.import_utils import is_liger_kernel_available, is_vllm_available
from trl.models import prepare_deepspeed, prepare_fsdp, unwrap_model_for_generation
from trl.models.utils import _ForwardRedirection
from trl.trainer.callbacks import SyncRefModelCallback
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import (
    disable_dropout_in_model,
    generate_model_card,
    get_comet_experiment_url,
    pad,
    print_prompt_completions_sample,
    selective_log_softmax,
)


if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_liger_kernel_available():
    from liger_kernel.chunked_loss import LigerFusedLinearGRPOLoss

if is_vllm_available():
    from vllm import LLM, SamplingParams
    # from vllm.sampling_params import GuidedDecodingParams # deprecated in latest vllm-v0.20.0

if is_wandb_available():
    import wandb

# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]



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

class RepeatSampler(Sampler):
    """
    Sampler that repeats the indices of a dataset in a structured manner.

    Args:
        data_source (`Sized`):
            Dataset to sample from.
        mini_repeat_count (`int`):
            Number of times to repeat each index per batch.
        batch_size (`int`, *optional*, defaults to `1`):
            Number of unique indices per batch.
        repeat_count (`int`, *optional*, defaults to `1`):
            Number of times to repeat the full sampling process.
        shuffle (`bool`, *optional*, defaults to `True`):
            Whether to shuffle the dataset.
        seed (`int` or `None`, *optional*, defaults to `None`):
            Random seed for reproducibility (only affects this sampler).

    Example:
    ```python
    >>> sampler = RepeatRandomSampler(
    ...     ["a", "b", "c", "d", "e", "f", "g"], mini_repeat_count=2, batch_size=3, repeat_count=4
    ... )
    >>> list(sampler)
    [4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,
     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6]
    ```

    ```txt
    mini_repeat_count = 3
          -   -   -
         [0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,      |
          4,  4,  4,  5,  5,  5,  6,  6,  6,  7,  7,  7,      |
          8,  8,  8,  9,  9,  9, 10, 10, 10, 11, 11, 11,      |
                                                                repeat_count = 2
          0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,      |
          4,  4,  4,  5,  5,  5,  6,  6,  6,  7,  7,  7,      |
          8,  8,  8,  9,  9,  9, 10, 10, 10, 11, 11, 11, ...] |
          ---------   ---------   ---------   ---------
           ---------   ---------   ---------   ---------
            ---------   ---------   ---------   ---------
                         batch_size = 12
    ```
    """

    def __init__(
        self,
        data_source: Sized,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.shuffle = shuffle
        self.seed = seed

        if shuffle:
            self.generator = torch.Generator()  # Create a local random generator
            if seed is not None:
                self.generator.manual_seed(seed)

    def __iter__(self):
        if self.shuffle:
            # E.g., [2, 4, 3, 1, 0, 6, 5] (num_samples = 7)
            indexes = torch.randperm(self.num_samples, generator=self.generator).tolist()
        else:
            indexes = list(range(self.num_samples))

        #    [2, 4, 3, 1, 0, 6, 5]
        # -> [[2, 4, 3], [1, 0, 6], [5]]  (batch_size = 3)
        indexes = [indexes[i : i + self.batch_size] for i in range(0, len(indexes), self.batch_size)]

        #    [[2, 4, 3], [1, 0, 6], [5]]
        # -> [[2, 4, 3], [1, 0, 6]]
        indexes = [chunk for chunk in indexes if len(chunk) == self.batch_size]

        for chunk in indexes:
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        return self.num_samples * self.mini_repeat_count * self.repeat_count


# torch.nanstd doesn't exist, so we define it here
def nanstd(tensor: torch.Tensor) -> torch.Tensor:
    variance = torch.nanmean((tensor - torch.nanmean(tensor, keepdim=True)) ** 2)  # Compute variance ignoring NaNs
    count = torch.sum(~torch.isnan(tensor))  # Count of non-NaN values
    variance *= count / (count - 1)  # Bessel's correction
    return torch.sqrt(variance)


def split_tensor_dict(
    tensor_dict: dict[str, Optional[torch.Tensor]], num_chunks: int
) -> list[dict[str, Optional[torch.Tensor]]]:
    first_tensor = next(tensor for tensor in tensor_dict.values() if tensor is not None)
    chunk_size = first_tensor.shape[0] // num_chunks
    return [
        {
            key: tensor[i * chunk_size : (i + 1) * chunk_size] if tensor is not None else None
            for key, tensor in tensor_dict.items()
        }
        for i in range(num_chunks)
    ]


def shuffle_tensor_dict(tensor_dict: dict[str, Optional[torch.Tensor]]) -> dict[str, Optional[torch.Tensor]]:
    first_tensor = next(tensor for tensor in tensor_dict.values() if tensor is not None)
    batch_size = first_tensor.shape[0]
    permutation = torch.randperm(batch_size)
    return_dict = {}
    for key, tensor in tensor_dict.items():
        if tensor is not None:
            if key == "completions_text":
                return_dict[key] = [tensor[i] for i in permutation.tolist()]
            else:
                return_dict[key] = tensor[permutation]
        else:
            return_dict[key] = None
    return return_dict


def nanmin(tensor: torch.Tensor) -> torch.Tensor:
    if torch.isnan(tensor).all():
        return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
    return torch.min(tensor[~torch.isnan(tensor)])


def nanmax(tensor: torch.Tensor) -> torch.Tensor:
    if torch.isnan(tensor).all():
        return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
    return torch.max(tensor[~torch.isnan(tensor)])


def identity(x):
    """Do we really need docs for this?"""
    return x


class GRPOTrainer(Trainer):
    _tag_names = ["trl", "grpo"]

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: Optional[GRPOConfig] = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
    ):
        # Models
        # Trained model
        model_init_kwargs = args.model_init_kwargs or {}
        model_id = model.config._name_or_path

        # Enable gradient checkpointing if requested
        if args.gradient_checkpointing:
            model = self._enable_gradient_checkpointing(model, args)

        # Processing class
        if processing_class.tokenizer.pad_token is None:
            processing_class.tokenizer.pad_token = processing_class.tokenizer.eos_token

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        self.reward_func_names = []
        for i, reward_func in enumerate(reward_funcs):
            self.reward_func_names.append(reward_funcs[i].__name__)
        self.reward_funcs = reward_funcs

        # Reward weights
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match number of reward "
                    f"functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        self.num_generations = args.num_generations  # = G in the GRPO paper
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.top_k = args.top_k
        self.min_p = args.min_p
        self.repetition_penalty = args.repetition_penalty
        self.use_liger_loss = args.use_liger_loss
        self.loss_type = args.loss_type
        self.scale_rewards = args.scale_rewards
        self.mask_truncated_completions = args.mask_truncated_completions
        self.use_vllm = args.use_vllm
        self.vllm_mode = args.vllm_mode
        self.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization  # only applies to colocation mode
        self.vllm_tensor_parallel_size = args.vllm_tensor_parallel_size  # only applies to colocation mode

        # Datasets
        self.shuffle_dataset = args.shuffle_dataset

        if (
            isinstance(train_dataset, IterableDataset)
            or isinstance(eval_dataset, IterableDataset)
            or (
                isinstance(eval_dataset, dict) and any(isinstance(ds, IterableDataset) for ds in eval_dataset.values())
            )
        ):
            # See https://github.com/huggingface/trl/issues/3213
            raise NotImplementedError(
                "Iterable datasets are not yet supported in GRPOTrainer. Please use a standard dataset instead."
            )

        # Multi-step
        self.num_iterations = args.num_iterations  # = 𝜇 in the GRPO paper
        self.epsilon_low = args.epsilon
        self.epsilon_high = args.epsilon_high if args.epsilon_high is not None else args.epsilon
        # Tracks the number of iterations (forward + backward passes), including those within a grad accum cycle
        self._step = 0
        # Buffer the batch to reuse generated outputs across multiple updates. For more details, see
        # `_get_train_sampler` and `_prepare_inputs`.
        self._buffered_inputs = None

        super().__init__(
            model=model,
            args=args,
            data_collator=identity,  # No data collation is needed in GRPO
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        # Reference model
        self.beta = args.beta
        # RLTR no need ref_model
        self.ref_model = None

        # Disable dropout in the models
        if args.disable_dropout:
            disable_dropout_in_model(model)

        # Initialize the metrics
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0
        self.log_completions = args.log_completions
        self.wandb_log_unique_prompts = args.wandb_log_unique_prompts
        self.num_completions_to_print = args.num_completions_to_print
        # maxlen is set to the total number of forward passes per step. This value of `maxlen` ensures we log only the
        # final optimization step.
        maxlen = self.accelerator.num_processes * args.per_device_train_batch_size * args.steps_per_generation
        self._textual_logs = {
            "prompt": deque(maxlen=maxlen),
            "completion": deque(maxlen=maxlen),
            "rewards": defaultdict(lambda: deque(maxlen=maxlen)),
            "advantages": deque(maxlen=maxlen),
        }

        # Ensure each process receives a unique seed to prevent duplicate completions when generating with
        # transformers if num_generations exceeds per_device_train_batch_size. We could skip it if we use vLLM, but
        # it's safer to set it in all cases.
        set_seed(args.seed, device_specific=True)

        if is_vllm_available():
            raise ImportError(
                "vLLM is not available and `use_vllm` is set to True. Please install vLLM with "
                "`pip install vllm` to use it."
            )

        # RLTR模型本地部署
        generation_kwargs = {
            "max_new_tokens": self.max_completion_length,
            "do_sample": True,
            "pad_token_id": processing_class.tokenizer.pad_token_id,
            "bos_token_id": processing_class.tokenizer.bos_token_id,
            "eos_token_id": processing_class.tokenizer.eos_token_id,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repetition_penalty": self.repetition_penalty,
            "cache_implementation": args.cache_implementation,
        }
        if args.generation_kwargs is not None:
            generation_kwargs.update(args.generation_kwargs)
        self.generation_config = GenerationConfig(**generation_kwargs)

        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        # Add tags to the model
        self.model.add_model_tags(self._tag_names)

        cfg_prune = getattr(self.args, "use_pruning_adaptor_grpo", None)
        um0 = self.accelerator.unwrap_model(self.model)
        core0 = getattr(um0, "model", None)
        has_pruning = core0 is not None and getattr(core0, "pruning_adaptor", None) is not None
        if cfg_prune is True and not has_pruning:
            raise ValueError("use_pruning_adaptor_grpo=True 但当前模型没有 pruning_adaptor。")
        self.pruning_grpo_active = bool(has_pruning if cfg_prune is None else cfg_prune)
        self._pruning_retain_backward_graph = False
        if self.pruning_grpo_active:
            if self.use_vllm:
                raise NotImplementedError("剪枝 GRPO 当前仅支持 transformers generate，请将 use_vllm 设为 False。")
            if self.use_liger_loss:
                warnings.warn("剪枝 GRPO 不支持 liger fused loss，已改用 mask log-prob 损失。")
                self.use_liger_loss = False
            for pn, pv in um0.named_parameters():
                pv.requires_grad = "pruning_adaptor" in pn

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            # Images live inside `prompts` as JPEG bytes; do not keep `image` (HF Image decode is slow).
            self._signature_columns = [
                "prompts",
                "answer",
                "image_path",
                "image_size",
                "target_bboxes",
                "source",
                "sample_type",
                "reward_type",
            ]

    # This method overrides `Trainer.get_train_dataloader` to support our custom batching strategy.
    # Instead of returning a standard per-step batch (i.e., `per_device_batch_size), our dataloader loads an
    # *generation* batch (i.e., `per_device_batch_size × steps_per_generation`). This allows us to generate completions
    # once every steps_per_generation step—rather than once per accumulation step—which is significantly more
    # efficient. The only change from the original implementation is multiplying the batch size by
    # `steps_per_generation`. Thus, `_prepare_inputs` is called with this *generation* batch, and it handles the
    # splitting internally.
    # Maintenance note: This method is a copy-paste of the original `Trainer.get_train_dataloader` with only one line
    # modification. As a result, some parts of the method aren't relevant to GRPO, but we keep them to stay one line
    # apart from the super method, ensuring easier maintenance in the future.
    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        dataloader_params = {
            "batch_size": self._train_batch_size * self.args.steps_per_generation,  # < this is the change
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_train_sampler()
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            if version.parse(transformers.__version__) >= version.parse("4.52.0"):
                # from transformers 4.52.0, the `seed_worker` requires the `num_workers` and `rank` arguments
                dataloader_params["worker_init_fn"] = partial(
                    seed_worker, num_workers=self.args.dataloader_num_workers, rank=self.args.process_index
                )
            else:
                dataloader_params["worker_init_fn"] = seed_worker
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))

    def _get_train_sampler(self, dataset: Optional[Dataset] = None) -> Sampler:
        # Returns a sampler that
        # 1. ensures each prompt is repeated across multiple processes. This guarantees that identical prompts are
        #    distributed to different GPUs, allowing rewards to be computed and normalized correctly within each prompt
        #    group. Using the same seed across processes ensures consistent prompt assignment, preventing discrepancies
        #    in group formation.
        # 2. repeats the batch multiple times to allow reusing generations across multiple updates. Refer to
        #    _prepare_inputs to see how the generations are stored and reused.

        # In the following figure, the values are the prompt indices. The first row shows the first sampled batch, the
        # second row shows the second sampled batch, and so on.
        #
        #                                      |   GPU 0  |   GPU 1  |
        #
        #                 global_step   step    <-───>  num_generations=2
        #                                       <-───────> per_device_train_batch_size=3
        #  grad_accum    ▲  ▲  0          0     0   0   1   1   2   2   <- Generate for the first `steps_per_generation` (prompts 0 to 11); store the completions; use the first slice to compute the loss
        #     =2         ▼  |  0          1     3   3   4   4   5   5   <- Take the stored generations and use the second slice to compute the loss
        #                   |
        #                   |  1          2     6   6   7   7   8   8   <- Take the stored generations and use the third slice to compute the loss
        #  steps_per_gen=4  ▼  1          3     9   9  10  10  11  11   <- Take the stored generations and use the fourth slice to compute the loss
        #
        #                      2          4    12  12  13  13  14  14   <- Generate for the second `steps_per_generation` (prompts 12 to 23); store the completions; use the first slice to compute the loss
        #                      2          5    15  15  16  16  17  17   <- Take the stored generations and use the second slice to compute the loss
        #                                          ...
        if dataset is None:
            dataset = self.train_dataset
        return RepeatSampler(
            data_source=dataset,
            mini_repeat_count=self.num_generations,
            batch_size=self.args.generation_batch_size // self.num_generations,
            repeat_count=self.num_iterations * self.args.steps_per_generation,
            shuffle=self.shuffle_dataset,
            seed=self.args.seed,
        )

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        # 使用顺序采样器
        return SequentialSampler(
            data_source=eval_dataset
        )

    def _enable_gradient_checkpointing(self, model: PreTrainedModel, args: GRPOConfig) -> PreTrainedModel:
        """Enables gradient checkpointing for the model."""
        # Ensure use_cache is disabled
        model.config.use_cache = False
        # Enable gradient checkpointing on the base model for PEFT
        if is_peft_model(model):
            model.base_model.gradient_checkpointing_enable()
        # Enable gradient checkpointing for non-PEFT models
        else:
            model.gradient_checkpointing_enable()
        gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs or {}
        use_reentrant = (
            "use_reentrant" not in gradient_checkpointing_kwargs or gradient_checkpointing_kwargs["use_reentrant"]
        )
        if use_reentrant:
            model.enable_input_require_grads()
        return model

    @profiling_decorator
    def _get_last_hidden_state(self, unwrapped_model, input_ids, attention_mask, logits_to_keep=None):
        if is_peft_model(unwrapped_model):
            unwrapped_model = unwrapped_model.base_model.model
        last_hidden_state = unwrapped_model.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        last_hidden_state = last_hidden_state[:, :-1, :]  # (B, L-1, H)
        if logits_to_keep is not None:
            last_hidden_state = last_hidden_state[:, -logits_to_keep:, :]  # (B, logits_to_keep, H)
        return last_hidden_state

    # Get the per-token log probabilities for the completions for the model and the reference model
    @profiling_decorator
    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None) -> torch.Tensor:
        batch_size = batch_size or input_ids.size(0)  # Chunk inputs into smaller batches to reduce memory peak
        all_logps = []
        for i in range(0, input_ids.size(0), batch_size):
            input_ids_batch = input_ids[i : i + batch_size]
            attention_mask_batch = attention_mask[i : i + batch_size]

            # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded
            logits = model(
                input_ids=input_ids_batch, attention_mask=attention_mask_batch, logits_to_keep=logits_to_keep + 1
            ).logits
            logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
            input_ids_batch = input_ids_batch[:, -logits_to_keep:]
            # Divide logits by sampling temperature.
            # See https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo#policy-training-implementation-details
            logits = logits / self.temperature
            logps = selective_log_softmax(logits, input_ids_batch)  # compute logprobs for the input tokens
            all_logps.append(logps)
        return torch.cat(all_logps, dim=0)

    def _get_eval_inputs(
            self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ):
        # ========== 1. 反序列化图像 + 清理空字段（保留原逻辑） ==========
        for sample in inputs:
            self._deserialize_messages_content_images_to_pil(sample["prompts"])

        messages = [x["prompts"] for x in inputs]
        for conv in messages:
            for msg in conv:
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for part in content:
                    if isinstance(part, dict):
                        if part.get("text") is None:
                            part.pop("text", None)
                        if part.get("image") is None:
                            part.pop("image", None)

        label_texts = [x["answer"] for x in inputs]

        # ========== 2. 生成每个样本的 prompt 文本（注意：循环里要用 item，不是 messages） ==========
        prompt_texts = []
        for item in messages:
            p = self.processing_class.apply_chat_template(
                item,                          # ← 原代码这里写成了 messages，是 bug
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_texts.append(p)

        # ========== 3. 单独 tokenize label，拿到每个样本的 label_len ==========
        tokenizer = self.processing_class.tokenizer
        label_ids_list = [
            tokenizer(lt, add_special_tokens=False).input_ids for lt in label_texts
        ]
        label_lens = [len(ids) for ids in label_ids_list]

        # ========== 4. 把 label 拼到 prompt 文本后面，整体过 processor ==========
        full_texts = [p + l for p, l in zip(prompt_texts, label_texts)]

        # 用 processor 直接处理拼接后的文本 + 图像
        # 注意：apply_chat_template 只能处理 messages 结构，拼了 label 之后不再是 messages，
        # 所以这里改成直接调 processor()，并手动传 images
        # 从 messages 里抽图像（Qwen-VL 系列用 qwen_vl_utils.process_vision_info）
        from qwen_vl_utils import process_vision_info
        image_inputs, video_inputs = process_vision_info(messages)

        inputs_features = self.processing_class(
            text=full_texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            padding_side="left",
            return_tensors="pt",
        )

        inputs_features = super()._prepare_inputs(inputs_features)

        input_ids = inputs_features["input_ids"]
        attention_mask = inputs_features["attention_mask"]
        mm_token_type_ids = inputs_features.get("mm_token_type_ids")
        pixel_values = inputs_features["pixel_values"]
        image_grid_thw = inputs_features["image_grid_thw"]
        # print(f"pixel_values shape: {pixel_values.shape}")

        if pixel_values is None:
            raise ValueError("剪枝 GRPO 需要 pixel_values（图像输入），请检查 processor / 模板。")

        # ========== 5. 截断处理（注意：截断不能切到 label！） ==========
        if self.max_prompt_length is not None:
            # 原来直接 [:, -max_prompt_length:]，会把 label 也一起切掉
            # 正确做法：保证 label 完整保留，只截 prompt 部分
            max_total = self.max_prompt_length + max(label_lens)
            if input_ids.shape[1] > max_total:
                input_ids = input_ids[:, -max_total:]
                attention_mask = attention_mask[:, -max_total:]
                if mm_token_type_ids is not None:
                    mm_token_type_ids = mm_token_type_ids[:, -max_total:]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "label_lens": label_lens,            # ← 关键：后面切 logits 要用
            "label_ids_list": label_ids_list,    # ← 可选：算 NLL 或验证用
        }

    def _build_gt_teacher_forcing_batch(
        self,
        inputs: list[dict[str, Union[torch.Tensor, Any]]],
        num_generations: int,
        expected_batch_size: int,
    ) -> dict[str, Optional[torch.Tensor]]:
        """Build image + prompt + ground-truth answer teacher-forcing batch aligned with visual_mask_rows."""
        g = num_generations
        if len(inputs) == expected_batch_size:
            unique_inputs = [inputs[i] for i in range(0, expected_batch_size, g)]
        else:
            unique_inputs = inputs

        for sample in unique_inputs:
            self._deserialize_messages_content_images_to_pil(sample["prompts"])

        messages = [x["prompts"] for x in unique_inputs]
        for conv in messages:
            for msg in conv:
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for part in content:
                    if isinstance(part, dict):
                        if part.get("text") is None:
                            part.pop("text", None)
                        if part.get("image") is None:
                            part.pop("image", None)

        label_texts = [x.get("answer", "") for x in unique_inputs]

        # Match generate path tokenization so image placeholder count aligns with imb_full.
        prompt_features = self.processing_class.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            padding=True,
            padding_side="left",
            return_tensors="pt",
        )
        prompt_features = super()._prepare_inputs(prompt_features)

        prompt_ids = prompt_features["input_ids"]
        prompt_attention_mask = prompt_features["attention_mask"]
        mm_token_type_ids = prompt_features.get("mm_token_type_ids")
        pixel_values = prompt_features["pixel_values"]
        image_grid_thw = prompt_features["image_grid_thw"]

        if pixel_values is None:
            raise ValueError("attention consistency reward 需要 pixel_values，请检查 processor / 模板。")

        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_attention_mask = prompt_attention_mask[:, -self.max_prompt_length :]
            if mm_token_type_ids is not None:
                mm_token_type_ids = mm_token_type_ids[:, -self.max_prompt_length :]

        tokenizer = self.processing_class.tokenizer
        device = self.accelerator.device
        prompt_ids = prompt_ids.to(device)
        prompt_attention_mask = prompt_attention_mask.to(device)
        pixel_values = pixel_values.to(device)
        image_grid_thw = image_grid_thw.to(device)
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids.to(device)

        answer_ids_list = [
            tokenizer(lt, add_special_tokens=False).input_ids for lt in label_texts
        ]
        max_answer_len = max((len(ids) for ids in answer_ids_list), default=0)
        pad_id = tokenizer.pad_token_id
        answer_ids = torch.full(
            (len(unique_inputs), max_answer_len),
            pad_id,
            dtype=prompt_ids.dtype,
            device=device,
        )
        answer_mask = torch.zeros(
            (len(unique_inputs), max_answer_len),
            dtype=prompt_attention_mask.dtype,
            device=device,
        )
        for i, ids in enumerate(answer_ids_list):
            if not ids:
                continue
            answer_ids[i, : len(ids)] = torch.tensor(ids, dtype=prompt_ids.dtype, device=device)
            answer_mask[i, : len(ids)] = 1

        input_ids = torch.cat([prompt_ids, answer_ids], dim=1)
        attention_mask = torch.cat([prompt_attention_mask, answer_mask], dim=1)
        if mm_token_type_ids is not None:
            answer_mm = torch.zeros_like(answer_ids)
            mm_token_type_ids = torch.cat([mm_token_type_ids, answer_mm], dim=1)

        if g > 1:
            num_vis_u = torch.prod(image_grid_thw, dim=1).tolist()
            pv_chunks = torch.split(pixel_values, num_vis_u)
            pixel_values = torch.cat([chunk for chunk in pv_chunks for _ in range(g)], dim=0)
            input_ids = input_ids.repeat_interleave(g, dim=0)
            attention_mask = attention_mask.repeat_interleave(g, dim=0)
            image_grid_thw = image_grid_thw.repeat_interleave(g, dim=0)
            if mm_token_type_ids is not None:
                mm_token_type_ids = mm_token_type_ids.repeat_interleave(g, dim=0)

        if input_ids.size(0) != expected_batch_size:
            raise ValueError(
                f"teacher-forcing batch 大小 {input_ids.size(0)} 与 visual_mask_rows "
                f"batch {expected_batch_size} 不一致。"
            )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "mm_token_type_ids": mm_token_type_ids,
        }

    @staticmethod
    def _build_tf_visual_mask_rows(
        vl_core: nn.Module,
        visual_mask_rows: torch.Tensor,
        old_image_token_bool: torch.Tensor,
        tf_batch: dict[str, Optional[torch.Tensor]],
    ) -> torch.Tensor:
        """Map prompt-length visual_mask_rows onto teacher-forcing [B, S] sequence."""
        _, tf_image_token_bool = vl_core.build_inputs_embeds_for_pruning_policy(
            tf_batch["input_ids"],
            tf_batch["pixel_values"],
            tf_batch["image_grid_thw"],
        )
        input_ids = tf_batch["input_ids"]
        device = input_ids.device
        batch_size, seq_len = input_ids.shape

        tf_visual_mask_rows = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)
        old_image_token_bool = old_image_token_bool.to(device=device, dtype=torch.bool)

        for row in range(batch_size):
            old_img = old_image_token_bool[row]
            new_img = tf_image_token_bool[row].to(device=device, dtype=torch.bool)
            old_vis_count = int(old_img.sum().item())
            new_vis_count = int(new_img.sum().item())
            if old_vis_count != new_vis_count:
                raise RuntimeError(
                    f"row {row}: old visual token count {old_vis_count} != "
                    f"teacher-forcing visual token count {new_vis_count}"
                )
            if old_vis_count > 0:
                old_keep = visual_mask_rows[row, old_img].to(device=device, dtype=torch.bool)
                tf_visual_mask_rows[row, new_img] = old_keep

        assert tf_visual_mask_rows.shape == input_ids.shape
        assert tf_visual_mask_rows.dtype == torch.bool
        assert tf_visual_mask_rows.device == input_ids.device
        for row in range(batch_size):
            old_count = int(old_image_token_bool[row].sum().item())
            new_count = int(tf_image_token_bool[row].sum().item())
            assert old_count == new_count, (
                f"row {row}: old_image_token_bool.sum()={old_count} != "
                f"tf_image_token_bool.sum()={new_count}"
            )

        return tf_visual_mask_rows

    def _should_compute_attention_consistency(self) -> bool:
        if "attention_consistency_reward" not in self.reward_func_names:
            return False
        idx = self.reward_func_names.index("attention_consistency_reward")
        return float(self.reward_weights[idx].item()) != 0.0

    def _compute_attention_consistency_rewards(
        self,
        model: nn.Module,
        inputs: list[dict[str, Union[torch.Tensor, Any]]],
        visual_mask_rows: torch.Tensor,
        old_image_token_bool: torch.Tensor,
        num_generations: int,
    ) -> list[float]:
        """Full vs masked decoder attention L2 consistency; reward = 1 / (1 + dist)."""
        batch_size = int(visual_mask_rows.size(0))
        if not self._should_compute_attention_consistency():
            return [0.0] * batch_size

        unwrapped_model = self.accelerator.unwrap_model(model)
        vl_core = unwrapped_model.model
        expected_batch_size = int(visual_mask_rows.size(0))

        saved_visual_mask = vl_core.visual_mask
        saved_trainer_flag = vl_core._pruning_masks_from_trainer
        root_was_training = unwrapped_model.training

        tf_batch = self._build_gt_teacher_forcing_batch(inputs, num_generations, expected_batch_size)
        tf_visual_mask_rows = self._build_tf_visual_mask_rows(
            vl_core, visual_mask_rows, old_image_token_bool, tf_batch
        )
        forward_kwargs: dict[str, Any] = {
            "input_ids": tf_batch["input_ids"],
            "attention_mask": tf_batch["attention_mask"],
            "pixel_values": tf_batch["pixel_values"],
            "image_grid_thw": tf_batch["image_grid_thw"],
            "output_attentions": True,
            "use_cache": False,
            "rltr_disable_physical_drop": True,
        }
        if tf_batch.get("mm_token_type_ids") is not None:
            forward_kwargs["mm_token_type_ids"] = tf_batch["mm_token_type_ids"]

        try:
            unwrapped_model.eval()
            with torch.no_grad():
                # True no-mask: visual_mask=None and skip eval-time auto mask recompute.
                vl_core.visual_mask = None
                vl_core._pruning_masks_from_trainer = True
                full_outputs = unwrapped_model(**forward_kwargs)

                vl_core.visual_mask = tf_visual_mask_rows
                vl_core._pruning_masks_from_trainer = True
                mask_outputs = unwrapped_model(**forward_kwargs)

            if full_outputs.attentions is None or mask_outputs.attentions is None:
                raise RuntimeError(
                    "attention consistency reward 需要 outputs.attentions，但 forward 返回 None。"
                )

            full_attn = full_outputs.attentions[-1]
            mask_attn = mask_outputs.attentions[-1]
            seq_len = tf_batch["input_ids"].shape[1]

            if full_attn is None or mask_attn is None:
                raise RuntimeError("最后一层 decoder attention 为 None。")
            if full_attn.shape != mask_attn.shape:
                raise RuntimeError(
                    f"full/mask attention shape 不一致: {tuple(full_attn.shape)} vs {tuple(mask_attn.shape)}"
                )
            if full_attn.ndim != 4:
                raise RuntimeError(f"期望 4D attention，得到 ndim={full_attn.ndim}")
            assert full_attn.shape[-1] == mask_attn.shape[-1] == seq_len
            assert full_attn.shape[-2] == seq_len

            full_score = full_attn.float().mean(dim=1).mean(dim=-2)
            mask_score = mask_attn.float().mean(dim=1).mean(dim=-2)
            dist = torch.norm(full_score - mask_score, p=2, dim=-1)
            rewards = 1.0 / (1.0 + dist)

            if (
                self.accelerator.is_main_process
                and getattr(self, "_attn_consistency_debug_print_count", 0) < 3
            ):
                print(
                    f"[attention_consistency] tf_mask={tuple(tf_visual_mask_rows.shape)} "
                    f"full_attn={tuple(full_attn.shape)} "
                    f"score={tuple(full_score.shape)} dist_mean={dist.mean().item():.4f} "
                    f"reward_mean={rewards.mean().item():.4f}",
                    flush=True,
                )
                self._attn_consistency_debug_print_count = (
                    getattr(self, "_attn_consistency_debug_print_count", 0) + 1
                )

            return rewards.detach().cpu().tolist()
        finally:
            vl_core.visual_mask = saved_visual_mask
            vl_core._pruning_masks_from_trainer = saved_trainer_flag
            if root_was_training:
                unwrapped_model.train()
            else:
                unwrapped_model.eval()


    @profiling_decorator
    def _prepare_inputs(
        self, generation_batch: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        mode = "train" if self.model.training else "eval"
        if mode == "train":
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self._step % generate_every == 0 or self._buffered_inputs is None:
                # self._buffered_inputs=None can occur when resuming from a checkpoint
                generation_batch = self._generate_and_score_completions(generation_batch)
                generation_batch = shuffle_tensor_dict(generation_batch)
                self._buffered_inputs = split_tensor_dict(generation_batch, self.args.steps_per_generation)
            slice_idx = self._step % self.args.steps_per_generation
            inputs = self._buffered_inputs[slice_idx]
            # 剪枝 adaptor 的 mask_log_probs 来自同一前向：`split_tensor_dict` 的切片共用一张 autograd 图。
            # 除本周期最后一次 backward 外需 retain_graph，否则会报第二次 backward。
            if getattr(self, "pruning_grpo_active", False):
                self._pruning_retain_backward_graph = slice_idx != self.args.steps_per_generation - 1
            self._step += 1
        else:
            self._pruning_retain_backward_graph = False
            # In evaluation, there is neither batch grouping for generation, nor multiple iterations, hence
            # local generation batch == local eval batch
            inputs = self._get_eval_inputs(generation_batch)
        return inputs

    @profiling_decorator
    def _calculate_rewards(
        self,
        inputs,
        completions_text: list[str],
        completion_ids_list: list[list[int]],
        pruning_context: Optional[dict[str, Any]] = None,
    ):
        device = self.accelerator.device

        solutions = [x.get("answer", "") for x in inputs]

        reward_kwargs = {
            "solutions": solutions,
            "solution": solutions,
            "target_bboxes": [x.get("target_bboxes", []) for x in inputs],
            "image_sizes": [x.get("image_size", []) for x in inputs],
        }

        rewards_per_func = torch.zeros(
            len(solutions),
            len(self.reward_funcs),
            device=device,
        )

        for i, (reward_func, reward_func_name) in enumerate(
            zip(self.reward_funcs, self.reward_func_names)
        ):
            with profiling_context(self, reward_func_name):
                if getattr(reward_func, "needs_pruning_context", False):
                    if pruning_context is None:
                        output_reward_func = [0.0] * len(solutions)
                    else:
                        call_kwargs = dict(reward_kwargs)
                        call_kwargs.update(pruning_context)
                        call_kwargs.setdefault("inputs", inputs)

                        output_reward_func = reward_func(
                            completions=completions_text,
                            **call_kwargs,
                        )
                else:
                    output_reward_func = reward_func(
                        completions=completions_text,
                        **reward_kwargs,
                    )

                output_reward_func = [
                    reward if reward is not None else torch.nan
                    for reward in output_reward_func
                ]

                rewards_per_func[:, i] = torch.tensor(
                    output_reward_func,
                    dtype=torch.float32,
                    device=device,
                )

        rewards_per_func = gather(rewards_per_func)
        return rewards_per_func
    @staticmethod
    def _to_pil_image_for_vllm(image_obj: Any) -> Any:
        if isinstance(image_obj, PILImage.Image):
            return image_obj.convert("RGB") if image_obj.mode != "RGB" else image_obj
        if isinstance(image_obj, dict):
            image_bytes = image_obj.get("bytes")
            image_path = image_obj.get("path")
            if image_bytes is not None:
                return PILImage.open(BytesIO(image_bytes)).convert("RGB")
            if image_path is not None:
                return PILImage.open(image_path).convert("RGB")
        return image_obj

    def _deserialize_messages_content_images_to_pil(self, messages: list[dict[str, Any]]) -> None:
        """Turn Dataset-serialized image payloads (e.g. {\"bytes\": ...}) into PIL.Image inside message parts."""
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "image":
                    continue
                if "image" not in part:
                    continue
                part["image"] = self._to_pil_image_for_vllm(part["image"])

    def _generate_and_score_completions_pruning_adaptor(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        """剪枝 adaptor GRPO：每个样本算一次 adaptor_delta，对 G 组生成各采样一次 mask+log_prob，再一次性 generate，损失为 -mean(A.detach() * log_prob)。"""
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        for sample in inputs:
            self._deserialize_messages_content_images_to_pil(sample["prompts"])

        messages = [x["prompts"] for x in inputs]
        for conv in messages:
            for msg in conv:
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for part in content:
                    if isinstance(part, dict):
                        if part.get("text") is None:
                            part.pop("text", None)
                        if part.get("image") is None:
                            part.pop("image", None)

        inputs_features = self.processing_class.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            padding=True,
            padding_side="left",
            return_tensors="pt",
        )
        inputs_features = super()._prepare_inputs(inputs_features)
        input_ids = inputs_features["input_ids"]
        attention_mask = inputs_features["attention_mask"]
        mm_token_type_ids = inputs_features["mm_token_type_ids"]
        pixel_values = inputs_features["pixel_values"]
        # print(f"pixel_values shape: {pixel_values.shape}")
        image_grid_thw = inputs_features["image_grid_thw"]

        if pixel_values is None:
            raise ValueError("剪枝 GRPO 需要 pixel_values（图像输入），请检查 processor / 模板。")

        if self.max_prompt_length is not None:
            input_ids = input_ids[:, -self.max_prompt_length :]
            attention_mask = attention_mask[:, -self.max_prompt_length :]

        g = self.num_generations
        b = input_ids.size(0)
        if b % g != 0:
            raise ValueError(f"本地 batch 大小 {b} 必须能被 num_generations={g} 整除。")
        b_uniq = b // g

        root = self.accelerator.unwrap_model(self.model)
        num_vis_full = torch.prod(image_grid_thw, dim=1).tolist()
        num_vis_u = [num_vis_full[j] for j in range(0, b, g)]
        input_ids_u = torch.stack([input_ids[j] for j in range(0, b, g)], dim=0)
        pixel_values_u = torch.split(pixel_values, num_vis_full)
        pixel_values_u = torch.cat([pixel_values_u[j] for j in range(0, b, g)])
        image_grid_thw_u = torch.stack([image_grid_thw[j] for j in range(0, b, g)], dim=0)

        vl_core = root.model
        importance_u, imb_u = vl_core.compute_pruning_importance(
            input_ids_u, pixel_values_u, image_grid_thw_u
        )

        # imb_u每个位置重复g次
        imb_full = imb_u.repeat_interleave(g, dim=0)
        visual_mask_rows = torch.zeros_like(imb_full, dtype=torch.bool)
        mask_log_probs = torch.zeros(b, device=device, dtype=importance_u.dtype)
        for gi in range(g):
            spatial_pool_u = _build_region_pool_masks(
                importance_u,
                image_grid_thw_u,
                num_vis_u,
                pool_ratio=getattr(self.args, "spatial_pool_ratio", 0.25),
                max_regions_per_side=getattr(self.args, "spatial_max_regions_per_side", 4),
                candidates_per_region=getattr(self.args, "spatial_candidates_per_region", 2),
            )

            flat_mask, log_p = vl_core.pruning_adaptor.compute_mask(
                importance_u,
                vl_core.keep_ratio,
                num_vis_u,
                training=self.model.training,
                gumbel_rank_temperature=getattr(self.args, "gumbel_rank_temperature", 1.0),
                spatial_pool_masks=spatial_pool_u,
                spatial_quota=getattr(self.args, "spatial_quota", 0.25),
                spatial_prior_alpha=getattr(self.args, "spatial_prior_alpha", 1.0),
                spatial_prior_bias=getattr(self.args, "spatial_prior_bias", 1.0),
            )
            per_sample_masks = torch.split(flat_mask, [i//4 for i in num_vis_u])
            for j in range(b_uniq):
                row = j * g + gi
                vis_idx = imb_full[row]
                visual_mask_rows[row, vis_idx] = per_sample_masks[j]
                mask_log_probs[row] = log_p[j]

        vl_core._pruning_masks_from_trainer = True
        vl_core.visual_mask = visual_mask_rows
        root_was_training = root.training
        root.eval()
        try:
            with unwrap_model_for_generation(
                self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
            ) as unwrapped_model:
                with (
                    FSDP.summon_full_params(self.model_wrapped, recurse=False)
                    if self.is_fsdp_enabled
                    else nullcontext()
                ):
                    prompt_completion_ids = unwrapped_model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                        mm_token_type_ids=mm_token_type_ids,
                        generation_config=self.generation_config,
                    )
        finally:
            root.train(root_was_training)
            vl_core._pruning_masks_from_trainer = False
            vl_core.visual_mask = None

        prompt_length = input_ids.size(1)
        prompt_ids = prompt_completion_ids[:, :prompt_length]
        completion_ids = prompt_completion_ids[:, prompt_length:]
        prompt_attention_mask = attention_mask

        is_eos = completion_ids == self.processing_class.tokenizer.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        completion_ids_list = [
            [tid.item() for tid, m in zip(row, mask_row) if m] for row, mask_row in zip(completion_ids, completion_mask)
        ]
        completion_lengths = completion_mask.sum(1)

        if self.mask_truncated_completions:
            truncated_completions = ~is_eos.any(dim=1)
            completion_mask = completion_mask * (~truncated_completions).unsqueeze(1).int()

        attention_mask = torch.cat([prompt_attention_mask, completion_mask], dim=1)

        completions_text = self.processing_class.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        attention_consistency_scores = self._compute_attention_consistency_rewards(
            self.model,
            inputs,
            visual_mask_rows,
            imb_full,
            self.num_generations,
        )
        rewards_per_func = self._calculate_rewards(
            inputs,
            completions_text,
            completion_ids_list,
            pruning_context={
                "inputs": inputs,
                "visual_mask_rows": visual_mask_rows,
                "imb_full": imb_full,
                "image_grid_thw": image_grid_thw,
                "num_generations": self.num_generations,
                "attention_consistency_scores": attention_consistency_scores,
            },
        )

        rewards = (
            rewards_per_func
            * self.reward_weights.to(device).unsqueeze(0)
        ).nansum(dim=1)

        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        is_std_zero = torch.isclose(std_grouped_rewards, torch.zeros_like(std_grouped_rewards))

        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards
        if self.scale_rewards:
            advantages = advantages / (std_grouped_rewards + 1e-4)

        process_slice = slice(
            self.accelerator.process_index * len(messages),
            (self.accelerator.process_index + 1) * len(messages),
        )
        all_process_advantages = advantages.clone()
        advantages = advantages[process_slice]

        if mode == "train":
            self.state.num_input_tokens_seen += self.accelerator.gather(attention_mask.sum()).sum().item()
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        agg_completion_lengths = self.accelerator.gather(completion_lengths)
        self._metrics[mode]["completions/mean_length"].append(agg_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_length"].append(agg_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_length"].append(agg_completion_lengths.float().max().item())

        agg_terminated_with_eos = self.accelerator.gather(is_eos.any(dim=1))
        term_completion_lengths = agg_completion_lengths[agg_terminated_with_eos]
        clipped_completions_ratio = 1 - len(term_completion_lengths) / len(agg_completion_lengths)
        self._metrics[mode]["completions/clipped_ratio"].append(clipped_completions_ratio)
        if len(term_completion_lengths) == 0:
            term_completion_lengths = torch.zeros(1, device=device)
        self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_terminated_length"].append(term_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_terminated_length"].append(term_completion_lengths.float().max().item())

        for i, reward_func_name in enumerate(self.reward_func_names):
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(mean_rewards)
            std_rewards = nanstd(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/std"].append(std_rewards)
        self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())

        prompts_text = self.processing_class.tokenizer.batch_decode(prompt_ids, skip_special_tokens=True)
        self._textual_logs["prompt"].extend(gather_object(prompts_text))
        self._textual_logs["completion"].extend(gather_object(completions_text))
        for i, name in enumerate(self.reward_func_names):
            self._textual_logs["rewards"][name].extend(rewards_per_func[:, i].tolist())
        self._textual_logs["advantages"].extend(all_process_advantages.tolist())

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_attention_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "advantages": advantages,
            "mask_log_probs": mask_log_probs,
            "old_per_token_logps": None,
            "ref_per_token_logps": None,
            "completions_text": completions_text,
        }

    def _generate_and_score_completions(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        if getattr(self, "pruning_grpo_active", False):
            return self._generate_and_score_completions_pruning_adaptor(inputs)
        else:
            raise ValueError("`pruning_grpo_active` 应该一直被设置为True")

    def training_step(
        self,
        model: nn.Module,
        inputs: dict[str, Union[torch.Tensor, Any]],
        num_items_in_batch: Optional[torch.Tensor | int] = None,
    ) -> torch.Tensor:
        """与 `Trainer.training_step` 相同，仅在剪枝 GRPO 时给 `backward` 注入 `retain_graph`。"""
        if not getattr(self, "pruning_grpo_active", False):
            return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)

        # 由于在`_prepare_inputs`中，`split_tensor_dict`把`mask_log_probs`给分开了
        # 计算图在多步反向传播求梯度的时候被清理了，这里需要它别清理
        accel = self.accelerator
        orig_backward = accel.backward

        def _backward_with_pruning_retain(loss, *args, **kwargs):
            kwargs.setdefault("retain_graph", getattr(self, "_pruning_retain_backward_graph", False))
            return orig_backward(loss, *args, **kwargs)

        accel.backward = _backward_with_pruning_retain  # type: ignore[method-assign]
        try:
            return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        finally:
            accel.backward = orig_backward  # type: ignore[method-assign]

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")
        if getattr(self, "pruning_grpo_active", False):
            advantages = inputs["advantages"]
            logp = inputs["mask_log_probs"]
            return -(advantages.detach() * logp).mean()
        if self.use_liger_loss:
            # Compute the loss using the liger grpo loss
            unwrapped_model = self.accelerator.unwrap_model(model)
            return self._forward_redirection(model, unwrapped_model, self.compute_liger_loss, unwrapped_model, inputs)
        else:
            return self._compute_loss(model, inputs)

    def _compute_loss(self, model, inputs):
        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens

        per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        # Compute the KL divergence between the model and the reference model
        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )

        # Compute the loss
        advantages = inputs["advantages"]
        # When using num_iterations == 1 and steps_per_generation <= gradient_accumulation_steps
        # old_per_token_logps == per_token_logps, so we can skip it's computation
        # (see _generate_and_score_completions) and use per_token_logps.detach() instead.
        old_per_token_logps = (
            per_token_logps.detach() if inputs["old_per_token_logps"] is None else inputs["old_per_token_logps"]
        )
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        # Two-sided clipping
        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)

        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.loss_type == "grpo":
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Log the metrics
        mode = "train" if self.model.training else "eval"

        if self.beta != 0.0:
            mean_kl = (per_token_kl * completion_mask).sum() / completion_mask.sum()
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())

        # Compute the clipped probability ratios
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = (is_low_clipped * completion_mask).sum() / completion_mask.sum()
        high_clip = (is_high_clipped * completion_mask).sum() / completion_mask.sum()
        clip_ratio = (is_region_clipped * completion_mask).sum() / completion_mask.sum()

        gathered_low_clip = self.accelerator.gather(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())
        return loss

    @profiling_decorator
    def get_eval_kl_loss(self, unwrapped_model: object, inputs: dict[str, Union[torch.Tensor, Any]]):
        # ========== 1. 准备 batch 输入（含 label） ==========
        eval_inputs = inputs.copy()  # 避免修改原输入
        label_lens = eval_inputs.pop("label_lens")
        label_ids_list = eval_inputs.pop("label_ids_list", None)

        # 组装 forward kwargs
        forward_kwargs = dict(
            input_ids=eval_inputs["input_ids"],
            attention_mask=eval_inputs["attention_mask"],
            pixel_values=eval_inputs["pixel_values"],
            image_grid_thw=eval_inputs["image_grid_thw"],
        )
        if eval_inputs.get("mm_token_type_ids") is not None:
            forward_kwargs["mm_token_type_ids"] = eval_inputs["mm_token_type_ids"]

        # ========== 2. 记录原始 keep_ratio，准备两次 forward ==========
        ori_keep_ratio = unwrapped_model.model.keep_ratio

        # ----- 第一次：剪枝模型（Q）-----
        unwrapped_model.model.keep_ratio = ori_keep_ratio
        out_q = unwrapped_model(**forward_kwargs)
        logits_q = out_q.logits   # [B, seq_len, vocab]

        # ----- 第二次：完整模型（P，参考分布）-----
        unwrapped_model.model.keep_ratio = 1.0
        out_p = unwrapped_model(**forward_kwargs)
        logits_p = out_p.logits

        # 恢复原始 keep_ratio，避免污染后续 step
        unwrapped_model.model.keep_ratio = ori_keep_ratio

        # ========== 3. 在 label 区间切片并算 KL ==========
        B = logits_p.shape[0]
        kl_per_sample = []

        for i in range(B):
            n = label_lens[i]
            # left padding 下，label 在末尾，预测 label 的 logits 在 [-n-1 : -1]
            lp = logits_p[i, -n - 1 : -1, :].float()
            lq = logits_q[i, -n - 1 : -1, :].float()

            log_p = F.log_softmax(lp, dim=-1)
            log_q = F.log_softmax(lq, dim=-1)
            p = log_p.exp()

            # KL(P || Q) = Σ P * (log P - log Q)
            kl_tokens = (p * (log_p - log_q)).sum(dim=-1)   # [n]
            kl_per_sample.append(kl_tokens.mean())           # 每个样本 token 平均

        # 释放显存
        del logits_p, logits_q, out_p, out_q
        torch.cuda.empty_cache()   # 把 caching allocator 的空闲块还给驱动
        
        # [B] -> 标量在外面由 .mean() 处理
        loss = torch.stack(kl_per_sample)
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: Optional[list[str]] = None):
        unwrapped_model = self.accelerator.unwrap_model(model)
        inputs = self._prepare_inputs(inputs)

        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.get_eval_kl_loss(unwrapped_model, inputs)
            loss = loss.mean().detach()

        return loss, None, None

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        mode = "train" if self.model.training else "eval"

        # ========== eval 模式：只 log 传入的标准指标，跳过 train 的聚合逻辑 ==========
        if mode == "eval":
            # logs 里已经是 {'eval_loss': ..., 'eval_runtime': ..., ...}
            # 直接交给父类记录即可
            super().log(logs, start_time)
            # 清理 eval 侧可能残留的 _metrics（避免下次切到 train 时混入）
            self._metrics[mode].clear()
            return

        # ========== train 模式：保持原有逻辑 ==========
        metrics = {key: sum(val) / len(val) for key, val in self._metrics[mode].items()}
        logs = {**logs, **metrics}
        super().log(logs, start_time)
        self._metrics[mode].clear()

        if self.accelerator.is_main_process and self.log_completions:
            if is_rich_available():
                print_prompt_completions_sample(
                    self._textual_logs["prompt"],
                    self._textual_logs["completion"],
                    self._textual_logs["rewards"],
                    self._textual_logs["advantages"],
                    self.state.global_step,
                    self.num_completions_to_print,
                )
            if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:
                import pandas as pd
                table = {
                    "step": [str(self.state.global_step)] * len(self._textual_logs["prompt"]),
                    "prompt": self._textual_logs["prompt"],
                    "completion": self._textual_logs["completion"],
                    **self._textual_logs["rewards"],
                    "advantage": self._textual_logs["advantages"],
                }
                df = pd.DataFrame(table)
                if self.wandb_log_unique_prompts:
                    df = df.drop_duplicates(subset=["prompt"])
                wandb.log({"completions": wandb.Table(dataframe=df)})

    # Ensure the model card is saved along with the checkpoint
    def _save_checkpoint(self, model, trial):
        if self.args.hub_model_id is None:
            model_name = Path(self.args.output_dir).name
        else:
            model_name = self.args.hub_model_id.split("/")[-1]
        self.create_model_card(model_name=model_name)
        super()._save_checkpoint(model, trial)

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        # normalize `tags` to a mutable set
        if tags is None:
            tags = set()
        elif isinstance(tags, str):
            tags = {tags}
        else:
            tags = set(tags)

        if hasattr(self.model.config, "unsloth_version"):
            tags.add("unsloth")

        tags.update(self._tag_names)

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            }
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
            trackio_url=None,
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))
