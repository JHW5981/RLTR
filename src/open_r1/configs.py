# coding=utf-8
# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import trl


@dataclass
class DatasetConfig:
    """Configuration for a dataset in a mixture."""

    id: str
    config: Optional[str] = None
    split: str = "train"
    columns: Optional[list[str]] = None
    weight: Optional[float] = None


@dataclass
class DatasetMixtureConfig:
    """Configuration for a mixture of datasets."""

    datasets: list[DatasetConfig]
    seed: int = 0
    test_split_size: Optional[float] = None


@dataclass
class ScriptArguments(trl.ScriptArguments):
    """
    Extended version of ScriptArguments with support for dataset mixtures.

    Args:
        dataset_mixture (`dict[str, Any]` or `None`, *optional*, defaults to `None`):
            Configuration for creating dataset mixtures with advanced options.
            Format:
              dataset_mixture:
                datasets:
                  - id: dataset_id1
                    config: config_name
                    columns:
                      - col1
                      - col2
                    weight: 0.5
                  - id: dataset_id2
                    config: config_name
                    columns:
                      - col1
                      - col2
                    weight: 0.5
                seed: 42
                test_split_size: 0.1
    """

    # Override the dataset_name to make it optional
    dataset_name: Optional[str] = field(
        default="/home/jihuawei/data/open-r1/Mixture-of-Thoughts", metadata={"help": "Dataset name. Can be omitted if using dataset_mixture."}
    )
    dataset_mixture: Optional[dict[str, Any]] = field(
        default=None,
        metadata={"help": "Configuration for creating dataset mixtures with advanced options like shuffling."},
    )
    dataset_prompt_column: str = field(
        default="prompt",
        metadata={"help": "Column to use as prompts for training."},
    )
    dataset_map_num_proc: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Parallel worker processes for HuggingFace `datasets.map` when building GRPO VL prompts "
                "(image resize, bbox draw). None or 1: single-process sequential (default). "
                "Integer > 1 sets `map(num_proc=...)`. Uses multiprocessing, not threads; uses more RAM."
            )
        },
    )

    def __post_init__(self):
        if self.dataset_name is None and self.dataset_mixture is None:
            raise ValueError("Either `dataset_name` or `dataset_mixture` must be provided")

        if self.dataset_mixture is not None:
            if not isinstance(self.dataset_mixture, dict) or "datasets" not in self.dataset_mixture:
                raise ValueError(
                    "dataset_mixture must be a dictionary with a 'datasets' key. "
                    "Expected format: {'datasets': [...], 'seed': int}"
                )

            datasets_list = []
            datasets_data = self.dataset_mixture.get("datasets", [])

            if isinstance(datasets_data, list):
                for dataset_config in datasets_data:
                    datasets_list.append(
                        DatasetConfig(
                            id=dataset_config.get("id"),
                            config=dataset_config.get("config"),
                            split=dataset_config.get("split", "train"),
                            columns=dataset_config.get("columns"),
                            weight=dataset_config.get("weight", 1.0),
                        )
                    )
            else:
                raise ValueError("'datasets' must be a list of dataset configurations")

            self.dataset_mixture = DatasetMixtureConfig(
                datasets=datasets_list,
                seed=self.dataset_mixture.get("seed", 0),
                test_split_size=self.dataset_mixture.get("test_split_size", None),
            )

            # Check that column names are consistent across all dataset configs
            columns_sets = [set(dataset.columns) for dataset in datasets_list if dataset.columns is not None]
            if columns_sets:
                first_columns = columns_sets[0]
                if not all(columns == first_columns for columns in columns_sets):
                    raise ValueError(
                        "Column names must be consistent across all dataset configurations in a mixture. "
                        f"Found different column sets: {[list(cols) for cols in columns_sets]}"
                    )


@dataclass
class RLTRModelConfig(trl.ModelConfig):
    """TRL ModelConfig with RLTR/Qwen3-VL–specific knobs (YAML / CLI)."""

    vision_token_keep_ratio: float = field(
        default=0.4,
        metadata={
            "help": (
                "Vision token keep ratio when using Qwen3-VL pruning; applied to "
                "`model.model.keep_ratio` after `from_pretrained` if the inner model exposes it. "
                "When `vision_token_keep_ratio_end` is set: this is the **first-epoch anchor**; if "
                "`vision_token_keep_ratio` > `vision_token_keep_ratio_end`, ratios step **down** each epoch; "
                "if smaller, they step **up** to the end value."
            )
        },
    )
    vision_token_keep_ratio_end: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "If set, epoch-wise step annealing between this value and `vision_token_keep_ratio`: "
                "each epoch uses a fixed ratio, moving by |end-start|/num_train_epochs per epoch until the last "
                "epoch equals this value (high→low when start>end, low→high when start<end)."
            )
        },
    )
    min_pixels: int = field(
        default=14112,
        metadata={"help": "Minimum number of image pixels for Qwen3-VL processor. Passed to RLTRQwen3VLProcessor.from_pretrained."},
    )
    max_pixels: int = field(
        default=1003520,
        metadata={"help": "Maximum number of image pixels for Qwen3-VL processor. Passed to RLTRQwen3VLProcessor.from_pretrained."},
    )
    pruning_adaptor_num_blocks: int = field(
        default=2,
        metadata={
            "help": (
                "Number of stacked pruning-adaptor blocks. Each block computes "
                "f(I) + g(T, f(I)) with vision self-attention f and text cross-attention g."
            )
        },
    )

    def __post_init__(self):
        super().__post_init__()
        end = self.vision_token_keep_ratio_end
        if end is not None:
            start = self.vision_token_keep_ratio
            if not (0 < start <= 1.0 and 0 < end <= 1.0):
                raise ValueError(
                    "`vision_token_keep_ratio` and `vision_token_keep_ratio_end` must be in (0, 1]. "
                    f"Got start={start}, end={end}."
                )


# TODO: add the shared options with a mixin to reduce code duplication
@dataclass
class GRPOConfig(trl.GRPOConfig):
    """
    args for callbacks, benchmarks etc
    """

    benchmarks: list[str] = field(
        default_factory=lambda: [],
        metadata={"help": "The benchmarks to run after training."},
    )
    callbacks: list[str] = field(
        default_factory=lambda: [],
        metadata={"help": "The callbacks to run during training."},
    )
    chat_template: Optional[str] = field(default=None, metadata={"help": "The chat template to use."})
    hub_model_revision: Optional[str] = field(
        default="main", metadata={"help": "The Hub model branch to push the model to."}
    )
    num_completions_to_print: int = field(default=0, metadata={"help": "Number of completions to print."})
    overwrite_hub_revision: bool = field(default=False, metadata={"help": "Whether to overwrite the Hub revision."})
    push_to_hub_revision: bool = field(default=False, metadata={"help": "Whether to push to a Hub revision/branch."})
    system_prompt: Optional[str] = field(
        default=None,
        metadata={"help": "The optional system prompt to use."},
    )
    wandb_log_unique_prompts: bool = field(
        default=True,
        metadata={
            "help": ("Whether to log the unique prompts to wandb. This will create a new run for each unique prompt.")
        },
    )
    wandb_entity: Optional[str] = field(
        default=None,
        metadata={"help": ("The entity to store runs under.")},
    )
    wandb_project: Optional[str] = field(
        default=None,
        metadata={"help": ("The project to store runs under.")},
    )
    wandb_run_group: Optional[str] = field(
        default=None,
        metadata={"help": ("The group to store runs under.")},
    )
    max_prompt_length: int = field(
        default=512,
        metadata={"help": "Maximum length of the prompt."},
    )
    use_liger_loss: bool = field(
        default=False,
        metadata={"help": "Whether to use Liger loss."},
    )
    # vllm_guided_decoding_regex: Optional[str] = field(
    #     default=None,
    #     metadata={"help": "Regex for guided decoding."},
    # )

    # 新加的参数
    mode: str = field(
        default="from_local_qwen3vl",
        metadata={
            "help": (
                "The mode to use for the model. Possible values: "
                "'from_auto', 'from_local_qwen3_5', 'from_local_qwen3vl', 'from_local_llava'."
            )
        },
    )
    use_pruning_adaptor_grpo: bool = field(
        default=True,
        metadata={
            "help": "If True, freeze backbone and train only pruning_adaptor (SFT and GRPO)."
        },
    )
    init_pruning_adaptor: Optional[bool] = field(
        default=None,
        metadata={
            "help": (
                "Whether to reinitialize pruning_adaptor after loading the model. "
                "None (default) auto-detects from checkpoint; True always reinitializes; "
                "False keeps loaded weights (e.g. SFT checkpoint)."
            )
        },
    )
    gumbel_rank_temperature: float = field(
        default=1.0,
        metadata={
            "help": (
                "Temperature for Plackett-Luce Gumbel-top-k token selection during GRPO. "
                "Rank logits are divided by this value before adding Gumbel noise; "
                "values below 1.0 sharpen the policy (model logits dominate noise), "
                "values above 1.0 increase exploration."
            )
        },
    )
    use_trajectory_grpo: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, each GRPO completion is a multi-step trajectory: one Gumbel ranking "
                "defines nested masks at trajectory_keep_ratios, LLM generates at each step, "
                "and step rewards are combined with trajectory_step_reward_weights. "
                "If False, use single keep_ratio mask sampling (default GRPO)."
            )
        },
    )
    trajectory_keep_ratios: list[float] = field(
        default_factory=lambda: [0.5, 0.3, 0.1, 0.05],
        metadata={
            "help": (
                "Keep ratios visited in order during trajectory GRPO. "
                "Masks are nested top-k subsets from one perturbed ranking."
            )
        },
    )
    trajectory_step_reward_weights: list[float] = field(
        default_factory=lambda: [0.1, 0.2, 0.3, 0.4],
        metadata={
            "help": (
                "Per-step coefficients for weighted trajectory reward. "
                "Must match len(trajectory_keep_ratios); applied to exact-match step rewards."
            )
        },
    )

    def __post_init__(self):
        super().__post_init__()
        if self.use_trajectory_grpo:
            ratios = self.trajectory_keep_ratios
            weights = self.trajectory_step_reward_weights
            if not ratios:
                raise ValueError("trajectory_keep_ratios must be non-empty when use_trajectory_grpo=True.")
            if len(weights) != len(ratios):
                raise ValueError(
                    f"trajectory_step_reward_weights length ({len(weights)}) must match "
                    f"trajectory_keep_ratios length ({len(ratios)})."
                )
            if any(r <= 0 or r > 1 for r in ratios):
                raise ValueError(f"trajectory_keep_ratios must be in (0, 1], got {ratios}.")
            if any(w < 0 for w in weights):
                raise ValueError(f"trajectory_step_reward_weights must be non-negative, got {weights}.")


@dataclass
class SFTConfig(trl.SFTConfig):
    """
    args for callbacks, benchmarks etc
    """

    benchmarks: list[str] = field(
        default_factory=lambda: [],
        metadata={"help": "The benchmarks to run after training."},
    )
    callbacks: list[str] = field(
        default_factory=lambda: [],
        metadata={"help": "The callbacks to run during training."},
    )
    chat_template: Optional[str] = field(default=None, metadata={"help": "The chat template to use."})
    system_prompt: Optional[str] = field(
        default=None,
        metadata={"help": "The optional system prompt to use for benchmarking."},
    )
    hub_model_revision: Optional[str] = field(
        default="main",
        metadata={"help": "The Hub model branch to push the model to."},
    )
    overwrite_hub_revision: bool = field(default=False, metadata={"help": "Whether to overwrite the Hub revision."})
    push_to_hub_revision: bool = field(default=False, metadata={"help": "Whether to push to a Hub revision/branch."})
    wandb_entity: Optional[str] = field(
        default=None,
        metadata={"help": ("The entity to store runs under.")},
    )
    wandb_project: Optional[str] = field(
        default=None,
        metadata={"help": ("The project to store runs under.")},
    )
    wandb_run_group: Optional[str] = field(
        default=None,
        metadata={"help": ("The group to store runs under.")},
    )

    # 新加的参数
    mode: str = field(
        default="from_local_qwen3vl",
        metadata={
            "help": (
                "The mode to use for the model. Possible values: "
                "'from_auto', 'from_local_qwen3_5', 'from_local_qwen3vl', 'from_local_llava'."
            )
        },
    )
    use_pruning_adaptor_grpo: bool = field(
        default=True,
        metadata={
            "help": "If True, freeze backbone and train only pruning_adaptor (SFT and GRPO)."
        },
    )
    assistant_only_loss: bool = field(
        default=True,
        metadata={"help": "If True, only train the assistant model."},
    )

@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format', 'reasoning_steps', 'cosine', 'repetition_penalty', 'length', 'tag_count', 'code', 'ioi_code', 'code_format', 'soft_overlong_punishment'.
        cosine_min_value_wrong (`float`):
            Minimum reward for cosine scaling for wrong answers.
        cosine_max_value_wrong (`float`):
            Maximum reward for cosine scaling for wrong answers.
        cosine_min_value_correct (`float`):
            Minimum reward for cosine scaling for correct answers.
        cosine_max_value_correct (`float`):
            Maximum reward for cosine scaling for correct answers.
        cosine_max_len (`int`):
            Maximum length for cosine scaling.
        code_language (`str`):
            Language for code format reward.
        max_completion_len (`int`):
            Maximum number of tokens in completion.
        soft_punish_cache (`int`):
            Minimum number of tokens in completion.
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "format", "tag_count"],
        metadata={
            "help": (
                "List of reward functions. Possible values include 'rltr_match', 'bbox_iou', "
                "'accuracy', 'format', 'reasoning_steps', 'cosine', 'repetition_penalty', "
                "'length', 'tag_count', 'code', 'code_format', 'soft_overlong_punishment'. "
                "'bbox_iou' requires pruning GRPO context and only applies when listed here."
            )
        },
    )
    cosine_min_value_wrong: float = field(
        default=0.0,
        metadata={"help": "Minimum reward for wrong answers"},
    )
    cosine_max_value_wrong: float = field(
        default=-0.5,
        metadata={"help": "Maximum reward for wrong answers"},
    )
    cosine_min_value_correct: float = field(
        default=0.5,
        metadata={"help": "Minimum reward for correct answers"},
    )
    cosine_max_value_correct: float = field(
        default=1.0,
        metadata={"help": "Maximum reward for correct answers"},
    )
    cosine_max_len: int = field(
        default=1000,
        metadata={"help": "Maximum length for scaling"},
    )
    repetition_n_grams: int = field(
        default=3,
        metadata={"help": "Number of n-grams for repetition penalty reward"},
    )
    repetition_max_penalty: float = field(
        default=-1.0,
        metadata={"help": "Maximum (negative) penalty for for repetition penalty reward"},
    )
    code_language: str = field(
        default="python",
        # '(?:python|cpp)'
        metadata={
            "help": "Language for code format reward. Based on E2B supported languages https://e2b.dev/docs/code-interpreting/supported-languages",
            "choices": ["python", "javascript", "r", "java", "bash", "cpp"],
        },
    )
    code_eval_test_batch_size: int = field(
        default=1,
        metadata={
            "help": "for each generation, evaluate these many test cases in parallel, then check if any of them failed (0 score): if so stop evaluating; otherwise continue with the next batch of test cases. Useful to avoid overloading the eval server + save time on wrong solutions"
        },
    )
    code_eval_scoring_mode: Literal["pass_fail", "partial", "weighted_sum"] = field(
        default="weighted_sum",
        metadata={"help": "use fraction of passed test cases as reward. If false, use 0/1 scoring."},
    )
    parallel_code_exec_per_proc: int = field(
        default=2,
        metadata={
            "help": "Number of parallel E2B code executions per process. Default of 2 is suitable for the Free Hobby tier of E2B with 8 GPUs used for training."
        },
    )

    e2b_router_url: Optional[str] = field(
        default=None,
        metadata={"help": "URL for the E2B router. See scripts/e2b_router.py"},
    )

    morph_router_url: Optional[str] = field(
        default=None,
        metadata={"help": "URL for the MorphCloud router. See scripts/morph_router.py"},
    )

    code_provider: Optional[str] = field(
        default="e2b",
        metadata={
            "help": "Provider for code execution. Options: 'e2b', 'local', 'morph'.",
            "choices": ["e2b", "local", "morph"],
        },
    )

    ioi_provider: Optional[str] = field(
        default="piston",
        metadata={
            "help": "Provider for IOI code execution. Options: 'piston', 'morph'.",
            "choices": ["piston", "morph"],
        },
    )

    max_completion_len: int = field(
        default=16384,
        metadata={"help": "Maximum number of characters in completion."},
    )
    soft_punish_cache: int = field(
        default=4096,
        metadata={"help": "Minimum number of characters in completion."},
    )