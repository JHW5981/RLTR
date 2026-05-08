#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import logging
import subprocess
from typing import Any, List

from transformers import Trainer, TrainerCallback
from transformers.trainer_callback import TrainerControl, TrainerState
from transformers.training_args import TrainingArguments

from .evaluation import run_benchmark_jobs
from .hub import push_to_hub_revision
from .model_utils import set_vision_token_keep_ratio_on_policy

logger = logging.getLogger(__name__)


def is_slurm_available() -> bool:
    # returns true if a slurm queueing system is available
    try:
        subprocess.run(["sinfo"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True
    except FileNotFoundError:
        return False


class DummyConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class PushToHubRevisionCallback(TrainerCallback):
    def __init__(self, model_config) -> None:
        self.model_config = model_config

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if state.is_world_process_zero:
            global_step = state.global_step

            # WARNING: if you use dataclasses.replace(args, ...) the accelerator dist state will be broken, so I do this workaround
            # Also if you instantiate a new SFTConfig, the accelerator dist state will be broken
            dummy_config = DummyConfig(
                hub_model_id=args.hub_model_id,
                hub_model_revision=f"{args.hub_model_revision}-step-{global_step:09d}",
                output_dir=f"{args.output_dir}/checkpoint-{global_step}",
                system_prompt=args.system_prompt,
            )

            future = push_to_hub_revision(
                dummy_config, extra_ignore_patterns=["*.pt"]
            )  # don't push the optimizer states

            if is_slurm_available():
                dummy_config.benchmarks = args.benchmarks

                def run_benchmark_callback(_):
                    print(f"Checkpoint {global_step} pushed to hub.")
                    run_benchmark_jobs(dummy_config, self.model_config)

                future.add_done_callback(run_benchmark_callback)


CALLBACKS = {
    "push_to_hub_revision": PushToHubRevisionCallback,
}


class VisionTokenKeepRatioAnnealCallback(TrainerCallback):
    """每个 epoch 开始时把 Qwen3-VL `keep_ratio` 设为该 epoch 的常数（相对上一 epoch 固定步长升高或降低）。"""

    def __init__(self, trainer: Trainer, model_config: Any) -> None:
        self.trainer = trainer
        self.model_config = model_config

    @staticmethod
    def _compute_ratio(epoch_idx: int, num_epochs: int, start: float, end: float) -> float:
        """第 k 个 epoch（0-based）：每步 |end-start|/N；最后一轮恰为 end（start>end 为降，start<end 为升）。"""
        N = max(int(num_epochs), 1)
        if start == end:
            return float(start)
        if start > end:
            return float(start - (epoch_idx + 1) * (start - end) / N)
        return float(start + (epoch_idx + 1) * (end - start) / N)

    def on_epoch_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        num_epochs = int(args.num_train_epochs)
        epoch_idx = int(state.epoch)
        start = float(self.model_config.vision_token_keep_ratio)
        end = float(self.model_config.vision_token_keep_ratio_end)
        ratio = self._compute_ratio(epoch_idx, num_epochs, start, end)
        direction = "flat" if start == end else ("step-up" if start < end else "step-down")
        root = self.trainer.accelerator.unwrap_model(self.trainer.model)
        if set_vision_token_keep_ratio_on_policy(root, ratio):
            if self.trainer.accelerator.is_main_process:
                logger.info(
                    "Vision keep_ratio (%s): epoch %s/%s -> keep_ratio=%.6f (anchors %s -> %s)",
                    direction,
                    epoch_idx + 1,
                    num_epochs,
                    ratio,
                    start,
                    end,
                )
        elif self.trainer.accelerator.is_main_process:
            logger.warning(
                "VisionTokenKeepRatioAnnealCallback: could not find `keep_ratio` on policy; skip ratio=%s",
                ratio,
            )
        return control


def get_callbacks(train_config, model_config) -> List[TrainerCallback]:
    callbacks = []
    for callback_name in train_config.callbacks:
        if callback_name not in CALLBACKS:
            raise ValueError(f"Callback {callback_name} not found in CALLBACKS.")
        callbacks.append(CALLBACKS[callback_name](model_config))

    return callbacks
