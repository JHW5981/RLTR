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

"""
Supervised fine-tuning script for decoder language models.

Usage:

# One 1 node of 8 x H100s
accelerate launch --config_file=recipes/accelerate_configs/zero3.yaml src/open_r1/sft.py \
    --model_name_or_path open-r1/Qwen2.5-Math-7B-RoPE-300k \
    --dataset_name open-r1/Mixture-of-Thoughts \
    --dataset_config all \
    --eos_token '<|im_end|>' \
    --learning_rate 4.0e-5 \
    --num_train_epochs 5 \
    --max_seq_length 32768 \
    --per_device_train_batch_size 2 \
    --gradient_checkpointing \
    --bf16 \
    --use_liger_kernel \
    --output_dir data/OpenR1-Distill-7B
"""

import logging
import os
import sys
import torch
import datasets
import transformers
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint

from dataset.sft_prepare import prepare_sharegpt4v_sft_dataset, prepare_mixture_sft_dataset
from open_r1.configs import RLTRModelConfig, ScriptArguments, SFTConfig
from open_r1.utils import get_dataset, get_model, get_tokenizer
from open_r1.utils.model_utils import configure_pruning_adaptor_only_training
from open_r1.utils.callbacks import VisionTokenKeepRatioAnnealCallback, get_callbacks
from open_r1.utils.wandb_logging import init_wandb_training
from open_r1.sft_trainer import SFTTrainer

from trl import TrlParser, get_peft_config # setup_chat_format

logger = logging.getLogger(__name__)


def main(script_args, training_args, model_args):
    set_seed(training_args.seed)

    ###############
    # Setup logging
    ###############
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    logger.info(f"Model parameters {model_args}")
    logger.info(f"Script parameters {script_args}")
    logger.info(f"Training parameters {training_args}")

    # Check for last checkpoint
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    if "wandb" in training_args.report_to:
        init_wandb_training(training_args)

    ######################################
    # Load dataset, tokenizer, and model #
    ######################################
    if getattr(script_args, "dataset_mixture", None) is not None:
        dataset = prepare_mixture_sft_dataset(script_args, training_args, logger)
        train_dataset = dataset["train"]
        eval_dataset = dataset["test"]
    elif script_args.dataset_name and "sharegpt4v" in script_args.dataset_name.lower():
        dataset = prepare_sharegpt4v_sft_dataset(script_args, training_args, logger)
        train_dataset = dataset["train"]
        eval_dataset = dataset["test"]
    else:
        dataset = get_dataset(script_args)
        split = dataset.train_test_split(test_size=0.2, seed=training_args.seed)
        train_dataset = split["train"]
        eval_dataset = split["test"]

    tokenizer = get_tokenizer(model_args, training_args)
    model = get_model(model_args, training_args)
    # 训练时需要重新初始化，不训练的时候不需要
    # from_pretrain会把pruning_adaptor的权重变得不可知（还可能有nan），这里手动再初始化一遍
    pruning_adaptor = model.model.pruning_adaptor
    with torch.no_grad():
        for block in pruning_adaptor.blocks:
            for proj in (block.self_q, block.self_k, block.self_v, block.cross_k, block.cross_v):
                torch.nn.init.xavier_uniform_(proj.weight)

        torch.nn.init.zeros_(pruning_adaptor.out_proj.weight)
        torch.nn.init.zeros_(pruning_adaptor.out_proj.bias)
    logger.info(f"*** RLTR Keep Ratio is {model.model.keep_ratio}***")

    train_adaptor_only = getattr(training_args, "use_pruning_adaptor_grpo", True)
    if train_adaptor_only:
        if not configure_pruning_adaptor_only_training(model, enabled=True):
            raise ValueError("use_pruning_adaptor_grpo=True but model has no pruning_adaptor.")
    else:
        logger.warning("Full-model SFT: use_pruning_adaptor_grpo=False, all parameters are trainable.")

    if tokenizer.chat_template is None:
        raise ValueError("No chat template provided, defaulting to ChatML.")
        # logger.info("No chat template provided, defaulting to ChatML.")
        # model, tokenizer = setup_chat_format(model, tokenizer, format="chatml")

    ############################
    # Initialize the SFT Trainer
    ############################
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
        callbacks=get_callbacks(training_args, model_args),
    )
    if model_args.vision_token_keep_ratio_end is not None:
        trainer.add_callback(VisionTokenKeepRatioAnnealCallback(trainer, model_args))

    ###############
    # Training loop
    ###############
    logger.info("*** Train ***")
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(train_dataset)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    ##################################
    # Save model and create model card
    ##################################
    logger.info("*** Save model ***")
    # Align the model's generation config with the tokenizer's eos token
    # to avoid unbounded generation in the transformers `pipeline()` function
    eos_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    trainer.model.generation_config.eos_token_id = eos_tokenizer.eos_token_id
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    # Save everything else on main process
    kwargs = {
        "dataset_name": script_args.dataset_name,
        "tags": ["open-r1"],
    }
    if trainer.accelerator.is_main_process:
        trainer.create_model_card(**kwargs)
        # Restore k,v cache for fast inference
        trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)

    ##########
    # Evaluate
    ##########
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(eval_dataset)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    #############
    # push to hub
    #############
    if training_args.push_to_hub:
        logger.info("Pushing to hub...")
        trainer.push_to_hub(**kwargs)


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, SFTConfig, RLTRModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
