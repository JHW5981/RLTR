"""GRPO 多模态训练：合并数据子集、划分 train/test、生成带 bbox 可视化与 chat prompts 的样本。"""

from __future__ import annotations

import logging
from functools import partial

from datasets import DatasetDict
from dataset.make_conversation import _make_conversation_mme, _make_conversation_refcoco

from open_r1.configs import GRPOConfig, GRPOScriptArguments
from open_r1.utils import get_dataset


def prepare_mme_grpo_vl_dataset(
    script_args: GRPOScriptArguments,
    training_args: GRPOConfig,
    logger: logging.Logger,
) -> DatasetDict:
    dataset = get_dataset(script_args)
    full_dataset = dataset
    split = full_dataset.train_test_split(test_size=0.2, seed=training_args.seed)
    out = DatasetDict(train=split["train"], test=split["test"])
    logger.info(
        "Dataset split 80%%/20%%: "
        f"train={len(out['train'])}, test={len(out['test'])}, total={len(full_dataset)}"
    )    

    mapper = partial(_make_conversation_mme, prompt_column=script_args.dataset_prompt_column)
    map_kw = {}
    nproc = script_args.dataset_map_num_proc
    if nproc is not None and nproc > 1:
        map_kw["num_proc"] = nproc
        logger.info("Dataset.map using num_proc=%s (multiprocessing, not threads)", nproc)
    return out.map(mapper, **map_kw)

def prepare_refcoco_grpo_vl_dataset(
    script_args: GRPOScriptArguments,
    training_args: GRPOConfig,
    logger: logging.Logger,
) -> DatasetDict:
    """
    加载脚本配置的数据集，合并 val/test/testA/testB，按 seed 做 8:2 划分，
    再为每条样本生成带 bbox 绘制与多模态 prompts 的字段。
    """
    dataset = get_dataset(script_args)
    # def _sample_subset(subset):
    #     return subset.select(range(min(100, len(subset))))

    # full_dataset = concatenate_datasets(
    #     [
    #         _sample_subset(dataset["val"]),
    #         _sample_subset(dataset["test"]),
    #         _sample_subset(dataset["testA"]),
    #         _sample_subset(dataset["testB"]),
    #     ]
    # )
    # full_dataset = concatenate_datasets(
    #     [dataset["val"], dataset["test"], dataset["testA"], dataset["testB"]]
    # )
    full_dataset = dataset
    split = full_dataset.train_test_split(test_size=0.2, seed=training_args.seed)
    out = DatasetDict(train=split["train"], test=split["test"])
    logger.info(
        "Dataset split 80%%/20%% from merged val+test+testA+testB: "
        f"train={len(out['train'])}, test={len(out['test'])}, total={len(full_dataset)}"
    )
    mapper = partial(_make_conversation_refcoco, prompt_column=script_args.dataset_prompt_column)
    map_kw = {}
    nproc = script_args.dataset_map_num_proc
    if nproc is not None and nproc > 1:
        map_kw["num_proc"] = nproc
        map_kw["writer_batch_size"] = 50
        logger.info("Dataset.map using num_proc=%s (multiprocessing, not threads)", nproc)
    return out.map(mapper, **map_kw)
