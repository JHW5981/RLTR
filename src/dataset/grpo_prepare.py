"""GRPO 多模态训练：合并数据子集、划分 train/test、生成带 bbox 可视化与 chat prompts 的样本。"""

from __future__ import annotations

import logging
import os
from functools import partial
from PIL import Image
from datasets import DatasetDict
from dataset.make_conversation import (
    _make_conversation_mme,
    _make_conversation_refcoco,
    _make_conversation_sharegpt4v,
    _make_conversation_auto_mix,
    _mix_norm_get_answer,
    _mix_norm_get_image_path,
    _mix_norm_get_image_paths,
)

from open_r1.configs import GRPOConfig, GRPOScriptArguments
from open_r1.utils import get_dataset


def _to_py(x):
    """Convert numpy/pyarrow-like values to plain Python containers."""
    if x is None:
        return []
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, tuple):
        return [_to_py(v) for v in x]
    if isinstance(x, list):
        return [_to_py(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _to_py(v) for k, v in x.items()}
    return x
def _get_image_size_from_path(image_path):
    """
    Return image size as [W, H] from local image path.
    Used by MIX_NORM bbox_iou_reward.
    """
    if not image_path:
        return []
    try:
        with Image.open(str(image_path)) as im:
            w, h = im.size
        return [int(w), int(h)]
    except Exception:
        return []



def _keep_mix_norm_grpo_columns_only(dataset):
    """
    Keep only GRPO-needed columns for MIX_NORM.

    prompts already contains image path in the image item, so we drop raw image columns
    to avoid unnecessary PIL/Arrow decoding in DataLoader.
    """
    keep = {
        "prompts",
        "question",
        "answer",
        "image_path",
        "image_paths",
        "source",
        "image_size",
        "sample_type",
        "reward_type",
        "target_bboxes",
        "support_bboxes",
    }
    remove = [name for name in dataset.column_names if name not in keep]
    if remove:
        dataset = dataset.remove_columns(remove)
    return dataset


def _keep_prompt_columns_only(dataset):
    """Drop raw image / bbox columns after prompts are built to avoid PIL decode in DataLoader."""
    keep = {"prompts", "answer", "bbox", "image_size"}
    remove = [name for name in dataset.column_names if name not in keep]
    if remove:
        dataset = dataset.remove_columns(remove)
    return dataset

LLAVA_PRETRAIN_ROOT = "/mnt/inaisfs/home/hbysci/sci_1/pretraining_data/liuhaotian/LLaVA-Pretrain"
LLAVA_INSTRUCT_ROOT = "/mnt/inaisfs/home/hbysci/sci_1/pretraining_data/liuhaotian/LLaVA-Instruct-150K"
LLAVA_PRETRAIN_PREFIX = "llava/llava_pretrain"


def _resolve_sharegpt4v_image_path(image_obj: str) -> str:
    if LLAVA_PRETRAIN_PREFIX in image_obj:
        return os.path.join(
            LLAVA_PRETRAIN_ROOT,
            image_obj[len(LLAVA_PRETRAIN_PREFIX) + 1 :],
        )
    return os.path.join(LLAVA_INSTRUCT_ROOT, image_obj)


def _resolve_sharegpt4v_images(example):
    if isinstance(example["image"], list):
        example["image"] = [_resolve_sharegpt4v_image_path(str(img)) for img in example["image"]]
    else:
        example["image"] = _resolve_sharegpt4v_image_path(str(example["image"]))
    return example


def _all_sharegpt4v_images_exist(example):
    images = example["image"] if isinstance(example["image"], list) else [example["image"]]
    return all(os.path.isfile(str(img)) for img in images)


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
        "Dataset split 80%/20%: "
        f"train={len(out['train'])}, test={len(out['test'])}, total={len(full_dataset)}"
    )    

    mapper = partial(_make_conversation_mme, prompt_column=script_args.dataset_prompt_column)
    map_kw = {}
    nproc = script_args.dataset_map_num_proc
    if nproc is not None and nproc > 1:
        map_kw["num_proc"] = nproc
        logger.info("Dataset.map using num_proc=%s (multiprocessing, not threads)", nproc)
    mapped = out.map(mapper, **map_kw)
    return DatasetDict({split: _keep_prompt_columns_only(mapped[split]) for split in mapped})


def prepare_sharegpt4v_grpo_vl_dataset(
    script_args: GRPOScriptArguments,
    training_args: GRPOConfig,
    logger: logging.Logger,
) -> DatasetDict:
    dataset = get_dataset(script_args)

    # # 先把dataset[*]['image']里有sam的删掉，这个数据还没下载好
    # def _no_sam_image(example):
    #     images = example["image"] if isinstance(example["image"], list) else [example["image"]]
    #     return not any("sam" in str(img) for img in images)
    # dataset = dataset.filter(_no_sam_image)
    # debug: 只用前 1000 条
    dataset = dataset.select(range(min(1000, len(dataset))))

    before_path_filter = len(dataset)
    dataset = dataset.map(_resolve_sharegpt4v_images)
    dataset = dataset.filter(_all_sharegpt4v_images_exist)
    logger.info(
        "ShareGPT4V image path resolve: kept %s / %s samples (dropped missing files)",
        len(dataset),
        before_path_filter,
    )

    full_dataset = dataset
    split = full_dataset.train_test_split(test_size=0.2, seed=training_args.seed)
    out = DatasetDict(train=split["train"], test=split["test"])
    logger.info(
        "Dataset split 80%/20%: "
        f"train={len(out['train'])}, test={len(out['test'])}, total={len(full_dataset)}"
    )    

    mapper = partial(_make_conversation_sharegpt4v, prompt_column=script_args.dataset_prompt_column)
    map_kw = {}
    nproc = script_args.dataset_map_num_proc
    if nproc is not None and nproc > 1:
        map_kw["num_proc"] = nproc
        logger.info("Dataset.map using num_proc=%s (multiprocessing, not threads)", nproc)
    mapped = out.map(mapper, **map_kw)
    return DatasetDict({split: _keep_prompt_columns_only(mapped[split]) for split in mapped})



def prepare_mix_norm_grpo_vl_dataset(
    script_args: GRPOScriptArguments,
    training_args: GRPOConfig,
    logger: logging.Logger,
) -> DatasetDict:
    """
    Prepare MIX_NORM_PATHIMG / dataset_mixture for GRPO.

    Output:
      - prompts: multimodal chat prompt, image path embedded in image item
      - question: normalized question
      - answer: normalized target answer for reward
      - image_path: local absolute image path
    """
    dataset = get_dataset(script_args)

    if isinstance(dataset, DatasetDict):
        if script_args.dataset_train_split in dataset:
            full_dataset = dataset[script_args.dataset_train_split]
        elif "train" in dataset:
            full_dataset = dataset["train"]
        else:
            first_key = list(dataset.keys())[0]
            full_dataset = dataset[first_key]
    else:
        full_dataset = dataset

    mix_cfg = getattr(script_args, "dataset_mixture", None)
    test_size = getattr(mix_cfg, "test_split_size", 0.1) if mix_cfg is not None else 0.1
    split_seed = getattr(mix_cfg, "seed", training_args.seed) if mix_cfg is not None else training_args.seed

    if test_size and float(test_size) > 0:
        split = full_dataset.train_test_split(test_size=float(test_size), seed=split_seed)
        out = DatasetDict({"train": split["train"], "test": split["test"]})
    else:
        out = DatasetDict({"train": full_dataset})

    logger.info(
        "MIX_NORM GRPO split: "
        f"train={len(out['train'])}, "
        f"test={len(out['test']) if 'test' in out else 0}, "
        f"total={len(full_dataset)}, test_size={test_size}"
    )

    prompt_column = getattr(script_args, "dataset_prompt_column", None) or "question"

    def mapper(example):
        converted = _make_conversation_auto_mix(example, prompt_column=prompt_column)
        answer = _mix_norm_get_answer(example)
        image_paths = _mix_norm_get_image_paths(example)
        image_path = image_paths[0] if image_paths else ""

        converted["answer"] = answer
        # Keep old single-path field for existing reward/logging code.
        converted["image_path"] = image_path or ""
        # Multi-image field for validation/debug.
        converted["image_paths"] = image_paths
        converted["source"] = str(example.get("source", "") or "")
        converted["sample_type"] = str(example.get("sample_type", "") or "")
        converted["reward_type"] = str(example.get("reward_type", "") or "")
        converted["target_bboxes"] = _to_py(example.get("target_bboxes", []))
        converted["support_bboxes"] = _to_py(example.get("support_bboxes", []))
        converted["image_size"] = _get_image_size_from_path(image_path)
        return converted

    def valid(example):
        image_paths = example.get("image_paths", None)
        if image_paths is None:
            image_paths = []
        if hasattr(image_paths, "tolist"):
            image_paths = image_paths.tolist()
        if not isinstance(image_paths, (list, tuple)):
            image_paths = [str(example.get("image_path", "")).strip()]

        image_paths = [str(p).strip() for p in image_paths if str(p).strip()]

        return (
            isinstance(example.get("prompts"), list)
            and len(example["prompts"]) > 0
            and str(example.get("answer", "")).strip() != ""
            and len(image_paths) > 0
            and all(os.path.isfile(str(p)) for p in image_paths)
        )

    map_kw = {}
    nproc = script_args.dataset_map_num_proc
    if nproc is not None and nproc > 1:
        map_kw["num_proc"] = nproc
        logger.info("Dataset.map using num_proc=%s for MIX_NORM GRPO", nproc)

    mapped = out.map(mapper, **map_kw)
    mapped = mapped.filter(valid, **map_kw)

    logger.info(
        "MIX_NORM GRPO prepared: "
        f"train={len(mapped['train'])}, "
        f"test={len(mapped['test']) if 'test' in mapped else 0}"
    )

    return DatasetDict({split: _keep_mix_norm_grpo_columns_only(mapped[split]) for split in mapped})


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
    mapped = out.map(mapper, **map_kw)
    return DatasetDict({split: _keep_prompt_columns_only(mapped[split]) for split in mapped})
