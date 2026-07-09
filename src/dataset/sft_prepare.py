"""SFT 多模态训练：ShareGPT4V → TRL SFTTrainer 期望的 messages + image 格式。"""

from __future__ import annotations

import logging
import os
from functools import partial

from datasets import Dataset, DatasetDict, Image, Sequence

from dataset.grpo_prepare import _all_sharegpt4v_images_exist, _resolve_sharegpt4v_images
from dataset.make_conversation import (
    convert_sharegpt4v_to_sft,
    convert_mix_norm_to_sft,
    _mix_norm_get_answer,
    _mix_norm_get_image_path,
    _mix_norm_get_image_paths,
)
from open_r1.configs import ScriptArguments, SFTConfig
from open_r1.utils import get_dataset


def _test_split_size(script_args: ScriptArguments, default: float = 0.2) -> float:
    if script_args.dataset_mixture and script_args.dataset_mixture.test_split_size is not None:
        return script_args.dataset_mixture.test_split_size
    return default


def _cast_image_columns(dataset: Dataset) -> Dataset:
    if "image" in dataset.column_names:
        dataset = dataset.cast_column("image", Image())
    if "images" in dataset.column_names:
        dataset = dataset.cast_column("images", Sequence(Image()))
    return dataset

def prepare_sharegpt4v_sft_dataset(
    script_args: ScriptArguments,
    training_args: SFTConfig,
    logger: logging.Logger,
) -> DatasetDict:
    dataset = get_dataset(script_args)
    # dataset = dataset.select(range(min(10000, len(dataset))))

    before_path_filter = len(dataset)
    dataset = dataset.map(_resolve_sharegpt4v_images)
    dataset = dataset.filter(_all_sharegpt4v_images_exist)
    logger.info(
        "ShareGPT4V image path resolve: kept %s / %s samples (dropped missing files)",
        len(dataset),
        before_path_filter,
    )

    test_size = _test_split_size(script_args)
    split = dataset.train_test_split(test_size=test_size, seed=training_args.seed)
    out = DatasetDict(train=split["train"], test=split["test"])
    logger.info(
        "Dataset split: train=%s, test=%s, total=%s (test_size=%s)",
        len(out["train"]),
        len(out["test"]),
        len(dataset),
        test_size,
    )

    system_prompt = training_args.system_prompt or None
    if system_prompt == "":
        system_prompt = None
    mapper = partial(convert_sharegpt4v_to_sft, system_prompt=system_prompt)
    map_kw: dict = {}
    nproc = script_args.dataset_map_num_proc
    if nproc is not None and nproc > 1:
        map_kw["num_proc"] = nproc
        logger.info("Dataset.map using num_proc=%s", nproc)

    def _convert_split(ds: Dataset) -> Dataset:
        mapped = ds.map(mapper, remove_columns=ds.column_names, **map_kw)
        return _cast_image_columns(mapped)

    return DatasetDict({split_name: _convert_split(out[split_name]) for split_name in out})



def _valid_mix_norm_sft_example(example: dict) -> bool:
    image_paths = _mix_norm_get_image_paths(example)
    answer = _mix_norm_get_answer(example)

    return bool(
        image_paths
        and all(os.path.isfile(str(p)) for p in image_paths)
        and answer
    )

def prepare_mixture_sft_dataset(
    script_args: ScriptArguments,
    training_args: SFTConfig,
    logger: logging.Logger,
) -> DatasetDict:
    """
    Prepare OpenR1 dataset_mixture for RLTR/Qwen3-VL SFT.

    MIX_NORM_PATHIMG input:
        question / answer / fullAnswer / answers / image_path / image_uri / source / sample_type ...

    SFTTrainer VLM output:
        messages + image
    """
    dataset = get_dataset(script_args)

    dataset = dataset.filter(_valid_mix_norm_sft_example)


    test_size = _test_split_size(script_args)
    split = dataset.train_test_split(test_size=test_size, seed=training_args.seed)
    out = DatasetDict(train=split["train"], test=split["test"])

    logger.info(
        "MIX_NORM SFT split: train=%s, test=%s, total=%s (test_size=%s)",
        len(out["train"]),
        len(out["test"]),
        len(dataset),
        test_size,
    )

    system_prompt = training_args.system_prompt or None
    if system_prompt == "":
        system_prompt = None

    mapper = partial(
        convert_mix_norm_to_sft,
        prompt_column=script_args.dataset_prompt_column or "question",
        system_prompt=system_prompt,
    )

    map_kw: dict = {}
    nproc = script_args.dataset_map_num_proc
    if nproc is not None and nproc > 1:
        map_kw["num_proc"] = nproc
        logger.info("Dataset.map using num_proc=%s", nproc)

    def _convert_split(ds: Dataset) -> Dataset:
        mapped = ds.map(mapper, remove_columns=ds.column_names, **map_kw)
        return _cast_image_columns(mapped)

    return DatasetDict({split_name: _convert_split(out[split_name]) for split_name in out})
