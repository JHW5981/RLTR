"""GRPO 多模态训练：合并数据子集、划分 train/test、生成带 bbox 可视化与 chat prompts 的样本。"""

from __future__ import annotations

import logging
from functools import partial
from io import BytesIO

import PIL
from PIL import ImageDraw
from PIL.Image import Image

from datasets import DatasetDict, concatenate_datasets

from open_r1.configs import GRPOConfig, GRPOScriptArguments
from open_r1.utils import get_dataset

from qwen_vl_utils import smart_resize


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_box_list(value) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 4 and all(_is_number(coord) for coord in value)


def _normalize_box_coordinates(raw_box):
    if isinstance(raw_box, dict):
        if {"x1", "y1", "x2", "y2"}.issubset(raw_box):
            return float(raw_box["x1"]), float(raw_box["y1"]), float(raw_box["x2"]), float(raw_box["y2"]), "xyxy"
        if {"xmin", "ymin", "xmax", "ymax"}.issubset(raw_box):
            return float(raw_box["xmin"]), float(raw_box["ymin"]), float(raw_box["xmax"]), float(raw_box["ymax"]), "xyxy"
        if {"left", "top", "right", "bottom"}.issubset(raw_box):
            return float(raw_box["left"]), float(raw_box["top"]), float(raw_box["right"]), float(raw_box["bottom"]), "xyxy"
        if {"x", "y", "w", "h"}.issubset(raw_box):
            return float(raw_box["x"]), float(raw_box["y"]), float(raw_box["w"]), float(raw_box["h"]), "xywh"
        if {"x", "y", "width", "height"}.issubset(raw_box):
            return (
                float(raw_box["x"]),
                float(raw_box["y"]),
                float(raw_box["width"]),
                float(raw_box["height"]),
                "xywh",
            )
        return None

    if _is_box_list(raw_box):
        x1, y1, x2, y2 = [float(coord) for coord in raw_box]
        # If the 3rd/4th values are not valid xyxy corners, treat as width/height.
        coordinate_mode = "xywh" if x2 <= x1 or y2 <= y1 else "xyxy"
        return x1, y1, x2, y2, coordinate_mode

    return None


def _collect_boxes_for_image(raw_bbox, image_idx: int, num_images: int):
    if raw_bbox is None:
        return []

    if _normalize_box_coordinates(raw_bbox) is not None:
        return [raw_bbox]

    if isinstance(raw_bbox, dict):
        if "bbox" in raw_bbox:
            return _collect_boxes_for_image(raw_bbox["bbox"], image_idx, num_images)
        if "boxes" in raw_bbox:
            return _collect_boxes_for_image(raw_bbox["boxes"], image_idx, num_images)
        return []

    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) == 0:
        return []

    if num_images > 1 and len(raw_bbox) == num_images:
        return _collect_boxes_for_image(raw_bbox[image_idx], image_idx, num_images)

    return [box for box in raw_bbox if _normalize_box_coordinates(box) is not None]


def _to_pil_image(image_obj) -> Image:
    if isinstance(image_obj, Image):
        return image_obj.copy().convert("RGB")
    if isinstance(image_obj, dict):
        if image_obj.get("bytes") is not None:
            return PIL.Image.open(BytesIO(image_obj["bytes"])).convert("RGB")
        if image_obj.get("path") is not None:
            return PIL.Image.open(image_obj["path"]).convert("RGB")
    if isinstance(image_obj, str):
        return PIL.Image.open(image_obj).convert("RGB")
    raise TypeError(f"Unsupported image type for drawing bbox: {type(image_obj)}")


def _draw_bboxes(image: Image, boxes, original_size: tuple[int, int]) -> Image:
    if not boxes:
        return image

    draw = ImageDraw.Draw(image)
    dst_width, dst_height = image.size
    src_width, src_height = original_size
    line_width = max(2, min(dst_width, dst_height) // 160)

    for raw_box in boxes:
        normalized_box = _normalize_box_coordinates(raw_box)
        if normalized_box is None:
            continue
        x1, y1, x2, y2, coordinate_mode = normalized_box
        if coordinate_mode == "xywh":
            x2 = x1 + x2
            y2 = y1 + y2

        max_coord = max(abs(x1), abs(y1), abs(x2), abs(y2))
        if max_coord <= 1.0 + 1e-6:
            scale_x = dst_width
            scale_y = dst_height
        elif max_coord <= 1000.0 and (max(x1, x2) > src_width or max(y1, y2) > src_height):
            # Some datasets store boxes in a 0-1000 normalized space.
            scale_x = dst_width / 1000.0
            scale_y = dst_height / 1000.0
        else:
            scale_x = dst_width / max(src_width, 1)
            scale_y = dst_height / max(src_height, 1)

        x_left, x_right = min(x1, x2), max(x1, x2)
        y_top, y_bottom = min(y1, y2), max(y1, y2)

        x1 = max(0, min(dst_width - 1, int(round(x_left * scale_x))))
        y1 = max(0, min(dst_height - 1, int(round(y_top * scale_y))))
        x2 = max(0, min(dst_width - 1, int(round(x_right * scale_x))))
        y2 = max(0, min(dst_height - 1, int(round(y_bottom * scale_y))))
        if x2 <= x1:
            x2 = min(dst_width - 1, x1 + 1)
        if y2 <= y1:
            y2 = min(dst_height - 1, y1 + 1)

        draw.rectangle([(x1, y1), (x2, y2)], outline=(255, 0, 0), width=line_width)

    return image


def _post_process_image(image_obj, boxes) -> Image:
    image = _to_pil_image(image_obj)
    original_size = image.size
    if smart_resize is not None:
        width, height = image.size
        resized_height, resized_width = smart_resize(
            height, width, factor=28, max_pixels=256 * 28 * 28
        )
        image = image.resize((resized_width, resized_height))
    return _draw_bboxes(image, boxes, original_size)


def _pil_image_to_arrow_value(image: Image) -> dict:
    """HF Datasets / Arrow cannot store raw PIL.Image; use bytes like Image() feature."""
    buf = BytesIO()
    image.save(buf, format="PNG")
    return {"bytes": buf.getvalue()}


def _make_conversation(example: dict, prompt_column: str) -> dict:
    image_list = example["image"] if isinstance(example["image"], list) else [example["image"]]
    raw_bbox = example.get("bbox")
    image_data = [
        _post_process_image(image_obj, _collect_boxes_for_image(raw_bbox, image_idx, len(image_list)))
        for image_idx, image_obj in enumerate(image_list)
    ]

    placeholders = [{"type": "image", "image": _pil_image_to_arrow_value(image_d)} for image_d in image_data]
    # Every message uses list-valued content so Arrow does not mix str vs list on the same field.
    prompts = [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
        {
            "role": "user",
            "content": [
                *placeholders,
                {"type": "text", "text": example[prompt_column] + " Answer in a short brief word or phrase."},
            ],
        },
    ]
    return {"prompts": prompts}


def prepare_grpo_vl_dataset(
    script_args: GRPOScriptArguments,
    training_args: GRPOConfig,
    logger: logging.Logger,
) -> DatasetDict:
    """
    加载脚本配置的数据集，合并 val/test/testA/testB，按 seed 做 8:2 划分，
    再为每条样本生成带 bbox 绘制与多模态 prompts 的字段。
    """
    dataset = get_dataset(script_args)
    full_dataset = concatenate_datasets(
        [dataset["val"], dataset["test"], dataset["testA"], dataset["testB"]]
    )
    split = full_dataset.train_test_split(test_size=0.2, seed=training_args.seed)
    out = DatasetDict(train=split["train"], test=split["test"])
    logger.info(
        "Dataset split 80%%/20%% from merged val+test+testA+testB: "
        f"train={len(out['train'])}, test={len(out['test'])}, total={len(full_dataset)}"
    )
    mapper = partial(_make_conversation, prompt_column=script_args.dataset_prompt_column)
    map_kw = {}
    nproc = script_args.dataset_map_num_proc
    if nproc is not None and nproc > 1:
        map_kw["num_proc"] = nproc
        logger.info("Dataset.map using num_proc=%s (multiprocessing, not threads)", nproc)
    return out.map(mapper, **map_kw)
