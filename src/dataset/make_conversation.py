from __future__ import annotations
import os
import PIL
from PIL import ImageDraw
from PIL.Image import Image
from io import BytesIO
from qwen_vl_utils import smart_resize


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

def _make_conversation_mme(example: dict, prompt_column: str) -> dict:
    image_data = []
    image_list = example["image"] if isinstance(example["image"], list) else [example["image"]]
    for image_idx, image_obj in enumerate(image_list):
        image = _to_pil_image(image_obj)
        if smart_resize is not None:
            width, height = image.size
            resized_height, resized_width = smart_resize(
                height, width, factor=28, max_pixels=1280 * 28 * 28
            )
            image = image.resize((resized_width, resized_height))
        image_data.append(image)

    placeholders = [{"type": "image", "image": _pil_image_to_arrow_value(image_d)} for image_d in image_data]
    # Every message uses list-valued content so Arrow does not mix str vs list on the same field.
    prompts = [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
        {
            "role": "user",
            "content": [
                *placeholders,
                {"type": "text", "text": example[prompt_column] + " Answer question in Yes/No."},
            ],
        },
    ]
    return {"prompts": prompts}


def _make_conversation_sharegpt4v(example: dict, prompt_column: str) -> dict:
    image_data = []
    image_list = example["image"] if isinstance(example["image"], list) else [example["image"]]
    for image_idx, image_obj in enumerate(image_list):
        image = _to_pil_image(image_obj)
        if smart_resize is not None:
            width, height = image.size
            resized_height, resized_width = smart_resize(
                height, width, factor=28, max_pixels=1280 * 28 * 28
            )
            image = image.resize((resized_width, resized_height))
        image_data.append(image)

    placeholders = [{"type": "image", "image": _pil_image_to_arrow_value(image_d)} for image_d in image_data]
    # Every message uses list-valued content so Arrow does not mix str vs list on the same field.
    prompts = [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
        {
            "role": "user",
            "content": [
                *placeholders,
                {"type": "text", "text": example["conversations"][0]["value"].replace("\n<image>", "").replace("<image>", "")},
            ],
        },
    ]
    answer = example["conversations"][-1]["value"]
    return {"prompts": prompts, "answer": answer}


ROLE_MAP_SHAREGPT = {"human": "user", "gpt": "assistant", "system": "system"}


def _strip_sharegpt_image_placeholder(text: str) -> str:
    text = text.replace("\n<image>", "").replace("<image>\n", "").replace("<image>", "")
    return text.strip()


def convert_sharegpt4v_to_sft(example: dict, system_prompt: str | None = None) -> dict:
    """Convert ShareGPT/LLaVA-style rows to TRL SFTTrainer VLM format (messages + image path)."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})

    for turn in example["conversations"]:
        role = ROLE_MAP_SHAREGPT.get(turn.get("from"), turn.get("from"))
        value = turn.get("value") or ""
        has_image = "<image>" in value
        text = _strip_sharegpt_image_placeholder(value)

        if role == "user" and has_image:
            content = [{"type": "image"}, {"type": "text", "text": text}]
        else:
            content = [{"type": "text", "text": text}]
        messages.append({"role": role, "content": content})

    image_list = example["image"] if isinstance(example["image"], list) else [example["image"]]
    result: dict = {"messages": messages}
    if len(image_list) == 1:
        result["image"] = image_list[0]
    else:
        result["images"] = image_list
    return result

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
            height, width, factor=28, max_pixels=1280 * 28 * 28
        )
        image = image.resize((resized_width, resized_height))
    return _draw_bboxes(image, boxes, original_size)


def _pil_image_to_arrow_value(image: Image) -> dict:
    """Serialize PIL image as JPEG bytes for Arrow (faster decode than PNG at train time)."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return {"bytes": buf.getvalue()}


def _make_conversation_refcoco(example: dict, prompt_column: str) -> dict:
    image_list = example["image"] if isinstance(example["image"], list) else [example["image"]]
    raw_bbox = example.get("bbox")
    
    first_image = _to_pil_image(image_list[0])
    image_size = first_image.size
    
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
    
    return {
        "prompts": prompts,
        "bbox": raw_bbox,
        "image_size": image_size,
    }


def _build_mix_norm_question(example: dict, prompt_column: str = "question") -> str:
    """
    Shared MIX_NORM prompt policy.

    Used by:
    - _make_conversation_auto_mix for GRPO
    - convert_mix_norm_to_sft for SFT
    """
    question_raw = str(example.get(prompt_column, example.get("question", "")) or "").strip()

    source = str(example.get("source", "") or "").lower()
    sample_type = str(example.get("sample_type", "") or "").lower()
    reward_type = str(example.get("reward_type", "") or "").lower()

    # Mantis/NLVR2 already stores the exact user prompt.
    # Do not append extra instructions, do not remove <image>, do not rewrite Options.
    if "mantis" in source or "nlvr2" in source or "multi_image_mcqa" in sample_type:
        return question_raw

    if "docvqa" in source or "document" in sample_type:
        return question_raw + "\nAnswer the question using a short word or phrase from the document."

    if "aokvqa" in source or "reasoning_vqa" in sample_type:
        return question_raw

    if "chartqa" in source or "chart" in sample_type:
        return question_raw

    if "mathvista" in source or "math_reasoning" in sample_type:
        return question_raw

    if "llava" in source or "instruction_vqa" in sample_type:
        return question_raw

    if "sharegpt4v" in source or "long" in sample_type:
        return question_raw if question_raw else "Please describe the image in detail."

    if "caption" in sample_type or "caption" in reward_type:
        return "Provide a one-sentence caption for the provided image."

    if "refcoco" in source or "grounding" in sample_type:
        return "Provide a short description for this region."

    if "gqa" in source or "textvqa" in source or reward_type == "vqa_match":
        return question_raw + "\nAnswer the question using a single word or phrase."

    return question_raw


def _mix_norm_get_answer(example: dict) -> str:
    """Choose a single SFT/GRPO target from MIX_NORM fields."""
    for key in ("answer", "fullAnswer"):
        value = example.get(key)
        if value is None:
            continue
        value = str(value).strip()
        if value and value.lower() not in {"none", "nan", "null"}:
            return value

    answers = example.get("answers")
    if isinstance(answers, (list, tuple)):
        for value in answers:
            if value is None:
                continue
            value = str(value).strip()
            if value and value.lower() not in {"none", "nan", "null"}:
                return value

    return ""


def _mix_norm_get_image_path(example: dict) -> str | None:
    """Get absolute local image path from MIX_NORM fields."""
    image_value = example.get("image_path") or example.get("image_uri")

    if image_value is None or str(image_value).strip() == "":
        return None

    image_value = str(image_value).strip()
    if image_value.startswith("file://"):
        image_value = image_value[len("file://"):]

    return image_value




def _mix_norm_get_image_paths(example: dict) -> list[str]:
    """
    Return one or more local image paths from MIX_NORM fields.

    Keep _mix_norm_get_image_path unchanged for old single-image code.
    This helper is for multi-image rows such as Mantis NLVR2.
    """
    value = example.get("image_path")
    if value is None or str(value).strip() == "":
        value = example.get("image_uri")

    if hasattr(value, "tolist"):
        value = value.tolist()

    def clean(x) -> str:
        if x is None:
            return ""
        p = str(x).strip()
        if p.startswith("file://"):
            p = p[len("file://"):]
        return p

    if isinstance(value, (list, tuple)):
        return [clean(x) for x in value if clean(x)]

    p = clean(value)
    if p:
        return [p]

    image_value = example.get("image")
    if hasattr(image_value, "tolist"):
        image_value = image_value.tolist()

    if isinstance(image_value, (list, tuple)):
        paths = []
        for x in image_value:
            if isinstance(x, str):
                p = clean(x)
                if p:
                    paths.append(p)
            elif isinstance(x, dict) and x.get("path"):
                p = clean(x.get("path"))
                if p:
                    paths.append(p)
        return paths

    if isinstance(image_value, str):
        p = clean(image_value)
        return [p] if p else []

    if isinstance(image_value, dict) and image_value.get("path"):
        p = clean(image_value.get("path"))
        return [p] if p else []

    return []
def _make_conversation_auto_mix(example: dict, prompt_column: str = "question") -> dict:
    """
    Generic prompt builder for MIX_NORM_PATHIMG.

    GRPO format:
        prompts + question

    The original answer column is kept by Dataset.map and used by reward funcs.
    """
    question = _build_mix_norm_question(example, prompt_column=prompt_column)
    image_path = _mix_norm_get_image_path(example)

    if image_path is None:
        image_item = {"type": "image"}
    else:
        image_item = {"type": "image", "image": image_path}

    prompts = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant."}],
        },
        {
            "role": "user",
            "content": [
                image_item,
                {"type": "text", "text": question},
            ],
        },
    ]

    return {
        "prompts": prompts,
        "question": question,
    }


def convert_mix_norm_to_sft(
    example: dict,
    prompt_column: str = "question",
    system_prompt: str | None = None,
) -> dict:
    """
    Convert MIX_NORM_PATHIMG row to TRL VLM SFT format.

    This function always emits an "images" column:
    - single-image rows: images = [path]
    - multi-image rows: images = [path0, path1, ...]

    Using one unified output column avoids Arrow schema mismatch when a full MIX
    contains both single-image and multi-image samples.
    """
    question = _build_mix_norm_question(example, prompt_column=prompt_column)
    answer = _mix_norm_get_answer(example)
    image_paths = _mix_norm_get_image_paths(example)

    messages = []

    if system_prompt:
        messages.append(
            {
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}],
            }
        )

    image_items = [{"type": "image"} for _ in image_paths] if image_paths else [{"type": "image"}]

    messages.append(
        {
            "role": "user",
            "content": [
                *image_items,
                {"type": "text", "text": question},
            ],
        }
    )

    messages.append(
        {
            "role": "assistant",
            "content": [{"type": "text", "text": answer}],
        }
    )

    return {
        "messages": messages,
        "images": image_paths,
    }

