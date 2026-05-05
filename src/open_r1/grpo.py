import logging
import os
import sys
from io import BytesIO

import PIL
from PIL import ImageDraw
from PIL.Image import Image

import datasets
from datasets import concatenate_datasets

import transformers
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint

from open_r1.configs import GRPOConfig, GRPOScriptArguments, RLTRModelConfig
from open_r1.rewards import get_reward_funcs
from open_r1.utils import get_dataset, get_model, get_tokenizer
from open_r1.utils.callbacks import get_callbacks
from open_r1.utils.wandb_logging import init_wandb_training
from open_r1.grpo_trainer import GRPOTrainer
from trl import TrlParser, get_peft_config

from qwen_vl_utils import smart_resize

logger = logging.getLogger(__name__)


def main(script_args, training_args, model_args):
    # Set seed for reproducibility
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

    # Log on each process a small summary
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f" distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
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

    # Load the dataset
    dataset = get_dataset(script_args)
    # train是val+test+testA+testB
    dataset['train'] = concatenate_datasets([dataset['val'], dataset['test'], dataset['testA'], dataset['testB']])

    ################
    # Load tokenizer
    ################
    tokenizer = get_tokenizer(model_args, training_args)

    ##############
    # Load model #
    ##############
    logger.info("*** Loading model ***")
    model = get_model(model_args, training_args)

    # Get reward functions from the registry
    reward_funcs = get_reward_funcs(script_args)

    # Format into conversation
    def make_conversation(example, prompt_column: str = script_args.dataset_prompt_column):
        def is_number(value) -> bool:
            return isinstance(value, (int, float)) and not isinstance(value, bool)

        def is_box_list(value) -> bool:
            return isinstance(value, (list, tuple)) and len(value) == 4 and all(is_number(coord) for coord in value)

        def normalize_box_coordinates(raw_box):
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

            if is_box_list(raw_box):
                x1, y1, x2, y2 = [float(coord) for coord in raw_box]
                # If the 3rd/4th values are not valid xyxy corners, treat as width/height.
                coordinate_mode = "xywh" if x2 <= x1 or y2 <= y1 else "xyxy"
                return x1, y1, x2, y2, coordinate_mode

            return None

        def collect_boxes_for_image(raw_bbox, image_idx: int, num_images: int):
            if raw_bbox is None:
                return []

            if normalize_box_coordinates(raw_bbox) is not None:
                return [raw_bbox]

            if isinstance(raw_bbox, dict):
                if "bbox" in raw_bbox:
                    return collect_boxes_for_image(raw_bbox["bbox"], image_idx, num_images)
                if "boxes" in raw_bbox:
                    return collect_boxes_for_image(raw_bbox["boxes"], image_idx, num_images)
                return []

            if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) == 0:
                return []

            if num_images > 1 and len(raw_bbox) == num_images:
                return collect_boxes_for_image(raw_bbox[image_idx], image_idx, num_images)

            return [box for box in raw_bbox if normalize_box_coordinates(box) is not None]

        def to_pil_image(image_obj) -> Image:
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

        def draw_bboxes(image: Image, boxes, original_size: tuple[int, int]) -> Image:
            if not boxes:
                return image

            draw = ImageDraw.Draw(image)
            dst_width, dst_height = image.size
            src_width, src_height = original_size
            line_width = max(2, min(dst_width, dst_height) // 160)

            for raw_box in boxes:
                normalized_box = normalize_box_coordinates(raw_box)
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

        def post_process_image(image_obj, boxes) -> Image:
            image = to_pil_image(image_obj)
            original_size = image.size
            if smart_resize is not None:
                width, height = image.size
                resized_height, resized_width = smart_resize(
                    height, width, factor=28, max_pixels=256 * 28 * 28
                )
                image = image.resize((resized_width, resized_height))
            return draw_bboxes(image, boxes, original_size)

        def pil_image_to_arrow_value(image: Image) -> dict:
            """HF Datasets / Arrow cannot store raw PIL.Image; use bytes like Image() feature."""
            buf = BytesIO()
            image.save(buf, format="PNG")
            return {"bytes": buf.getvalue()}

        image_list = example["image"] if isinstance(example["image"], list) else [example["image"]]
        raw_bbox = example.get("bbox")
        image_data = [
            post_process_image(image_obj, collect_boxes_for_image(raw_bbox, image_idx, len(image_list)))
            for image_idx, image_obj in enumerate(image_list)
        ]

        placeholders = [{"type": "image", "image": pil_image_to_arrow_value(image_d)} for image_d in image_data]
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
        
        # inputs = tokenizer.apply_chat_template(
        #     messages, 
        #     tokenize=True, 
        #     add_generation_prompt=True,
        #     return_dict=True,
        # )

        return {
            "prompts": prompts,
        }

    dataset = dataset.map(make_conversation)

    #############################
    # Initialize the GRPO trainer
    #############################
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=(dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None),
        peft_config=get_peft_config(model_args),
        callbacks=get_callbacks(training_args, model_args),
        processing_class=tokenizer,
    )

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
    metrics["train_samples"] = len(dataset[script_args.dataset_train_split])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    ##################################
    # Save model and create model card
    ##################################
    logger.info("*** Save model ***")
    # Align the model's generation config with the tokenizer's eos token
    # to avoid unbounded generation in the transformers `pipeline()` function
    trainer.model.generation_config.eos_token_id = tokenizer.tokenizer.eos_token_id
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
        metrics["eval_samples"] = len(dataset[script_args.dataset_test_split])
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    #############
    # push to hub
    #############
    if training_args.push_to_hub:
        logger.info("Pushing to hub...")
        trainer.push_to_hub(**kwargs)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, RLTRModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config(fail_with_unknown_args=True)
    main(script_args, training_args, model_args)
