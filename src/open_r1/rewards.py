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

"""Reward functions for GRPO training."""

import asyncio
import json
import math
import re
from difflib import SequenceMatcher
from functools import partial, update_wrapper
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Union

import torch

from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, verify

from .utils.code_providers import get_provider
from .utils.competitive_programming import (
    SubtaskResult,
    add_includes,
    get_morph_client_from_env,
    get_piston_client_from_env,
)
from .utils.competitive_programming import patch_code as cf_patch_code
from .utils.competitive_programming import score_submission as cf_score_submission
from .utils.competitive_programming import score_subtask


def rltr_match_reward(
    solutions: Sequence[Union[str, Sequence[str]]],
    completions: List[str],
    **kwargs,
) -> List[Optional[float]]:
    """
    RefCOCO / referring-expression style reward.

    ``solutions[i]`` may be several acceptable human phrases (synonyms across annotators);
    reward is the best similarity between the model completion and any gold phrase.

    Completions may optionally wrap the answer in ``<answer>...</answer>``; if present,
    only that span is graded (same convention as ``format_reward``).

    Similarity mixes exact match after normalization with token‑F1 and character
    SequenceMatcher ratio, so spelling variants still get partial credit unless you
    only want exact hits (clamp output yourself in config if needed).

    Args:
        solutions: Per-example gold. Each entry is ``str`` or ``list[str]``.
        completions: Decoded assistant strings aligned with ``solutions``.
    """

    rewards: List[Optional[float]] = []

    def _normalize(s: str) -> str:
        s = (s or "").lower().strip()
        s = re.sub(r"\s+", " ", s)
        return s

    def _token_f1(p: str, g: str) -> float:
        pt = set(p.split())
        gt = set(g.split())
        if not pt and not gt:
            return 1.0
        if not pt or not gt:
            return 0.0
        inter = len(pt & gt)
        if inter == 0:
            return 0.0
        prec = inter / len(pt)
        rec = inter / len(gt)
        return 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    def _extract_answer_span(text: str) -> str:
        m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
        return text.strip()

    def _as_gold_list(sol: Union[str, Sequence[str], Any]) -> list[str]:
        if sol is None:
            return []
        if isinstance(sol, str):
            return [sol] if sol else []
        if isinstance(sol, (list, tuple)):
            out: list[str] = []
            for x in sol:
                if isinstance(x, str) and x:
                    out.append(x)
                elif x is not None and not isinstance(x, (list, tuple, dict)):
                    xs = str(x).strip()
                    if xs:
                        out.append(xs)
            return out
        xs = str(sol).strip()
        return [xs] if xs else []

    def _similarity(pred: str, gold: str) -> float:
        """Return similarity in ``[0, 1]`` for one hypothesis vs one gold string."""
        p, g = _normalize(pred), _normalize(gold)
        if not p or not g:
            return 0.0 if (p or g) else 1.0
        if p == g:
            return 1.0
        char_ratio = SequenceMatcher(None, p, g).ratio()
        return max(_token_f1(p, g), char_ratio)

    for idx, completion in enumerate(completions):
        if idx >= len(solutions):
            rewards.append(None)
            continue

        golds = _as_gold_list(solutions[idx])
        if not golds:
            rewards.append(None)
            continue

        pred_raw = _extract_answer_span(completion)
        pred_n = _normalize(pred_raw)

        best = max(_similarity(pred_raw, gold) for gold in golds)
        # Empty model span after extraction → no match
        rewards.append(best if pred_n else 0.0)

    return rewards


PRUNING_CONTEXT_REWARD_NAMES = frozenset({"bbox_iou", "attention_consistency"})


def bbox_iou_reward(
    solutions: Sequence[Union[str, Sequence[str]]],
    completions: List[str],
    inputs: Optional[list[dict[str, Any]]] = None,
    visual_mask_rows: Optional[torch.Tensor] = None,
    imb_full: Optional[torch.Tensor] = None,
    image_grid_thw: Optional[torch.Tensor] = None,
    num_generations: Optional[int] = None,
    target_bboxes: Optional[Sequence[Any]] = None,
    image_sizes: Optional[Sequence[Any]] = None,
    **kwargs,
) -> List[Optional[float]]:
    """
    Mask-level bbox overlap reward.

    Requirements:
      - target_bboxes: absolute xywh, [x, y, w, h] or [[x, y, w, h]]
      - image_size: [W, H]
      - visual_mask_rows / imb_full / image_grid_thw from pruning_context

    Reward:
      - overlap = intersection / min(kept_area, bbox_area)
      - range: [0, 1]
    """
    del solutions, kwargs

    if (
        inputs is None
        or visual_mask_rows is None
        or imb_full is None
        or image_grid_thw is None
        or num_generations is None
    ):
        return [0.0] * len(completions)

    device = visual_mask_rows.device
    rewards: List[Optional[float]] = []

    local_batch_size = int(visual_mask_rows.size(0))
    g = int(num_generations)

    for row in range(local_batch_size):
        src_idx = row // g

        if len(inputs) == local_batch_size:
            sample = inputs[row]
        else:
            sample = inputs[min(src_idx, len(inputs) - 1)]

        box = sample.get("target_bboxes", None)

        box_empty = (
            box is None
            or (isinstance(box, str) and box == "")
            or (isinstance(box, (list, tuple)) and len(box) == 0)
        )

        if box_empty and target_bboxes is not None:
            if row < len(target_bboxes):
                box = target_bboxes[row]
            elif src_idx < len(target_bboxes):
                box = target_bboxes[src_idx]

        if isinstance(box, torch.Tensor):
            box = box.detach().cpu().tolist()
        elif hasattr(box, "tolist"):
            box = box.tolist()

        # Accept [x, y, w, h] or [[x, y, w, h]]
        if isinstance(box, (list, tuple)) and len(box) > 0:
            if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
                pass
            elif isinstance(box[0], (list, tuple)) and len(box[0]) >= 4:
                box = box[0]
            else:
                rewards.append(None)
                continue
        else:
            rewards.append(None)
            continue

        image_size = sample.get("image_size", None)

        image_size_empty = (
            image_size is None
            or (isinstance(image_size, str) and image_size == "")
            or (isinstance(image_size, (list, tuple)) and len(image_size) == 0)
        )

        if image_size_empty and image_sizes is not None:
            if row < len(image_sizes):
                image_size = image_sizes[row]
            elif src_idx < len(image_sizes):
                image_size = image_sizes[src_idx]

        if isinstance(image_size, torch.Tensor):
            image_size = image_size.detach().cpu().tolist()
        elif hasattr(image_size, "tolist"):
            image_size = image_size.tolist()

        if not isinstance(image_size, (list, tuple)) or len(image_size) < 2:
            rewards.append(None)
            continue

        try:
            x, y, w, h = [float(v) for v in box[:4]]
            img_w, img_h = float(image_size[0]), float(image_size[1])
        except Exception:
            rewards.append(None)
            continue

        if img_w <= 0 or img_h <= 0 or w <= 0 or h <= 0:
            rewards.append(None)
            continue

        # Absolute xywh -> normalized xyxy
        x1 = max(0.0, min(1.0, x / img_w))
        y1 = max(0.0, min(1.0, y / img_h))
        x2 = max(0.0, min(1.0, (x + w) / img_w))
        y2 = max(0.0, min(1.0, (y + h) / img_h))

        if x2 <= x1 or y2 <= y1:
            rewards.append(None)
            continue

        if image_grid_thw.size(0) == local_batch_size:
            grid = image_grid_thw[row]
        else:
            grid = image_grid_thw[min(src_idx, image_grid_thw.size(0) - 1)]

        raw_grid_h = int(grid[-2].item())
        raw_grid_w = int(grid[-1].item())

        vis_idx = imb_full[row]
        kept_mask = visual_mask_rows[row, vis_idx].bool()

        grid_h, grid_w = raw_grid_h, raw_grid_w
        for merge_size in (1, 2, 4, 8):
            if (
                raw_grid_h % merge_size == 0
                and raw_grid_w % merge_size == 0
                and (raw_grid_h // merge_size) * (raw_grid_w // merge_size) == kept_mask.numel()
            ):
                grid_h = raw_grid_h // merge_size
                grid_w = raw_grid_w // merge_size
                break

        xs = (torch.arange(grid_w, device=device).float() + 0.5) / float(grid_w)
        ys = (torch.arange(grid_h, device=device).float() + 0.5) / float(grid_h)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")

        bbox_mask = ((xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)).reshape(-1)

        n = min(kept_mask.numel(), bbox_mask.numel())
        if n == 0:
            rewards.append(None)
            continue

        kept_mask = kept_mask[:n]
        bbox_mask = bbox_mask[:n]

        inter = (kept_mask & bbox_mask).sum().float()
        kept_area = kept_mask.sum().float()
        bbox_area = bbox_mask.sum().float()

        min_area = torch.minimum(kept_area, bbox_area)

        if kept_area.item() <= 0 or bbox_area.item() <= 0 or min_area.item() <= 0:
            rewards.append(None)
        else:

            reward = inter / min_area.clamp(min=1.0)
            rewards.append(float(reward.clamp(min=0.0, max=1.0).item()))

    return rewards

bbox_iou_reward.needs_pruning_context = True  # type: ignore[attr-defined]


def attention_consistency_reward(
    completions: List[str],
    attention_consistency_scores: Optional[Sequence[float]] = None,
    **kwargs,
) -> List[Optional[float]]:
    """Return precomputed full-vs-masked decoder attention consistency scores from the trainer."""
    del kwargs

    if attention_consistency_scores is None:
        return [0.0] * len(completions)

    rewards: List[Optional[float]] = []
    for idx in range(len(completions)):
        if idx >= len(attention_consistency_scores):
            rewards.append(None)
            continue
        score = attention_consistency_scores[idx]
        if score is None:
            rewards.append(None)
        else:
            rewards.append(float(score))
    return rewards


attention_consistency_reward.needs_pruning_context = True  # type: ignore[attr-defined]


def accuracy_reward(completions: list[list[dict[str, str]]], solution: list[str], **kwargs) -> list[Optional[float]]:
    """Reward function that checks if the completion is the same as the ground truth."""
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    for content, sol in zip(contents, solution):
        gold_parsed = parse(
            sol,
            extraction_mode="first_match",
        )
        if len(gold_parsed) != 0:
            # We require the answer to be provided in correct latex (no malformed operators)
            answer_parsed = parse(
                content,
                extraction_config=[
                    LatexExtractionConfig(
                        normalization_config=NormalizationConfig(
                            nits=False,
                            malformed_operators=False,
                            basic_latex=True,
                            boxed="all",
                            units=True,
                        ),
                        # Ensures that boxed is tried first
                        boxed_match_priority=0,
                        try_extract_without_anchor=False,
                    )
                ],
                extraction_mode="first_match",
            )
            # Compute binary rewards if verifiable, `None` otherwise to skip this example
            try:
                reward = float(verify(gold_parsed, answer_parsed))
            except Exception as e:
                print(f"verify failed: {e}, answer: {answer_parsed}, gold: {gold_parsed}")
                reward = None
        else:
            # If the gold solution is not parseable, we assign `None` to skip this example
            reward = None
            print("Failed to parse gold solution: ", sol)
        rewards.append(reward)

    return rewards


def format_reward(completions, **kwargs):
    """Reward function that checks if the reasoning process is enclosed within <think> and </think> tags, while the final answer is enclosed within <answer> and </answer> tags."""
    pattern = r"^<think>\n.*?\n</think>\n<answer>\n.*?\n</answer>$"
    completion_contents = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, content, re.DOTALL | re.MULTILINE) for content in completion_contents]
    return [1.0 if match else 0.0 for match in matches]


def tag_count_reward(completions, **kwargs) -> list[float]:
    """Reward function that checks if we produce the desired number of think and answer tags associated with `format_reward()`.

    Adapted from: https://gist.github.com/willccbb/4676755236bb08cab5f4e54a0475d6fb#file-grpo_demo-py-L90
    """

    def count_tags(text: str) -> float:
        count = 0.0
        if text.count("<think>\n") == 1:
            count += 0.25
        if text.count("\n</think>\n") == 1:
            count += 0.25
        if text.count("\n<answer>\n") == 1:
            count += 0.25
        if text.count("\n</answer>") == 1:
            count += 0.25
        return count

    contents = [completion[0]["content"] for completion in completions]
    return [count_tags(c) for c in contents]


def reasoning_steps_reward(completions, **kwargs):
    r"""Reward function that checks for clear step-by-step reasoning.
    Regex pattern:
        Step \d+: - matches "Step 1:", "Step 2:", etc.
        ^\d+\. - matches numbered lists like "1.", "2.", etc. at start of line
        \n- - matches bullet points with hyphens
        \n\* - matches bullet points with asterisks
        First,|Second,|Next,|Finally, - matches transition words
    """
    pattern = r"(Step \d+:|^\d+\.|\n-|\n\*|First,|Second,|Next,|Finally,)"
    completion_contents = [completion[0]["content"] for completion in completions]
    matches = [len(re.findall(pattern, content)) for content in completion_contents]

    # Magic number 3 to encourage 3 steps and more, otherwise partial reward
    return [min(1.0, count / 3) for count in matches]


def len_reward(completions: list[Dict[str, str]], solution: list[str], **kwargs) -> float:
    """Compute length-based rewards to discourage overthinking and promote token efficiency.

    Taken from the Kimi 1.5 tech report: https://huggingface.co/papers/2501.12599

    Args:
        completions: List of model completions
        solution: List of ground truth solutions

    Returns:
        List of rewards where:
        - For correct answers: reward = 0.5 - (len - min_len)/(max_len - min_len)
        - For incorrect answers: reward = min(0, 0.5 - (len - min_len)/(max_len - min_len))
    """
    contents = [completion[0]["content"] for completion in completions]

    # First check correctness of answers
    correctness = []
    for content, sol in zip(contents, solution):
        gold_parsed = parse(
            sol,
            extraction_mode="first_match",
            extraction_config=[LatexExtractionConfig()],
        )
        if len(gold_parsed) == 0:
            # Skip unparseable examples
            correctness.append(True)  # Treat as correct to avoid penalizing
            print("Failed to parse gold solution: ", sol)
            continue

        answer_parsed = parse(
            content,
            extraction_config=[
                LatexExtractionConfig(
                    normalization_config=NormalizationConfig(
                        nits=False,
                        malformed_operators=False,
                        basic_latex=True,
                        boxed=True,
                        units=True,
                    ),
                    boxed_match_priority=0,
                    try_extract_without_anchor=False,
                )
            ],
            extraction_mode="first_match",
        )
        correctness.append(verify(answer_parsed, gold_parsed))

    # Calculate lengths
    lengths = [len(content) for content in contents]
    min_len = min(lengths)
    max_len = max(lengths)

    # If all responses have the same length, return zero rewards
    if max_len == min_len:
        return [0.0] * len(completions)

    rewards = []
    for length, is_correct in zip(lengths, correctness):
        lambda_val = 0.5 - (length - min_len) / (max_len - min_len)

        if is_correct:
            reward = lambda_val
        else:
            reward = min(0, lambda_val)

        rewards.append(float(reward))

    return rewards


def get_cosine_scaled_reward(
    min_value_wrong: float = -1.0,
    max_value_wrong: float = -0.5,
    min_value_correct: float = 0.5,
    max_value_correct: float = 1.0,
    max_len: int = 1000,
):
    def cosine_scaled_reward(completions, solution, **kwargs):
        """Reward function that scales based on completion length using a cosine schedule.

        Shorter correct solutions are rewarded more than longer ones.
        Longer incorrect solutions are penalized less than shorter ones.

        Args:
            completions: List of model completions
            solution: List of ground truth solutions

        This function is parameterized by the following arguments:
            min_value_wrong: Minimum reward for wrong answers
            max_value_wrong: Maximum reward for wrong answers
            min_value_correct: Minimum reward for correct answers
            max_value_correct: Maximum reward for correct answers
            max_len: Maximum length for scaling
        """
        contents = [completion[0]["content"] for completion in completions]
        rewards = []

        for content, sol in zip(contents, solution):
            gold_parsed = parse(
                sol,
                extraction_mode="first_match",
                extraction_config=[LatexExtractionConfig()],
            )
            if len(gold_parsed) == 0:
                rewards.append(1.0)  # Skip unparseable examples
                print("Failed to parse gold solution: ", sol)
                continue

            answer_parsed = parse(
                content,
                extraction_config=[
                    LatexExtractionConfig(
                        normalization_config=NormalizationConfig(
                            nits=False,
                            malformed_operators=False,
                            basic_latex=True,
                            boxed=True,
                            units=True,
                        ),
                        boxed_match_priority=0,
                        try_extract_without_anchor=False,
                    )
                ],
                extraction_mode="first_match",
            )

            is_correct = verify(answer_parsed, gold_parsed)
            gen_len = len(content)

            # Apply cosine scaling based on length
            progress = gen_len / max_len
            cosine = math.cos(progress * math.pi)

            if is_correct:
                min_value = min_value_correct
                max_value = max_value_correct
            else:
                # Swap min/max for incorrect answers
                min_value = max_value_wrong
                max_value = min_value_wrong

            reward = min_value + 0.5 * (max_value - min_value) * (1.0 + cosine)
            rewards.append(float(reward))

        return rewards

    return cosine_scaled_reward


def get_repetition_penalty_reward(ngram_size: int, max_penalty: float, language: str = "en"):
    """
    Computes N-gram repetition penalty as described in Appendix C.2 of https://huggingface.co/papers/2502.03373.
    Reference implementation from: https://github.com/eddycmu/demystify-long-cot/blob/release/openrlhf/openrlhf/reward/repetition.py

    Args:
    ngram_size: size of the n-grams
    max_penalty: Maximum (negative) penalty for wrong answers
    language: Language of the text, defaults to `en`. Used to choose the way to split the text into n-grams.
    """
    if max_penalty > 0:
        raise ValueError(f"max_penalty {max_penalty} should not be positive")

    if language == "en":

        def zipngram(text: str, ngram_size: int):
            words = text.lower().split()
            return zip(*[words[i:] for i in range(ngram_size)]), words

    elif language == "zh":
        from transformers.utils.import_utils import _is_package_available

        if not _is_package_available("jieba"):
            raise ValueError("Please install jieba to use Chinese language")

        def zipngram(text: str, ngram_size: int):
            import jieba

            seg_list = list(jieba.cut(text))
            return zip(*[seg_list[i:] for i in range(ngram_size)]), seg_list

    else:
        raise ValueError(
            f"Word splitting for language `{language}` is not yet implemented. Please implement your own zip-ngram function."
        )

    def repetition_penalty_reward(completions, **kwargs) -> float:
        """
        reward function the penalizes repetitions
        ref implementation: https://github.com/eddycmu/demystify-long-cot/blob/release/openrlhf/openrlhf/reward/repetition.py

        Args:
            completions: List of model completions
        """

        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        for completion in contents:
            if completion == "":
                rewards.append(0.0)
                continue

            ngrams = set()
            total = 0
            ngram_array, words = zipngram(completion, ngram_size)

            if len(words) < ngram_size:
                rewards.append(0.0)
                continue

            for ng in ngram_array:
                ngrams.add(ng)
                total += 1

            scaling = 1 - len(ngrams) / total
            reward = scaling * max_penalty
            rewards.append(reward)
        return rewards

    return repetition_penalty_reward


def _init_event_loop():
    """Initialize or get the current event loop."""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop


def ioi_code_reward(completions, test_batch_size: int = 1, provider_type: str = "piston", **kwargs) -> list[float]:
    """Reward function that evaluates IOI problems using a specified execution client.

    Assumes the dataset has the same format as hf.co/datasets/open-r1/ioi

    Args:
        completions: List of model completions to evaluate
        test_batch_size: Evaluate these many test cases in parallel, then check if any of them failed (0 score):
                       if so stop evaluating; otherwise continue with the next batch of test cases.
        provider_type: The execution provider to use (default: "piston"). Supported values: "piston", "morph"
        **kwargs: Additional arguments passed from the dataset
    """
    # Get the appropriate client based on provider_type
    if provider_type == "morph":
        execution_client = get_morph_client_from_env()
    else:
        # for info on setting up piston workers, see slurm/piston/README.md
        execution_client = get_piston_client_from_env()

    code_snippets = [
        # note: grading is automatically skipped if no code is extracted
        add_includes(extract_code(completion[-1]["content"], "cpp"), problem_id)
        for completion, problem_id in zip(completions, kwargs["id"])
    ]

    async def run_catch_exceptions(task):
        try:
            return await task
        except Exception as e:
            print(f"Error from {provider_type} worker: {e}")
            return SubtaskResult()

    problems_data = [dict(zip(kwargs.keys(), values)) for values in zip(*kwargs.values())]

    loop = _init_event_loop()
    evals = [
        loop.create_task(
            run_catch_exceptions(
                score_subtask(
                    execution_client,
                    problem_data,
                    code,
                    test_batch_size=test_batch_size,
                )
            )
        )
        for problem_data, code in zip(problems_data, code_snippets)
    ]
    results = loop.run_until_complete(asyncio.gather(*evals))

    return [result.score for result in results]


def cf_code_reward(
    completions,
    test_batch_size: int = 1,
    patch_code: bool = False,
    scoring_mode: Literal["pass_fail", "partial", "weighted_sum"] = "weighted_sum",
    **kwargs,
) -> list[float]:
    """Reward function that evaluates Codeforces problems using Piston+our CF package.

    Assumes the dataset has the same format as hf.co/datasets/open-r1/codeforces (verifiable-prompts subset)

    test_batch_size: evaluate these many test cases in parallel, then check if any of them failed (0 score): if so stop evaluating; otherwise continue with the next batch of test cases.
    """
    # for info on setting up piston workers, see slurm/piston/README.md
    piston_client = get_piston_client_from_env()

    languages = kwargs["language"] if "language" in kwargs else [None] * len(completions)
    code_snippets = [
        # note: grading is automatically skipped if a problem has no tests
        cf_patch_code(extract_code(completion[-1]["content"], language), language)
        if patch_code
        else extract_code(completion[-1]["content"], language)
        for completion, language in zip(completions, languages)
    ]

    async def run_catch_exceptions(task):
        try:
            return await task
        except Exception as e:
            print(f"Error from Piston worker: {e}")
            return None

    # load problem data. undo separating kwargs by column
    problems_data = [dict(zip(kwargs.keys(), values)) for values in zip(*kwargs.values())]

    loop = _init_event_loop()
    evals = [
        loop.create_task(
            run_catch_exceptions(
                cf_score_submission(
                    piston_client,
                    problem_data,
                    code,
                    test_batch_size=test_batch_size,
                    scoring_mode=scoring_mode,
                    submission_language=problem_data.get("language", None),
                )
            )
        )
        for problem_data, code in zip(problems_data, code_snippets)
    ]
    results = loop.run_until_complete(asyncio.gather(*evals))

    return results


def extract_code(completion: str, language: str | None = "python") -> str:
    if language is None:
        return ""
    pattern = re.compile(rf"```{language}\n(.*?)```", re.DOTALL)
    matches = pattern.findall(completion)
    extracted_answer = matches[-1] if len(matches) >= 1 else ""
    return extracted_answer


def binary_code_reward(
    completions,
    num_parallel: int = 2,
    provider_type: str = "e2b",
    enforce_same_language: bool = False,
    **kwargs,
) -> list[float]:
    rewards = code_reward(
        completions,
        num_parallel=num_parallel,
        provider_type=provider_type,
        enforce_same_language=enforce_same_language,
        **kwargs,
    )
    BINARY_THRESHOLD = 0.99

    output = []
    for reward in rewards:
        if reward is None:
            output.append(None)
        else:
            output.append(1.0 if reward > BINARY_THRESHOLD else 0.0)

    return output


def code_reward(
    completions,
    num_parallel: int = 2,
    provider_type: str = "e2b",
    enforce_same_language: bool = False,
    **kwargs,
) -> list[float]:
    """Reward function that evaluates code snippets using a code execution provider.

    Assumes the dataset contains a `verification_info` column with test cases.

    Args:
        completions: List of model completions to evaluate
        num_parallel: Number of parallel code executions (default: 2)
        provider_type: Which code execution provider to use (default: "e2b")
        enforce_same_language: If True, verify all problems use the same language (default: False)
        **kwargs: Additional arguments passed to the verification
    """
    evaluation_script_template = """
    import subprocess
    import json

    def evaluate_code(code, test_cases):
        passed = 0
        total = len(test_cases)
        exec_timeout = 5

        for case in test_cases:
            process = subprocess.run(
                ["python3", "-c", code],
                input=case["input"],
                text=True,
                capture_output=True,
                timeout=exec_timeout
            )

            if process.returncode != 0:  # Error in execution
                continue

            output = process.stdout.strip()

            # TODO: implement a proper validator to compare against ground truth. For now we just check for exact string match on each line of stdout.
            all_correct = True
            for line1, line2 in zip(output.split('\\n'), case['output'].split('\\n')):
                all_correct = all_correct and line1.strip() == line2.strip()

            if all_correct:
                passed += 1

        success_rate = (passed / total)
        return success_rate

    code_snippet = {code}
    test_cases = json.loads({test_cases})

    evaluate_code(code_snippet, test_cases)
    """

    code_snippets = [extract_code(completion[-1]["content"]) for completion in completions]
    verification_info = kwargs["verification_info"]

    template = evaluation_script_template

    scripts = [
        template.format(code=json.dumps(code), test_cases=json.dumps(json.dumps(info["test_cases"])))
        for code, info in zip(code_snippets, verification_info)
    ]

    language = verification_info[0]["language"]

    if enforce_same_language:
        all_same_language = all(v["language"] == language for v in verification_info)
        if not all_same_language:
            raise ValueError("All verification_info must have the same language", verification_info)

    execution_provider = get_provider(
        provider_type=provider_type,
        num_parallel=num_parallel,
        **kwargs,
    )

    return execution_provider.execute_scripts(scripts, ["python"] * len(scripts))


def get_code_format_reward(language: str = "python"):
    """Format reward function specifically for code responses.

    Args:
        language: Programming language supported by E2B https://e2b.dev/docs/code-interpreting/supported-languages
    """

    def code_format_reward(completions, **kwargs):
        # if there is a language field, use it instead of the default language. This way we can have mixed language training.
        languages = kwargs["language"] if "language" in kwargs else [language] * len(completions)

        completion_contents = [completion[0]["content"] for completion in completions]
        matches = [
            re.match(
                rf"^<think>\n.*?\n</think>\n<answer>\n.*?```{sample_language}.*?```.*?\n</answer>$",
                content,
                re.DOTALL | re.MULTILINE,
            )
            for content, sample_language in zip(completion_contents, languages)
        ]
        return [1.0 if match else 0.0 for match in matches]

    return code_format_reward


def get_soft_overlong_punishment(max_completion_len, soft_punish_cache):
    """
    Reward function that penalizes overlong completions. It is used to penalize overlong completions,
    but not to reward shorter completions. Reference: Eq. (13) from the DAPO paper (https://huggingface.co/papers/2503.14476)

    Args:
        max_completion_len: Maximum length of the completion
        soft_punish_cache: Minimum length of the completion. If set to 0, no minimum length is applied.
    """

    def soft_overlong_punishment_reward(completion_ids: list[list[int]], **kwargs) -> list[float]:
        """Reward function that penalizes overlong completions."""
        rewards = []
        for ids in completion_ids:
            completion_length = len(ids)
            if completion_length <= max_completion_len - soft_punish_cache:
                rewards.append(0.0)
            elif max_completion_len - soft_punish_cache < completion_length <= max_completion_len:
                rewards.append((max_completion_len - soft_punish_cache - completion_length) / soft_punish_cache)
            else:
                rewards.append(-1.0)
        return rewards

    return soft_overlong_punishment_reward


def get_reward_funcs(script_args) -> list[Callable]:
    REWARD_FUNCS_REGISTRY = {
        "rltr_match": rltr_match_reward,
        "accuracy": accuracy_reward,
        "format": format_reward,
        "reasoning_steps": reasoning_steps_reward,
        "cosine": get_cosine_scaled_reward(
            min_value_wrong=script_args.cosine_min_value_wrong,
            max_value_wrong=script_args.cosine_max_value_wrong,
            min_value_correct=script_args.cosine_min_value_correct,
            max_value_correct=script_args.cosine_max_value_correct,
            max_len=script_args.cosine_max_len,
        ),
        "repetition_penalty": get_repetition_penalty_reward(
            ngram_size=script_args.repetition_n_grams,
            max_penalty=script_args.repetition_max_penalty,
        ),
        "length": len_reward,
        "code": update_wrapper(
            partial(
                code_reward,
                num_parallel=script_args.parallel_code_exec_per_proc,
                provider_type=script_args.code_provider,
                enforce_same_language=getattr(script_args, "enforce_same_language", False),
            ),
            code_reward,
        ),
        "binary_code": update_wrapper(
            partial(
                binary_code_reward,
                num_parallel=script_args.parallel_code_exec_per_proc,
                provider_type=script_args.code_provider,
                enforce_same_language=getattr(script_args, "enforce_same_language", False),
            ),
            binary_code_reward,
        ),
        "ioi_code": update_wrapper(
            partial(
                ioi_code_reward,
                test_batch_size=script_args.code_eval_test_batch_size,
                provider_type=getattr(script_args, "ioi_provider", "piston"),
            ),
            ioi_code_reward,
        ),
        "cf_code": update_wrapper(
            partial(
                cf_code_reward,
                test_batch_size=script_args.code_eval_test_batch_size,
                scoring_mode=script_args.code_eval_scoring_mode,
            ),
            cf_code_reward,
        ),
        "code_format": get_code_format_reward(language=script_args.code_language),
        "tag_count": tag_count_reward,
        "soft_overlong_punishment": get_soft_overlong_punishment(
            max_completion_len=script_args.max_completion_len,
            soft_punish_cache=script_args.soft_punish_cache,
        ),
        "bbox_iou": bbox_iou_reward,
        "attention_consistency": attention_consistency_reward,
    }
    reward_funcs = [REWARD_FUNCS_REGISTRY[func] for func in script_args.reward_funcs]

    return reward_funcs
