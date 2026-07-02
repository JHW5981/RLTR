#!/usr/bin/env bash
# Hyperparameter search for RLTR SFT: train -> eval (keep ratio = 0.2 only).
#
# Usage:
#   bash scripts/train-sft-eval-search.sh                     # run all experiments
#   bash scripts/train-sft-eval-search.sh --only baseline   # single experiment
#   bash scripts/train-sft-eval-search.sh --skip-train        # eval only (needs existing checkpoints)
#   bash scripts/train-sft-eval-search.sh --skip-eval         # train only
#   bash scripts/train-sft-eval-search.sh --from keep-0.1     # resume from an experiment
#
# Environment overrides:
#   TRAIN_GPUS=4,5          GPUs for training (default: 4,5)
#   EVAL_GPUS=4             GPU for lmms-eval (default: 4, single-process)
#   ACCELERATOR=ddp         accelerate config name (default: ddp)
#   BASE_CONFIG=...         base yaml (default: config_demo_full_data.yaml)
#   SEARCH_DATA_ROOT=...    where to write checkpoints (default: data/hparam-search)

set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ENV="${CONDA_ENV:-rltr}"

if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/anaconda3/etc/profile.d/conda.sh"
fi
if command -v conda &>/dev/null; then
  conda activate "$CONDA_ENV" 2>/dev/null || true
fi
BASE_CONFIG="${BASE_CONFIG:-$PROJECT_ROOT/recipes/RLTR_Qwen3VL_2B/sft/config_demo_full_data.yaml}"
SEARCH_DATA_ROOT="${SEARCH_DATA_ROOT:-$PROJECT_ROOT/data/hparam-search}"
# train-sft.sh 要求 config 必须在 recipes/.../sft/ 目录下
SEARCH_CONFIG_DIR="${SEARCH_CONFIG_DIR:-$PROJECT_ROOT/recipes/RLTR_Qwen3VL_2B/sft}"
EVAL_RESULTS_ROOT="${PROJECT_ROOT}/eval/results/hparam-search"
TRAIN_GPUS="${TRAIN_GPUS:-4,5}"
EVAL_GPUS="${EVAL_GPUS:-4}"
ACCELERATOR="${ACCELERATOR:-ddp}"
EVAL_KEEP_RATIO="${EVAL_KEEP_RATIO:-0.2}"

SKIP_TRAIN=0
SKIP_EVAL=0
ONLY_EXP=""
FROM_EXP=""
SKIP_COMPLETED=1

usage() {
  cat <<'EOF'
Usage: bash scripts/train-sft-eval-search.sh [options]

Options:
  --only NAME       run a single experiment by name (e.g. baseline, lr1e-4, blocks-8)
  --skip-train      skip training, only run eval (checkpoint must exist)
  --skip-eval       skip eval after training
  --from NAME       start from this experiment (skip earlier ones)
  --no-skip-completed
                    do not auto-skip experiments with existing eval results
  -h, --help        show this help

Experiments (name | lr | blocks | train_keep_ratio | weight_profile):
  baseline          2e-5   4   0.2   default
  lr1e-4            1e-4   4   0.2   default
  lr5e-5            5e-5   4   0.2   default
  blocks-2          2e-5   2   0.2   default
  blocks-8          2e-5   8   0.2   default
  keep-0.1          2e-5   4   0.1   default
  keep-0.3          2e-5   4   0.3   default
  weight-vqa-heavy  2e-5   4   0.2   vqa_heavy
  weight-reason-heavy 2e-5 4   0.2   reason_heavy
  weight-caption-heavy 2e-5 4  0.2   caption_heavy
EOF
}

while [[ $# -gt 0 ]]; do
  case $1 in
    --only) ONLY_EXP="$2"; shift 2 ;;
    --from) FROM_EXP="$2"; shift 2 ;;
    --skip-train) SKIP_TRAIN=1; shift ;;
    --skip-eval) SKIP_EVAL=1; shift ;;
    --no-skip-completed) SKIP_COMPLETED=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

mkdir -p "$SEARCH_CONFIG_DIR" "$SEARCH_DATA_ROOT" "$EVAL_RESULTS_ROOT"

# name|learning_rate|pruning_adaptor_num_blocks|vision_token_keep_ratio|weight_profile
declare -a EXPERIMENTS=(
  "baseline|2e-5|4|0.2|default"
  "lr1e-4|1e-4|4|0.2|default"
  "lr5e-5|5e-5|4|0.2|default"
  "blocks-2|2e-5|2|0.2|default"
  "blocks-8|2e-5|8|0.2|default"
  "keep-0.1|2e-5|4|0.1|default"
  "keep-0.3|2e-5|4|0.3|default"
  "weight-vqa-heavy|2e-5|4|0.2|vqa_heavy"
  "weight-reason-heavy|2e-5|4|0.2|reason_heavy"
  "weight-caption-heavy|2e-5|4|0.2|caption_heavy"
)

generate_config() {
  local exp_name="$1"
  local lr="$2"
  local blocks="$3"
  local keep_ratio="$4"
  local weight_profile="$5"
  local out_yaml="$6"
  local output_dir="$7"
  local run_name="$8"

  python3 - "$BASE_CONFIG" "$out_yaml" "$output_dir" "$run_name" "$lr" "$blocks" "$keep_ratio" "$weight_profile" <<'PY'
import copy
import sys
from pathlib import Path

import yaml

base_path, out_path, output_dir, run_name, lr, blocks, keep_ratio, weight_profile = sys.argv[1:9]

# weight 含义：取该子集的比例，范围 (0, 1]；不是混合采样倍率，>1 会报错
WEIGHT_PROFILES = {
    "default": {},
    "vqa_heavy": {
        "textvqa_10k": 0.5,      # default 0.2
        "docvqa_train": 0.6,     # default 0.3
        "chartqa_2k": 1.0,       # default 0.8，已是该集上限
        "coco_caption_2k": 0.4,  # 略降，相对提高 VQA 占比
        "flickr30k_2k": 0.3,
    },
    "reason_heavy": {
        "gqa_debug_2k": 1.0,     # default 1.0
        "mathvista_2k": 1.0,     # default 1.0
        "aokvqa_2k": 1.0,        # default 0.8
        "coco_caption_2k": 0.4,
        "sharegpt4v_2k": 0.2,
    },
    "caption_heavy": {
        "coco_caption_2k": 1.0,  # default 0.8
        "flickr30k_2k": 1.0,     # default 0.6
        "sharegpt4v_2k": 0.8,    # default 0.4
        "llava80k_2k": 0.8,      # default 0.5
        "textvqa_10k": 0.1,
        "docvqa_train": 0.15,
    },
}

with open(base_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cfg["learning_rate"] = float(lr)
cfg["pruning_adaptor_num_blocks"] = int(blocks)
cfg["vision_token_keep_ratio"] = float(keep_ratio)
cfg["output_dir"] = output_dir
cfg["run_name"] = run_name

profile = WEIGHT_PROFILES.get(weight_profile, {})
if profile:
    for ds in cfg.get("dataset_mixture", {}).get("datasets", []):
        ds_id = Path(str(ds.get("id", ""))).name
        if ds_id in profile:
            ds["weight"] = min(float(profile[ds_id]), 1.0)

Path(out_path).parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
PY
}

find_checkpoint() {
  local output_dir="$1"
  if [[ -f "$output_dir/model.safetensors" || -f "$output_dir/pytorch_model.bin" ]]; then
    echo "$output_dir"
    return 0
  fi
  local latest=""
  local step=-1
  local ckpt
  for ckpt in "$output_dir"/checkpoint-*; do
    [[ -d "$ckpt" ]] || continue
    local n="${ckpt##*-}"
    if [[ "$n" =~ ^[0-9]+$ ]] && (( n > step )); then
      step=$n
      latest="$ckpt"
    fi
  done
  if [[ -n "$latest" ]]; then
    echo "$latest"
    return 0
  fi
  return 1
}

has_eval_results() {
  local exp_name="$1"
  local out_dir="${EVAL_RESULTS_ROOT}/${exp_name}/keep${EVAL_KEEP_RATIO}"
  compgen -G "${out_dir}/*/*_results.json" >/dev/null 2>&1
}

has_train_checkpoint() {
  local output_dir="$1"
  find_checkpoint "$output_dir" >/dev/null 2>&1
}

run_eval() {
  local exp_name="$1"
  local checkpoint="$2"
  local out_dir="${EVAL_RESULTS_ROOT}/${exp_name}/keep${EVAL_KEEP_RATIO}"

  echo "==================================================================="
  echo " Eval | exp=${exp_name} keep=${EVAL_KEEP_RATIO} ckpt=${checkpoint}"
  echo " out: ${out_dir}"
  echo "==================================================================="

  mkdir -p "$out_dir"
  cd "$PROJECT_ROOT"

  export PYTHONPATH="${PROJECT_ROOT}/eval/lmms-eval:${PROJECT_ROOT}:${PYTHONPATH:-}"
  export HF_HOME="/mnt/inaisfs/home/hbysci/sci_9/hf_cache"
  export HF_HUB_CACHE="/mnt/inaisfs/home/hbysci/sci_9/hf_cache/hub"
  export HF_DATASETS_CACHE="/mnt/inaisfs/home/hbysci/sci_9/hf_cache/datasets"
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  unset HF_ENDPOINT

  local tasks="gqa,vqav2_val,seedbench,ocrbench,textvqa_val,pope,scienceqa_img,mme"
  local max_pixels=1003520
  local min_pixels=14112
  local attn="eager"
  # lmms_eval 单进程 eval 更稳；EVAL_GPUS 只取第一张卡（默认 gpu4）
  local port="${EVAL_PORT:-0}"
  local eval_gpu="${EVAL_GPUS%%,*}"
  export CUDA_VISIBLE_DEVICES="$eval_gpu"
  echo "Eval GPU: ${eval_gpu} (single process)"

  accelerate launch \
    --num_processes=1 \
    --main_process_port="${port}" \
    -m lmms_eval \
    --model rltrqwen3_vl \
    --model_args "pretrained=${checkpoint},max_pixels=${max_pixels},min_pixels=${min_pixels},attn_implementation=${attn},interleave_visuals=False,ratio=${EVAL_KEEP_RATIO}" \
    --tasks "${tasks}" \
    --batch_size 1 \
    --output_path "${out_dir}" \
    --eval_name "hparam-${exp_name}-keep${EVAL_KEEP_RATIO}" \
    --gen_kwargs "max_new_tokens=24" \
    --limit 2500
}

should_run_exp() {
  local name="$1"
  [[ -z "$ONLY_EXP" || "$ONLY_EXP" == "$name" ]]
}

should_start_from_here() {
  local name="$1"
  if [[ -z "$FROM_EXP" ]]; then
    return 0
  fi
  [[ "$name" == "$FROM_EXP" ]] && FROM_EXP=""
  [[ -z "$FROM_EXP" ]]
}

FAILED=()
SUCCEEDED=()
SKIPPED=()

for entry in "${EXPERIMENTS[@]}"; do
  IFS='|' read -r exp_name lr blocks keep_ratio weight_profile <<< "$entry"
  should_run_exp "$exp_name" || continue
  should_start_from_here "$exp_name" || {
    SKIPPED+=("${exp_name}:before-from")
    continue
  }

  output_dir="${SEARCH_DATA_ROOT}/${exp_name}"
  run_name="hparam-${exp_name}-lr${lr}-bk${blocks}-keep${keep_ratio}-${weight_profile}"
  config_file="${SEARCH_CONFIG_DIR}/config_hparam_${exp_name}.yaml"

  if [[ "$SKIP_COMPLETED" -eq 1 ]] && has_eval_results "$exp_name"; then
    echo "SKIP (eval done): ${exp_name}"
    SKIPPED+=("${exp_name}:eval-done")
    continue
  fi

  echo ""
  echo "###################################################################"
  echo "# Experiment: ${exp_name}"
  echo "#   lr=${lr}  blocks=${blocks}  train_keep=${keep_ratio}  weights=${weight_profile}"
  echo "#   output_dir=${output_dir}"
  echo "###################################################################"

  generate_config "$exp_name" "$lr" "$blocks" "$keep_ratio" "$weight_profile" \
    "$config_file" "$output_dir" "$run_name"

  do_train="$SKIP_TRAIN"
  if [[ "$do_train" -eq 0 ]] && has_train_checkpoint "$output_dir"; then
    echo "SKIP train (checkpoint exists): ${exp_name}"
    do_train=1
  fi

  if [[ "$do_train" -eq 0 ]]; then
    if ! bash "$PROJECT_ROOT/scripts/train-sft.sh" \
      --config-file "$config_file" \
      --accelerator "$ACCELERATOR" \
      --gpus "$TRAIN_GPUS"; then
      echo "ERROR: training failed for ${exp_name}" >&2
      FAILED+=("${exp_name}:train")
      continue
    fi
  fi

  if [[ "$SKIP_EVAL" -eq 1 ]]; then
    SUCCEEDED+=("${exp_name}:train-only")
    continue
  fi

  checkpoint=""
  if ! checkpoint="$(find_checkpoint "$output_dir")"; then
    echo "ERROR: no checkpoint found under ${output_dir}" >&2
    FAILED+=("${exp_name}:no-checkpoint")
    continue
  fi

  if run_eval "$exp_name" "$checkpoint"; then
    SUCCEEDED+=("${exp_name}")
  else
    echo "ERROR: eval failed for ${exp_name}" >&2
    FAILED+=("${exp_name}:eval")
  fi
done

echo ""
echo "==================== Summary ===================="
echo "Succeeded (${#SUCCEEDED[@]}): ${SUCCEEDED[*]:-<none>}"
echo "Skipped   (${#SKIPPED[@]}): ${SKIPPED[*]:-<none>}"
echo "Failed    (${#FAILED[@]}): ${FAILED[*]:-<none>}"
echo "Configs:   ${SEARCH_CONFIG_DIR}"
echo "Checkpoints: ${SEARCH_DATA_ROOT}"
echo "Eval results: ${EVAL_RESULTS_ROOT}"
echo "================================================="

if [[ ${#FAILED[@]} -gt 0 ]]; then
  exit 1
fi
