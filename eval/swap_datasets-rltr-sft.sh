#!/bin/bash
# RLTR visual-token pruning on Qwen3-VL SFT checkpoint: sweep keep ratio.
# `ratio` controls the fraction of image tokens retained by RLTR pruning.
# Multi-GPU data parallel via accelerate.
# Note: no `set -e` so one failing ratio/task does not abort the whole sweep.

cd /mnt/inaisfs/home/hbysci/sci_1/workspace/RLTR

export PYTHONPATH="/mnt/inaisfs/home/hbysci/sci_1/workspace/RLTR/eval/lmms-eval:/mnt/inaisfs/home/hbysci/sci_1/workspace/RLTR:${PYTHONPATH:-}"

export HF_HOME="/mnt/inaisfs/home/hbysci/sci_9/hf_cache"
export HF_HUB_CACHE="/mnt/inaisfs/home/hbysci/sci_9/hf_cache/hub"
export HF_DATASETS_CACHE="/mnt/inaisfs/home/hbysci/sci_9/hf_cache/datasets"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset HF_ENDPOINT

PRETRAINED="${PRETRAINED:-/mnt/inaisfs/home/hbysci/sci_1/workspace/RLTR/data/hparam-search/keep-0.1}"
RESULTS_ROOT="${RESULTS_ROOT:-/mnt/inaisfs/home/hbysci/sci_1/workspace/RLTR/eval/results/rltr-sft-results}"

# ---------------------------------------------------------------------------
# Same benchmark set as the random/visionzip sweeps (READY = already cached).
# ---------------------------------------------------------------------------
TASKS="gqa,vqav2_val,seedbench,ocrbench,textvqa_val,pope,scienceqa_img,mme"
# mmbench_en_dev

MAX_PIXELS=1003520
MIN_PIXELS=14112
ATTN="eager"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-5}"
NUM_PROC=1
PORT="${PORT:-12347}"
PROC_NAME_BASE="${PROC_NAME:-}"

# Sweep keep ratios (0.2 excluded per experiment plan).
for KEEP in 0.01 0.05 0.07 0.1 0.3 0.4 0.5 0.6 0.7 0.8 0.9; do
  OUT_DIR="${RESULTS_ROOT}/rltr_keep${KEEP}"
  mkdir -p "$OUT_DIR"

  if [[ -n "$PROC_NAME_BASE" ]]; then
    export PROC_NAME="${PROC_NAME_BASE}-k${KEEP}"
  fi

  echo "==================================================================="
  echo " RLTR sweep | keep=${KEEP} ratio=${KEEP} attn=${ATTN}"
  echo " out: ${OUT_DIR}"
  echo " proc: ${PROC_NAME:-python}"
  echo "==================================================================="

  accelerate launch \
    --num_processes=${NUM_PROC} \
    --main_process_port=${PORT} \
    -m lmms_eval \
    --model rltrqwen3_vl \
    --model_args pretrained=${PRETRAINED},max_pixels=${MAX_PIXELS},min_pixels=${MIN_PIXELS},attn_implementation=${ATTN},interleave_visuals=False,ratio=${KEEP} \
    --tasks "${TASKS}" \
    --batch_size 1 \
    --output_path "${OUT_DIR}" \
    --eval_name "rltr-keep${KEEP}" \
    --gen_kwargs "max_new_tokens=24" \
    --limit 2500
done

echo "All ratio sweeps finished. Results under: ${RESULTS_ROOT}"
