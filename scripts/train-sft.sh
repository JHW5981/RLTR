#!/usr/bin/env bash
# Local SFT launcher (no Slurm).
#
# Example:
#   bash scripts/train-sft.sh \
#     --config-file recipes/RLTR_Qwen3VL_2B/sft/config_demo_sharegpt4v.yaml \
#     --accelerator ddp \
#     --gpus 0,1,2,3 \
#     --args "--learning_rate 2e-5 --num_train_epochs 3 --run_name ep3"
#
# GPU selection (--gpus and --num-gpus are mutually exclusive):
#   --gpus 0,1,2,3          use exactly these physical GPU ids (num_processes = 4)
#   --num-gpus 4            use the first 4 GPUs: 0,1,2,3
#   (omit both)             use all visible GPUs (respects existing CUDA_VISIBLE_DEVICES)

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK="sft"

usage() {
  cat <<'EOF'
Usage: bash scripts/train-sft.sh [options]

方式 A（推荐，config 路径）:
  bash scripts/train-sft.sh \
    --config-file recipes/RLTR_Qwen3VL_2B/sft/config_demo_sharegpt4v.yaml \
    --accelerator ddp \
    --gpus 0,1,2,3 \
    --args "--learning_rate 2e-5 --num_train_epochs 3"

方式 B（recipes 相对路径）:
  bash scripts/train-sft.sh \
    --model RLTR_Qwen3VL_2B --config demo_sharegpt4v \
    --accelerator ddp --gpus 0,1

Options:
  --config-file PATH       SFT 训练 yaml（绝对路径或相对 PROJECT_ROOT）
  --model MODEL            recipes/$MODEL/sft/...（方式 B）
  --config SUFFIX          config_$SUFFIX.yaml（方式 B）
  --accelerator NAME       recipes/accelerate_configs/$NAME.yaml（如 ddp, zero2）
  --gpus IDS               逗号分隔的 GPU id，如 0,1,2,3（进程数 = GPU 个数）
  --num-gpus N             使用前 N 张卡（0..N-1），与 --gpus 二选一
  --args "ARGS"            透传给 src/open_r1/sft.py 的额外 CLI 参数
  -h, --help               显示本帮助

Environment:
  CUDA_VISIBLE_DEVICES     若未指定 --gpus/--num-gpus，且该变量已设置，则按其决定可见卡
  HF_HOME / HF_TOKEN       HuggingFace 缓存与认证（按需自行 export）
  CONDA_ENV                conda 环境名（默认 rltr）
EOF
}

MODEL=""
CONFIG_SUFFIX=""
CONFIG_FILE_DIRECT=""
ACCELERATOR=""
GPUS=""
NUM_GPUS=""
OPTIONAL_ARGS=""
CONDA_ENV="${CONDA_ENV:-rltr}"

while [[ $# -gt 0 ]]; do
  case $1 in
    --config-file)
      CONFIG_FILE_DIRECT="$2"
      shift 2
      ;;
    --model)
      MODEL="$2"
      shift 2
      ;;
    --config)
      CONFIG_SUFFIX="$2"
      shift 2
      ;;
    --accelerator)
      ACCELERATOR="$2"
      shift 2
      ;;
    --gpus)
      GPUS="$2"
      shift 2
      ;;
    --num-gpus)
      NUM_GPUS="$2"
      shift 2
      ;;
    --args)
      OPTIONAL_ARGS="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -n "$GPUS" && -n "$NUM_GPUS" ]]; then
  echo "Error: --gpus and --num-gpus are mutually exclusive." >&2
  exit 1
fi

if [[ -n "$CONFIG_FILE_DIRECT" ]]; then
  if [[ "$CONFIG_FILE_DIRECT" = /* ]]; then
    CONFIG_FILE="$CONFIG_FILE_DIRECT"
  else
    CONFIG_FILE="$PROJECT_ROOT/$CONFIG_FILE_DIRECT"
  fi
  if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "Error: config not found: $CONFIG_FILE" >&2
    exit 1
  fi
  if [[ "$(basename "$(dirname "$CONFIG_FILE")")" != "sft" ]]; then
    echo "Error: config must live under a recipes/.../sft/ directory: $CONFIG_FILE" >&2
    exit 1
  fi
  if [[ -z "$ACCELERATOR" ]]; then
    echo "Error: --accelerator is required (e.g. ddp)" >&2
    exit 1
  fi
else
  if [[ -z "$MODEL" || -z "$CONFIG_SUFFIX" || -z "$ACCELERATOR" ]]; then
    echo "Error: provide --config-file, or --model --config --accelerator together." >&2
    usage >&2
    exit 1
  fi
  CONFIG_FILE="$PROJECT_ROOT/recipes/$MODEL/sft/config_$CONFIG_SUFFIX.yaml"
fi

ACCELERATE_CFG="$PROJECT_ROOT/recipes/accelerate_configs/${ACCELERATOR}.yaml"
if [[ ! -f "$ACCELERATE_CFG" ]]; then
  echo "Error: accelerate config not found: $ACCELERATE_CFG" >&2
  exit 1
fi
if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "Error: config not found: $CONFIG_FILE" >&2
  exit 1
fi

GRAD_ACC_STEPS=$(grep -E '^\s*gradient_accumulation_steps\s*:' "$CONFIG_FILE" | head -n1 | awk '{print $2}')
if [[ -z "$GRAD_ACC_STEPS" ]]; then
  echo "Error: could not read gradient_accumulation_steps from $CONFIG_FILE" >&2
  exit 1
fi

IFS=' ' read -ra CLI_ARGS <<< "$OPTIONAL_ARGS"
for arg in "${CLI_ARGS[@]}"; do
  if [[ "$arg" == "--gradient_accumulation_steps="* ]]; then
    GRAD_ACC_STEPS="${arg#*=}"
    break
  fi
done

# --- GPU selection ---
if [[ -n "$GPUS" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
  IFS=',' read -ra GPU_ARR <<< "$GPUS"
  NUM_PROCESSES="${#GPU_ARR[@]}"
elif [[ -n "$NUM_GPUS" ]]; then
  if ! [[ "$NUM_GPUS" =~ ^[0-9]+$ ]] || [[ "$NUM_GPUS" -lt 1 ]]; then
    echo "Error: --num-gpus must be a positive integer." >&2
    exit 1
  fi
  GPU_LIST=$(seq -s, 0 $((NUM_GPUS - 1)))
  export CUDA_VISIBLE_DEVICES="$GPU_LIST"
  NUM_PROCESSES="$NUM_GPUS"
else
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -ra GPU_ARR <<< "$CUDA_VISIBLE_DEVICES"
    NUM_PROCESSES="${#GPU_ARR[@]}"
  elif command -v nvidia-smi &>/dev/null; then
    NUM_PROCESSES="$(nvidia-smi -L | wc -l | tr -d ' ')"
    if [[ "$NUM_PROCESSES" -lt 1 ]]; then
      echo "Error: no GPU detected." >&2
      exit 1
    fi
  else
    echo "Error: specify --gpus/--num-gpus, or set CUDA_VISIBLE_DEVICES." >&2
    exit 1
  fi
fi

# --- conda / python ---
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
if ! command -v python &>/dev/null; then
  echo "Error: python not found. Activate conda env (e.g. conda activate $CONDA_ENV)." >&2
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p logs

export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"
export NCCL_ASYNC_ERROR_HANDLING=1

echo "PROJECT_ROOT=$PROJECT_ROOT"
echo "CONFIG_FILE=$CONFIG_FILE"
echo "TASK=$TASK  ACCELERATOR=$ACCELERATOR  GRAD_ACC_STEPS=$GRAD_ACC_STEPS"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}  NUM_PROCESSES=$NUM_PROCESSES"

TRAIN_SCRIPT="$PROJECT_ROOT/src/open_r1/sft.py"
if [[ ! -f "$TRAIN_SCRIPT" ]]; then
  echo "Error: training script not found: $TRAIN_SCRIPT" >&2
  exit 1
fi

START_TIME=$(date +%s)
echo "START TIME: $(date)"

EXTRA_ARGS=()
if [[ -n "$OPTIONAL_ARGS" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=($OPTIONAL_ARGS)
fi

ACCELERATE_LOG_LEVEL=info TRANSFORMERS_VERBOSITY=info accelerate launch \
  --config_file "$ACCELERATE_CFG" \
  --gradient_accumulation_steps "$GRAD_ACC_STEPS" \
  --num_machines 1 \
  --num_processes "$NUM_PROCESSES" \
  --machine_rank 0 \
  --main_process_port "${MASTER_PORT:-29502}" \
  --rdzv_backend static \
  "$TRAIN_SCRIPT" \
  --config "$CONFIG_FILE" \
  "${EXTRA_ARGS[@]}"

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "END TIME: $(date)"
echo "TOTAL TIME: $((ELAPSED / 3600))h $(((ELAPSED % 3600) / 60))m $((ELAPSED % 60))s (${ELAPSED}s)"

# Example:
# bash scripts/train-sft.sh \
#   --config-file /mnt/inaisfs/home/hbysci/sci_1/workspace/RLTR/recipes/RLTR_Qwen3VL_2B/sft/config_demo_full_data.yaml \
#   --accelerator ddp \
#   --gpus 4,5 \
#   --args "--vision_token_keep_ratio 0.2 --num_train_epochs 1 --run_name sft-lr-1e-4-ep-1-bk-4-assist-only-arch-norm-res"