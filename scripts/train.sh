#!/usr/bin/env bash
# Local GRPO/SFT launcher (no Slurm). Usage mirrors slurm/train.slurm.
#
# Example:
#   bash scripts/train.sh \
#     --config-file recipes/RLTR_Qwen3VL_2B/grpo/config_demo_mme.yaml \
#     --accelerator ddp \
#     --gpus 0,1,2,3,4,5,6,7 \
#     --args "--learning_rate 1e-4 --num_train_epochs 5 --run_name lr1e-4_ep5"
#
# GPU selection (--gpus and --num-gpus are mutually exclusive):
#   --gpus 0,1,2,3          use exactly these physical GPU ids (num_processes = 4)
#   --num-gpus 4            use the first 4 GPUs: 0,1,2,3
#   (omit both)             use all visible GPUs (respects existing CUDA_VISIBLE_DEVICES)

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: bash scripts/train.sh [options]

方式 A（推荐，config 路径）:
  bash scripts/train.sh \
    --config-file recipes/RLTR_Qwen3VL_2B/grpo/config_demo_mme.yaml \
    --accelerator ddp \
    --gpus 0,1,2,3 \
    --args "--learning_rate 1e-4 --num_train_epochs 5"

方式 B（recipes 相对路径）:
  bash scripts/train.sh \
    --model RLTR_Qwen3VL_2B --task grpo --config demo_mme \
    --accelerator ddp --gpus 0,1

Options:
  --config-file PATH       训练 yaml（绝对路径或相对 PROJECT_ROOT）
  --model MODEL            recipes/$MODEL/...（方式 B）
  --task TASK              sft | grpo（方式 B）
  --config SUFFIX          config_$SUFFIX.yaml（方式 B）
  --accelerator NAME       recipes/accelerate_configs/$NAME.yaml（如 ddp, zero2）
  --gpus IDS               逗号分隔的 GPU id，如 0,1,2,3（进程数 = GPU 个数）
  --num-gpus N             使用前 N 张卡（0..N-1），与 --gpus 二选一
  --dp N                   vLLM data parallel（默认 1，仅 use_vllm: true 时）
  --tp N                   vLLM tensor parallel（默认 1）
  --args "ARGS"            透传给训练脚本的额外 CLI 参数
  -h, --help               显示本帮助

Environment:
  CUDA_VISIBLE_DEVICES     若未指定 --gpus/--num-gpus，且该变量已设置，则按其决定可见卡
  HF_HOME / HF_TOKEN       HuggingFace 缓存与认证（按需自行 export）
  CONDA_ENV                conda 环境名（默认 rltr）
EOF
}

MODEL=""
TASK=""
CONFIG_SUFFIX=""
CONFIG_FILE_DIRECT=""
ACCELERATOR=""
GPUS=""
NUM_GPUS=""
DP=1
TP=1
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
    --task)
      TASK="$2"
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
    --dp)
      DP="$2"
      shift 2
      ;;
    --tp)
      TP="$2"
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
  TASK="$(basename "$(dirname "$CONFIG_FILE")")"
  if [[ -z "$ACCELERATOR" ]]; then
    echo "Error: --accelerator is required (e.g. ddp)" >&2
    exit 1
  fi
else
  if [[ -z "$MODEL" || -z "$TASK" || -z "$CONFIG_SUFFIX" || -z "$ACCELERATOR" ]]; then
    echo "Error: provide --config-file, or --model --task --config --accelerator together." >&2
    usage >&2
    exit 1
  fi
  CONFIG_FILE="$PROJECT_ROOT/recipes/$MODEL/$TASK/config_$CONFIG_SUFFIX.yaml"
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
  # 未指定时：沿用已有 CUDA_VISIBLE_DEVICES，或默认所有卡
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

USE_VLLM="false"
if grep -qE '^\s*use_vllm:\s*true' "$CONFIG_FILE"; then
  USE_VLLM="true"
fi

TRAIN_SCRIPT="$PROJECT_ROOT/src/open_r1/${TASK}.py"
if [[ ! -f "$TRAIN_SCRIPT" ]]; then
  echo "Error: training script not found: $TRAIN_SCRIPT" >&2
  exit 1
fi

if [[ "$USE_VLLM" == "true" ]]; then
  HUB_MODEL=$(grep -E '^\s*model_name_or_path\s*:' "$CONFIG_FILE" | head -n1 | awk '{print $2}')
  REVISION=$(grep -E '^\s*model_revision\s*:' "$CONFIG_FILE" | head -n1 | awk '{print $2}')
  echo "Starting vLLM server in background (tp=$TP dp=$DP)..."
  trl vllm-serve \
    --model "$HUB_MODEL" \
    --revision "$REVISION" \
    --tensor_parallel_size "$TP" \
    --data_parallel_size "$DP" &
  VLLM_PID=$!
  trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT
  OPTIONAL_ARGS="$OPTIONAL_ARGS --vllm_server_host=127.0.0.1"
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
  --main_process_port "${MASTER_PORT:-29500}" \
  --rdzv_backend static \
  "$TRAIN_SCRIPT" \
  --config "$CONFIG_FILE" \
  "${EXTRA_ARGS[@]}"

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "END TIME: $(date)"
echo "TOTAL TIME: $((ELAPSED / 3600))h $(((ELAPSED % 3600) / 60))m $((ELAPSED % 60))s (${ELAPSED}s)"
