#!/bin/bash
#SBATCH --job-name=rltr-grpo
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --partition=RTX4090
#SBATCH --nodelist=main-2
#SBATCH --gres=gpu:nvidia_geforce_rtx_4090:8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --output=/home/jihuawei/storage/workspace/RLTR/logs/%x-%j.out
#SBATCH --error=/home/jihuawei/storage/workspace/RLTR/logs/%x-%j.err
#SBATCH --exclusive

# 工程根目录（提交任务前无需 cd，脚本内会 cd 到这里）
PROJECT_ROOT="${PROJECT_ROOT:-/home/jihuawei/storage/workspace/RLTR}"
# 本节点 GPU 数，需与 #SBATCH --gres=...:N 里的 N 一致（或与实际可见卡数一致）
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
# 跳过物理 GPU 0（常用 1–7）：sbatch 前 export EXCLUDE_PHYSICAL_GPU0=1
# 或 export TRAIN_CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7（优先级更高，可自定义列表）
EXCLUDE_PHYSICAL_GPU0="${EXCLUDE_PHYSICAL_GPU0:-0}"

if [[ "$*" == *"--help"* ]]; then
  echo "Usage: sbatch [Slurm options] slurm/train.slurm [options]"
  echo ""
  echo "方式 A（推荐，本地绝对路径 config）："
  echo "  sbatch slurm/train.slurm --config-file /path/to/config.yaml --accelerator ddp"
  echo "  会从 config 路径的父目录名推断 task（例如 .../grpo/config_demo.yaml -> grpo）。"
  echo ""
  echo "方式 B（原 OpenR1 相对路径 recipes/...）："
  echo "  sbatch slurm/train.slurm --model DeepSeek-R1-Distill-Qwen-1.5B --task grpo --config demo --accelerator ddp"
  echo ""
  echo "Options:"
  echo "  --config-file PATH       训练 yaml 的绝对路径或相对于 PROJECT_ROOT 的路径"
  echo "  --model MODEL            recipes/\$MODEL/...（方式 B）"
  echo "  --task TASK              sft | grpo（方式 B）"
  echo "  --config SUFFIX          config_\$SUFFIX.yaml（方式 B）"
  echo "  --accelerator NAME       recipes/accelerate_configs/\$NAME.yaml（如 ddp, zero2）"
  echo "  --dp N                   vLLM data parallel（默认 1）"
  echo "  --tp N                   vLLM tensor parallel（默认 1）"
  echo "  --args \"ARGS\"          透传给训练脚本的额外参数"
  echo ""
  echo "环境变量:"
  echo "  TRAIN_CUDA_VISIBLE_DEVICES   若设置则 export 为 CUDA_VISIBLE_DEVICES（如 1,2,3,4,5,6,7 跳过物理 0）"
  echo "  EXCLUDE_PHYSICAL_GPU0=1      等价于使用 1,2,3,4,5,6,7（仅当未设置 TRAIN_CUDA_VISIBLE_DEVICES）"
  echo "  GPUS_PER_NODE                进程数请与此及可见 GPU 数量一致"
  exit 0
fi

set -x -e

# 可选：集群 module（没有就跳过）
if type module &>/dev/null; then
  module load cuda/12.4 2>/dev/null || true
fi

source ~/.bashrc
if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/anaconda3/etc/profile.d/conda.sh"
fi
if command -v conda &>/dev/null; then
  conda activate rltr 2>/dev/null || true
fi
if ! command -v python &>/dev/null; then
  echo "请先在本脚本或 ~/.bashrc 中配置可用的 conda（推荐: conda activate rltr）"
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p logs

START_TIME=$(date +%s)
echo "START TIME: $(date)"
echo "PROJECT_ROOT=$PROJECT_ROOT  GPUS_PER_NODE=$GPUS_PER_NODE"

# 可选：仅当存在 HF Weka 路径时刷新（原 HuggingFace 集群逻辑）
if [[ -d /fsx/h4 ]]; then
  echo "Refreshing Weka filesystem..."
  find -L /fsx/h4/ -type f 2>/dev/null | xargs -d '\n' -r -n512 -P64 weka fs tier fetch 2>/dev/null || true
fi

MODEL=""
TASK=""
CONFIG_SUFFIX=""
CONFIG_FILE_DIRECT=""
ACCELERATOR=""
DP=1
TP=1
OPTIONAL_ARGS=""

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
    *)
      echo "Unknown option: $1"
      echo "Use --help for usage information"
      exit 1
      ;;
  esac
done

if [[ -n "$CONFIG_FILE_DIRECT" ]]; then
  if [[ "$CONFIG_FILE_DIRECT" = /* ]]; then
    CONFIG_FILE="$CONFIG_FILE_DIRECT"
  else
    CONFIG_FILE="$PROJECT_ROOT/$CONFIG_FILE_DIRECT"
  fi
  if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "Error: config not found: $CONFIG_FILE"
    exit 1
  fi
  # 从 .../grpo/config_xxx.yaml 推断 task
  TASK="$(basename "$(dirname "$CONFIG_FILE")")"
  if [[ -z "$ACCELERATOR" ]]; then
    echo "Error: --accelerator is required (e.g. ddp)"
    exit 1
  fi
else
  if [[ -z "$MODEL" || -z "$TASK" || -z "$CONFIG_SUFFIX" || -z "$ACCELERATOR" ]]; then
    echo "Error: 使用方式 B 时需同时提供 --model --task --config --accelerator；或使用 --config-file"
    echo "Run with --help for usage information"
    exit 1
  fi
  CONFIG_FILE="$PROJECT_ROOT/recipes/$MODEL/$TASK/config_$CONFIG_SUFFIX.yaml"
fi

ACCELERATE_CFG="$PROJECT_ROOT/recipes/accelerate_configs/${ACCELERATOR}.yaml"
if [[ ! -f "$ACCELERATE_CFG" ]]; then
  echo "Error: accelerate config not found: $ACCELERATE_CFG"
  exit 1
fi

GRAD_ACC_STEPS=$(grep -E '^\s*gradient_accumulation_steps\s*:' "$CONFIG_FILE" | head -n1 | awk '{print $2}')
if [[ -z "$GRAD_ACC_STEPS" ]]; then
  echo "Error: could not read gradient_accumulation_steps from $CONFIG_FILE"
  exit 1
fi

IFS=' ' read -ra ARGS <<< "$OPTIONAL_ARGS"
for arg in "${ARGS[@]}"; do
  if [[ "$arg" == "--gradient_accumulation_steps="* ]]; then
    GRAD_ACC_STEPS="${arg#*=}"
    break
  fi
done

echo "CONFIG_FILE=$CONFIG_FILE"
echo "TASK=$TASK  ACCELERATOR=$ACCELERATOR  GRAD_ACC_STEPS=$GRAD_ACC_STEPS"

HUB_MODEL=$(grep -E '^\s*model_name_or_path\s*:' "$CONFIG_FILE" | head -n1 | awk '{print $2}')
REVISION=$(grep -E '^\s*model_revision\s*:' "$CONFIG_FILE" | head -n1 | awk '{print $2}')

NUM_NODES=${SLURM_NNODES:-1}
WORLD_SIZE=$((NUM_NODES * GPUS_PER_NODE))
NODELIST=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
MASTER_ADDR=${NODELIST[0]}
MASTER_PORT="${MASTER_PORT:-6000}"
TRAIN_NODES=("${NODELIST[@]}")

export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"


# HuggingFace 环境变量（可选，推荐设置 HF_HOME 到本地路径以避免集群 Weka 相关问题；如已设置 HF_ENDPOINT 镜像站则离线时建议 unset）
export HF_HOME="/home/jihuawei/storage/hf_cache"
export HF_HUB_CACHE="/home/jihuawei/storage/hf_cache/hub"
export HF_DATASETS_CACHE="/home/jihuawei/storage/hf_cache/datasets"
export HF_TOKEN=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

export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0
export TRANSFORMERS_OFFLINE=0

# 如果之前设置了镜像站，离线时建议取消
unset HF_ENDPOINT



# 训练只使用列出的物理 GPU；覆盖 Slurm 注入的 CUDA_VISIBLE_DEVICES（整节点独占时常见）
if [[ -n "${TRAIN_CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$TRAIN_CUDA_VISIBLE_DEVICES"
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (from TRAIN_CUDA_VISIBLE_DEVICES)"
elif [[ "$EXCLUDE_PHYSICAL_GPU0" == "1" || "$EXCLUDE_PHYSICAL_GPU0" == "true" ]]; then
  export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7
  echo "EXCLUDE_PHYSICAL_GPU0: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi

USE_VLLM="false"
if [[ -f "$CONFIG_FILE" ]] && grep -qE '^\s*use_vllm:\s*true' "$CONFIG_FILE"; then
  USE_VLLM="true"
fi
if [[ "$USE_VLLM" == "true" ]]; then
  TRAIN_NODES=("${NODELIST[@]:0:$((NUM_NODES - 1))}")
  VLLM_NODE=${NODELIST[-1]}
  WORLD_SIZE=$((WORLD_SIZE - GPUS_PER_NODE))
  NUM_NODES=$((NUM_NODES - 1))
  srun --nodes=1 --ntasks=1 --nodelist="$VLLM_NODE" trl vllm-serve --model "$HUB_MODEL" --revision "$REVISION" --tensor_parallel_size "$TP" --data_parallel_size "$DP" &
  OPTIONAL_ARGS="$OPTIONAL_ARGS --vllm_server_host=$VLLM_NODE"
fi

export NCCL_ASYNC_ERROR_HANDLING=1

export CMD="src/open_r1/${TASK}.py --config $CONFIG_FILE $OPTIONAL_ARGS"

export LAUNCHER="ACCELERATE_LOG_LEVEL=info TRANSFORMERS_VERBOSITY=info accelerate launch \
    --config_file $ACCELERATE_CFG \
    --gradient_accumulation_steps $GRAD_ACC_STEPS \
    --num_machines $NUM_NODES \
    --num_processes $WORLD_SIZE \
    --main_process_ip $MASTER_ADDR \
    --main_process_port $MASTER_PORT \
    --machine_rank ${SLURM_PROCID:-0} \
    --rdzv_backend=c10d \
    --max_restarts 1 \
    --tee 3 \
    "

NODELIST_CSV=$(IFS=,; echo "${TRAIN_NODES[*]}")
SRUN_ARGS=" \
    --wait=60 \
    --kill-on-bad-exit=1 \
    --nodes=$NUM_NODES \
    --ntasks=$NUM_NODES \
    --nodelist=$NODELIST_CSV \
    "
srun $SRUN_ARGS bash -c "$LAUNCHER $CMD" 2>&1

END_TIME=$(date +%s)
echo "END TIME: $(date)"
ELAPSED_SECONDS=$((END_TIME - START_TIME))
HOURS=$((ELAPSED_SECONDS / 3600))
MINUTES=$(( (ELAPSED_SECONDS % 3600) / 60 ))
SECONDS=$((ELAPSED_SECONDS % 60))
echo "TOTAL JOB TIME: ${HOURS}h ${MINUTES}m ${SECONDS}s (${ELAPSED_SECONDS} seconds)"
