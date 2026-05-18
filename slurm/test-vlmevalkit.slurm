#!/bin/bash
#SBATCH --job-name=vlmeval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=RTX4090
#SBATCH --nodelist=main-2
#SBATCH --gres=gpu:7
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --output=/home/jihuawei/storage/workspace/RLTR/logs/%x-%j.out
#SBATCH --error=/home/jihuawei/storage/workspace/RLTR/logs/%x-%j.err

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=INFO

nvidia-smi
conda activate vlmevalkit
cd /home/jihuawei/storage/workspace/RLTR/eval/VLMEvalKit
srun torchrun --nproc-per-node=7 run.py \
--data MMBench_DEV_EN MME SEEDBench_IMG CCBench MMVet ScienceQA_VAL TextVQA_VAL ChartQA_TEST DocVQA_VAL InfoVQA_VAL OCRBench POPE MMMB A-OKVQA TableVQABench GQA_TestDev_Balanced \
--model Qwen3-VL-2B-Instruct RLTRQwen3-VL-2B-Instruct-LR1e-4-EP5-Ratio0.2 RLTRQwen3-VL-2B-Instruct-LR1e-4-EP10-Ratio0.2 \
--work-dir /home/jihuawei/storage/workspace/RLTR/eval/results \
--verbose

