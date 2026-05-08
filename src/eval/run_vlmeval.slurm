#!/bin/bash
#SBATCH --job-name=vlmeval
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_a800_80gb_pcie:8
#SBATCH --mem=200G
#SBATCH --partition=A800
#SBATCH --nodelist=node4
#SBATCH --output=/home/jihuawei/workspace/RLTR/logs/%x-%j.out
#SBATCH --error=/home/jihuawei/workspace/RLTR/logs/%x-%j.err
#SBATCH --time=24:00:00

cd /home/jihuawei/codes/VLMEvalKit || exit 1

torchrun --nproc-per-node=8 run.py \
  --data MMBench_DEV_EN MME SEEDBench_IMG CCBench MMVet ScienceQA_VAL TextVQA_VAL ChartQA_TEST DocVQA_VAL InfoVQA_VAL OCRBench POPE MMMB A-OKVQA TableVQABench GQA_TestDev_Balanced \
  --model RLTRQwen3-VL-2B-Instruct Qwen3-VL-2B-Instruct \
  --verbose