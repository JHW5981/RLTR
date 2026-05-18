#!/bin/bash
#SBATCH --job-name=lmms-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=RTX4090
#SBATCH --nodelist=main-2
#SBATCH --gres=gpu:8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --output=/home/jihuawei/storage/workspace/RLTR/logs/%x-%j.out
#SBATCH --error=/home/jihuawei/storage/workspace/RLTR/logs/%x-%j.err

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=INFO
export PYTHONPATH=/home/jihuawei/storage/workspace/RLTR:$PYTHONPATH

export HF_HOME="/home/jihuawei/storage/hf_cache"
export HF_HUB_CACHE="/home/jihuawei/storage/hf_cache/hub"
export HF_DATASETS_CACHE="/home/jihuawei/storage/hf_cache/datasets"
export HF_TOKEN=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

export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0
export TRANSFORMERS_OFFLINE=0

# 如果之前设置了镜像站，离线时建议取消
unset HF_ENDPOINT


export OPENAI_BASE_URL="https://api2.aigcbest.top/v1"
export OPENAI_API_KEY="sk-E3wtKYRv124dDCEISAlzi2ldRYUD6VLyDwyXklvATTXxLJsQ"

nvidia-smi
conda activate lmms-eval

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model rltrqwen3_vl \
    --model_args=pretrained=/home/jihuawei/storage/workspace/RLTR/data/RLTR_Qwen3VL_2B-GRPO_lr1e-4_ep5_ratio0.2,max_pixels=1003520,min_pixels=14112,attn_implementation=eager,interleave_visuals=False \
    --tasks "mme,chartqa,gqa,ok_vqa_val2014,pope,scienceqa_img,seedbench,vizwiz_vqa_val,mmbench_en_dev,mmvet,mmmu_val" \
    --batch_size 1 \
    --output_path /home/jihuawei/storage/workspace/RLTR/eval/results/lmms-eval

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model rltrqwen3_vl \
    --model_args=pretrained=/home/jihuawei/storage/workspace/RLTR/data/RLTR_Qwen3VL_2B-GRPO_lr1e-4_ep10_ratio0.2,max_pixels=1003520,min_pixels=14112,attn_implementation=eager,interleave_visuals=False \
    --tasks "mme,chartqa,gqa,ok_vqa_val2014,pope,scienceqa_img,seedbench,vizwiz_vqa_val,mmbench_en_dev,mmvet,mmmu_val" \
    --batch_size 1 \
    --output_path /home/jihuawei/storage/workspace/RLTR/eval/results/lmms-eval
