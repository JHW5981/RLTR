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

# 数据根目录
DATA_DIR="/home/jihuawei/storage/workspace/RLTR/data"

# 第一层：遍历 DATA_DIR 下的所有文件夹名字 n
for n_path in "$DATA_DIR"/*/; do
    # 去掉结尾的斜杠，取出文件夹名字
    n=$(basename "$n_path")

    # 第二层：遍历 ratio r，从 0.1 到 0.9
    for r in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9; do

        echo "=========================================="
        echo "运行中: n=$n, ratio=$r"
        echo "=========================================="

        accelerate launch --num_processes=4 --main_process_port=12346 -m lmms_eval \
            --model rltrqwen3_vl \
            --model_args=pretrained="$DATA_DIR/$n",max_pixels=1003520,min_pixels=14112,attn_implementation=eager,interleave_visuals=False,ratio="$r" \
            --tasks "mme" \
            --batch_size 1 \
            --output_path /home/jihuawei/storage/workspace/RLTR/eval/results/lmms-eval \
            --eval_name "lmms-eval-mme-$r"

    done
done

# accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
#     --model rltrqwen3_vl \
#     --model_args=pretrained=/home/jihuawei/storage/workspace/RLTR/data/RLTR_Qwen3VL_2B-GRPO_lr1e-4_ep10_ratio0.2,max_pixels=1003520,min_pixels=14112,attn_implementation=eager,interleave_visuals=False \
#     --tasks "mme,chartqa,gqa,ok_vqa_val2014,pope,scienceqa_img,seedbench,vizwiz_vqa_val,mmbench_en_dev,mmvet,mmmu_val" \
#     --batch_size 1 \
#     --output_path /home/jihuawei/storage/workspace/RLTR/eval/results/lmms-eval
