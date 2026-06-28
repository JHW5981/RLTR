export HF_HOME="/home/jihuawei/storage/hf_cache"
export HF_HUB_CACHE="/home/jihuawei/storage/hf_cache/hub"
export HF_DATASETS_CACHE="/home/jihuawei/storage/hf_cache/datasets"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 如果之前设置了镜像站，离线时建议取消
unset HF_ENDPOINT

accelerate launch --num_processes=8 --main_process_port=12346 -m lmms_eval \
    --model rltrqwen3_vl \
    --model_args=pretrained=/home/jihuawei/storage/workspace/RLTR/data/RLTR_Qwen3VL_2B-GRPO_lr1e-4_ep5_ratio0.2,max_pixels=12845056,attn_implementation=flash_attention_2,interleave_visuals=False \
    --tasks "mmmu_val,mmbench_en_dev,ocrbench,realworldqa,mmstar" \
    --batch_size 1 \
    ----output_path /home/jihuawei/storage/workspace/RLTR/eval/results/lmms-eval