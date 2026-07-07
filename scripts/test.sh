
export PYTHONPATH="/mnt/inaisfs/home/hbysci/sci_9/RLTR_dev/eval/baseline:/mnt/inaisfs/home/hbysci/sci_9/RLTR_dev/src/models:/mnt/inaisfs/home/hbysci/sci_9/RLTR_dev:/mnt/inaisfs/home/hbysci/sci_9/RLTR_dev/eval/lmms-eval:${PYTHONPATH:-}"

export HF_HOME="/mnt/inaisfs/home/hbysci/sci_9/hf_cache"
export HF_HUB_CACHE="/mnt/inaisfs/home/hbysci/sci_9/hf_cache/hub"
export HF_DATASETS_CACHE="/mnt/inaisfs/home/hbysci/sci_9/hf_cache/datasets"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset HF_ENDPOINT



OUT_DIR="/mnt/inaisfs/home/hbysci/sci_9/RLTR/eval/results/lmms-eval/ratio0.20_full"
mkdir -p "$OUT_DIR"

CUDA_VISIBLE_DEVICES=5 accelerate launch \
  --num_processes=1 \
  --main_process_port=12346 \
  -m lmms_eval \
  --model rltrqwen3_vl \
  --model_args=pretrained=/mnt/inaisfs/home/hbysci/sci_9/RLTR/data/debug-spatial,max_pixels=1003520,min_pixels=14112,attn_implementation=eager,interleave_visuals=False,ratio=0.2 \
  --tasks "mmmu_val" \
  --batch_size 1 \
  --output_path "$OUT_DIR"