set -e
echo "==== SFT launch $(date) ===="
for g in 0 1; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g); echo "pre-flight GPU$g=${u}MiB"; [ "$u" -gt 500 ] && { echo "ABORT GPU$g busy"; exit 3; }; done
source /mnt/nas1/disk06/bowenguo/conda/miniconda3/etc/profile.d/conda.sh
conda activate /mnt/nas1/disk06/bowenguo/conda/envs/medrl
cd /mnt/nas1/disk06/bowenguo/codes/medrl/Qwen-VL-Series-Finetune
export HF_HOME=/mnt/nas1/disk06/bowenguo/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME=$CONDA_PREFIX CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
EXP=/mnt/nas1/disk06/bowenguo/codes/medrl/experiment/Qwen2-VL-2B-Instruct/9_sft_fullparam_20260705
export MEDRL_SWANLAB_PROJECT=medvlm-r1-repro MEDRL_SWANLAB_EXP=9_sft_fullparam_20260705 MEDRL_SWANLAB_LOGDIR="$EXP/swanlog"
env USE_DEEPSPEED=1 DEEPSPEED_CONFIG=scripts/zero3.json MASTER_PORT=29539 \
  MODEL_NAME=Qwen/Qwen2-VL-2B-Instruct \
  DATA_PATH=/mnt/nas1/disk06/bowenguo/codes/medrl/data/medvlm_r1/train_mr500_strict.json \
  IMAGE_FOLDER=/mnt/nas1/disk06/bowenguo/datasets/VQA/OmniMedVQA/medvlm_extracted \
  OUTPUT_DIR="$EXP/checkpoints" \
  NUM_TRAIN_EPOCHS=3 PER_DEVICE_TRAIN_BATCH_SIZE=2 GRADIENT_ACCUMULATION_STEPS=2 \
  SAVE_STRATEGY=steps SAVE_STEPS=50 LEARNING_RATE=2e-5 \
  IMAGE_MIN_PIXELS=3136 IMAGE_MAX_PIXELS=401408 DISABLE_FLASH_ATTN2=False \
  USE_MEDVLM_SYSTEM_PROMPT=True REPORT_TO=swanlab \
  bash scripts/finetune_sft_medvlm.sh
echo "==== SFT done $(date) ===="
