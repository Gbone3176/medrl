set -e
echo "==== GRPO(id10) launch $(date) ===="
for g in 1 3; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g); echo "pre-flight GPU$g=${u}MiB"; [ "$u" -gt 500 ] && { echo "ABORT GPU$g busy"; exit 3; }; done
source /mnt/nas1/disk06/bowenguo/conda/miniconda3/etc/profile.d/conda.sh
conda activate /mnt/nas1/disk06/bowenguo/conda/envs/medrl
cd /mnt/nas1/disk06/bowenguo/codes/medrl/Qwen-VL-Series-Finetune
export HF_HOME=/mnt/nas1/disk06/bowenguo/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME=$CONDA_PREFIX CUDA_VISIBLE_DEVICES=1,3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
G=/mnt/nas1/disk06/bowenguo/codes/medrl/experiment/Qwen2-VL-2B-Instruct/10_grpo_fullparam_mr600_nosys_20260706
export SWANLAB_MODE=offline MEDRL_SWANLAB_PROJECT=medvlm-r1-repro MEDRL_SWANLAB_EXP=10_grpo_mr600_nosys MEDRL_SWANLAB_LOGDIR="$G/swanlog"
env USE_DEEPSPEED=1 DEEPSPEED_CONFIG=scripts/zero3.json MASTER_PORT=29541 \
  MODEL_NAME=Qwen/Qwen2-VL-2B-Instruct \
  DATA_PATH=/mnt/nas1/disk06/bowenguo/codes/medrl/data/medvlm_r1/train_mr600.json \
  IMAGE_FOLDER=/mnt/nas1/disk06/bowenguo/datasets/VQA/OmniMedVQA/medvlm_extracted \
  OUTPUT_DIR="$G/checkpoints" \
  NUM_TRAIN_EPOCHS=2 NUM_GENERATIONS=4 PER_DEVICE_TRAIN_BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=2 \
  SAVE_STRATEGY=steps SAVE_STEPS=50 LEARNING_RATE=1e-6 BETA=0.04 \
  IMAGE_MIN_PIXELS=3136 IMAGE_MAX_PIXELS=401408 DISABLE_FLASH_ATTN2=False \
  USE_MEDVLM_SYSTEM_PROMPT=False REPORT_TO=swanlab \
  bash scripts/finetune_grpo_medvlm.sh
echo "==== GRPO(id10) done $(date) ===="
