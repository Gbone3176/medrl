#!/bin/bash
# MedVLM-R1 SFT baseline 复现(论文 Table 1 的 SFT 行)。
# 与 GRPO run 唯一变量 = 方法(SFT vs RL)+ 目标(答案-only NLL): 同数据/同 prompt(MEDVLM system)/同分辨率。
# 全部 knob 由环境变量驱动。SMOKE=1 只跑 2 步验证 infra。

set -euo pipefail

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2-VL-2B-Instruct}"
DATA_PATH="${DATA_PATH:-/path/to/medvlm_train.json}"
IMAGE_FOLDER="${IMAGE_FOLDER:-/path/to/images}"
OUTPUT_DIR="${OUTPUT_DIR:-output/medvlm_sft_qwen2vl_2b}"
DISABLE_FLASH_ATTN2="${DISABLE_FLASH_ATTN2:-False}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-scripts/zero3.json}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-True}"
USE_LIGER="${USE_LIGER:-True}"

export PYTHONPATH=src:${PYTHONPATH:-}

NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
SAVE_STRATEGY="${SAVE_STRATEGY:-steps}"
SAVE_STEPS="${SAVE_STEPS:-50}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
SEED="${SEED:-42}"
REPORT_TO="${REPORT_TO:-swanlab}"
USE_MEDVLM_SYSTEM_PROMPT="${USE_MEDVLM_SYSTEM_PROMPT:-True}"
FREEZE_VISION_TOWER="${FREEZE_VISION_TOWER:-False}"
FREEZE_LLM="${FREEZE_LLM:-False}"
FREEZE_MERGER="${FREEZE_MERGER:-False}"

MAX_STEPS_ARG=()
[[ -n "${MAX_STEPS:-}" ]] && MAX_STEPS_ARG=(--max_steps "$MAX_STEPS")

# 可选 per-module lr: 仅在显式设置时追加(默认不设 -> 全模型统一用 learning_rate, 对齐作者 sft.py 单 lr)
EXTRA_ARGS=()
[[ -n "${VISION_LR:-}" ]] && EXTRA_ARGS+=(--vision_lr "$VISION_LR")
[[ -n "${MERGER_LR:-}" ]] && EXTRA_ARGS+=(--merger_lr "$MERGER_LR")

if [[ "${SMOKE:-0}" == "1" ]]; then
    MAX_STEPS_ARG=(--max_steps 2)
    SAVE_STRATEGY="no"
fi

if [[ "${USE_DEEPSPEED:-1}" == "1" ]]; then
    LAUNCHER=(deepspeed --master_port "${MASTER_PORT:-29517}" src/train/train_sft.py --deepspeed "$DEEPSPEED_CONFIG")
else
    LAUNCHER=(python src/train/train_sft.py)
fi

"${LAUNCHER[@]}" \
    --use_liger_kernel "$USE_LIGER" \
    --model_id "$MODEL_NAME" \
    --data_path "$DATA_PATH" \
    --image_folder "$IMAGE_FOLDER" \
    --use_medvlm_system_prompt "$USE_MEDVLM_SYSTEM_PROMPT" \
    --remove_unused_columns False \
    --freeze_vision_tower "$FREEZE_VISION_TOWER" \
    --freeze_llm "$FREEZE_LLM" \
    --freeze_merger "$FREEZE_MERGER" \
    "${EXTRA_ARGS[@]}" \
    --seed "$SEED" \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 "$DISABLE_FLASH_ATTN2" \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs "$NUM_TRAIN_EPOCHS" \
    "${MAX_STEPS_ARG[@]}" \
    --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE" \
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
    --image_min_pixels "${IMAGE_MIN_PIXELS:-$((4 * 28 * 28))}" \
    --image_max_pixels "${IMAGE_MAX_PIXELS:-$((512 * 28 * 28))}" \
    --learning_rate "$LEARNING_RATE" \
    --weight_decay 0.1 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing "$GRADIENT_CHECKPOINTING" \
    --report_to "$REPORT_TO" \
    --lazy_preprocess True \
    --save_strategy "$SAVE_STRATEGY" \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit 10 \
    --dataloader_num_workers 4
