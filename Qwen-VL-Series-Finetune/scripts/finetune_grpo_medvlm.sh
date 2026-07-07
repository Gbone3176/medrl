#!/bin/bash

set -euo pipefail

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2-VL-2B-Instruct}"
DATA_PATH="${DATA_PATH:-/path/to/medvlm_train.json}"
IMAGE_FOLDER="${IMAGE_FOLDER:-/path/to/medvlm/images}"
OUTPUT_DIR="${OUTPUT_DIR:-output/medvlm_r1_grpo_qwen2vl_2b}"
DISABLE_FLASH_ATTN2="${DISABLE_FLASH_ATTN2:-False}"
# ZeRO-3 partitions params and conflicts with gradient checkpointing recompute; for a 2B
# model on 49GB GPUs ZeRO-2 is sufficient and avoids that conflict.
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-scripts/zero2.json}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-False}"

export PYTHONPATH=src:${PYTHONPATH:-}

# SMOKE=1 keeps the same method path but caps runtime for tiny mock data on 1-2 GPUs.
# All knobs below are env-overridable for calibration and the full paper-scale run.
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
SAVE_STRATEGY="${SAVE_STRATEGY:-epoch}"
LEARNING_RATE="${LEARNING_RATE:-1e-6}"
BETA="${BETA:-0.04}"   # GRPO KL 系数; 忠实作者(其 trl@main 论文期默认 0.04)
SEED="${SEED:-42}"
REPORT_TO="${REPORT_TO:-swanlab}"
MAX_STEPS_ARG=()
[[ -n "${MAX_STEPS:-}" ]] && MAX_STEPS_ARG=(--max_steps "$MAX_STEPS")

# --- 训练主体的冻结/LoRA 方案 (全部 env 可覆盖) ---
# 默认: 全参训练 (freeze 全 False, lora 关). LoRA-on-LLM 方案见 scripts 注释 / EXP 启动命令.
FREEZE_VISION_TOWER="${FREEZE_VISION_TOWER:-False}"
FREEZE_LLM="${FREEZE_LLM:-False}"
FREEZE_MERGER="${FREEZE_MERGER:-False}"
LORA_ENABLE="${LORA_ENABLE:-False}"
VISION_LORA="${VISION_LORA:-False}"
LORA_RANK="${LORA_RANK:-64}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
# 可选项: 仅在设置时追加, 避免用 None 覆盖框架默认
EXTRA_ARGS=()
[[ -n "${LORA_NAMESPAN_EXCLUDE:-}" ]] && EXTRA_ARGS+=(--lora_namespan_exclude "$LORA_NAMESPAN_EXCLUDE")
[[ -n "${VISION_LR:-}" ]] && EXTRA_ARGS+=(--vision_lr "$VISION_LR")
[[ -n "${MERGER_LR:-}" ]] && EXTRA_ARGS+=(--merger_lr "$MERGER_LR")

if [[ "${SMOKE:-0}" == "1" ]]; then
    MAX_STEPS_ARG=(--max_steps 2)
    NUM_GENERATIONS=2
    # trl GRPOConfig 要求 generation_batch_size (= per_device_batch × grad_accum × world_size)
    # 能被 num_generations 整除; 单卡 per_device=1 时须让 grad_accum ≥ num_generations 且整除.
    GRADIENT_ACCUMULATION_STEPS=2
    SAVE_STRATEGY="no"
fi

# 启动器: 默认用 deepspeed(多卡/ZeRO); 单卡且无 CUDA 工具链(如 farm04 无 /usr/local/cuda)时
# 设 USE_DEEPSPEED=0 直接用 python 单卡, 绕开 deepspeed 对 CUDA_HOME 的编译期检查.
if [[ "${USE_DEEPSPEED:-1}" == "1" ]]; then
    LAUNCHER=(deepspeed --master_port "${MASTER_PORT:-29517}" src/train/train_grpo.py --deepspeed "$DEEPSPEED_CONFIG")
else
    LAUNCHER=(python src/train/train_grpo.py)
fi

"${LAUNCHER[@]}" \
    --model_id "$MODEL_NAME" \
    --data_path "$DATA_PATH" \
    --image_folder "$IMAGE_FOLDER" \
    --use_medvlm_system_prompt "${USE_MEDVLM_SYSTEM_PROMPT:-True}" \
    --reward_funcs "mcq_accuracy,medvlm_format" \
    --freeze_vision_tower "$FREEZE_VISION_TOWER" \
    --freeze_llm "$FREEZE_LLM" \
    --freeze_merger "$FREEZE_MERGER" \
    --lora_enable "$LORA_ENABLE" \
    --vision_lora "$VISION_LORA" \
    --lora_rank "$LORA_RANK" \
    --lora_alpha "$LORA_ALPHA" \
    --lora_dropout "$LORA_DROPOUT" \
    "${EXTRA_ARGS[@]}" \
    --seed "$SEED" \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 "$DISABLE_FLASH_ATTN2" \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs "$NUM_TRAIN_EPOCHS" \
    "${MAX_STEPS_ARG[@]}" \
    --num_generations "$NUM_GENERATIONS" \
    --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE" \
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
    --max_completion_length 512 \
    --max_prompt_length 512 \
    --image_min_pixels "${IMAGE_MIN_PIXELS:-$((128 * 28 * 28))}" \
    --image_max_pixels "${IMAGE_MAX_PIXELS:-$((256 * 28 * 28))}" \
    --learning_rate "$LEARNING_RATE" \
    --beta "$BETA" \
    --remove_unused_columns False \
    --weight_decay 0.1 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --save_steps "${SAVE_STEPS:-500}" \
    --tf32 True \
    --gradient_checkpointing "$GRADIENT_CHECKPOINTING" \
    --report_to "$REPORT_TO" \
    --lazy_preprocess True \
    --save_strategy "$SAVE_STRATEGY" \
    --save_total_limit 10 \
    --dataloader_num_workers 4
