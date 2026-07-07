#!/usr/bin/env python3
"""Test Qwen2-VL style models on a held-out MedVLM-R1 multiple-choice test set.

术语约束(严格): eval/valid = 训练期验证; test = held-out 最终测试。本脚本做的是 **test**。"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import torch
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration


def _is_lora_checkpoint(model_path: str) -> bool:
    """LoRA checkpoint = 目录内含 adapter_config.json + adapter_model.safetensors."""
    p = Path(model_path)
    return (p / "adapter_config.json").exists() and (p / "adapter_model.safetensors").exists()


def _load_model_and_processor(args):
    """加载完整模型或 LoRA checkpoint(base + 非lora全参 + adapter 合并)。返回 (model, processor)。"""
    device_map = {"": 0} if args.device_map == "cuda:0" else args.device_map
    common = dict(torch_dtype=torch.bfloat16, attn_implementation=args.attn_implementation)

    if _is_lora_checkpoint(args.model_path):
        from peft import PeftModel
        with open(os.path.join(args.model_path, "adapter_config.json")) as f:
            base_id = args.model_base or json.load(f)["base_model_name_or_path"]
        print(f"[test] LoRA checkpoint -> base={base_id}")
        model = Qwen2VLForConditionalGeneration.from_pretrained(base_id, device_map=device_map, **common)
        # 若 vision/merger 做过全参微调, 其权重在 non_lora_state_dict.bin; 空则 no-op
        nl_path = os.path.join(args.model_path, "non_lora_state_dict.bin")
        if os.path.exists(nl_path):
            nl = torch.load(nl_path, map_location="cpu")
            nl = {(k[11:] if k.startswith("base_model.") else k): v for k, v in nl.items()}
            if nl:
                missing = model.load_state_dict(nl, strict=False)
                print(f"[test] loaded {len(nl)} non-lora(vision/merger) tensors; unexpected={len(missing.unexpected_keys)}")
            else:
                print("[test] non_lora_state_dict 为空 -> vision/merger 停在 base(本 run 仅训 LLM-LoRA)")
        model = PeftModel.from_pretrained(model, args.model_path)
        model = model.merge_and_unload()
        proc_src = base_id
    else:
        print(f"[test] full model -> {args.model_path}")
        model = Qwen2VLForConditionalGeneration.from_pretrained(args.model_path, device_map=device_map, **common)
        proc_src = args.model_path

    processor = AutoProcessor.from_pretrained(proc_src, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    return model, processor


COMPLEX_TEMPLATE = (
    "{Question}\n"
    "Your task:\n"
    "1. Think through the question step by step, enclose your reasoning process in <think>...</think> tags.\n"
    "2. Then provide the correct single-letter choice (A, B, C, D,...) inside <answer>...</answer> tags.\n"
    "3. No extra information or text outside of these tags."
)
SIMPLE_TEMPLATE = "{Question}\nYour task: provide the correct single-letter choice (A, B, C, D,...)."
LETTERS = "ABCDEFGHIJ"

# 与训练一致的 system message(Qwen-VL-Series-Finetune/src/constants.py:MEDVLM_R1_SYSTEM_MESSAGE)。
# GRPO 训练用 use_medvlm_system_prompt=True 特化到此 system prompt; test 必须同用, 否则模型不出 <answer> 标签。
MEDVLM_R1_SYSTEM_MESSAGE = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think><answer> answer here </answer>"
)


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MedVLM-R1-style Qwen2-VL medical TEST on held-out set.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--model_base", default=None,
                        help="LoRA checkpoint 的 base 模型 id;缺省时从 adapter_config.json 读取。")
    parser.add_argument("--limit", type=int, default=0,
                        help="仅测试前 N 题(>0 时生效),用于 pipeline 冒烟测试。")
    parser.add_argument("--use_medvlm_system_prompt", type=parse_bool, default=False,
                        help="加上与训练一致的 MedVLM system prompt;测试 GRPO 训练模型时必须为 True(train/test 一致)。")
    parser.add_argument("--prompt_path", required=True, help="Held-out test set JSON path.")
    parser.add_argument("--base_path", required=True, help="Image root used with relative image paths.")
    parser.add_argument("--modality", choices=["MRI", "CT", "Xray", "all"], default="all")
    parser.add_argument("--prompt_type", choices=["simple", "complex"], default="complex")
    parser.add_argument("--bsz", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--do_sample", type=parse_bool, default=False)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--attn_implementation", choices=["flash_attention_2", "sdpa"], default="sdpa")
    parser.add_argument("--min_pixels", type=int, default=128 * 28 * 28,
                        help="Cap vision tokens; must match training to avoid token explosion / degenerate output.")
    parser.add_argument("--max_pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--device_map", default="cuda:0",
                        help='Model placement. "cuda:0" keeps the 2B model on one GPU (fast); "auto" shards.')
    return parser.parse_args()


def load_dataset(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list dataset in {path}, got {type(data).__name__}")
    return data


def modality_matches(item: dict[str, Any], modality: str) -> bool:
    if modality == "all":
        return True
    haystack = " ".join(str(item.get(k, "")) for k in ("subset", "modality", "dataset", "image")).lower()
    if modality == "MRI":
        return "mri" in haystack or "mr " in haystack or "magnetic resonance" in haystack
    if modality == "CT":
        return "ct" in haystack or "computed tomography" in haystack
    if modality == "Xray":
        return "xray" in haystack or "x-ray" in haystack or "x ray" in haystack or "radiograph" in haystack
    return True


def filtered_dataset(dataset: list[dict[str, Any]], modality: str) -> list[dict[str, Any]]:
    by_subset = [item for item in dataset if modality_matches(item, modality)]
    if by_subset or modality == "all":
        return by_subset if modality != "all" else list(dataset)

    # Compatibility with the original 300/300/rest MRI/CT/Xray layout.
    if modality == "MRI":
        return dataset[:300]
    if modality == "CT":
        return dataset[300:600]
    if modality == "Xray":
        return dataset[600:]
    return list(dataset)


def image_list(item: dict[str, Any]) -> list[str]:
    value = item.get("image")
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def file_uri(base_path: str, rel_or_abs: str) -> str:
    if rel_or_abs.startswith(("file://", "http://", "https://")):
        return rel_or_abs
    path = Path(rel_or_abs)
    if not path.is_absolute():
        path = Path(base_path) / path
    return f"file://{path}"


def build_message(item: dict[str, Any], base_path: str, prompt_type: str,
                  use_system: bool = False) -> list[dict[str, Any]]:
    template = COMPLEX_TEMPLATE if prompt_type == "complex" else SIMPLE_TEMPLATE
    question = item.get("problem") or item.get("question") or ""
    content = [{"type": "image", "image": file_uri(base_path, image)} for image in image_list(item)]
    content.append({"type": "text", "text": template.format(Question=question)})
    messages = []
    if use_system:
        messages.append({"role": "system",
                         "content": [{"type": "text", "text": MEDVLM_R1_SYSTEM_MESSAGE}]})
    messages.append({"role": "user", "content": content})
    return messages


def extract_letter_answer(output: str) -> str | None:
    tagged = re.search(r"<answer>\s*([A-J])\s*</answer>", output, flags=re.IGNORECASE)
    if tagged:
        return tagged.group(1).upper()
    fallback = re.search(r"\b([A-J])\b", output.upper())
    if fallback:
        return fallback.group(1).upper()
    return None


def main() -> None:
    args = parse_args()
    dataset = filtered_dataset(load_dataset(args.prompt_path), args.modality)
    if not dataset:
        raise ValueError(f"No examples selected for modality={args.modality}")
    if args.limit and args.limit > 0:
        dataset = dataset[: args.limit]
        print(f"[test] --limit={args.limit} -> 仅测试前 {len(dataset)} 题(pipeline 冒烟)")

    model, processor = _load_model_and_processor(args)
    generation_config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        num_return_sequences=1,
        pad_token_id=151643,
    )

    messages = [build_message(item, args.base_path, args.prompt_type, args.use_medvlm_system_prompt) for item in dataset]
    outputs: list[str] = []

    for start in tqdm(range(0, len(messages), args.bsz), desc="Testing"):
        batch_messages = messages[start : start + args.bsz]
        text = [
            processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            for message in batch_messages
        ]
        image_inputs, video_inputs = process_vision_info(batch_messages)
        inputs = processor(
            text=text,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        generated_ids = model.generate(
            **inputs,
            use_cache=True,
            generation_config=generation_config,
        )
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        outputs.extend(
            processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        )

    results = []
    correct = 0
    for item, output in zip(dataset, outputs):
        prediction = extract_letter_answer(output)
        ground_truth = str(item.get("solution", "")).strip().upper()
        is_correct = prediction is not None and prediction == ground_truth
        correct += int(is_correct)
        results.append(
            {
                "question": item,
                "ground_truth": ground_truth,
                "model_output": output,
                "extracted_answer": prediction,
                "correct": is_correct,
            }
        )

    accuracy = correct / len(dataset) * 100
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{len(dataset)})")

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"accuracy": accuracy, "correct": correct, "total": len(dataset), "results": results},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
