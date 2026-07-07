#!/usr/bin/env python3
"""Convert MedVLM-R1/HuatuoGPT-style VQA JSON into GRPO training JSON."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


QUESTION_TEMPLATE = (
    "{Question}\n"
    "Your task:\n"
    "1. Think through the question step by step, enclose your reasoning process in <think>...</think> tags.\n"
    "2. Then provide the correct single-letter choice (A, B, C, D,...) inside <answer>...</answer> tags.\n"
    "3. No extra information or text outside of these tags."
)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert MedVLM-R1 JSON to GRPO conversation JSON.")
    parser.add_argument("--input", required=True, help="Input MedVLM-R1/HuatuoGPT-style JSON file.")
    parser.add_argument("--image_folder", required=True, help="Root used for relativizing image paths.")
    parser.add_argument("--output", required=True, help="Output training JSON path.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of converted examples.")
    parser.add_argument("--modality", choices=["MRI", "CT", "Xray", "all"], default="all")
    return parser.parse_args()


def load_json(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("data", "samples", "items", "annotations"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list or dict containing a list, got {type(data).__name__}")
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


def normalize_options(options: Any) -> list[str]:
    if isinstance(options, list):
        return [str(opt).strip() for opt in options]
    if isinstance(options, dict):
        pairs = sorted(options.items(), key=lambda kv: str(kv[0]))
        return [str(v).strip() for _, v in pairs]
    raise ValueError("options must be a list or dict")


def build_question(question: str, options: list[str]) -> str:
    lines = [question.strip()]
    lines.extend(f"{LETTERS[i]}) {option}" for i, option in enumerate(options))
    return "\n".join(lines)


def solution_to_letter(solution: Any, options: list[str]) -> str:
    raw = str(solution).strip()
    if not raw:
        raise ValueError("empty solution")
    upper = raw.upper()
    if len(upper) == 1 and upper in LETTERS[: len(options)]:
        return upper
    if len(upper) >= 2 and upper[0] in LETTERS[: len(options)] and upper[1] in ").:":
        return upper[0]

    normalized_raw = raw.strip().rstrip(".").casefold()
    for idx, option in enumerate(options):
        normalized_option = option.strip().rstrip(".").casefold()
        if normalized_raw == normalized_option:
            return LETTERS[idx]
    raise ValueError(f"Could not map solution {raw!r} to one of {options!r}")


def first_image_path(image_value: Any) -> str:
    if isinstance(image_value, list):
        if not image_value:
            raise ValueError("image list is empty")
        image_value = image_value[0]
    return str(image_value)


def relative_image_path(image_value: Any, image_folder: str) -> str:
    image = first_image_path(image_value)
    if image.startswith("file://"):
        image = image[len("file://") :]
    if image.startswith("http://") or image.startswith("https://"):
        return image

    image_path = Path(image)
    if image_path.is_absolute():
        try:
            return os.path.relpath(image_path, image_folder)
        except ValueError:
            return image_path.name
    return image


def convert_item(item: dict[str, Any], image_folder: str) -> dict[str, Any]:
    question = str(item.get("question") or "").strip()
    options = normalize_options(item.get("options"))
    if not question and isinstance(item.get("problem"), str):
        question = item["problem"].splitlines()[0].strip()
    if not question:
        raise ValueError("missing question")

    solution = item.get("solution", item.get("answer"))
    letter = solution_to_letter(solution, options)
    question_text = build_question(question, options)
    prompt = QUESTION_TEMPLATE.format(Question=question_text)
    image = relative_image_path(item.get("image"), image_folder)

    return {
        "image": image,
        "conversations": [
            {"from": "human", "value": f"<image>\n{prompt}"},
            {"from": "gpt", "value": letter},
        ],
    }


def main() -> None:
    args = parse_args()
    input_data = load_json(args.input)
    output_data = []
    skipped = 0

    for item in input_data:
        if not isinstance(item, dict) or not modality_matches(item, args.modality):
            continue
        try:
            output_data.append(convert_item(item, args.image_folder))
        except Exception as exc:
            skipped += 1
            print(f"Skipping item {len(output_data) + skipped}: {exc}")
            continue
        if args.limit is not None and len(output_data) >= args.limit:
            break

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(output_data)} examples to {output_path}")
    if skipped:
        print(f"Skipped {skipped} malformed/unmappable examples")


if __name__ == "__main__":
    main()
