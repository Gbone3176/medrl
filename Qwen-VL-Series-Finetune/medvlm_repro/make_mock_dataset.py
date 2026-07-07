#!/usr/bin/env python3
"""Create a tiny format-check mock dataset from real MedVLM-R1 image files."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MOCK_ROOT = REPO_ROOT / "medvlm_repro" / "mock"
MOCK_IMAGE_DIR = MOCK_ROOT / "images"
SOURCE_IMAGE_ROOT = Path("/mnt/nas1/disk06/bowenguo/codes/medrl/MedVLM-R1/images")

QUESTION_TEMPLATE = (
    "{Question}\n"
    "Your task:\n"
    "1. Think through the question step by step, enclose your reasoning process in <think>...</think> tags.\n"
    "2. Then provide the correct single-letter choice (A, B, C, D,...) inside <answer>...</answer> tags.\n"
    "3. No extra information or text outside of these tags."
)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def find_images() -> list[Path]:
    images = sorted(
        p for p in SOURCE_IMAGE_ROOT.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(images) < 6:
        raise RuntimeError(f"Need at least 6 source images under {SOURCE_IMAGE_ROOT}, found {len(images)}")
    return images


def infer_subset(path: Path, index: int) -> str:
    name = path.name.lower()
    if "mr" in name or "brain" in name or "knee" in name:
        return "MRI"
    if "lung" in name or "abd" in name or "spine" in name:
        return "CT"
    if "xray" in name or "person" in name or "shoulder" in name or "foot" in name or "ankle" in name:
        return "Xray"
    return ["MRI", "CT", "Xray"][index % 3]


def build_problem(question: str, options: list[str]) -> str:
    option_lines = [f"{LETTERS[i]}) {option}" for i, option in enumerate(options)]
    return "\n".join([question, *option_lines])


def train_prompt(problem: str) -> str:
    return QUESTION_TEMPLATE.format(Question=problem)


def main() -> None:
    source_images = find_images()[:8]
    MOCK_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    train_items = []
    eval_items = []
    copied_paths = []

    for idx, src in enumerate(source_images):
        dst_name = f"mock_{idx:02d}_{src.name}"
        dst = MOCK_IMAGE_DIR / dst_name
        shutil.copy2(src, dst)
        rel_image = f"images/{dst_name}"
        copied_paths.append(str(dst))

        subset = infer_subset(src, idx)
        question = f"Mock {subset} question {idx + 1}: which option is marked as correct for this format test?"
        options = [
            f"{subset} mock choice A",
            f"{subset} mock choice B",
            f"{subset} mock choice C",
            f"{subset} mock choice D",
        ]
        solution = LETTERS[idx % len(options)]
        problem = build_problem(question, options)

        train_items.append(
            {
                "image": rel_image,
                "conversations": [
                    {"from": "human", "value": f"<image>\n{train_prompt(problem)}"},
                    {"from": "gpt", "value": solution},
                ],
            }
        )
        eval_items.append(
            {
                "question": question,
                "options": options,
                "problem": problem,
                "solution": solution,
                "image": [rel_image],
                "subset": subset,
            }
        )

    train_path = MOCK_ROOT / "train_mock.json"
    eval_path = MOCK_ROOT / "eval_mock.json"
    with train_path.open("w", encoding="utf-8") as f:
        json.dump(train_items, f, indent=2, ensure_ascii=False)
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(eval_items, f, indent=2, ensure_ascii=False)

    print(f"Mock train items: {len(train_items)}")
    print(f"Mock eval items: {len(eval_items)}")
    print(f"Train JSON: {train_path}")
    print(f"Eval JSON: {eval_path}")
    print(f"Image dir: {MOCK_IMAGE_DIR}")
    print("Copied images:")
    for path in copied_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
