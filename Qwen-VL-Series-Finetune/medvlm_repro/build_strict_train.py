#!/usr/bin/env python3
"""STRICT replica of MedVLM-R1's training set.

Mirrors the original open-r1 grpo.py 'Huatuo' branch exactly:
  ds = load_dataset('FreedomIntelligence/Medical_Multimodal_Evaluation_Data', split='test')
  ds_mr = ds.filter(subset=='MR (Mag-netic Resonance Imaging)').select(range(500))
  problem = question + labeled options ;  solution = letter(options.index(answer))
Images are pulled from OmniMedVQA.zip by basename. Output = GRPO DATA CONTRACT.
NOTE: like the paper, no eval de-duplication is applied (train MR may overlap the
900-item MR eval; the OOD CT/XRAY eval remains clean since training is MR-only).
"""
from __future__ import annotations
import json, os, re, zipfile
from datasets import load_dataset

LETTERS = "ABCDEFGHIJ"
QUESTION_TEMPLATE = (
    "\n        {Question} \n"
    "        Your task: \n"
    "        1. Think through the question step by step, enclose your reasoning process in <think>...</think> tags. \n"
    "        2. Then provide the correct single-letter choice (A, B, C, D,...) inside <answer>...</answer> tags. \n"
    "        3. No extra information or text outside of these tags.\n        "
)
Z = "/mnt/nas1/disk06/bowenguo/datasets/VQA/OmniMedVQA/GMAI___OmniMedVQA/raw/OmniMedVQA.zip"
OUT = "/mnt/nas1/disk06/bowenguo/codes/medrl/data_strict"


def sanitize(n): return re.sub(r"[^A-Za-z0-9._-]+", "_", n).strip("_")


def main():
    img_dir = os.path.join(OUT, "images"); os.makedirs(img_dir, exist_ok=True)
    z = zipfile.ZipFile(Z)
    base2path = {}
    for n in z.namelist():
        if n.startswith("OmniMedVQA/Images/") and not n.endswith("/"):
            base2path.setdefault(os.path.basename(n).lower(), n)

    ds = load_dataset("FreedomIntelligence/Medical_Multimodal_Evaluation_Data", split="test")
    mr = ds.filter(lambda x: x["subset"] == "MR (Mag-netic Resonance Imaging)").select(range(500))

    out, miss = [], 0
    for ex in mr:
        opts = list(ex["options"])
        ans = ex["answer"]
        if ans not in opts:
            miss += 1; continue
        letter = LETTERS[opts.index(ans)]
        problem = ex["question"] + "\n" + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
        bn = os.path.basename(ex["image"][0]).lower()
        zp = base2path.get(bn)
        if zp is None:
            miss += 1; continue
        fname = sanitize(os.path.basename(zp))
        with open(os.path.join(img_dir, fname), "wb") as f:
            f.write(z.read(zp))
        out.append({
            "image": fname,
            "conversations": [
                {"from": "human", "value": "<image>" + QUESTION_TEMPLATE.format(Question=problem)},
                {"from": "gpt", "value": letter},
            ],
        })

    json.dump(out, open(os.path.join(OUT, "train_grpo_strict.json"), "w"), ensure_ascii=False, indent=1)
    print(f"strict train: {len(out)} MR items (skipped {miss}) -> {OUT}/train_grpo_strict.json")
    print(f"images -> {img_dir}")
    print("sample gpt letter:", out[0]["conversations"][1]["value"], "| image:", out[0]["image"])


if __name__ == "__main__":
    main()
