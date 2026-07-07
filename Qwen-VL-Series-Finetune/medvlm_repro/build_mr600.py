#!/usr/bin/env python3
"""600-MRI 训练集(对齐论文正文的 600, 区别于源码的 range(500))。

完全镜像 build_strict_train.py / 作者 grpo.py 'Huatuo' 分支, 仅把 range(500)->range(600):
  ds = load_dataset('FreedomIntelligence/Medical_Multimodal_Evaluation_Data', split='test')
  ds_mr = ds.filter(subset=='MR (Mag-netic Resonance Imaging)').select(range(600))
图像按 basename 从 OmniMedVQA.zip 抽到共享的 medvlm_extracted(与 500 版同址同命名, 幂等)。
输出 = GRPO/SFT DATA CONTRACT。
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
IMG_DIR = "/mnt/nas1/disk06/bowenguo/datasets/VQA/OmniMedVQA/medvlm_extracted"
OUT_JSON = "/mnt/nas1/disk06/bowenguo/codes/medrl/data/medvlm_r1/train_mr600.json"
N = 600


def sanitize(n): return re.sub(r"[^A-Za-z0-9._-]+", "_", n).strip("_")


def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    z = zipfile.ZipFile(Z)
    base2path = {}
    for n in z.namelist():
        if n.startswith("OmniMedVQA/Images/") and not n.endswith("/"):
            base2path.setdefault(os.path.basename(n).lower(), n)

    ds = load_dataset("FreedomIntelligence/Medical_Multimodal_Evaluation_Data", split="test")
    mr = ds.filter(lambda x: x["subset"] == "MR (Mag-netic Resonance Imaging)").select(range(N))

    out, miss, extracted = [], 0, 0
    for ex in mr:
        opts = list(ex["options"]); ans = ex["answer"]
        if ans not in opts:
            miss += 1; continue
        letter = LETTERS[opts.index(ans)]
        problem = ex["question"] + "\n" + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
        bn = os.path.basename(ex["image"][0]).lower()
        zp = base2path.get(bn)
        if zp is None:
            miss += 1; continue
        fname = sanitize(os.path.basename(zp))
        dst = os.path.join(IMG_DIR, fname)
        if not os.path.exists(dst):
            with open(dst, "wb") as f:
                f.write(z.read(zp))
            extracted += 1
        out.append({
            "image": fname,
            "conversations": [
                {"from": "human", "value": "<image>" + QUESTION_TEMPLATE.format(Question=problem)},
                {"from": "gpt", "value": letter},
            ],
        })

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(out, open(OUT_JSON, "w"), ensure_ascii=False, indent=1)
    print(f"train_mr600: {len(out)} MR items (skipped {miss}, newly-extracted {extracted} imgs) -> {OUT_JSON}")
    print("sample:", out[0]["image"], "| gpt:", out[0]["conversations"][1]["value"])


if __name__ == "__main__":
    main()
