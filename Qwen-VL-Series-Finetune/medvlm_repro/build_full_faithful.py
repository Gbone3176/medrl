#!/usr/bin/env python3
"""Build the FAITHFUL MedVLM-R1 reproduction dataset from OmniMedVQA.zip.

- Train: ~1600 MR (RadImageNet) Disease-Diagnosis items, EXCLUDING any image used
  in the paper eval set (no train/test leakage).  -> GRPO DATA CONTRACT json.
- OOD eval: the paper's exact MRI_CT_XRAY_300each_dataset.json (900 items),
  images mapped from the zip by basename.        -> 900-schema json.
Images for both are extracted selectively from the zip into <out>/images.
"""
from __future__ import annotations
import argparse, json, os, re, zipfile, random

LETTERS = "ABCDEFGHIJ"
QUESTION_TEMPLATE = (
    "{Question}\n"
    "Your task:\n"
    "1. Think through the question step by step, enclose your reasoning process in <think>...</think> tags.\n"
    "2. Then provide the correct single-letter choice (A, B, C, D,...) inside <answer>...</answer> tags.\n"
    "3. No extra information or text outside of these tags."
)
Z = "/mnt/nas1/disk06/bowenguo/datasets/VQA/OmniMedVQA/GMAI___OmniMedVQA/raw/OmniMedVQA.zip"
EVAL_900 = "/mnt/nas1/disk06/bowenguo/codes/medrl/MedVLM-R1/MRI_CT_XRAY_300each_dataset.json"


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def options_of(x: dict) -> list[str]:
    opts = []
    for L in LETTERS:
        v = x.get(f"option_{L}")
        if v is not None and str(v).strip():
            opts.append(str(v).strip())
    return opts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/nas1/disk06/bowenguo/codes/medrl/data_full")
    ap.add_argument("--n_train", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    out = args.out
    img_dir = os.path.join(out, "images")
    os.makedirs(img_dir, exist_ok=True)
    z = zipfile.ZipFile(Z)

    # index: basename(lower) -> zip path (images only)
    base2path = {}
    for n in z.namelist():
        if n.startswith("OmniMedVQA/Images/") and not n.endswith("/"):
            base2path.setdefault(os.path.basename(n).lower(), n)

    extracted: dict[str, str] = {}  # zip_path -> local filename

    def extract(zip_path: str) -> str | None:
        if zip_path in extracted:
            return extracted[zip_path]
        try:
            data = z.read(zip_path)
        except KeyError:
            return None
        fname = sanitize(os.path.basename(zip_path))
        # avoid collision
        if fname in extracted.values():
            fname = f"{len(extracted):06d}_{fname}"
        with open(os.path.join(img_dir, fname), "wb") as f:
            f.write(data)
        extracted[zip_path] = fname
        return fname

    # ---- OOD eval: the paper 900-json ----
    eval_src = json.load(open(EVAL_900))
    eval_out = []
    eval_basenames = set()
    for x in eval_src:
        bn = os.path.basename(x["image"][0]).lower()
        eval_basenames.add(bn)
        zp = base2path.get(bn)
        if zp is None:
            continue
        fname = extract(zp)
        item = dict(x)
        item["image"] = [fname]
        eval_out.append(item)
    print(f"eval: {len(eval_out)}/{len(eval_src)} items (images extracted)")

    # ---- Train: 1600 MR disease-diagnosis from RadImageNet, no eval leakage ----
    rad = json.loads(z.read("OmniMedVQA/QA_information/Open-access/RadImageNet.json"))
    mr = [x for x in rad
          if ("MR" in (x.get("modality") or x.get("modality_type") or ""))
          and x.get("question_type") == "Disease Diagnosis"
          and os.path.basename(x["image_path"]).lower() not in eval_basenames]
    rng.shuffle(mr)
    print(f"MR disease-diagnosis pool (leak-free): {len(mr)}")

    train_out = []
    for x in mr:
        if len(train_out) >= args.n_train:
            break
        q = str(x.get("question", "")).strip()
        opts = options_of(x)
        gt = str(x.get("gt_answer", "")).strip()
        letter = next((LETTERS[i] for i, o in enumerate(opts) if o.casefold() == gt.casefold()), None)
        if not q or len(opts) < 2 or letter is None:
            continue
        zp = "OmniMedVQA/" + x["image_path"]
        fname = extract(zp)
        if fname is None:
            continue
        problem = q + "\n" + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
        train_out.append({
            "image": fname,
            "conversations": [
                {"from": "human", "value": f"<image>\n{QUESTION_TEMPLATE.format(Question=problem)}"},
                {"from": "gpt", "value": letter},
            ],
        })

    json.dump(train_out, open(os.path.join(out, "train_grpo_mr.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(eval_out, open(os.path.join(out, "eval_ood_900.json"), "w"), ensure_ascii=False, indent=1)

    import collections
    print(f"train: {len(train_out)} MR items -> train_grpo_mr.json")
    print("eval per-subset:", dict(collections.Counter(x["subset"] for x in eval_out)))
    print(f"total images extracted: {len(extracted)} -> {img_dir}")


if __name__ == "__main__":
    main()
