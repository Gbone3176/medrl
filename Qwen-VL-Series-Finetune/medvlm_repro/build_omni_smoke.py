#!/usr/bin/env python3
"""Build a small REAL-data smoke slice from OmniMedVQA.zip.

Produces JSON in the MedVLM-R1 900-item schema (question/options/problem/
solution/image/subset), which is directly consumable by:
  - medvlm_repro/test_medvlm.py            (held-out test)
  - medvlm_repro/convert_huatuo_to_grpo.py (-> GRPO training JSON)

Images referenced by the selected QA items are extracted (selectively) from
the zip into <out>/images with sanitized flat filenames.
"""
from __future__ import annotations
import argparse, json, re, zipfile, random
from pathlib import Path

LETTERS = "ABCDEFGHIJ"
# Preferred sources: disease-diagnosis-heavy CT and X-Ray subsets of OmniMedVQA.
CT_SOURCES = ["SARS-CoV-2 CT-scan", "Covid CT", "Chest CT Scan"]
XRAY_SOURCES = ["Chest X-Ray PA", "CoronaHack", "Pulmonary Chest Shenzhen", "Covid19 heywhale"]
QA_PREFIX = "OmniMedVQA/QA_information/Open-access/"


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def options_of(x: dict) -> list[str]:
    opts = []
    for L in LETTERS:
        v = x.get(f"option_{L}")
        if v is not None and str(v).strip():
            opts.append(str(v).strip())
    return opts


def to_schema_item(x: dict) -> dict | None:
    q = str(x.get("question", "")).strip()
    opts = options_of(x)
    gt = str(x.get("gt_answer", "")).strip()
    if not q or len(opts) < 2 or not gt:
        return None
    # map gt_answer text -> letter
    letter = None
    for i, o in enumerate(opts):
        if o.casefold() == gt.casefold():
            letter = LETTERS[i]
            break
    if letter is None:
        return None
    problem = q + "\n" + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
    modality = x.get("modality") or x.get("modality_type") or ""
    return {
        "question": q,
        "options": opts,
        "problem": problem,
        "solution": letter,
        "subset": modality,
        "dataset": "OmniMedVQA",
        "_zip_image": "OmniMedVQA/" + x["image_path"],  # internal, stripped later
    }


def collect(z: zipfile.ZipFile, sources: list[str], n: int, rng: random.Random) -> list[dict]:
    picked = []
    for src in sources:
        name = QA_PREFIX + src + ".json"
        if name not in z.namelist():
            continue
        data = json.loads(z.read(name))
        rng.shuffle(data)
        # prefer Disease Diagnosis / Anatomy, fallback to anything
        ranked = sorted(data, key=lambda x: 0 if x.get("question_type") in
                        ("Disease Diagnosis", "Anatomy Identification", "Lesion Grading") else 1)
        for x in ranked:
            item = to_schema_item(x)
            if item:
                picked.append(item)
            if len(picked) >= n:
                return picked
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="/mnt/nas1/disk06/bowenguo/datasets/VQA/OmniMedVQA/GMAI___OmniMedVQA/raw/OmniMedVQA.zip")
    ap.add_argument("--out", default="/mnt/nas1/disk06/bowenguo/codes/medrl/data_real_smoke")
    ap.add_argument("--n_ct", type=int, default=30)
    ap.add_argument("--n_xray", type=int, default=30)
    ap.add_argument("--n_eval", type=int, default=20, help="held-out items for eval")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    out = Path(args.out); img_dir = out / "images"; img_dir.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(args.zip)

    items = collect(z, CT_SOURCES, args.n_ct, rng) + collect(z, XRAY_SOURCES, args.n_xray, rng)
    rng.shuffle(items)
    print(f"collected {len(items)} items")

    # extract images, assign flat sanitized names
    final = []
    for i, it in enumerate(items):
        zpath = it.pop("_zip_image")
        try:
            data = z.read(zpath)
        except KeyError:
            print("  missing image in zip:", zpath); continue
        fname = f"{i:04d}_{sanitize(Path(zpath).name)}"
        (img_dir / fname).write_bytes(data)
        it["image"] = [fname]
        final.append(it)

    rng.shuffle(final)
    n_eval = min(args.n_eval, len(final) // 3)
    eval_items, train_items = final[:n_eval], final[n_eval:]

    (out / "omni_smoke_all.json").write_text(json.dumps(final, ensure_ascii=False, indent=1))
    (out / "omni_smoke_eval.json").write_text(json.dumps(eval_items, ensure_ascii=False, indent=1))
    (out / "omni_smoke_train_src.json").write_text(json.dumps(train_items, ensure_ascii=False, indent=1))

    from collections import Counter
    print("modality:", Counter(x["subset"] for x in final))
    print(f"images -> {img_dir}  ({len(final)} files)")
    print(f"train_src={len(train_items)}  eval={len(eval_items)}")
    print("files:", out / "omni_smoke_train_src.json", "|", out / "omni_smoke_eval.json")


if __name__ == "__main__":
    main()
