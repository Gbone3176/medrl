import json, os, re, collections

PROJ = "/mnt/nas1/disk06/bowenguo/codes/medrl"
BASE = "Qwen2-VL-2B-Instruct"
E = f"{PROJ}/experiment/{BASE}"
DF = f"{PROJ}/data_full"

# src json -> (dest test dir, step, model, pixels)
JOBS = [
    (f"{DF}/eval_trained_ood900.json",     f"{E}/grpo_frozenllm-mr1600_20260702/test",        "1600", "ours-mr1600",  200704),
    (f"{DF}/eval_strict_ood900.json",      f"{E}/grpo_frozenllm-mr500-strict_20260702/test",  "1000", "ours-mr500",   401408),
    (f"{DF}/eval_base_ood900.json",        f"{E}/_reference/base_px200704_20260702/test",     None,   "base",         200704),
    (f"{DF}/eval_base401408_ood900.json",  f"{E}/_reference/base_px401408_20260702/test",     None,   "base",         401408),
    (f"{DF}/eval_official_ood900.json",    f"{E}/_reference/official-medvlm-r1_px401408_20260703/test", None, "official-medvlm-r1", 401408),
]
SUB = {"MR (Mag-netic Resonance Imaging)": "MR", "CT(Computed Tomography)": "CT", "X-Ray": "XRAY"}

def summarize(fp, step, model, px):
    d = json.load(open(fp))
    r = d["results"]
    acc = collections.defaultdict(lambda: [0, 0]); fmt = collections.defaultdict(lambda: [0, 0])
    for x in r:
        s = SUB.get(x["question"]["subset"], x["question"]["subset"])
        acc[s][0] += int(x["correct"]); acc[s][1] += 1
        ok = bool(re.search(r"<think>.*?</think>\s*<answer>.*?</answer>", x["model_output"], re.DOTALL))
        fmt[s][0] += int(ok); fmt[s][1] += 1
    per = {s: {"acc": round(acc[s][0]/acc[s][1]*100, 2), "format": round(fmt[s][0]/fmt[s][1]*100, 2), "n": acc[s][1]} for s in acc}
    return {"test_set": "ood-900", "step": step, "model": model, "image_max_pixels": px,
            "overall_acc": round(d["accuracy"], 2), "n": d["total"], "per_modality": per, "source": os.path.basename(fp)}

for fp, dest, step, model, px in JOBS:
    if not os.path.exists(fp):
        print("MISS", fp); continue
    os.makedirs(dest, exist_ok=True)
    line = summarize(fp, step, model, px)
    with open(os.path.join(dest, "ood-900.jsonl"), "a") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    # 详情原样移入(保留逐样本结果)
    os.rename(fp, os.path.join(dest, "ood-900_details.json"))
    print(f"{model:20} step={str(step):5} overall={line['overall_acc']}% -> {dest}/ood-900.jsonl")
