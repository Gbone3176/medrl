import zipfile, json, os, re
from datasets import load_dataset

def norm(s): return re.sub(r"\s+", " ", str(s)).strip().casefold()

z = zipfile.ZipFile("/mnt/nas1/disk06/bowenguo/datasets/VQA/OmniMedVQA/GMAI___OmniMedVQA/raw/OmniMedVQA.zip")
qa_files = [n for n in z.namelist() if n.startswith("OmniMedVQA/QA_information/") and n.endswith(".json")]
local = {}          # (basename, question) -> (answer, frozenset(options))
local_bn = set()
for n in qa_files:
    try:
        d = json.loads(z.read(n))
    except Exception:
        continue
    for x in d:
        bn = os.path.basename(x["image_path"]).lower(); local_bn.add(bn)
        opts = frozenset(norm(x[k]) for k in ("option_A", "option_B", "option_C", "option_D") if x.get(k))
        local[(bn, norm(x["question"]))] = (norm(x["gt_answer"]), opts)
print("本地 QA 条目:", len(local), "| 本地唯一图名:", len(local_bn))

ds = load_dataset("FreedomIntelligence/Medical_Multimodal_Evaluation_Data", split="test")
mr = ds.filter(lambda x: x["subset"] == "MR (Mag-netic Resonance Imaging)")

def check(items, label):
    exact = img = 0; miss = []
    for ex in items:
        bn = os.path.basename(ex["image"][0]).lower()
        if bn in local_bn: img += 1
        key = (bn, norm(ex["question"]))
        if key in local:
            ans, opts = local[key]
            if ans == norm(ex["answer"]) and frozenset(norm(o) for o in ex["options"]) == opts:
                exact += 1
            else:
                miss.append(("content-diff", bn))
        else:
            miss.append(("no-qa-match", bn))
    print(f"{label}: 图名命中 {img}/{len(items)} | (图名+问题+选项+答案)完全一致 {exact}/{len(items)}")
    if miss[:3]:
        print("   未完全匹配样例:", miss[:3])

check(mr.select(range(500)), "训练500 MR")
check(mr, "全部 4040 MR")
