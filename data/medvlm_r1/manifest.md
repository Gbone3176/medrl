# data/medvlm_r1 — 数据 reform 清单

本目录仅存**组织原始数据的 reform 文件**(json),图像字节在共享区 `datasets/VQA/OmniMedVQA/medvlm_extracted/`(按 basename 从 OmniMedVQA.zip 抽取)。

| 文件 | 内容 | 来源与过滤 |
|---|---|---|
| `test_ood900.json` | **标准测试集**(900:300 MR/CT/XRAY) | 论文原始 `MedVLM-R1/MRI_CT_XRAY_300each_dataset.json`,图像按 basename 映射自 OmniMedVQA |
| `train_mr1600.json` | 1600 MR 训练(GRPO 格式) | 本地 OmniMedVQA/RadImageNet MR "Disease Diagnosis",已排除 900 测试图像 |
| `train_mr500_strict.json` | 500 MR 训练(严格对齐论文) | HF `Medical_Multimodal_Evaluation_Data` → filter MR → `select(range(500))`;图像取自本地 OmniMedVQA |

## 溯源与泄漏检查(已核验)
- HF `Medical_Multimodal_Evaluation_Data` 的 QA 是本地 OmniMedVQA QA 的**完全子集**(500/500、4040/4040 内容逐字一致)。
- 图像字节与 OmniMedVQA.zip **MD5 一致**;HF 仅提供 QA 文本+文件名,图像全来自本地。
- **训练/测试泄漏**:`train_mr1600` 与 900 测试图像重叠 = 0;`train_mr500_strict` 与 900 测试重叠 = 0。

## 格式
- 训练 json(GRPO DATA CONTRACT):`{image: <basename>, conversations:[{from:human, value:"<image>\n<模板+题干+选项>"}, {from:gpt, value:"<正确字母>"}]}`
- 测试 json(900-schema):`{question, options[], problem, solution(字母), image[<basename>], subset}`
- 统一 `image_folder / base_path = datasets/VQA/OmniMedVQA/medvlm_extracted`
