# 260707
## 7-8-9-10-11_对比baseline和四组后训练实验

### 实验汇总表格

测试集均为项目登记的标准 held-out `ood-900`。本表只汇总已有机器结果,未新增评测。

字段说明:
- `Extract Fail`: 评测脚本未能从模型输出中抽取出合法选项答案(A/B/C/D)的样本数。通常这类样本无法判定为正确答案,会拉低准确率。
- `Micro Acc`: 全部样本合并后的准确率,计算方式为 `correct / total`。
- `Macro Acc`: 三个模态准确率的宏平均,计算方式为 `(MR Acc + CT Acc + XRAY Acc) / 3`,用于观察跨模态整体均衡表现。本次标准测试集 MR/CT/XRAY 各 300 题,因此 `Macro Acc` 应与 `Micro Acc` 一致;表中分模态数值按明细 JSON 的 `question.subset` 重新统计。

| id | 实验 | 方法/关键设置 | step | use_medvlm_system_prompt | Micro Acc | Macro Acc | Correct/Total | Extract Fail | MR Acc | CT Acc | XRAY Acc | 结果来源 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 8 | `_reference/8_base_px401408_sysprompt_20260705` | Base Qwen2-VL-2B-Instruct, px 3136/401408, sysprompt baseline | - | True | 38.00 | 38.00 | 342/900 | 10 | 38.33 | 40.00 | 35.67 | `test/ood900.json` |
| 7 | `7_grpo_fullparam_faithful_20260704` | GRPO full-param faithful, 500MR, G=4, beta=0.04, 2ep | 1000 | True | 76.33 | 76.33 | 687/900 | 0 | 90.00 | 68.67 | 70.33 | `test/ood900_step1000.json` |
| 9 | `9_sft_fullparam_20260705` | SFT full-param, answer-only, 500MR, 3ep | 189 | True | 76.56 | 76.56 | 689/900 | 0 | 98.33 | 74.00 | 57.33 | `test/ood900_step189.json` |
| 10 | `10_grpo_fullparam_mr600_nosys_20260706` | GRPO full-param, 600MR, no-sysprompt, G=4, beta=0.04, 2ep | 1200 | False | 78.00 | 78.00 | 702/900 | 0 | 96.67 | 69.33 | 68.00 | `test/ood-900.jsonl` |
| 11 | `11_sft_fullparam_mr600_nosys_20260706` | SFT full-param, answer-only, 600MR, no-sysprompt, 3ep | 225 | False | 76.56 | 76.56 | 689/900 | 0 | 98.33 | 80.67 | 50.67 | `test/ood-900.jsonl` |

### 针对表格的数据进行对比并得出结论

1. 以 id8 sysprompt baseline 为参照,四个训练后实验总体准确率都有大幅提升:id7 +38.33 点,id9 +38.56 点,id10 +40.00 点,id11 +38.56 点。其中 id10 的 Micro/Macro Acc 最高,达到 78.00%(702/900)。

2. id7 与 id9 是同一 sysprompt 评测口径,可直接横向比较。二者 Micro/Macro Acc 基本持平:GRPO id7 为 76.33%,SFT id9 为 76.56%。分模态上,SFT id9 的 MR/CT 更高(MR 98.33 vs 90.00,CT 74.00 vs 68.67),但 XRAY 明显低于 GRPO id7(57.33 vs 70.33)。

3. id10 与 id11 是 no-sysprompt 评测口径,可直接横向比较。GRPO id10 Micro/Macro Acc 高于 SFT id11:78.00% vs 76.56%,领先 1.44 点。分模态上,SFT id11 在 MR/CT 更高(MR 98.33,CT 80.67),但 XRAY 明显低(50.67);GRPO id10 的 XRAY 更好(68.00),因此整体更均衡。

4. 从跨模态泛化看,XRAY 是区分 GRPO/SFT 的关键项。两组 SFT(id9/id11)都表现为 MR 很高但 XRAY 下降明显;两组 GRPO(id7/id10)的 XRAY 保持在 68-70 左右,更接近 OOD 泛化目标。

5. id8 baseline 有 10 个 extract_fail,四个训练后实验 extract_fail 均为 0,说明训练后模型输出格式更稳定。但需要注意:id8/id7/id9 使用 sysprompt,而 id10/id11 使用 no-sysprompt;因此 id10/id11 与 id8 的提升可作参考,但严格 prompt 匹配对比应分别看 id7 vs id9、id10 vs id11。
