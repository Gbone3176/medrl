# 实验管理状态 (EXPERIMENTS)

> 基座:Qwen2-VL-2B-Instruct｜任务:复现 MedVLM-R1 (GRPO 医学 VLM 推理 RL)｜测试集:论文原始 900 题 OOD (`data/medvlm_r1/test_ood900.json`)

## 登记表

> 时间列约定:`开始时间`=任务实际启动时刻;`预计结束时间`=启动时据 it/s×总步数(或题数)估算的完成时刻(训练/长 test 才需要,完成后可留原估算或标"已完成");格式 `MM-DD HH:MM`。类型:训练=training,held-out 最终测试=test(**不与 eval/valid 混用**)。

| id | EXP_ID | 类型 | 开始时间 | 预计结束时间 | 目的 | 关键配置 | 状态 | 头条结果 (900 OOD 总体) |
|---|---|---|---|---|---|---|---|---|
| 1 | `_reference/base_px200704` | test | 07-02 | 已完成 | 基线 | base 模型, px200704 | ✅ | 53.9% |
| 2 | `_reference/base_px401408` | test | 07-02 | 已完成 | 匹配基线 | base 模型, px401408 | ✅ | 56.2% |
| 3 | `grpo_frozenllm-mr1600` | training | 07-02 | 已完成 | 首轮复现 | 1600MR, zero2, px200704, **freeze_llm**, 1ep | ✅ | 60.8%(实为 +1.8,分辨率占了 +2) |
| 4 | `grpo_frozenllm-mr500-strict` | training | 07-02 | 已完成 | 严格对齐论文超参 | 500MR, zero3, px401408, **freeze_llm**, 2ep | ✅ | 58.0% |
| 5 | `_reference/official-medvlm-r1` | test | 07-03 | 已完成 | 官方权重诊断 | 官方 checkpoint, px401408 | ✅ | **80.3%**（≥论文78.22%）|
| 6 | `grpo_llm-lora_g6_20260704` | training | 07-04 17:08 | — | 跑通验证(事后判定超参偏离作者) | **LLM-LoRA(r64)**, 500MR, G=6, zero2, px200704, 1ep, seed42, farm04:GPU0 | ⏹️ 已停(step~450,偏离作弃) | — |
| 7 | `grpo_fullparam_faithful_20260704` | training | 07-04 21:26 | 07-05 04:55(实际) | **忠实复现**(完全对齐作者 train_script.sh) | **全参**, zero3, **G=4**, 500MR, **px401408**, **2ep**, save50, lr1e-6, **beta0.04**, flash2, seed42, farm04:**GPU0+2** | ✅ 完成 | **76.33%**(MR90/CT68.9/XRAY70.2) |
| 7t | `..._faithful` / test ck1000 | test | 07-05 08:06 | 已完成(~48min) | 忠实模型最终 test(用训练同款 system prompt) | ck1000, 900-OOD 全量, **px401408 + use_medvlm_system_prompt**, farm01:GPU0 | ✅ 完成 | **76.33%**(抽取失败0%);⚠️首测40%为缺system-prompt的流水线bug已修 |
| 8 | `_reference/base_px401408_sysprompt_20260705` | test | 07-05 09:04 | 已完成(~50min) | base 公平重基线(同 id=7 的 prompt) | base 模型, 900-OOD, px401408, **use_medvlm_system_prompt**, farm01:GPU0 | ✅ 完成 | **38.00%**(MR38/CT40/XRAY35);system prompt 反拖累 base(无它=56.2%) |
| 9 | `9_sft_fullparam_20260705` | training | 07-05 14:12 | 07-05 14:44(实际) | **SFT baseline 复现**(论文'SFT memorizes') | **全参 SFT**, 答案-only NLL, 500MR, zero3, **lr2e-5**, **3ep**, px401408, MEDVLM-sysprompt, seed42, farm01:**GPU0+1** | ✅ 完成(189步/~32min, 训练loss≈0) | **76.56%**(MR98.3/CT72.9/XRAY57.0) |
| 9t | `9_sft` / test ck189 | test | 07-05 14:52 | 已完成(~48min) | SFT 最终 test(同 GRPO prompt/px) | ck189, 900-OOD, px401408, MEDVLM-sysprompt, farm01:GPU0 | ✅ 完成 | **76.56%**;⚠️**未重现论文 OOD 崩塌**(SFT≈GRPO,详见结论6) |
| 10 | `10_grpo_fullparam_mr600_nosys_20260706` | training | 07-06 14:08 | 07-06 ~22:00 | GRPO 变体:**600MRI + 训练不用sysprompt**(贴论文正文600) | 全参, zero3, G4, **600MR**, px401408, **no-sysprompt**, 2ep, beta0.04, seed42, farm04:**GPU1+3** | 🔄 训练中 | — |
| 11 | `11_sft_fullparam_mr600_nosys_20260706` | training | 07-06 14:09 | 07-06 ~14:40 | SFT 变体:**600MRI + 训练不用sysprompt** | 全参SFT, 答案-only, zero3, **600MR**, px401408, **no-sysprompt**, lr2e-5, 3ep, seed42, farm04:**GPU2+4** | 🔄 训练中 | — |

## 关键结论(更新至 07-05)
1. **评测流程正确**:官方权重在我们流程上跑出 **80.3% ≥ 论文 78.22%** → 评测无误。
2. **忠实复现达标**:完全对齐作者 `train_script.sh`(全参 / zero3 / G4 / px401408 / 2ep / beta0.04)后,id=7 **76.33%**,距论文 78.22% 仅 ~1.9%、逼近官方 80.3%。MR(训练模态)90%,CT/XRAY(OOD)69–70%。
3. **根因回顾 = 冻结 LLM**:早期 freeze_llm 两次仅 58%;解冻(全参)才是复现关键。
4. **test 必须与训练 prompt 一致**:id=7 首测 40%(<base)是 `test_medvlm.py` **缺 system prompt** 的流水线 bug;补上训练同款 `MEDVLM_R1_SYSTEM_MESSAGE`(`--use_medvlm_system_prompt True`)后 40%→76.33%,抽取失败 41%→0%。→ 分辨率、prompt/system message 等**凡影响输入分布者,test 一律锁死同训练**。
5. **训练净增益(固定 prompt)= +38.3**:同带 system prompt 下 base **38.00%** → 训练后 **76.33%**(id=8 vs id=7)。有趣:system prompt **拖累 base**(无它 56.2% > 有它 38%)但**成就训练模型**(它被特化到该 prompt);故各模型有各自最佳 prompt,衡量训练效果须固定 prompt。
6. **⚠️ SFT 未重现论文"OOD 崩塌"(重要偏差)**:id=9 SFT(answer-only,只吐裸字母)= **76.56%(MR98.3/CT72.9/XRAY57.0)**,与我们 GRPO(id=7,76.33%)几乎持平,**OOD 没崩**。而论文 SFT 是 MRI94/CT54/**XRAY34(低于 base)**——"SFT 记忆、RL 泛化"在我们复现里**不成立**。可能原因:①训练数据不同(我们 500 OmniMedVQA MR vs 论文 600 MRI,分布/难度不同)②answer-only(1 token)SFT 太"轻",几乎不扰动视觉特征 → 记住 MR 却不损 OOD ③论文 SFT 超参更激进(未公开)。**待查:换更接近论文的数据/更强过拟合设置再验**。

## 下一步
- **beta 敏感性**(可选):beta=0.04 为重建的作者当期默认;若想更接近官方 80.3%,补跑 beta=0.0 对照。
- **数据对齐**(可选):当前 500 MR vs 论文 600 MRI。
- **(可选)学习曲线**:test ck550~950 找最优 step。
- 复现达标 → 转入 `IDEAS.md` 创新方向。
