# 科研实验 Harness（项目基本约束）

> 骨架优先:先把"资产归属"和"实验单元"定死,让每次实验自包含、可复现、可追溯。细节规范随实践在文末逐步补充。

## 1. 数据与预训练权重
- **原始数据位置不变**:所有 Medical VQA 原始数据统一在 `/mnt/nas1/disk06/bowenguo/datasets/VQA/`(共享、只读,不得改动原文件)。
- **预训练权重**:统一经 `HF_HOME=/mnt/nas1/disk06/bowenguo/hf_cache` 获取/缓存,不按实验重复下载。
- **项目内只放数据 reform 文件**:训练/评测过程中用于**组织原始数据**的 csv、json 等派生文件,统一存放在 `PROJ/data/`(不放原始图像/权重)。
- **标准测试集登记**:固定的 held-out 测试集(如论文 900 题)在 `PROJ/data/` 下登记为**标准测试集**(固定的 reform 文件 + manifest),**所有实验测同一套**,以保证结果横向可比。

## 2. 目录布局（canonical layout）
```
共享只读区:
  /mnt/nas1/disk06/bowenguo/datasets/VQA/     # 原始 Medical VQA 数据
  /mnt/nas1/disk06/bowenguo/hf_cache/         # 预训练权重 (HF_HOME)

PROJ = /mnt/nas1/disk06/bowenguo/codes/medrl
  ├── Qwen-VL-Series-Finetune/   # 代码:训练/评测框架
  ├── MedVLM-R1/                 # 代码:论文原始实现(参考/地面真值)
  ├── data/                      # 仅数据 reform 文件(csv/json + manifest;含标准测试集)
  └── experiment/
      ├── <BASE_MODEL_NAME>/     # 按基座模型分组
      │   ├── <EXP_ID>/          # 训练实验(自包含,见 §3)
      │   └── _reference/<REF_ID>/   # 无训练的测试(base 基线 / 官方权重 / 外部模型)
      ├── EXPERIMENTS.md         # 实验管理/进度状态
      └── IDEAS.md               # 创新点设计
```

## 3. 实验单元（训练与测试同址,自包含）
一次实验的全部产物落在 `PROJ/experiment/<BASE_MODEL_NAME>/<EXP_ID>/`:
- **BASE_MODEL_NAME**:基座模型名,例 `Qwen2-VL-2B-Instruct`。
- **EXP_ID 命名** = `<方法>_<关键配置>_<日期>`,例:`grpo_llm-lora_20260703`。
- **REF_ID 命名**(`_reference/` 内无训练的纯测试)= `<模型来源>_<关键配置>_<日期>`,例:`base_qwen2vl2b_20260703`、`official-medvlm-r1_20260703`。

**目录内容:**
- `args_snapshot.json` — **启动训练所用的完整参数/配置快照**(含数据来源、基座、代码 commit、**随机种子**)。
- **训练记录 log 文件** — 记录整个训练过程的 **loss、metrics** 等关键信息,以 **log 文件**形式保存(便于配合 logger module 使用)。
- `checkpoints/<state>/` — 检查点权重:**每个状态单独一个文件夹**(如 `step-0500/`、`step-1000/`、`final/`)。**保存检查点时必须包含优化器(optimizer)与调度器(scheduler)状态**,以支持断点续训。
- `test/<test-set>.jsonl` — **测试集结果**,统一 JSONL;**同一测试集下一次训练所有 step/checkpoint 的结果汇总到同一个 jsonl**(每行一条、标注 step),不为每个 step 新建文件夹。用 `test/`(非 `eval/`)以区别于训练期验证。
- **无训练的纯测试**(base 基线、官方权重、外部模型)放 `<BASE_MODEL_NAME>/_reference/<REF_ID>/test/<test-set>.jsonl`,便于与训练实验横向对比。

**可复现:** 每个实验必须**固定并在 `args_snapshot.json` 记录随机种子(seed)**;对照实验只在同一测试配置下比较。

**框架适配约定(重要):**
> 现在及后续使用的框架可能自带训练状态的保存逻辑。**首次使用一个新框架/codebase 前,在训练开始之前**必须:
> 1. **确认该 codebase 会自动记录哪些训练状态数据,并确认其输出文件结构。**
> 2. 若其输出已包含上述各项(参数快照 / 训练 log / 含优化器·调度器的检查点 / 测试结果)→ **沿用其保存逻辑**,但按需**修改输出路径设置以符合本 Harness**。
> 3. 若缺少其中某项 → **手动修改脚本补齐**。

## 4. 运行环境与实验记录
- 所有实验**统一使用 `medrl` conda 环境**;**只维护这一个环境**。
- **禁止自行创建/使用 venv**;观测/辅助工具亦不得以 venv 形式引入。确有必要新增环境时,**先向用户申请**,并以**新建独立 conda 环境**的方式隔离(不污染 medrl)。
- **实验数据在线记录统一用 `swanlab`**(经 `SwanLabCallback` / `report_to` 接入训练);loss/metrics 除写本地 log 文件外,同步上报 swanlab 在线看板。首次使用需 `swanlab login`。

## 5. 实验管理(飞轮)
`PROJ/experiment/` 下维护两份 md,持续迭代:
- `EXPERIMENTS.md` — **实验管理状态**:登记每次 run(EXP_ID、日期、目的、关键配置、状态、头条结果),追踪进度。
- `IDEAS.md` — **创新点设计**:记录待验证想法、假设、方案与优先级。

## 6. 统一路径变量(脚本接口)
所有实验脚本通过环境变量消费路径,避免硬编码:
```
PROJ=/mnt/nas1/disk06/bowenguo/codes/medrl
DATASETS=/mnt/nas1/disk06/bowenguo/datasets/VQA     # 原始数据(只读)
HF_HOME=/mnt/nas1/disk06/bowenguo/hf_cache           # 预训练权重
DATA_DIR=$PROJ/data                                  # 数据 reform 文件(含标准测试集)
EXP_DIR=$PROJ/experiment/<BASE_MODEL_NAME>/<EXP_ID>  # 当前实验(输出全落此)
```

---

## 附:细则(随实践迭代补充)
> 具体避坑手法、超参判读、监控技巧等,遇到并解决后再逐条沉淀,保持骨架清爽。
