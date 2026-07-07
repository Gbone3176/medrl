# 创新点设计 (IDEAS)

> 记录待验证的想法、假设、方案与优先级。当前阶段目标:先把 MedVLM-R1 复现做对(达到官方 ~80%),再在此基础上创新。

## 阶段 A:先复现对(P0,进行中)
- **假设**:上两次失败的唯一主因是 `freeze_llm=True`。改为让 LLM 可训即可逼近官方 80%。
- **方案 A1(当前选定)**:LLM 用 **LoRA** + 视觉塔/merger **全参**(省显存)。
  - 关键配置:`lora_enable=True, freeze_llm=True(=只训 LoRA), freeze_vision_tower=False, freeze_merger=False, vision_lora=False`;LoRA lr 需高于 1e-6(全参用的),视觉/merger 用较小 lr。
  - 待定:LoRA rank/alpha、learning_rate(LoRA)、vision_lr、merger_lr、num_generations(论文=6)。
  - 验收:900 OOD 总体较 base@401408(56.2%)显著提升,格式率趋近 100%,并向官方 80% 靠拢。
- **方案 A2(备选)**:全参微调(最忠实,但显存高;单卡需 zero3/offload)。

## 阶段 B:复现达标后的创新方向(P1,待展开)
- 占位:奖励设计 / 数据配比 / 跨模态泛化机制 / 推理长度控制 等,后续填充。

## 备忘
- 论文训练量参考:600 MRI、300 steps、batch 2、G=6(见严格 run 的 args_snapshot)。
- 官方权重路径:`hf_cache/hub/models--JZPeterPan--MedVLM-R1`(诊断地面真值)。
