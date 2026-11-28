# ATLAS T04 状态依赖噪声消融

在 2 ns 初态、0.1 ns 采样、5 ns 自由 rollout 的冻结 T04 协议上，复用多步拟合的两标量流式推进器。固定目标映射、漂移、标准化和记忆衰减。比较原噪声、只重拟合一个常量尺度、再增加两个状态项的条件尺度。状态项取自当前标准化对数距离和它相对历史摘要的偏差。尺度乘数在 0.25 和 4 之间，推进中根据生成状态更新，持续状态仍为两个标量。[配置](../results/benchmark/contact_noise_atlas_v1.config.json) · [拟合参数](../results/benchmark/contact_noise_atlas_v1.fit.json)

两种尺度用相同的 **5,610 个训练起点**、固定正态随机流和自由路径边际 CRPS 拟合。训练窗从 22,440 个既有完整训练起点按预先设定的间隔抽取。主评分沿用原注册的硬首达事件 Brier。3,620 个开发风险窗全部配对，已恢复的原噪声模型和直接 HGB 的逐窗概率与原归档精确一致。直接 HGB 从合法的 21 帧目标历史输出事件概率。

| 开发轨道 | 原常量噪声 | 重拟合常量 | 状态依赖 | 21 帧 VAR | 直接 HGB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 未见蛋白 | 0.17998 | 0.17972 | 0.17903 | 0.17965 | 0.17155 |
| 独立 R2 | 0.17873 | 0.17870 | 0.17789 | 0.17566 | 0.16699 |

状态依赖相对重拟合常量的 Brier 差值分别为 **−0.00070 [−0.00305, 0.00146]** 和 **−0.00081 [−0.00334, 0.00160]**。两个区间按序列簇配对重采样。相对直接 HGB 的点估计分别高 **0.00748** 和 **0.01090**，区间均跨零。目前只观察到小幅点估计改善，保留原两标量模型作为后续漂移试验的参考。[统计](../results/benchmark/contact_noise_atlas_v1.summary.json) · [逐窗记录](../results/benchmark/contact_noise_atlas_v1.raw.json.gz)

本地实验用时 **57.27 s**，尺度拟合 **8.09 s**。原噪声和状态依赖的全窗 rollout 加读出分别用 **2.01 s**、**3.00 s**，轨迹读取、投影和直接预测推理另计。独立恢复 8 个真实前缀，生成后再打开参考未来，重放 **80 个事件概率**，最大差为零。两条轨道均为开发数据，确认集保持封存。[前缀重放](../results/benchmark/contact_noise_atlas_v1.replay.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.v2_benchmark_atlas_contact_noise --out results/benchmark/contact_noise_atlas_v1_repeat
```

## 等参数漂移消融

复用预定的 5,610 个训练起点、相同创新样本和七个训练预测步。固定两标量记忆和常量噪声，两个方法各拟合三个漂移修正系数。线性修正使用偏置、当前坐标和当前坐标减历史摘要。非线性修正在两个状态项上使用有界的 tanh，保留原线性漂移。线性对照在稳定域内拟合，部署使用融合后的线性核。两者共用原 3,620 个风险窗和首达 Brier。[冻结配置](../results/benchmark/contact_drift_atlas_v1.config.json) · [拟合参数](../results/benchmark/contact_drift_atlas_v1.fit.json)

| 开发轨道 | 冻结两标量 | 重拟合线性 | 有界非线性 | 21 帧 VAR | 直接 HGB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 未见蛋白 | 0.17998 | 0.17967 | 0.18077 | 0.17965 | 0.17155 |
| 独立 R2 | 0.17873 | 0.17885 | 0.17957 | 0.17566 | 0.16699 |

非线性减等参数线性对照的 Brier 差值分别为 **+0.00110 [0.00059, 0.00167]** 和 **+0.00072 [0.00005, 0.00140]**，均按序列簇配对。非线性训练 CRPS 为 0.0420504，线性为 0.0420780。当前两项开发结果支持以紧凑线性推进器作为候选变量筛选参照。[配对统计](../results/benchmark/contact_drift_atlas_v1.summary.json)

本地运行耗时 **54.96 s**，其中漂移拟合 **6.22 s**。线性和非线性全窗生成加读出为 **1.89 s、2.75 s**。原紧凑模型和直接 HGB 的全部匹配概率与旧归档相同。另从 8 个原始前缀重放了 **80 个概率输出**，生成完成后才读取对应的参考未来，最大差为零。[逐窗结果](../results/benchmark/contact_drift_atlas_v1.raw.json.gz) · [重放记录](../results/benchmark/contact_drift_atlas_v1.replay.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.v2_benchmark_atlas_contact_noise --drift --out results/benchmark/contact_drift_atlas_v1_repeat
```
