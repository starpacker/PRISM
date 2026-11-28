# 冻结 ATLAS Projector 的 R3 独立副本复验

> **物理量更正（2026-11-28）**　本报告保存更正前的实验。旧 T02 扭转角和由其训练的共享排序器已撤回用于论文比较。原子身份与冻结起点可追溯，更正后的物理角、同窗对照和共训模型见[物理扭转角核验](ATLAS_T02_PHYSICAL_V2.md)及[重训结果](ATLAS_PHYSICAL_TORSION_PROJECTOR_V2.md)。

## 协议与覆盖

模型、分数和优先比较在读取 R3 前锁定。主比较为 T04 学习排序减同类错配任务，复验 R2 中观察到的正确信息增益。使用原 30 个训练蛋白的独立 R3 文件，并保留训练 R1、开发 R2 和未见蛋白队列。R3 与已知历史测试簇的交集为空。沿用 0.1 ns 采样、2 ns 合法前缀、5 ns 预测和原 T04 风险集及驻留定义。

30 条 R3 通过覆盖核验。T02 有 **1,680 个窗**。T04 有 **1,323 个风险窗**，其中 664 个阳性窗、368 个按轨迹起点去重的正窗。形成和断裂均达到原覆盖门槛。评测恢复已用 R1 训练的 128 路径选择器、分算子推进器、目标历史 VAR 和直接 HGB，所有模型都保持冻结。每颗评分种子生成 32 条路径。[先行注册](../results/benchmark/projector_atlas_r3_v1.config.json) · [冻结覆盖](../results/benchmark/projector_atlas_r3_v1.coverage.json) · [评分配置](../results/benchmark/projector_atlas_r3_scored_v1.config.json)

## 同窗结果

| 任务 | 目标量流式 | 固定模板 | 学习排序 | 错配任务 | 21 帧目标 VAR | 直接 HGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T02 圆周能量 | 0.11502 | 0.11506 | 0.11505 | 0.11505 | 0.11322 | — |
| T04 Brier | 0.20506 | 0.20410 | 0.20395 | 0.20330 | 0.19664 | 0.17563 |

T04 学习排序减错配任务为 **+0.000653 [−0.000245, 0.001565]**。原 R2 的负差值未在第三副本复现。学习排序减固定模板为 **−0.000142 [−0.001581, 0.001314]**，减目标 VAR 为 **+0.007312 [−0.001617, 0.016763]**，减直接 HGB 为 **+0.028322 [0.012575, 0.042507]**。T02 学习排序减错配任务为 **+0.000005 [−0.000227, 0.000193]**。区间均按 30 个序列簇重采样。错配任务改变了 T02 的 348/1,680 个窗和 T04 的 309/1,323 个窗的辅助原子支持。[序列簇统计](../results/benchmark/projector_atlas_r3_scored_v1.summary.json) · [逐窗评分](../results/benchmark/projector_atlas_r3_scored_v1.raw.json.gz)

在 T04 的附加诊断中，从各颗种子的 Brier 和二元标签反推出事件概率，然后对同窗三个概率先平均再评分。均值评分从 **0.20395 降到 0.20194**，相当于方差项 **0.00202**，与 HGB 的差仍为 **0.02631**。形成方向上，生成模型的平均事件概率 **0.53899**，实际发生率 **0.48952**。此诊断保持原主评分口径，用于安排固定映射的自由路径校准和首达评分训练。[逐窗种子评分及 HGB 概率](../results/benchmark/projector_atlas_r3_scored_v1.raw.json.gz)

全量评分和重放耗时 **61.94 s**。读盘计入各臂明细，全部候选的生成耗时 **20.99 s**，VAR 生成和评分 **12.15 s**，HGB 推理 **0.21 s**。从 8 个许可前缀独立恢复的 144 个分数都与归档匹配，最大差 **2.22×10⁻¹⁶**，零失败。R3 证据适用于已有训练蛋白的独立副本，未见蛋白结论仍按原轨道解释。[前缀重放](../results/benchmark/projector_atlas_r3_scored_v1.replay.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.v2_benchmark_atlas_r3_coverage --source results/benchmark/projector_atlas_utility_sampling_v1 --out results/benchmark/projector_atlas_r3_v1_repeat
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.v2_benchmark_atlas_r3_scores --registry results/benchmark/projector_atlas_r3_v1 --source results/benchmark/projector_atlas_utility_sampling_v1 --out results/benchmark/projector_atlas_r3_scored_v1_repeat
```
