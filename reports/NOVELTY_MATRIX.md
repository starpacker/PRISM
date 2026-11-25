# M0 新颖性核对范围

此表基于 RESEARCH_PLAN.md §15 的相关工作描述。列值为规划阶段核对结果，问号表示需读原文或实现审计。

| 方法 | 目标算子进入映射选择 | 物理空间映射 | 有限历史联合选择 | 可独立 rollout | 成本条件化 |
| --- | --- | --- | --- | --- | --- |
| Goal-oriented model reduction | 目标输出 | 线性投影 | 未确认 | 依具体模型 | 固定维度 |
| CG autoencoder | 重建目标 | 学习离散映射 | 未确认 | 有效力场 | 固定维度 |
| VAMP-CG | 慢模态目标 | 最优分区候选 | 滞后作为评分尺度 | 需转移模型 | 固定 K |
| SPIB | 延迟状态预测 | latent 反应坐标 | 预测延迟 | 状态动力学或适配 | 固定 latent |
| ASCG | 力和活跃子空间 | 线性投影 | 未确认 | 有效方程 | 固定维度 |
| Many-body non-Markovian CG | 物理一致性目标 | 给定映射 | 显式记忆 | 有效随机动力学 | 未确认 |
| MDGen / BioEmu2 / ConfRover | 原生生成协议 | 发布表示 | 原生上下文或滞后 | 可按原生协议生成 | 不同协议待实测 |
| PRISM | 结构化科学查询 | 硬局部分区 | 硬预算下候选选择 | 测试从共同已知初态开始 | 标量历史缓存上限 |

待验证的重叠包括 observable-oriented reduction、预测状态表示以及 joint sensor selection 和 delay embedding。首次性结论待完成系统检索。
