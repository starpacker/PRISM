# PRISM 项目状态

M0–M3 第一阶段先导及证据核验完成。当前结论为 **NO-GO 提交普适联合优势主张，GO 继续受控机制与 ATLAS 局部距离的预注册诊断**。详见 [综合研究报告](reports/M0_M3_SYNTHESIS.md)。

| 阶段 | 实测证据 |
| --- | --- |
| [M0](reports/M0_report.md) | 96 条真实 replica 抽样，6,787 个系统的序列分组，Q1–Q3 注册表，8 系统 E0，外部模型短例 |
| [M1](reports/M1_report.md) | 30,240 条解析候选风险、Monte Carlo、两类非线性独立 rollout、原生 SPIB 机制 smoke |
| [M2](reports/M2_report.md) | 12 个 ATLAS 蛋白、408 个候选配置、独立 replica 路径与交叉评测，VAMP-CG、SPIB、全原子及参考波动控制 |
| [M3](reports/M3_report.md) | 共享随机动力学和预算选择器，四个冻结测试蛋白、1,440 行对照，observed-history 与 cold-start 部署 |

技术运行与论文级证据边界见 [baseline 状态](reports/BASELINE_STATUS.md) 和 [流量记录](reports/DOWNLOAD_MANIFEST.md)。全量实验、原生 VAMP-CG 示例、外部 Cα 匹配比较及 mdCATH 跨域泛化保留在后续范围。作者 VAMP-CG 代码归档未确认下载大小，目前对应示例为 BLOCKED。

## 第二阶段诊断

已完成端点保真、顺序扰动、空间上下文、指数递推状态和质量二阶矩的实测消融。新 ATLAS 队列为 24 个开发、8 个验证、8 个未打开的测试序列组。5 ns Q2 指数记忆的持续状态为 8 帧池化的四分之一，在新验证组与池化误差接近。1 ns Q2 单距离基线更强。Q1 动态内部矩精确补齐真实读出，长期生成收益仍未建立。以额外几何分支提高 Q2 预测的当前方案在开发时间块外未通过。

当前推进路线和实测区间见 [第二阶段报告](reports/PHASE2_TASK_SUFFICIENCY.md)。下一阶段以共同的生成动力学比较可精确读出的物理核心、有限记忆与强通用基线，先在验证集冻结协议，再打开最终测试组。

## 第三阶段诊断

在本地参考数据上审计了 [CypA 侧链门控和 AdK 裂隙开合](reports/PHASE3_TASK_GATE.md)。CypA 原生 10 ps 采样下的 5 ns 分支有 9/32 个命中。真实投影上即使保留 Phe113 的独立残基质心，仍只能检出其中 1–2 个。AdK 的单条长轨迹支持连续孔径开发。两类参考均暂不具备正式首达事件所需的独立性和事件覆盖。

[训练和选择器诊断](reports/PHASE3_BOTTLENECK.md) 在同一组八个验证蛋白上完成训练系统数、等变容量、相对排序及四步自回归训练比较。四步训练降低了 5 ns rollout 误差。R1 校准搜索显示同一候选库仍有选择空间，同时这个对照消费额外目标系统数据。结果属于验证组探索，八个最终测试蛋白保持封存。
