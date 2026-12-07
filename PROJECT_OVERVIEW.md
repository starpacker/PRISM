# PRISM 研究总览

2026-12-06 · 证据快照 `bff8cb6`（基准研究线）与 `98629f0`（原子任务对齐线）

**2026-12-07 最终决策：SCIENTIFIC_NO_GO。活动 PRISM 研究冻结，等待 PI 复核，建议原地归档。** mdCATH 最终413K竞争事件试验覆盖充分，但总信息缺口未通过预注册门槛；不自动开展后续搜索、模型开发或模拟。全部代码、数据、检查点和正负证据保留。[最终科学可行性报告](reports/V5_FINAL_SCIENTIFIC_FEASIBILITY.md) · [项目状态](PROJECT_STATUS.md)。以下路线图与“继续”建议均为历史计划，不是当前授权。

## 终极目标

**建立一套能发现并检验蛋白质构象动力学机制的方法。** 给定一个新蛋白、一项明确的物理问题、预测时间尺度、计算预算和许可的初态观测，PRISM 要找出哪些具名物理坐标和多少历史接近任务所需的最小表示。随后只用这些状态生成独立、带物理时间的随机轨迹，由生成坐标和静态信息恢复任务路径分布。真正的科学产出是识别这些变量何时可跨蛋白复用、何时随任务、环境或转变阶段改变，并据此提出能经独立干预检验的预测。[原始研究计划](RESEARCH_PLAN.md) · [旗舰研究总纲](PRISM_Research_Masterplan_v4.0.md)

**当两条轨迹的目标读数及其近期历史相似时，是否存在一组可指认的分子坐标，能解释它们为什么走向不同的构象路径？** 在相同观测和资源预算下，若目标历史、随机同预算区域或固定通用表示已达到同等效果，应保留这个适用边界。若附加坐标确有预测价值，还需验证这种价值能否保留到自由 rollout，以及改变相应物理相互作用是否按预期改变路径、首达概率或速率。[假设与证伪标准](RESEARCH_PLAN.md#1-scientific-question-与研究假设) · [强对照及旗舰验收](PRISM_Research_Masterplan_v4.0.md#3-training-and-scientific-evaluation)

| 最终交付 | 内容 |
| --- | --- |
| 可复现的方法 | 可执行 TaskSpec → 具名物理映射与逐变量记忆 → 共享随机动力学 → 由生成坐标计算观测量。提供预算、物理时钟、路径、配置、种子和成本记录。 |
| 可审计的证据 | 用解析与非线性系统检验信息保留和闭合，用 ATLAS、mdCATH 与有合格覆盖的 FastFolding 任务验证真实生成。用等信息、等成本对照呈现哪些任务需要空间变量、历史或两者。 |
| 机制与前瞻检验 | 记录选中变量、布局交换与失效条件。以总纲规定的至少两个真实旗舰系统为目标，先冻结可区分的干预预测，再用独立 MD 验证。有合适合作与测量时推进实验验证。 |

## 已完成的进展

| 阶段 | 已验证 | 可以得出的结论 |
| --- | --- | --- |
| M0 数据与复现 | 核验 96 条 ATLAS/mdCATH 抽样副本与 6,787 个系统的联合序列/PDB 分组。完成 8 个 ATLAS 系统的 E0 与外部模型短例。 | 已有真实数据、冻结分组与可追溯先导记录。[M0](reports/M0_report.md) |
| M1 可控物理机制 | 30,240 条 Gaussian 候选风险，解析 oracle、Monte Carlo 和两类非线性独立生成。 | 在受控系统里，可观测隐藏状态与独立隐藏驱动呈现不同的历史补偿特性。该证据适用于对应机制。[M1](reports/M1_report.md) |
| M2 真实蛋白先导 | 12 个 ATLAS 蛋白、408 个配置，独立 replica 上的自由 rollout 与全原子副本差异参考。 | 局部距离出现有利信号，全局尺寸与接触结果不一致。外部模型覆盖与限制按各自协议记录。[M2](reports/M2_report.md) · [基线状态](reports/BASELINE_STATUS.md) |
| M3 自动选择与部署 | 共享随机推进与硬预算选择，四个先导留出蛋白、1,440 行对照，已测试观测历史与冷启动入口。 | 自动选择和预算约束得到核验，尚未在新蛋白上稳健超过强固定对照。[M3](reports/M3_report.md) · [M0–M3 综合判定](reports/M0_M3_SYNTHESIS.md) |

### 后续真实数据验证

| 研究线 | 结果与现状 |
| --- | --- |
| v2 可重放基准 | 三数据源已有开发协议。新 PDB、许可 XTC 前缀和任务 DSL 已通过两个新位点的端到端重放。FastFolding T01 在三个蛋白组上，冻结 ATLAS 模型 CRPS 为 0.11225 nm，强波动基线为 0.11351 nm。种子间方向有差异，属于跨源开发证据。[基准](reports/BENCHMARK_V1.md) · [CLI](reports/NEW_PDB_FORECAST_CLI_V1.md) · [跨源结果](reports/FASTFOLDING_NEURAL_DISTANCE_V1.md) |
| v3 布局与推进器 | 已看到任务切换改变硬选区。ATLAS T03 的 2,961 个开发窗中，初版共享推进器与匹配历史 AR/VAR 有 31/42 个实质布局排序反转。专项驻留核改善首达分数，但排序仍未过门槛。五类同预算辅助变量诊断均未通过各自登记的效应门槛。难任务台账目前无 `ADMIT`。[四布局交叉核分](reports/ATLAS_V3_T03_CRITICS_V1.md) · [驻留核](reports/ATLAS_V3_T03_ANGULAR_DWELL_V1.md) · [同预算审计](reports/ATLAS_V3_AUXILIARY_OPPORTUNITY_V2.md) · [准入台账](docs/superpowers/plans/2026-11-30-hard-task-admission.md) |
| 原子任务对齐支线 | 48 个未见 mdCATH 蛋白域上，10 项任务中有 0 项在校正后显著优于全部六个注册对照。后续固定支持改善了即时距离读出，十项开发任务的专项对照仍优于自由支持的耦合 GLE。独立副本与未见蛋白单列。[冻结评估](https://github.com/starpacker/PRISM/blob/98629f0b0cbcfc091b55a94e60ff0479b8df16dd/reports/ATOM_ALIGNMENT.md) · [关系动力学](https://github.com/starpacker/PRISM/blob/98629f0b0cbcfc091b55a94e60ff0479b8df16dd/reports/RELATIONAL_ROLLOUT.md) |
| v4 温度机制与外推 | 匹配全局天然接触率 Q 后，混合 α/β 域的螺旋与 β 链分配变化在温度梯队上复现为描述性信号。封存集一次性联合确认仍为 `NOT_CONFIRMED`，主温度步区间跨零，报告记录了分组键缺陷及修正。预测准入为 `REJECT`。Arrhenius 时间缩放在 450 K、320 K 外推中分别补足未缩放模型至目标温度重拟合差距的 55% 和 87%，两项按各自冻结规则均为 `NO_GO`。[封存确认](reports/V4_H4_THERMAL_REORGANIZATION_V1.md#8-封存测试集一次性确认按冻结规则-not_confirmed) · [预测准入](reports/V4_H4_PREDICTIVE_ADMISSION_V1.md) · [外推](reports/V4_H4_RATE_TRANSFER_V1.md) |
| v4 局部螺旋 | 在 mdCATH 413/450 K、1 ns 采样协议下，邻域或全局接触历史相对局部目标历史的增益约 0.7–0.8%，低于 5% 门槛。主要指标未建立邻域相对随机等规模区域的选择性。判定 `REJECT`。[局部螺旋结果](reports/V4_T03_LOCAL_HELIX_V1.md) |
| v5 FastFolding | 已归档 12 条来源轨迹、20,764,978 帧的 Cα 缓存审计，记录帧完整性和邻帧位移。折叠路径任务准入与相应自由 rollout 尚未运行。[缓存审计](results/v5/fastfolding_audit_v1.json) · [只读缓存脚本](scripts/v5_fastfolding_cache.py) |

**当前项目判定为 SCIENTIFIC_NO_GO，活动研究冻结待 PI 复核；受控机制与历史任务证据保留归档。** 目前最明确的限制是，目标历史在多项开发任务上已很强，辅助变量的增益常缺乏区域选择性，或在自由 rollout 中无法保留。M0–M3 先导留出、原子对齐评估、v4 温度的一次性封存核分和后续旗舰确认各有独立协议。旗舰确认与前瞻干预尚无验收结果。[先导判定](reports/M0_M3_SYNTHESIS.md) · [确认名册](reports/ATLAS_CONFIRMATION_ROSTER_V1.md) · [逐项研究记录](PROJECT_STATUS.md)

## 旗舰论文还需要的证据

1. **找到有检验力的问题。** 优先在现有 FastFolding 轨迹筛查有足够独立转变的路径分支，ATLAS 和 mdCATH 已测任务继续作为正负对照。先用训练簇核对边界与物理时间、事件覆盖、目标历史基线及改进余量，再按现有准入合同检验额外变量的效应、区域选择性、预算和 rollout 保留。路径分支仍是候选，覆盖或功效不足即记录对应状态。[准入合同与台账](docs/superpowers/plans/2026-11-30-hard-task-admission.md) · [数据准入](reports/BENCHMARK_V1.md)
2. **证明表示收益能在自由 rollout 中保留。** 在同一前缀、物理时长和可比实测预算下，比较直接目标历史、等成本错区、固定通用布局和强表示基线。用固定布局和多个推进器检查任务路径适当评分、首达和驻留校准、排序一致性及失败率，再检验空间–记忆 Pareto 前沿。外部基线按原生输入、匹配输入及训练重叠分别注明。[原始验收规范](RESEARCH_PLAN.md#11-必须得到的结果icml-submission-checklist) · [推进器门槛](results/v3/task_admission_v1/stage_b_acceptance.json) · [外部基线](reports/BASELINE_STATUS.md)
3. **在独立条件确认并前瞻检验。** 最终统计与阈值在测试前冻结，独立 replica、未见序列簇、未见任务组合和跨源外推分别报告。机制案例先冻结变量与可区分的预测，再用独立 MD 比较指定干预、匹配对照和整体稳定性。公开可重放证据及阴性结果。[旗舰验收与后续阶段](PRISM_Research_Masterplan_v4.0.md#34-高目标验收预注册非承诺结果)

旗舰总纲提出至少四个复杂任务族进入严格评估、至少三个任务族复现相对强基线的改善，以及至少两个真实系统接受前瞻干预检验。这些是研发目标，具体实验沿用各自冻结的判定规则。[旗舰验收目标](PRISM_Research_Masterplan_v4.0.md#34-高目标验收预注册非承诺结果)

主文可先定义可核验的物理任务与信息瓶颈，再展示同预算的任务交换和空间–记忆权衡，在冻结队列验证自由生成，最后给出前瞻机制检验。合成 oracle、适用边界、完整成本与失败分母为主张提供解释和复核材料。[原始图表计划](RESEARCH_PLAN.md#figure-plan所有图待实测) · [旗舰确认方案](PRISM_Research_Masterplan_v4.0.md#p7--frozen-confirmatory-evaluation-and-paper-quality-evidence)

## 投稿定位

建议将 **Nature Methods** 作为方法成果成立后的首选顶刊，将 **Nature** 保留为可重复的机制发现取得广泛意义后的冲刺目标。以下是按当前官方范围作出的项目定位，具体投稿对象由最终主结果决定。

| 期刊 | PRISM 需要拿出的主结果 |
| --- | --- |
| **Nature Methods** | 可被其他研究者复用的动力学方法，在多个有生物学意义的任务上充分验证，有可靠的强对照、适用边界和复现入口。[官方范围](https://www.nature.com/nmeth/aims) |
| **Nature Machine Intelligence** | 任务充分性与预算约束下的时空选择本身构成可泛化的机器学习进展，并在独立蛋白、任务和成本条件下实证。[官方范围](https://www.nature.com/natmachintell/aims) |
| **Nature Structural & Molecular Biology** | 论文主贡献落在一个有明确功能意义的分子过程，结构、动力学和独立干预共同支持机制解释。[官方范围](https://www.nature.com/nsmb/submission-guidelines/about/aims) |
| **Nature** | 发现跨系统有意义的构象动力学规律，能给出事前预测，并由独立干预实证。方法性能支撑这条科学结论。[官方编辑标准](https://www.nature.com/nature/for-authors/editorial-criteria-and-processes) |
