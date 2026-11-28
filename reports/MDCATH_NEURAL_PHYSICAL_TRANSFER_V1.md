# ATLAS 神经动力学向 mdCATH 距离和回转半径任务的迁移

四任务多步模型从 300 K ATLAS 转到 320 K mdCATH，距离路径 T01 得 **0.09947 nm CRPS**，回转半径首达 T11 得 **0.08214 Brier**。两项任务均沿用原登记。在同样可见的三帧下，mdCATH 训练的 EMA 对应为 **0.08226 nm 和 0.08166**。T01 中神经模型比该对照高 0.01722 nm，簇配对 95% 区间为 [−0.00597, 0.03699]；T11 差值为 +0.00047 [−0.01366, 0.01719]。这些数据支持在两个开发任务上保留强短历史参照。[冻结口径](../results/benchmark/mdcath_neural_physical_transfer_v1/config.json) · [逐簇结果、每个目标和配对区间](../results/benchmark/mdcath_neural_physical_transfer_v1/summary.json)

| 实际可见历史 | 模型与拟合来源 | T01 距离 CRPS，nm | T11 首达 Brier |
|---|---|---:|---:|
| 末帧 | 持久性 | 0.10513 | 0.17419 |
| 3 帧 / 2 ns | ATLAS 冻结线性锚 | 0.08665 | 0.08242 |
| 3 帧 / 2 ns | ATLAS 四任务多步 | 0.09947 | 0.08214 |
| 3 帧 / 2 ns | ATLAS 四任务一步 | 0.13451 | 0.08243 |
| 3 帧 / 2 ns | ATLAS 四任务多步无记忆 | 0.33272 | 0.14062 |
| 3 帧 / 2 ns | ATLAS 三任务多步 | 0.10007 | 0.08259 |
| 3 帧 / 2 ns | ATLAS 同任务 VAR3 / EMA3 | 0.08095 / 0.08100 | 0.08481 / 0.08258 |
| 3 帧 / 2 ns | mdCATH 同任务 VAR3 / EMA3 | 0.08402 / 0.08226 | 0.08509 / 0.08166 |
| 17 帧 / 16 ns | ATLAS 同任务 VAR17 / EMA17 | 0.08198 / 0.07975 | 0.07661 / 0.07705 |
| 17 帧 / 16 ns | mdCATH 同任务 VAR17 / EMA17 | 0.07937 / 0.07915 | 0.07550 / 0.07913 |

所有误差越小越好。四任务模型三次训练的 T01 均值依次为 0.10117、0.10144、0.09581 nm，T11 为 0.08195、0.08217、0.08229。T01 两组 Cα 残基分位各有 54 个实例，主模型分别为 0.12558、0.07337 nm，同时报告的末帧持久性为 0.14658、0.06369 nm。T11 相对持久性差 −0.09205 [−0.18362, −0.02127]，相对同样观察预算的 ATLAS VAR3 差 −0.00268 [−0.01713, 0.01448]。每个序列簇内先平均任务窗与种子，再等权平均簇；表中两任务分别使用各自原始指标。区间为 5,000 次配对簇自举，逐项报告。[逐窗分数、种子与原生参考](../results/benchmark/mdcath_neural_physical_transfer_v1/scores.json)

## 数据角色与物理定义

T01 使用 6 个未见开发域在 320 K 的 R0，54 个原点共 108 个距离查询。T11 登记 20 个未见域、99 条独立运行，891 个候选起点中有 564 个满足初始风险资格，来自 **18 个可评分序列簇和 79 条运行**。其中 58 个首达分布在 14 个簇。各次运行是同一蛋白上的重复，簇是区间计算的独立单位。两个任务的开发轨均为 320 K。原 T01 的 413 K 属于历史测试登记，本次只使用开放的验证轨。这次源转移同时改变了模拟来源和温度，没有同一套开发蛋白的配对温度归因。[原生覆盖与输入分母](../results/benchmark/mdcath_neural_physical_transfer_v1/preparation.json) · [原始开发协议](../results/benchmark/replay_v1.config.json)

ATLAS 神经模型只用原先 30 个 R1 簇，迁移后权重、共享记忆衰减和训练标准化参数均冻结。目标开发队列与 ATLAS R1 无共同 canonical 簇、PDB 编号、完全相同或包含关系的序列，也没有达到 30% identity 与双方 75% coverage 的 MMseqs 命中。本地 mdCATH 对照另用原注册的 8 个距离训练域或 60 个 Rg 训练域、290 条副本。后者包含与 ATLAS 训练蛋白 1fk5_A 同簇的 2n2zA00，序列 identity 为 60.8%，覆盖为 97.8% / 98.9%；该命中只涉及两个拟合队列。另通过静态登记核对了所有使用队列与 120 个确认簇的组身份、PDB 和序列哈希，确认轨迹保持封存。[训练来源筛查](../results/benchmark/mdcath_neural_physical_transfer_v1/config.json) · [独立原生审计](../results/benchmark/mdcath_neural_physical_transfer_v1/audit.json)

T01 的真值来自按静态序列分位选出的两个 Cα 原子的距离。神经推进使用 ATLAS T04 的距离类型，原训练几何是两个所选残基的原子质心距离，物理缩放为 1。T11 两源使用全部蛋白质原子的质量加权 Rg。神经模型的物理尺度始终为 ATLAS 的 0.31355225 × N_CA^(1/3) nm，事件标签保持 mdCATH 原阈值 0.30806720 × N_CA^(1/3) nm。未来在原 1 ns 网格的连续两帧越阈时计首次进入，主分数为第 1–9 个可确认提前量的累计 Brier。T07 未进入该距离/Rg 迁移。[任务和阈值](../results/benchmark/mdcath_neural_physical_transfer_v1/config.json)

## 时间、成本和重放

神经模型只取 −2、−1、0 ns 三帧真实观测，在 0.1 ns 初始网格前持上一帧。各任务内部自回归推进 100 步，只在第 10、20、…、100 步读出，保存完整 10 ns 的原生预测。每个训练模型与起点使用三颗创新种子，每颗 32 条路径。原生对照的一个 1 ns 标准正态增量与九个独立增量进行正交变换，十个细步增量的和除以 √10 重现这一原生增量。[许可前缀](../results/benchmark/mdcath_neural_physical_transfer_v1/prefixes.json) · [预测路径签名](../results/benchmark/mdcath_neural_physical_transfer_v1/forecasts.json)

新设的短时与长时 VAR、EMA 在各自来源内使用相同的训练起点拟合，EMA 半衰期固定 2 ns。原档案也独立重放，T01 原 VAR16 使用 16 个读数，对应 15 ns 跨度，其均分为 0.07906 nm；T11 原 VAR8 得 0.08406，使用 17 帧完整 16 ns 的原 2 ns EMA 得 0.07786。这些方法有各自冻结的训练起点与随机流。原协议的允许历史长达 16 ns。[重拟合参数](../results/benchmark/mdcath_neural_physical_transfer_v1/controls.joblib) · [旧控制复核](../results/benchmark/mdcath_neural_physical_transfer_v1/audit.json)

四个 CPU worker 读取两源训练轨并拟合控制用时 15.68 秒，开发前缀投影 5.43 秒。四任务主模型在全部任务窗和三个创新种子上的每次训练检查点推断约 1.03–1.14 秒。参考未来打开前，部署实现与独立 PyTorch 递推完成 838,656 条百步神经路径重放，十个原生评分点最大差 3.20×10⁻¹⁴ nm。独立原子几何审计以中心二阶矩重算质量加权 Rg，逐前缀和未来误差均低于 2.67×10⁻¹⁴ nm，12,948 个既有控制分数独立重拟合重放的最大差为 1.11×10⁻¹⁶。各时间、输入及源码指纹均随档案保存。[运行脚本](../scripts/v2_run_mdcath_neural_transfer.py) · [独立审计脚本](../scripts/v2_audit_mdcath_neural_transfer.py)
