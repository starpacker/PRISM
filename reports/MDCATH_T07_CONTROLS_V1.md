# mdCATH T07 同窗开发对照

沿用冻结的区域二级结构失稳定义。由静态结构指定螺旋或折叠片区域，事件为区域内失去原类别的残基比例连续三帧达到 0.25。使用 1 ns 网格、2 ns 许可前史和 16 ns 预测。训练使用 96 个序列簇的 replica 0、1，未见开发蛋白使用 16 个独立序列簇的 replica 3。此协议没有同蛋白独立 replica 轨道，最终确认集保持封存。[标签与窗口](../results/benchmark/mdcath_t07_coverage_v2_raw.json) · [对照配置](../results/benchmark/mdcath_t07_controls_v1.config.json)

每个温度用 12,012 个完整训练起点拟合物理推进器。两个 VAR 分别使用末帧与全部三帧区域失稳比例。路径在半计数 logit 空间自由演化，再转回合法的区域残基计数，读出使用原事件规则。每窗三颗种子，各生成 32 条路径。直接 HGB 用相同的末帧或三帧目标历史，以及区域静态类别和长度。其训练使用 9,556、7,046 和 4,994 个冻结风险窗，只输出事件概率。气候值按训练温度和静态类别分别拟合。

| 温度 | 开发窗 / 事件 | 有效开发簇 | 训练发生率对照 | 末帧 VAR | 三帧 VAR | 末帧 HGB | 三帧 HGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 320 K | 107 / 12 | 16 | 0.11758 | 0.19041 | 0.12275 | 0.10487 | 0.11366 |
| 413 K | 74 / 20 | 16 | 0.22705 | 0.30483 | 0.19885 | 0.18904 | 0.21987 |
| 450 K | 63 / 28 | 15 | 0.24579 | 0.41032 | 0.24675 | 0.22117 | 0.21704 |

表内为按序列簇宏平均的 Brier。三帧相对末帧 VAR 的配对差值依次为 **−0.06766 [−0.09507, −0.03822]**、**−0.10598 [−0.17882, −0.03269]** 和 **−0.16357 [−0.23323, −0.09326]**。三帧 VAR 对训练发生率的三个差值区间均跨零。HGB 加入较早两帧的配对区间也均跨零。450 K 有一个开发序列簇无合格起点，仍保留在覆盖分母中。各温度的独立事件数都低于冻结覆盖门槛，这些结果用于开发选择。[统计与成本](../results/benchmark/mdcath_t07_controls_v1.summary.json)

本地实验耗时 **48.66 s**，其中六个三帧 VAR 拟合合计 **0.0053 s**，三个三帧 HGB 拟合合计 **0.315 s**。三帧 VAR 在 244 个窗生成三组路径并读出的累计时间为 **1.26 s**，三帧 HGB 推理累计 **0.33 s**。DSSP 读取、标签配对及随机流采样分别记账。单独恢复检查点，用保存的合法前缀重新计算全部 **2,440 个概率**，与逐窗记录精确一致。[拟合参数](../results/benchmark/mdcath_t07_controls_v1.fit.json) · [逐窗概率](../results/benchmark/mdcath_t07_controls_v1.raw.json.gz)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.v2_benchmark_mdcath_t07_controls --out results/benchmark/mdcath_t07_controls_v1_repeat
```

## 两标量流式记忆复验

在同一批 244 个开发窗和同一组逐窗随机流上，与显式三帧 VAR 比较两标量流式推进。两种模型都可读三帧初态。流式推进持续维护当前变量与 1 ns 半衰期的历史摘要。先按原完整训练起点拟合一步转移，再在 1、2、4、8、12、16 ns 的自由路径边际上拟合计数 logit 的高斯 CRPS。按温度和静态区域类别分别拟合的六个模型都收敛，谱半径介于 0.981 和 0.993。既有六个对照的逐窗概率全部与归档一致。[冻结配置](../results/benchmark/mdcath_t07_compact_memory_v1.config.json) · [拟合记录](../results/benchmark/mdcath_t07_compact_memory_v1.fit.json)

| 温度 | 三帧 VAR | 两标量一步拟合 | 两标量多步拟合 | 多步减三帧 VAR 的配对差值与 95% 区间 |
| --- | ---: | ---: | ---: | --- |
| 320 K | 0.12275 | 0.12448 | 0.11899 | −0.00376 [−0.01990, 0.01385] |
| 413 K | 0.19885 | 0.19557 | 0.20215 | +0.00330 [−0.04605, 0.06510] |
| 450 K | 0.24675 | 0.23536 | 0.20354 | −0.04322 [−0.08798, −0.00186] |

450 K 的多步流式模型优于该轨道的三帧 VAR，和三帧 HGB、一步流式模型的配对区间均跨零。450 K 只有 15 个可评分开发簇和 28 个事件。三温度比较保留为开发证据，等待更多独立事件与 replica 验证。[配对统计](../results/benchmark/mdcath_t07_compact_memory_v1.summary.json)

整轮用时 **46.45 s**。六个多步训练合计 **0.51 s**，三帧 VAR 和两标量多步的生成加读出分别用 **0.64 s、0.78 s**。恢复检查点并从合法前缀重放 **3,904 个概率输出**，与归档精确一致。[逐窗结果](../results/benchmark/mdcath_t07_compact_memory_v1.raw.json.gz) · [重放记录](../results/benchmark/mdcath_t07_compact_memory_v1.replay.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.v2_benchmark_mdcath_t07_controls --compact-memory --out results/benchmark/mdcath_t07_compact_memory_v1_repeat
```

## 同蛋白独立 replica 复验

按原静态区域、起点、时钟、事件与 Brier 口径，单独注册 96 个训练序列簇的 replica index 2。模型检查点由同一批蛋白的 index 0、1 拟合。复验直接恢复六组动力学和 HGB 检查点，复用已拟合的训练发生率。每个温度读 96 条来源轨迹，先从许可的三帧区域历史预测，再计算未来事件标签。各温度均达到预定的覆盖门槛。首轮归档因 NumPy 帧号的 JSON 类型失败，修正类型后按相同配置重跑。[冻结复验](../results/benchmark/mdcath_t07_replica_v2.config.json) · [首轮失败记录](../results/benchmark/mdcath_t07_replica_v1.failure.json)

| 温度 | 合格窗 / 去重区域事件 | 三帧 VAR | 两标量多步 | 三帧 HGB | 两标量多步减三帧 VAR 与 95% 区间 |
| --- | ---: | ---: | ---: | ---: | --- |
| 320 K | 697 / 65 | 0.10479 | 0.08618 | 0.07504 | −0.01861 [−0.02555, −0.01125] |
| 413 K | 531 / 138 | 0.20136 | 0.18253 | 0.16629 | −0.01884 [−0.03747, 0.00064] |
| 450 K | 388 / 145 | 0.22327 | 0.22818 | 0.22604 | +0.00491 [−0.02145, 0.03404] |

320 K 的两标量多步模型也改善了同预算一步流式模型，差值为 −0.01149 [−0.01730, −0.00495]。该温度的 HGB 分数更好，差值为 +0.01113 [0.00374, 0.01861]。450 K 未见蛋白开发轨上的增益在同蛋白 replica 轨上没有复现。两轨分别统计，支持继续验证条件相关的记忆收益。[覆盖与逐窗标签](../results/benchmark/mdcath_t07_replica_v2.coverage.json) · [配对统计](../results/benchmark/mdcath_t07_replica_v2.summary.json)

整轮评价用时 **34.82 s**。三帧 VAR 和两标量多步在 **1,616 个窗**的生成加读出分别用 **5.00 s、5.56 s**，三帧 HGB 推理 **2.05 s**。从保存的合法前缀重放 **25,856 个概率输出**，最大差为零。[逐窗结果](../results/benchmark/mdcath_t07_replica_v2.raw.json.gz) · [重放记录](../results/benchmark/mdcath_t07_replica_v2.replay.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.v2_benchmark_mdcath_t07_replica --out results/benchmark/mdcath_t07_replica_repeat
```
