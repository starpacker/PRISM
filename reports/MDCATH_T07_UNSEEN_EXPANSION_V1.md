# mdCATH T07 未见蛋白开发轨扩展

128 个新序列簇使三个温度的区域二级结构持续失稳事件都达到原覆盖门槛。在相同三帧初态下，用多步路径统计拟合的两标量生成模型，在三个温度都降低了三帧 VAR 的 Brier。450 K 的直接 HGB 仍有优势。[原协议与早期结果](MDCATH_T07_CONTROLS_V1.md) · [本轮分数和配对区间](../results/benchmark/mdcath_t07_unseen_expansion_v1.summary.json)

## 数据与任务

从全局序列相关性切分的 mdCATH validation 中，按预登记种子 20261220 和系统名的哈希选取 60–300 残基的域。128 个域分别来自 128 个序列簇、128 个 PDB accession。候选排除了已登记队列的 988 个簇和来源关联 accession，另排除了全局 test 的全部 accession，共排除 1,653 个 accession。排除表含原子级分支 120 簇确认集。冻结检查仅使用来源标识、序列和静态 PDB。每个域取 replica index 3，在 320、413、450 K 各评一次。新轨与先前 16 簇未见蛋白开发轨和同蛋白 replica 轨各自统计。[预注册配置](../results/benchmark/mdcath_t07_unseen_expansion_v1.config.json)

静态参考给出 375 个可评区域。一个域的区域全部落在原方案预留查询中，该域仍保留在每个温度 128 簇的覆盖分母。使用原定 2、36、68 ns 起点、1 ns 间隔、2 ns 可见前史及 16 ns 未来。起点区域中丢失原 DSSP 类别的比例须低于 25%，未来连续三个采样点达到或超过 25% 计为事件。每档温度有 1,125 个候选区域窗，均有完整的 16 ns 参考未来。每温度的最低覆盖要求为至少 10 个阳性序列簇和至少 50 个去重区域事件。[逐轨覆盖与事件起点](../results/benchmark/mdcath_t07_unseen_expansion_v1.coverage.json)

## 同窗、同历史的生成比较

所有方法均使用原 96 个训练簇的既有检查点。三帧 VAR 维护最近三个区域坐标。两标量模型维护当前坐标和一项指数加权历史量，按温度及静态区域类别推进；多步训练优化 1、2、4、8、12、16 ns 路径边际。两者从相同的 3 帧和相同随机数开始，每窗三颗种子各自产生 32 条 16 ns 路径。读出逐条检查生成区域坐标的持续失稳事件。直接 HGB 使用三帧历史和静态区域类型、大小，仅输出事件概率。[训练与检查点](../results/benchmark/mdcath_t07_compact_memory_v1.fit.json) · [预测原始值](../results/benchmark/mdcath_t07_unseen_expansion_v1.forecast.json.gz)

| 温度 | 可评分簇 / 阳性簇 | 合格窗 / 去重区域事件 | 三帧 VAR | 两标量一步 | 两标量多步 | 三帧 HGB | 多步减 VAR 及其 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 320 K | 126 / 69 | 896 / 112 | 0.11774 | 0.11375 | **0.10401** | 0.09621 | −0.01373 [−0.02176, −0.00585] |
| 413 K | 123 / 91 | 750 / 167 | 0.20198 | 0.19461 | **0.16231** | 0.16670 | −0.03967 [−0.05120, −0.02752] |
| 450 K | 123 / 100 | 557 / 175 | 0.24036 | 0.23424 | **0.20623** | 0.18784 | −0.03413 [−0.05300, −0.01600] |

每窗先平均三颗种子各自的 Brier，再按系统、序列簇等权。区间为同温度、同窗配对的序列簇 bootstrap，5,000 次抽样，逐项 95%。同一母轨迹中不同区域可分别贡献事件，簇是统计抽样单位。两标量多步也在三个温度改善了相同状态维度的一步模型，差值依次为 −0.00975、−0.03230、−0.02801，各自的配对区间均低于零。多步相对直接 HGB 在 320、413 K 的区间跨零，在 450 K 的差值为 +0.01839 [0.00333, 0.03370]。该对照说明了路径生成在高温下的预测代价。[各方法分数、二级结构分组及配对统计](../results/benchmark/mdcath_t07_unseen_expansion_v1.summary.json)

两颗训练种子各自的滚动波动模型相对同种子重新拟合的常量噪声，三个温度的差值区间均跨零。在 413 K，滚动模型相对仅用初态前缀设定波动的模型改善约 0.0035–0.0038，两颗种子的区间均低于零。增加可更新的噪声状态相对常量模型的收益仍需验证。这里直接推进给定的区域失稳坐标，研究问题是时间记忆和多步训练；选择其它原子或辅助变量带来的收益需要单独检验。[波动模型拟合](../results/benchmark/mdcath_t07_volatility_v1.fit.json) · [扩展轨配对结果](../results/benchmark/mdcath_t07_unseen_expansion_v1.summary.json)

## 成本与核验

静态注册耗时 20.24 s。运行 384 条来源轨迹的全轮评价和重放耗时 38.55 s，其中初态读取 20.25 s，14 个方法的推理合计 3.06 s，读取未来并评分 11.02 s。三帧 VAR 的生成与读出累计 0.257 s，两标量多步 0.246 s，三帧 HGB 推理 0.137 s。通用初态提取另计。这一轮新增拟合时间为零。[成本分项](../results/benchmark/mdcath_t07_unseen_expansion_v1.summary.json)

初态以逐帧索引从本地只读原生 DSSP 中抽取，2,203 窗的预测先单独存盘，随后再读取参考未来。独立加载已有检查点并从保存前缀重放，全部 74,902 个预测概率精确一致。另以整数残基计数重新读取 384 条轨迹，核对全部风险资格、最早事件、30,842 个逐窗 Brier 和 42 个温度与方法的按簇均分，逐窗分数最大绝对差为 1.11×10⁻¹⁶。[许可前缀](../results/benchmark/mdcath_t07_unseen_expansion_v1.prefix.json.gz) · [逐窗分数](../results/benchmark/mdcath_t07_unseen_expansion_v1.raw.json.gz) · [预测重放](../results/benchmark/mdcath_t07_unseen_expansion_v1.replay.json) · [独立原生核验](../results/benchmark/mdcath_t07_unseen_expansion_v1.audit.json)

复现实验使用独立的输出前缀。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.v2_mdcath_t07_unseen_expansion freeze --out results/benchmark/mdcath_t07_expansion_repeat
python -m scripts.v2_mdcath_t07_unseen_expansion evaluate --out results/benchmark/mdcath_t07_expansion_repeat
python -m scripts.v2_audit_mdcath_t07_unseen_expansion --run results/benchmark/mdcath_t07_expansion_repeat
```
