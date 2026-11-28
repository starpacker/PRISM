# ATLAS 到 FastFolding 的 T01 距离迁移

在冻结的 42 个 FastFolding 窗、84 个距离任务实例上评价 ATLAS 拟合的生成模型。两源共用 **0.2 ns 网格、2 ns 观察和 16 ns 预测**，距离按同一对静态 Cα 残基分位定义。训练使用 30 个 ATLAS R1 训练序列簇，每个距离定义有 2,490 个完整训练起点。原始轨迹只读。静态序列筛查使用本地 MMseqs2、30% 序列一致性和双边 75% 覆盖门槛，并检查精确子串和相同 PDB 标识。本次筛查没有检出需要排除的训练来源。[冻结配置](../results/benchmark/fastfolding_t01_atlas_transfer_v1.config.json)

先用许可前缀完成全部生成，再加载参考未来。直接比较末帧持久性、末帧 VAR、11 帧 VAR 和两标量流式记忆。两标量模型保留当前值和 1 ns 半衰期的历史摘要。各生成模型每窗使用三颗共用种子，每颗 32 条路径。主分数为时间平均经验 CRPS，按来源先汇总，再对蛋白组等权。[训练拟合](../results/benchmark/fastfolding_t01_atlas_transfer_v1.fit.json) · [逐窗分数](../results/benchmark/fastfolding_t01_atlas_transfer_v1.raw.json.gz)

| 蛋白组 | 持久性 | 末帧 VAR | 11 帧 VAR | 两标量一步拟合 | 两标量多步拟合 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1FME | 0.22070 | 0.18683 | 0.16887 | 0.17157 | 0.17615 |
| CLN025 | 0.10415 | 0.15860 | 0.08701 | 0.08574 | 0.08632 |
| UVF | 0.13470 | 0.12421 | 0.09315 | 0.09441 | 0.09831 |
| 等蛋白组平均 | 0.15319 | 0.15655 | 0.11634 | 0.11724 | 0.12026 |

表内单位为 nm。两标量一步拟合在三个蛋白组均改善持久性，等蛋白组 CRPS 比 11 帧 VAR 高 0.00090 nm。多步拟合在三组均较各自一步拟合退步。只有三个蛋白组及四个来源，两个 UVF 来源在同组汇总。这些结果属于跨来源开发轨道，时间网格匹配，模拟条件与蛋白规模的差异仍在。[分组统计](../results/benchmark/fastfolding_t01_atlas_transfer_v1.summary.json)

本地运行用时 **10.28 s**，训练投影 **8.53 s**，四种动力学拟合合计 **0.19 s**。逐方法恢复检查点时，在全部 42 个许可前缀上的 11 帧 VAR 和两标量一步生成耗时分别为 **0.29 s、0.34 s**，含输入编码、随机流和距离解码。与归档持久性逐窗一致，共重放 **1,092 个分数**，最大差为零。[重放与成本](../results/benchmark/fastfolding_t01_atlas_transfer_v1.replay.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.v2_benchmark_fastfolding_transfer --out results/benchmark/fastfolding_t01_atlas_transfer_v1_repeat
```
