# ATLAS Projector 的候选收益采样实验

> **物理量更正（2026-11-28）**　本报告保存更正前的实验。旧 T02 扭转角和由其训练的共享排序器已撤回用于论文比较。原子身份与冻结起点可追溯，更正后的物理角、同窗对照和共训模型见[物理扭转角核验](ATLAS_T02_PHYSICAL_V2.md)及[重训结果](ATLAS_PHYSICAL_TORSION_PROJECTOR_V2.md)。

## 比较口径

在 30 个 ATLAS 训练 R1 序列簇的五折中，恢复已有分算子推进器，逐窗对比每颗种子 32 和 128 条路径估计的候选收益。128 条路径在每个提前量保留原有 32 条对应的随机流。交叉拟合窗共 3,000 个，32 条路径的归档收益全部逐项复现。两组共用候选、训练折、排序器结构和正则化。128 条训练路径重新估计固定模板与收益排序。

开发端的 8,156 个窗仍使用 2 ns 观察、0.1 ns 网格、5 ns 预测，以及三颗种子各 32 条路径。旧选择器先在所有合法前缀上恢复原选择，再从相同静态信息与前缀运行新选择器。每个候选的生成路径分数已在同一推进器下归档，此处按新选择逐窗配对，随后独立恢复和生成抽取前缀。最终确认集保持封存。[冻结配置](../results/benchmark/projector_atlas_utility_sampling_v1.config.json) · [拟合](../results/benchmark/projector_atlas_utility_sampling_v1.fit.json) · [逐窗评分和训练种子记录](../results/benchmark/projector_atlas_utility_sampling_v1.raw.json.gz) · [分算子原研究](CONTEXT_PROJECTOR_TYPED_V1.md)

## 训练候选收益的稳定性

| 任务 | 每颗种子的训练路径 | 相对原固定模板产生正负两种符号的候选–窗 | 三次留种子比较都只有唯一赢家的窗 | 三次唯一赢家一致的窗 | 留种子事后减固定模板的逐窗均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| T02 | 32 | 8,496/15,120 | 1,680/1,680 | 899/1,680 | −0.000649 |
| T02 | 128 | 7,035/15,120 | 1,680/1,680 | 1,037/1,680 | −0.000752 |
| T04 | 32 | 5,956/12,636 | 208/1,320 | 143/1,320 | +0.001662 |
| T04 | 128 | 7,072/12,636 | 396/1,320 | 237/1,320 | −0.000606 |

三次事后比较各用两颗种子的真实评分选候选，用第三颗种子评分。表内固定模板使用原 32 条路径训练所选模板，显著性比较以开发侧另算。T02 的赢家一致性提高。T04 可区分的赢家更多，正负号同时出现的候选–窗也更多。事后均值改善仍包含真实结果信息，只用于判断候选评分的采样敏感性。[训练诊断统计](../results/benchmark/projector_atlas_utility_sampling_v1.summary.json)

## 开发侧结果

| 轨道 | 原学习排序 | 新固定模板 | 新学习排序 | 新错配任务 | 21 帧目标 VAR | 直接 HGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T02 未见蛋白，圆周能量 | 0.11120 | 0.11098 | 0.11110 | 0.11115 | 0.11050 | — |
| T02 独立 R2，圆周能量 | 0.11784 | 0.11764 | 0.11789 | 0.11791 | 0.11685 | — |
| T04 未见蛋白，Brier | 0.18030 | 0.17880 | 0.17987 | 0.18001 | 0.17965 | 0.17155 |
| T04 独立 R2，Brier | 0.17888 | 0.17923 | 0.17847 | 0.17927 | 0.17566 | 0.16699 |

扩大采样改变了 4,064/8,156 个窗中的学习排序辅助原子支持。T04 独立 R2 上，学习排序减错配任务为 **−0.000795 [−0.001392, −0.000236]**，按 30 个序列簇配对重采样。未见蛋白的对应差为 **−0.000138 [−0.000660, 0.000389]**。四轨新旧学习分差区间和四轨新学习减新固定模板区间均跨零。T04 独立 R2 的信号目前限于任务错配比较，直接 HGB 的点估计仍更低。这些是多轨开发比较。[成对结果](../results/benchmark/projector_atlas_utility_sampling_v1.summary.json)

## 复现与成本

训练候选生成与评分耗时从 **29.42 s 增至 113.36 s**。输入轨迹投影另计，整个复验共 **212.02 s**，新选择器拟合耗时 **0.061 s**。从磁盘重载后，16 个合法前缀的六种路由和三颗种子共 **288 个分数**通过独立生成重放，最大分差 **5.55×10⁻¹⁶**。学习排序单查询投影中位数为 **4.70 ms**，三颗种子的生成加读出中位数为 **2.97 ms**。重放时生成结束后才读取参考未来。[重放配置](../results/benchmark/projector_atlas_utility_sampling_v1.replay.config.json) · [重放记录](../results/benchmark/projector_atlas_utility_sampling_v1.replay.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.v2_benchmark_atlas_context_sampling --source results/benchmark/projector_atlas_typed_operator_v2 --out results/benchmark/projector_atlas_utility_sampling_v1_repeat
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.v2_replay_atlas_context --artifact results/benchmark/projector_atlas_utility_sampling_v1 --out results/benchmark/projector_atlas_utility_sampling_v1_replay_repeat.json
```
