# PRISM 固定表示的流式记忆开发实验

## 对照

在已冻结的 ATLAS T01、ATLAS T11 与 mdCATH T01 开发轨道上固定精确目标变量，用相同训练轨迹、训练预测起点、允许观测窗口与成对生成随机数比较 lag1、lag2、长 lag VAR 和指数递推记忆。三颗生成种子。拟合只访问训练轨迹，两类开发组分别保留。流式模型把当前标量与历史的指数摘要作为推进状态，每条生成路径持续维护 2 个 float64 标量。观测初始化使用 21 帧 ATLAS 或 17 帧 mdCATH 历史。短 lag 仅读取前缀中最近的帧，mdCATH 长 lag 读取 16 帧。这个实验比较同一可用观测合同下的误差和持续状态成本。

| 开发轨道 | 长 lag VAR | 流式记忆 | 流式减长 lag |
| --- | ---: | ---: | ---: |
| ATLAS 未见蛋白 T01 距离 0，CRPS nm | 0.03021 | 0.03015（1 ns 半衰期） | −0.00006 [−0.00057, 0.00074] |
| ATLAS 未见蛋白 T01 距离 1，CRPS nm | 0.03525 | 0.03395（1 ns） | −0.00130 [−0.00214, 0.00004] |
| ATLAS 未见蛋白 T11，首达 Brier | 0.03598 | 0.03640（0.2 ns） | +0.00042 [−0.00085, 0.00170] |
| mdCATH 未见蛋白 T01 距离 0，CRPS nm | 0.11403 | 0.11336（2 ns） | −0.00067 [−0.00572, 0.00279] |
| mdCATH 未见蛋白 T01 距离 1，CRPS nm | 0.04652 | 0.04635（2 ns） | −0.00017 [−0.00125, 0.00086] |

表列出开发集中表现较好的半衰期，全部候选和同蛋白独立 R2 结果见 raw。区间按序列簇成对重采样，未见 T01 开发轨道分别只有 3 个与 6 个序列簇。配对区间均跨零，目前信号是 **2 个持续状态标量可取得接近 21 或 16 个 lag 标量的分数**。实际生成时间未观察到提速。每路径持续状态大小是 16 字节，长 lag 状态是 168 或 128 字节。初始化读取、模型参数、生成样本缓冲和总内存另计。

15,408 条逐窗评分配对完成。55 个负距离样本保留在评分里，计入逐窗物理失败诊断。无协议执行失败。模型和半衰期还需在独立数据检验，确认后的主张由强对照和预设效应区间决定。[配置](../results/benchmark/memory_development_v1.config.json) · [逐窗与配对结果](../results/benchmark/memory_development_v1.json)

新增 mdCATH T11 的多副本首达比较有 18 个可评分未见开发序列簇、564 个风险窗、10,152 条评分。2 标量流式记忆（8 ns 半衰期）Brier 为 **0.07709**，8 标量长 lag 为 **0.07810**，2 标量短 lag 为 **0.08731**。流式减短 lag 的差值为 **−0.01022 [−0.02098, −0.00124]**，流式减长 lag 区间跨零。流式读取较长的合法前史，生成阶段保持 2 标量，并未表现出提速。[mdCATH T11 配置](../results/benchmark/memory_mdcath_t11_development_v1.config.json) · [逐窗结果](../results/benchmark/memory_mdcath_t11_development_v1.json)

## 固定持续状态的多步拟合

沿用第一轮开发结果选出的物理半衰期，保持同一任务、预测时距、允许前史和 2 标量状态。四个条件使用同一批完整训练起点。先拟合一步条件，再固定历史编码，对 6 个提前量的递推 Gaussian 边缘 CRPS 优化漂移和噪声。接受条件要求训练目标降低且线性递推稳定。首达 T11 在训练用连续 Rg CRPS，开发主指标仍为由自由采样路径计算的首达 Brier。

训练的 5 个标量模型都通过接受条件。开发共产生 10,272 条配对评分。全部 7 组开发对照的多步模型点估计改善，区间均跨零。例如 ATLAS 未见开发 T11 的 Brier **0.03638 → 0.03533**，配对差 **−0.00104 [−0.00770, 0.00601]**。mdCATH 未见开发 T01 距离 0 的 CRPS **0.11351 → 0.11205 nm**，配对差 **−0.00147 [−0.01032, 0.00788]**。记录了实际训练耗时、非物理样本和可恢复的全部模型参数。冻结测试保持封存。[冻结配置](../results/benchmark/multistep_development_v2.config.json) · [权重、逐窗及配对结果](../results/benchmark/multistep_development_v2.json)

两次运行的原始逐窗分数与汇总完全一致。另从 v2 保存的参数独立恢复每个协议的一个多步模型与开发起点，三个评分逐值一致。

## 复现

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.v2_benchmark_memory --out results/benchmark/memory_development_v1_repeat.json
OPENBLAS_NUM_THREADS=1 python -m scripts.v2_benchmark_multistep --out results/benchmark/multistep_development_repeat.json
```
