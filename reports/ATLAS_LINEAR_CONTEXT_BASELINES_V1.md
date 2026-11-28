# ATLAS 同动态状态宽度的线性投影对照

> **物理量更正（2026-11-28）**　本报告保存更正前的实验。旧 T02 扭转角和由其训练的共享排序器已撤回用于论文比较。原子身份与冻结起点可追溯，更正后的物理角、同窗对照和共训模型见[物理扭转角核验](ATLAS_T02_PHYSICAL_V2.md)及[重训结果](ATLAS_PHYSICAL_TORSION_PROJECTOR_V2.md)。

在原 8,156 个 T02/T04 开发窗上加入 PCA、tICA 和 VAMP。三个对照从相同的查询局部候选库压缩一个标量，连同精确目标变量交给相同形式的流式推进器。候选库对齐到按名字定义的物理模板，缺失模板用其训练均值填充。投影只用原 30 个训练 R1 序列簇拟合。tICA 和 VAMP 的 lag 为 1 ns，协方差配对在每条训练轨迹内。三个推进器使用相同训练起点，T04 均沿用七个提前量的多步目标。目标量模型参数和逐种子参考评分与冻结归档一致。[对照配置](../results/benchmark/projector_atlas_linear_controls_v2.config.json) · [拟合参数](../results/benchmark/projector_atlas_linear_controls_v2.fit.json)

各组都使用 21 帧合法前缀、0.1 ns 网格、5 ns 自由推进，每颗种子各 32 条路径。T02 和 T04 的持续状态各为 6 和 4 个标量。线性组合的支撑集为 9–13 个辅助 Cα，849 个查询的中位数为 12。学习排序生成端所保留的一个辅助变量使用 2–4 个 Cα。所有方法均可获得相同的原始坐标前缀，学习排序也能查看候选库的多个前缀值。[逐窗和支撑集](../results/benchmark/projector_atlas_linear_controls_v2.raw.json.gz)

| 轨道 | PCA | tICA | VAMP | 固定物理模板 | 学习排序 | 21 帧目标 VAR | 直接 HGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T02 未见蛋白，圆周能量 | 0.11126 | 0.11145 | 0.11145 | 0.11098 | 0.11110 | 0.11050 | — |
| T02 独立 R2，圆周能量 | 0.11776 | 0.11784 | 0.11784 | 0.11764 | 0.11789 | 0.11685 | — |
| T04 未见蛋白，Brier | 0.18100 | 0.17995 | 0.17993 | 0.17880 | 0.17987 | 0.17965 | 0.17155 |
| T04 独立 R2，Brier | 0.17812 | 0.17953 | 0.17956 | 0.17923 | 0.17847 | 0.17566 | 0.16699 |

在 T02 未见蛋白上，三个线性对照相对学习排序的分差区间均为正。其中 PCA 减学习排序为 **+0.000164 [0.000004, 0.000315]**。对固定模板的差值较大，PCA 减固定模板为 **+0.000275 [0.000135, 0.000412]**。T02 独立 R2 上三臂相对学习排序的区间均跨零。T04 两轨的新线性对照与学习排序之间的区间也均跨零。21 帧 VAR 在两条 T02 轨的点估计更低，直接 HGB 在两条 T04 轨的点估计更低。差值为开发数据上的序列簇配对区间。[统计结果](../results/benchmark/projector_atlas_linear_controls_v2.summary.json)

全量耗时 **90.35 s**。三个投影共拟合 **0.12 s**，各推进器拟合 **0.97–0.98 s**。从磁盘恢复后，16 个真实前缀的 **144 个分数**与归档逐项完全一致，零失败。独立重放的单前缀投影中位数 **4.18 ms**，单臂三颗种子的辅助路径推进中位数 **2.53–2.57 ms**。首次运行的诊断字段将七个提前量分别表示为 Python 元组和 JSON 列表，导致模型一致性核对中断。修正序列化后重跑，目标量参数逐项一致。[重放](../results/benchmark/projector_atlas_linear_controls_v2.replay.json) · [首跑失败记录](../results/benchmark/projector_atlas_linear_controls_v1.failure.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.v2_benchmark_atlas_context_projections --source results/benchmark/projector_atlas_utility_sampling_v1 --out results/benchmark/projector_atlas_linear_controls_v2_repeat
```
