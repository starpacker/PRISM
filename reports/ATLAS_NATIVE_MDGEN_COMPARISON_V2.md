# ATLAS 同初态原生 MDGen 与单帧 PRISM 的比较

在 ATLAS 已冻结的三任务未见开发轨中，有 28 个起点、两个蛋白通过 MDGen 发布训练与验证序列簇的重叠筛查。每个起点使用同一个 float16 Å Atom14 单帧，PRISM 的选择器也把它用作初始几何参考。每个方法有两个固定随机种子。双方都在起点后的 0.4、0.8、…、4.8 ns 共 12 个时间点计分；生成的第零帧仅用于检查条件结构的重建。MDGen 发布数据的档案可核验，原 checkpoint 的完整历史训练日志仍缺失。[来源筛查](../results/benchmark/mdgen_atlas_multitask_overlap_v1.json) · [补充协议](../configs/mdgen_atlas_native_comparison_v2.toml)

这里比较的三个连续物理量为指定主链四原子的二面角、指定残基两组共同重原子的几何质心距离、全部共同重原子的质量加权回转半径。按每个真实结构和生成结构相同的 Atom14 具名集合计算，省去氢及 Atom14 未定义的终端氧。扭转用圆周能量分数，另两项用 nm 表示的 CRPS。已有 ATLAS 2 ns 观察、5 ns 预测的 T04 接触事件与 T11 首达 Brier 仍在各自的正式协议中报告。[独立物理读出与逐窗预测](../results/benchmark/mdgen_native_atlas_250f_full_v1/length_readout/raw.json) · [主任务矩阵](ATLAS_PHYSICAL_TORSION_PROJECTOR_V2.md)

| 2 条路径的经验分数，越低越好 | 持久性 | 单帧 PRISM 纯目标 | 固定辅助 | 静态任务 Projector | MDGen 作者默认 250 帧 | MDGen 短片段 13 帧 |
|---|---:|---:|---:|---:|---:|---:|
| 主链扭转 | 0.19791 | 0.31303 | 0.31886 | 0.31886 | **0.18423** | 0.58002 |
| 局部重原子质心距离，nm | **0.05076** | 0.07461 | 0.07590 | 0.07590 | 0.07050 | 0.56189 |
| 全链重原子回转半径，nm | **0.01579** | 0.02508 | 0.02995 | 0.02995 | 0.02059 | 0.17951 |

先在每个蛋白内部对起点等权，再对两个蛋白等权。默认 MDGen 在两蛋白的扭转分数均优于持久性，局部距离在两蛋白均落后于持久性。Rg 在 6jpt_A 上两者接近，在 7ead_A 上持久性更好。单帧 PRISM 在三个指标上均落后于默认 MDGen；静态 Projector 与固定辅助的宏平均相同。这条轨道用于如实检验单帧部署和外部模型适配，两个统计簇不足以推断一般蛋白上的胜率。[PRISM 各臂逐蛋白分数](../results/benchmark/atlas_native_comparison_v2/summary.json) · [MDGen 两种原生片段](../results/benchmark/mdgen_native_atlas_250f_full_v1/length_readout/summary.json)

MDGen 的 ATLAS 发布 checkpoint 在本地以单张 A800 运行。56 条默认长度轨迹各生成 99.6 ns 后截取前 4.8 ns，生成调用合计 806.86 s，峰值约 9.44 GB。56 条独立的短片段仅生成 4.8 ns，合计 109.78 s。两组耗时差包括不同的生成物理时长。单帧 PRISM 的 30 个 R1 系统拟合约 3.89 s，84 个任务窗的候选投影及采样准备约 0.49 s，静态辅助的纯推进约 0.013 s（一次同时产生两条 12 步路径）。PRISM 为每个物理问题生成低维坐标，MDGen 一次生成全部重原子并供三项任务读出。预训练成本、本地拟合成本和指标各自记录。[MDGen 默认生成清单](../results/benchmark/mdgen_native_atlas_250f_full_v1/summary.json) · [短片段清单](../results/benchmark/mdgen_native_atlas_v1/summary.json) · [PRISM 成本](../results/benchmark/atlas_native_comparison_v2/summary.json)

新物理扭转角在原 141 条轨迹上已与 MDTraj 对照。在本补充协议，84 个任务窗从独立的原生轨迹及保存的初态重新评分，两个评估实现对 1,008 个参考提前量、2,016 个共同生成读出和 336 个共同统计量逐值一致。默认长度加独立实现的单个扭转读出最大差为 5.63 × 10⁻⁶ rad。更正前的旧分数及撤回原因单列保留。[独立匹配审计](../results/benchmark/mdgen_native_atlas_250f_full_v1/length_readout/main_parity.json) · [原代码结果撤回](../results/benchmark/atlas_native_comparison_v1/withdrawal.json)

## 额外未见蛋白的前瞻复验

根据序列簇、PDB 来源和历史开发/确认记录预先纳入十个新 ATLAS 开发系统，再沿用既有三任务资格与指派规则。三例有共同起点，分别是 6oz1_A 的 14 个、6ro6_A 的 14 个、7jfl_C 的 9 个。全部 37 个初态均保存了 Atom14，PRISM 对 111 个任务窗的预测先行归档，使用初次比较的冻结模型及切分。[前瞻注册](../results/benchmark/atlas_external_expansion_v1/config.json) · [完整分母](../results/benchmark/atlas_external_expansion_v1/summary.json) · [逐初态预测](../results/benchmark/atlas_external_expansion_v1/forecast.json)

未改原生 MDGen 在两个新蛋白的 23 个起点完成 46 条默认长轨，生成用时共 300.62 s。对 643 残基的 6oz1_A，第一次真实调用在小矩阵批量特征分解处失败，其余 27 条同形状调用记为未运行。该算法在本机 GPU 上处理 65,535 个矩阵成功，65,536 个出现相同错误。尚未得到该蛋白的原生模型分数。下表分母为两种方法均实际完成的 69 个任务窗。所有 111 个窗的 PRISM 分数及未匹配项另行归档。[原生运行及失败](../results/benchmark/mdgen_native_atlas_external_v1/summary.json) · [数值边界核验](../results/benchmark/mdgen_native_atlas_external_v1/native_linalg_shape_audit.json)

| 两个新蛋白等权 | 持久性 | 单帧 PRISM 纯目标 | 固定辅助 / 静态 Projector | MDGen 默认 250 帧 |
|---|---:|---:|---:|---:|
| 主链扭转 | 0.26234 | 0.33364 | 0.36434 | **0.20490** |
| 局部重原子质心距离，nm | 0.07047 | 0.09954 | 0.11833 | **0.06223** |
| 全链重原子回转半径，nm | **0.01518** | 0.02118 | 0.02335 | 0.01643 |

外部模型的扭转优势在这两个新蛋白的簇均值上继续出现。局部距离的 MDGen 与持久性顺序随队列改变。首轮和扩展分别报告，以保留前瞻数据的独立性及大蛋白的失败分母。[逐蛋白分数](../results/benchmark/atlas_external_expansion_v1/paired/summary.json) · [独立重放](../results/benchmark/atlas_external_expansion_v1/paired/replay.json)

## 643 残基的独立兼容协议

6oz1_A 的 14 个预登记起点各完成两颗种子，共 28 条全链、250 帧的兼容轨迹。局部实现把旋转转四元数使用的独立 4×4 特征分解按 8,192 个矩阵分批。输入单帧、权重、原始链长及时间网格沿用原协议。在 58 残基对照上，相同种子的全部 250 帧坐标与未修改实现逐位相同。未修改实现仍按前节登记为扩展组 74 条申请中 46 条成功、1 条真实失败、27 条同形状未运行。[实现与对照](../results/benchmark/mdgen_eigh_compat_atlas_v1/control.json) · [兼容组预注册](../results/benchmark/mdgen_eigh_compat_6oz1_cohort_v1/config.json) · [未修改实现的分母](../results/benchmark/mdgen_native_atlas_external_v1/summary.json)

| 6oz1_A，14 个起点等权，双样本分数 | 持久性 | 单帧 PRISM 纯目标 | 固定辅助 / 静态 Projector | MDGen 兼容实现 |
|---|---:|---:|---:|---:|
| 主链扭转 | 0.17642 | 0.32673 | 0.29644 | **0.13417** |
| 局部重原子质心距离，nm | **0.06238** | 0.16879 | 0.13543 | 0.07112 |
| 全链重原子回转半径，nm | 0.01665 | 0.05522 | 0.04974 | **0.01546** |

三项的单帧 PRISM 分数都高于兼容 MDGen。持久性在局部距离上得分最低。这个分母只有一个蛋白，14 个起点反映同一蛋白内的变化。每条路径归档前 13 帧及全长坐标哈希，仅在 0.4 至 4.8 ns 的 12 个正时间点计分。独立读取 4,956 个共同重原子，42 个任务窗重放 420 个主分数和单样本分数、504 个参考提前量。单独用 MDTraj 和显式几何公式核查兼容轨迹的 84 个分数，最大绝对差 3.4×10⁻⁸。[双样本与第一颗种子分数](../results/benchmark/mdgen_eigh_compat_6oz1_cohort_v1/readout_all/summary.json) · [逐窗预测及独立核验](../results/benchmark/mdgen_eigh_compat_6oz1_cohort_v1/readout_all/replay.json)

单张 A800 的 28 次生成调用合计 2,792.84 秒，单条 86.06 至 118.92 秒，峰值张量分配 15.67 GB，分配器峰值预留 23.33 GB。首条实际结果按 SHA256 复用，新增 27 条调用合计 2,696.99 秒。每条生成 99.6 ns 的重原子路径，供三个任务共同读出。同 42 个任务窗的单帧 PRISM 投影与随机数准备合计 1.938 秒，纯目标、固定辅助和静态 Projector 各自的双路径低维生成分别合计 0.0094、0.0083、0.0074 秒。[逐条生成与显存实测](../results/benchmark/mdgen_eigh_compat_6oz1_cohort_v1/summary.json) · [逐窗 PRISM 成本](../results/benchmark/atlas_external_expansion_v1/forecast.json)
