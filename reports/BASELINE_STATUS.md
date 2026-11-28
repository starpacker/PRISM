# Baseline 状态

| 方法 | 来源与本地版本 | 原生设置和当前证据 |
| --- | --- | --- |
| MDGen | bjing2016/mdgen，Aevum 版本 `81482a403b91c5a8437046da1d8d321ba97089cc`，MIT。ATLAS 权重 SHA-256 `bc90c66e7539f52c9d0514aeddd96c552061150a1eef3b10c120bc3aaff08015` | 单帧重原子生成，0.4 ns 间隔。首批两个蛋白、28 个起点，作者默认 250 帧与 13 帧各完成 56 条。前瞻扩展预登记 74 条，未修改实现完成 46 条，643 残基长链 1 条失败、27 条同形状未运行。单列分批求解兼容实现，在该长链 14 个起点完成 28/28 条并独立评分，GPU 调用合计 2,792.84 秒。所有配对均按前 4.8 ns 评分。[分协议结果与成本](ATLAS_NATIVE_MDGEN_COMPARISON_V2.md) |
| BioEmu2 | microsoft/bioemu2 本地源码 `6d1ca744fa8ed285edafae7b98da65205bf00fd3`，MIT，2.05 GB 本地 cache，独立 Python 环境，已有本地 MSA。实际 checkpoint SHA-256 为 `3b4ba9236b7b458f47b40b694847b6bb4110c744becd6d2c53de7b1d04c07a81`。 | mdCATH 的两个 canonical 验证蛋白已完成同初态十次 1 ns 传播，4 个起点各两条有序路径。等蛋白 T01 距离 CRPS 为 BioEmu2 0.09874、持久性 0.09896、ATLAS 关系核 PRISM 0.21306 nm。模型额外使用本地 MSA，预训练重叠未知。早期 1c7sA02 双步为单独的技术试验。[同帧比较](MDCATH_BIOEMU2_SINGLE_FRAME_V1.md)。 |
| ConfRover | ByteDance-Seed/ConfRover `30af5c3bfaee8497f8dfdf7f1c16097e843a0246`，Apache-2.0，本地 Aevum Python 3.10 环境。权重 SHA-256 `4ba22c4a83c21fc139b689cfb63ff48bbf451346ff3995d658cf158907f4c4c6`。 | PRISM 已从复用的本地作者 forward 示例生成两帧，原生示例 1.2 ns 间隔，1,079 重原子，GPU 约 143.5 s。ATLAS 匹配输入未运行。 |
| SPIB | tiwarylab/State-Predictive-Information-Bottleneck。相邻项目的 `baselines/spib.py` 实现 VAMP-2 加熵正则。 | 已离线安装核验后的 SPIB 1.1.0。M1 原生拟合和原生 lag 状态 rollout 完成。ATLAS 四系统中，一个原生 fit 和 latent rollout 成功，三个状态塌缩。本地重实现和 Task-SPIB 适配已在 4 系统独立 rollout。官方代码复现、原生 state/MSM kinetics 与训练 lag 网格仍缺证据。 |
| VAMP / tICA / PCA | PRISM 本地线性实现。 | M1 已用独立训练轨迹拟合投影。M2 已在 4 个 ATLAS 系统运行 latent rollout。v2 在 ATLAS T02/T04 的 8,156 个同窗加入单辅助标量对照，与 Projector 匹配观测前缀、自由推进时距和动态状态宽度。见 [线性同窗对照](ATLAS_LINEAR_CONTEXT_BASELINES_V1.md)。 |
| VAMP-CG | ClementiGroup/cg-mapping 论文与代码入口见计划。 | M2 同合法候选池的 VAMP-2 适配已实际运行。作者小体系复现 BLOCKED，归档未提供可确认的下载内容长度。 |
| ASCG | pak-group/ascg_m01。 | 作者示例 BLOCKED，已检查的目录中无可识别源码。可复用 mdCATH 的已核对力标签。 |
| AA reference、固定 CG、persistence | 原始 ATLAS、PRISM 固定映射与冻结读出。 | E0 已在 8 个蛋白实测。AA–AA 参考误差基线已对 12 个系统测量。 |

MDGen 稳定运行的本地 checkpoint 对应的源码版本发布了 1,266 个训练系统、39 个验证系统和 82 个测试系统。三份清单的系统标识及序列哈希全部与 PRISM 的 canonical 分组对应。ATLAS 三任务未见开发轨的 496 个共同起点中，454 个落在发布训练系统，14 个落在发布验证系统，28 个来自训练与验证序列簇之外的两个蛋白。独立 R2 的 226 个窗及 R3 的 240 个窗全部落在训练或验证系统。该结果核对了发布的清单，checkpoint 的完整历史训练日志尚未获得。原 0.1 ns 主轨和 2 ns 前缀单独保留。原生补充协议按单帧和 0.4 ns 输出进行同初态比较。[逐系统重叠审计](../results/benchmark/mdgen_atlas_multitask_overlap_v1.json)

28 个筛查后的初态从 7ead_A 与 6jpt_A 的已登记原轨迹只读提取，每个起点仅读取当前帧。按上游 Atom14 定义绑定 1,057 和 916 个重原子，使用其 Å 单位及 float16 存储。编码后的逐坐标最大误差约为 0.00155 nm。原子数组、起始帧和来源哈希均已归档，配对生成用各起点相对的 0.4 ns 网格。[初态配置](../results/benchmark/mdgen_atlas_multitask_anchors_v1.config.json) · [编码核验](../results/benchmark/mdgen_atlas_multitask_anchors_v1.summary.json)

MDGen 作者默认片段在扭转、局部重原子距离和 Rg 的两样本分数为 0.18423、0.07050 nm 和 0.02059 nm。在相同单帧条件下，持久性的对应分数为 0.19791、0.05076 nm 和 0.01579 nm。另从额外的未见开发系统中冻结共同起点，以独立分母扩展该比较。[主对照及短片段敏感性](ATLAS_NATIVE_MDGEN_COMPARISON_V2.md) · [新队列冻结](../results/benchmark/atlas_external_expansion_v1/summary.json)
