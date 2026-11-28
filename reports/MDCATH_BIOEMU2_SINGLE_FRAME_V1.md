# mdCATH 单帧 10 ns 距离路径的 BioEmu2 同窗对照

在两个预定的 mdCATH 320 K 开发蛋白上，BioEmu2 的等蛋白平均距离 CRPS 为 **0.09874 nm**，同起点持久性为 **0.09896 nm**，ATLAS R1 训练的三种子 PRISM 一步关系推进器均值为 **0.21306 nm**。两蛋白各自的 BioEmu2 与持久性排序相反。这组结果描述两种源外单帧部署在四个起点上的表现。原 T01 允许的完整历史模型及三帧短历史模型使用另一套观察协议。[预注册的样本与计分](../results/benchmark/mdcath_bioemu2_single_frame_v1/config.json) · [逐窗原始分数](../results/benchmark/mdcath_bioemu2_single_frame_v1/comparison.json) · [含前史的比较](MDCATH_NEURAL_PHYSICAL_TRANSFER_V1.md)

| 验证蛋白 | 残基数 | BioEmu2 | 持久性 | PRISM 三种子均值 |
|---|---:|---:|---:|---:|
| 1sknP00 | 74 | 0.07345 | 0.09737 | 0.18995 |
| 2lmeA00 | 105 | 0.12402 | 0.10055 | 0.23616 |
| 等蛋白均值 | | 0.09874 | 0.09896 | 0.21306 |

从已登记的六个未见 T01 开发域中按序列长度与名称选取前两个，固定 R0 的前两个原登记起点 16 和 43 ns；每起点沿用原任务的两对序列分位 Cα 距离，未来在 +1 到 +10 ns 的十个原生时点评分。每个蛋白的单次传播调用并行两个起点、各两条路径。下一步逐样本使用前一步生成的结构。PRISM 取完全相同的观测端点距离作为唯一坐标和参照，以 0.1 ns 步长自由生成 100 步后只读上述时点。三颗 R1 训练种子的两样本 CRPS 等蛋白均值分别是 0.20955、0.21018、0.21944 nm。原 T01 的观测协议、主样本数、训练模型均单独保留。本补充队列仅有两个独立蛋白，未计算总体胜率置信区间。[注册和实际运行入口](../scripts/v2_bioemu2_distance_control.py)

BioEmu2 使用作者提交 `6d1ca74`、本地预览版权重、匹配序列的本地 MSA、bf16 混合精度、平衡模式 EDM 采样器和 1 ns 连续传播。每个起点的全部共同重原子均来自许可单帧，未补造缺失原子。原 1sknP00 和 2lmeA00 的源帧分别与作者输入的 610 和 797 个原子一一对应，包括 3 和 2 项经原帧键长复核的 ILE CD/CD1 命名别名。首选本地 MSA 的查询把部分组氨酸写成 X，输入核查拒绝后改用已经存在、查询序列逐位正确的 MSA。集合、起点与规则在打开参考未来前保持冻结。外部模型额外读取 MSA，其预训练重叠仍未知，平衡传播接口也没有输入 mdCATH 温度的参数。[修正前的输入登记](../results/benchmark/mdcath_bioemu2_single_frame_v1/msa_preflight.json) · [第一蛋白原生记录](../results/benchmark/mdcath_bioemu2_single_frame_v1/1sknP00_native.json) · [第二蛋白原生记录](../results/benchmark/mdcath_bioemu2_single_frame_v1/2lmeA00_native.json)

单张 A800 上两蛋白各 10 次推进耗时 67.80 与 69.30 秒，模型加载一次耗时 7.06 秒，两个 MSA 编码各耗时 1.24 和 2.12 秒，张量峰值约 2.24 GB。PRISM 的逐查询 CPU 低维推进开销单独归档。两种模型生成的空间自由度不同。所有八条 10 ns BioEmu2 路径在打开原参考未来之前封存；独立程序逐步核对 80 个样本转移的前后状态、80 个原始参考读数，重放 24 个 PRISM 采样集合，复算 40 项窗口分数，最大差值 8.33 × 10⁻¹⁷ nm。[PRISM 原始路径及计时](../results/benchmark/mdcath_bioemu2_single_frame_v1/prism_forecast.json) · [独立审核](../results/benchmark/mdcath_bioemu2_single_frame_v1/audit.json)
