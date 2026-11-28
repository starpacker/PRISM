# ATLAS T04 · 固定目标条件辅助量的独立生成复验

## 合同

复用联合 T03/T04 的 120 个 R1 蛋白簇拟合及其冻结推进器。每个风险窗固定原任务的目标距离、阈值 0.8 nm、方向和连续两帧驻留。21 个许可观测帧覆盖 2 ns。末两帧必须严格处于事件阈值的另一侧，资格只从前缀求得。起点间隔 71 帧。推理从原生 XTC 逐窗读取许可前缀，检查原生物理时间戳与冻结文件身份。参考标签在独立提交预测和校验封存后载入。[冻结实验](../results/benchmark/atlas_v3_conditional_auxiliary_t04_v1/config.json) · [预测封存](../results/benchmark/atlas_v3_conditional_auxiliary_t04_v1/seal.json)

H3 保存三帧目标距离，H4 保存四帧。attention、pooled、blind、训练期 typed finite、最近物理候选、错区均保存同样三帧目标和一个当前辅助样本。H3 用 24 字节，其余组用 32 字节。错区沿同方向的下一登记接触任务评分，选择相同类型的辅助算子，仍推进原任务的目标。typed finite 在 R1 选定的规则用于所有开发窗口。各组共用同一任务无关推进器、三颗种子与每颗 32 条随机路径，以 0.1 ns 生成 50 个未来样本。主结果保持原 T04 5 ns 终点事件 Brier，先计算种子 Brier，再按窗口和蛋白簇等权。多时距输出保存为诊断。映射地址和支持逐窗存档，序列化控制开销没有计入 24/32 字节的动态状态。[R1 拟合](../results/benchmark/atlas_v3_conditional_auxiliary_v1/fit.json) · [预测与布局](../results/benchmark/atlas_v3_conditional_auxiliary_t04_v1/forecast.json.gz)

未见蛋白的 R1 轨道与训练簇分离。独立 R2 和 R3 分开报告，二者对应每轨 30 个已见蛋白的独立轨迹。旧 VAR 和直接 HGB 按同一风险窗身份匹配，用 21 帧较长历史作为强对照。确认集保持封存。[原 R3 口径](ATLAS_PROJECTOR_R3_V1.md) · [旧 T04 首达研究](ATLAS_T04_PASSAGE_MEMORY_V1.md)

## 原任务终点事件 Brier

未见蛋白、R2 和 R3 分别纳入 51/30/30 个蛋白簇、2,297/1,323/1,323 个风险窗和 999/702/664 次事件。4,943 个资格窗口均与独立存档键和事件方向匹配，零预测失败。区间为 5,000 次配对蛋白簇自举，逐项未作多重比较校正。[逐窗结果](../results/benchmark/atlas_v3_conditional_auxiliary_t04_v1/scores.json.gz) · [分轨统计](../results/benchmark/atlas_v3_conditional_auxiliary_t04_v1/summary.json)

| 布局或历史 | 未见蛋白 | R2 | R3 |
|---|---:|---:|---:|
| H3 | 0.31390 | 0.26530 | 0.28382 |
| H4 | 0.29129 | 0.24860 | 0.26693 |
| attention H3+H1 | 0.31378 | 0.26557 | 0.28363 |
| pooled H3+H1 | 0.31371 | 0.26558 | 0.28372 |
| blind H3+H1 | 0.31378 | 0.26557 | 0.28372 |
| typed finite H3+H1 | 0.31375 | 0.26474 | 0.28401 |
| 同方向错区 H3+H1 | 0.31380 | 0.26555 | 0.28362 |
| 最近候选 H3+H1 | 0.31437 | 0.26558 | 0.28397 |
| 归档 VAR21 | 0.17965 | 0.17566 | 0.19664 |
| 归档直接 HGB21 | 0.17155 | 0.16699 | 0.17563 |

attention 比等存储 H4 的 Brier 高 0.02248 [0.01825, 0.02688]、0.01697 [0.01346, 0.02108] 和 0.01669 [0.01228, 0.02111]。attention 减 H3 为 −0.00013 [−0.00042, 0.00016]、+0.00027 [−0.00009, 0.00066] 和 −0.00019 [−0.00052, 0.00012]。attention 对同方向错区和 typed finite 的差值绝对值都不到 0.001，未达到 0.01 的登记门槛。错区改变了 830/462/493 个窗口的辅助映射；typed finite 规则选用远区的距离算子，与 attention 的硬映射均不同。attention 在 4,922/4,943 个窗口上选择角度。它与 pooled 在 4,426 个窗口选择相同映射，与 blind 在 3,508 个窗口选择相同映射。排序变化产生的自由路径收益很小。[配对效应与硬布局](../results/benchmark/atlas_v3_conditional_auxiliary_t04_v1/summary.json)

attention 的 5 ns 平均事件概率为 0.775、0.781、0.774，实际发生率为 0.450、0.542、0.510；同一推进器的 H4 概率为 0.748、0.756、0.749。形成和断裂分别核分时，H4 的 Brier 在三轨仍低于 attention。这个共享推进器的终点事件概率高估约 0.24–0.33，限制了这一轮对候选变量价值的解释；现有证据支持等存储的目标历史优势，辅助量发现门槛未通过。[事件曲线与方向统计](../results/benchmark/atlas_v3_conditional_auxiliary_t04_v1/summary.json)

联合 R1 检查点原训练耗时 31.00 秒、131.43 worker 秒。本轮无重拟合。预测 38.46 秒、564.28 worker 秒，attention 生成及读出累计用时 31.86 worker 秒，H3 为 20.29、H4 为 21.76 worker 秒。读取和布局选择计入总时间。独立核分耗时 4.47 秒。结果限于曾使用的本地开发集和当前固定推进器；确认集、外部来源及新训练均未执行。[冻结训练](../results/benchmark/atlas_v3_conditional_auxiliary_v1/fit.json) · [分轨费用与哈希](../results/benchmark/atlas_v3_conditional_auxiliary_t04_v1/summary.json)

源码 checkpoint 为 `4e5e81e`，预测封存提交为 `c546ad1`。全仓 434 项测试通过。[工件 SHA-256](../results/benchmark/atlas_v3_conditional_auxiliary_t04_v1/SHA256SUMS)
