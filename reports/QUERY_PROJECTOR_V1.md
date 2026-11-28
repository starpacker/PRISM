# PRISM 精确查询投影对照

> 原子支持与绑定核验保留。此版使用的扭转算子后来修正，T02 物理值以独立 MDTraj 核验为准。[扭转角更正](ATLAS_T02_PHYSICAL_V2.md)

## 查询绑定

精确对照从已登记的 TaskSpec 编译一个目标变量及其物理原子支持。它只接收许可的已观测结构，返回可执行的映射、逐操作数和去重的原子索引、绑定哈希及采集和表示成本。修复了位置选择器的整数与字符串混用。零基位置现在按已选链的拓扑首次出现顺序解析，具名残基 ID 仍单独匹配。

## ATLAS 实测

在冻结的 111 条 ATLAS 训练、独立 R2 与未见开发轨迹上，各读入一个 2 ns 观测前缀。T02 主链二面角与 T04 接触共 **1,332 个查询实例**，全部与冻结登记的目标原子支持一致，和原标量算子的最大几何读出差为 **0**。在同一个前缀上交叉查询，6,882 对预期选不同支持的查询均发生支持变化，444 对共用几何的查询维持原支持。形成与断裂可以共用距离变量，同时按各自阈值方向读出未来事件。

这组对照验证了任务描述到原子支持和物理读出的绑定。完整输入仍通过只读加载器，坐标采集需求和实际输入大小分别记录。后续学习式 Projector 的价值要靠同预算下的独立自由路径分数判断。[冻结配置](../results/benchmark/query_support_atlas_v2.config.json) · [逐查询与交换核验](../results/benchmark/query_support_atlas_v2.json)

## 复现

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.v2_audit_query_support --out results/benchmark/query_support_atlas_repeat.json
```
