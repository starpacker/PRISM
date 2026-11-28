# ATLAS 前瞻确认队列

从全局 canonical test 中预先登记了 128 个独立来源成分，每个成分固定一个 ATLAS 蛋白。建册只用历史身份、静态序列与 PDB，以及轨迹文件的文件系统属性。另一次完整运行用系统调用跟踪记录全部文件打开请求，确认 XTC、HDF5 等动态文件打开尝试为零。任务风险分母、转变数、模型预测和确认分数均待最终模型与对照冻结后测量。[静态登记](../results/benchmark/atlas_confirmation_roster_v1/config.json) · [第二次运行和独立图遍历](../results/benchmark/atlas_confirmation_roster_v1/independent_audit.json)

## 如何隔离既有工作

在 ATLAS 和 mdCATH 全部 6,787 个系统上，由共同的 canonical 同源簇、完全相同的序列摘要或同一四字符 PDB 来源建图，按传递连通性整体排除。含 ATLAS test 的成分共有 184 个。56 个与已登记的历史实验或预留项目有交集。其余 128 个均通过本地 FastFolding 三个开发蛋白的静态同源筛查。若一个成分中含多个 ATLAS 条目，预先用固定哈希顺序取一个代表。筛查保留了所用历史清单和比较程序的版本；独立的广度优先遍历重现编号、成员与测试折归属。[筛查实现](../scripts/v2_freeze_atlas_confirmation.py) · [独立核验实现](../scripts/v2_audit_atlas_confirmation.py)

128 个蛋白均具有原 ATLAS 1–3 号副本的静态文件登记。共有 1,536 个主链扭转或接触查询和 256 个侧链换态查询。回转半径和共同起点的选择沿用已发表在本仓库的冻结协议。原始训练长度为 60–149 残基；本队列中 28 个蛋白位于该范围，5 个更短、95 个更长，总范围 41–1,144 残基。确认时以完整登记队列给出覆盖，并另报按原训练长度范围预定义的分层。源自训练折的同蛋白独立 R2/R3 开发结果单独保留。[训练长度来源](ATLAS_CLUSTER_SCALING_V1.md) · [三任务开发规范](ATLAS_PHYSICAL_TORSION_PROJECTOR_V2.md)

登记样本中有 5 个成分位于 MDGen 已发布训练/验证系统及其来源连通成分之外。外部模型只在通过其对应训练重叠筛查且时钟、原子和观察条件匹配的起点单列。现有单帧 MDGen 开发队列与此确认队列各自报告。[MDGen 开发对照](ATLAS_NATIVE_MDGEN_COMPARISON_V2.md)
