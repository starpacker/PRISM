# 原子任务对齐实验协议

主分析使用 mdCATH 的三帧历史，两个相邻保存帧间隔 1 ns。部署输入来自时间 t−2、t−1、t。每次自由推进 16 个 1 ns 步长。三处预设预测起点为第 2、36、68 ns。温度为 320、413、450 K。原始轨迹只读，所有衍生查询继承母轨迹切分。几何和事件任务各用本次冻结的终点 CRPS 和窗口 Brier。原版全局任务另按其第 2 ns 起点报告匹配历史结果。

## 样本与状态预算

| 协议 | 蛋白与 replica | 查询资格 |
|---|---|---|
| 训练 | 96 个域，R0、R1 | 已见查询，去除留出组合 |
| 选模型 | 16 个其他验证域，R3 | 预抽样每任务至多 36 条，两个种子同一批 |
| 新蛋白 | 48 个域，R4；排除既往测试组及所有训练和验证簇 | 已见查询规则 |
| 独立 replica | 训练中的前 24 个域，R4 | 已见查询 |
| 未见查询 | 同 24 个域，R3 | 每族留出的静态查询实例 |
| 未见组合 | 同 24 个域，R3 | 训练时留出的 β 片段恢复 |

每个槽最多选 8 个原子，四槽允许重叠。每槽生成两个标量，每条 GLE 样本在每步拥有 8 个位置、8 个速度样变量、8 个辅助记忆变量。槽支持在本次历史和生成过程中固定。槽间共享原子与交叉参照允许描述相对位置。映射的一般几何运算使用支持内部确定的原子参照和可学习点网络。任务 token 与操作区域由 DSL 给出，算子在此轮覆盖注册的十种查询类型。静态原子编号、四组硬选择、随机样本和建立选择时扫描的全蛋白成本均属于推理开销。生成阶段只访问保留状态、静态条件和新噪声。

首版只读取精确原子历史、元素、残基索引、操作区域及温度。第二版还读取 PDB 静态参考和原子名嵌入，在训练集使用固定原子选择的未来几何作为辅助标签，并用成对的等预算选择估计未来预测价值。两版各拟合 aligned、universal、markov、wide 两个种子。两版的差异涉及多个组件，整版的收益不宜单独归给某一组件。各方法以相同验证指标选架构并封存权重。wide 是全原子几何编码加同类动力学。direct 是同坐标历史的梯度提升树，observable 则使用真实任务量历史。二者都拥有温度、决策时刻和长度，observable 的额外任务观测在报告中单列。连续量的树基线返回八个条件分位点。persistence 用最近观测预测连续量，对“是否发生变化”的事件给零概率。

## 复现

在 worktree 根目录下，使用本机 Python 与 configs/local.toml 指向的数据。环境变量 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS 和 MKL_NUM_THREADS 在训练与评估时均设为 1。

```bash
python -m scripts.freeze_atom_alignment
python -m scripts.run_atom_alignment train
python -m scripts.refine_atom_alignment train
python -m scripts.refine_atom_alignment select
python -m scripts.atom_direct_nn train
python -m scripts.atom_secondary train
python -m scripts.run_atom_alignment evaluate
python -m scripts.analyze_atom_alignment
python -m scripts.interpret_atom_alignment
python -m scripts.export_atom_paths
python -m scripts.audit_atom_dynamics
python -m scripts.atom_direct_nn evaluate
python -m scripts.atom_secondary evaluate
python -m scripts.atom_legacy_comparison
```

权重、选择日志和 SHA-256 在 artifacts/atom_alignment。results/atom_alignment 包含冻结评估的原始预测、逐窗口评分、解释记录和配对统计。每个簇内先合并相同查询的训练种子，再合并蛋白内观测，最后给各序列簇等权。主检验要求未见蛋白上十项任务均优于全部六个注册对照，单侧符号翻转检验在 60 项比较内做 Holm 校正。独立 replica、新查询和新组合另行报告。

首帧参考对部分目标很重要。回转半径变化和片段距离变化依赖该 replica 首帧的分母，天然接触保持和跨区域接触丢失依赖该 replica 首帧的接触边，全局失稳依赖首帧的 DSSP 分类。observable 直接取得据此定义的最近三帧任务量。首版稀疏模型读三帧原子坐标，第二版另有静态 PDB；当出题时刻为 36 或 68 ns 时，二者均没有额外读取第 0 ns 的真实轨迹。由此形成的观测优势应与仅用坐标的对照分开解读。
