# PRISM — What to Keep and What to Remember
## Research Design v2.0：任务条件化的渐进式物理变量发现与动力学记忆

2026-11-27 · 研究设计与实施规范 · Proposed, not experimentally validated

后续架构讨论见 [PRISM Research Design v3.0](PRISM_Research_Design_v3.0.md)，重点是任务与蛋白的双编码对齐、逐步生成物理变量及独立的停止规则。

## 0. 研究目标与继承关系

PRISM 研究的是：给定蛋白质、有限的已观测历史、科学预测任务和计算预算，如何自动构建一组最小而充分的物理粗粒化变量，并确定演化这些变量所需的历史记忆。最终使用共享权重在冻结的未见蛋白上独立生成随机未来轨迹，检验任务预测、动力学闭合与成本的综合优势。

本设计继承 v1.1 的 task-conditioned projector、随机动力学、空间–时间 Pareto 前沿、固定映射对照和 oracle 验证顺序。主要变更：将仅学习 bead 聚合的映射扩展为可组合、带类型的物理变量定义；使用 autoregressive proposer 渐进生成变量；增加 FastFolding 作为折叠动力学挑战；明确区分初始化观察与演化记忆。不是要求删除原有 bead 路线，bead 仍是合法算子和基线。第一版不引入无限制符号程序搜索、全原子 decoder 或大型预训练模型。

核心科学假说（待检验，而非已证明）：

- H1：相同蛋白质面对不同任务，最有效的低维表示不同；相同任务面对不同蛋白质，最佳变量的支持区域和类型也可能不同。
- H2：在有限预算下，物理变量选择和历史记忆存在可量化的互补与替代关系；联合优化优于分别优化。
- H3：具有可执行物理定义的变量生成器能在新蛋白、新目标区域和新任务组合上迁移，在匹配信息预算和预测质量下获得更低成本，或在匹配成本下获得更好的随机动力学预测。

不要求所有任务必然存在低维充分表示；不能做到时应该报告不可闭合、预算不足或数据不足，而不是强行声称成功。

## 1. 数学问题与信息合同

令 $X_t\in\mathbb R^{N\times3}$ 为可观测原子坐标，$G$ 为静态拓扑、原子/残基身份、质量和允许的参考结构，$c$ 为温度、采样间隔、力场等已知条件，$\mathcal T$ 为 Task DSL。全微观状态还可能包括动量、溶剂等不可观察量，因此全原子坐标也未必构成马尔可夫状态。

$$ (M,H)=\Pi_\theta(G,X_{t-W:t},c,\mathcal T,B),\qquad z_k(s)=\mathrm{Exec}(M_k,X_s). $$

- $W$：Proposer 初始化可见的真实原子轨迹时长，主协议建议 2 ns；另设单帧协议。不同数据集可见帧数不同，必须报告。
- $H$：动力学实际保留的粗粒化帧数，物理历史时长为 $(H-1)\Delta t$。初始化必须满足 $(H-1)\Delta t\le W$，除非明确另设更长输入协议。
- $M=(M_1,\ldots,M_K)$：固定的变量定义。每个定义可输出一个或多个分量；总有效维度 $d=\sum_k d_k$，不以变量数量 K 冒充维数。
- $Z_s=(z_1(s),\ldots,z_K(s))$；所有动态状态均来自这些变量及其合法历史。共享动力学允许读取静态图、条件、任务和量化后的映射定义，不得读取额外动态 encoder embedding、真实未来或滚动真实坐标。

目标是最小化成本，同时满足任务充分性与闭合约束：

$$ p(Y^\mathcal T_{t+1:t+L}\mid X_{\le t},G,c,\mathcal T)\approx p(Y^\mathcal T_{t+1:t+L}\mid Z_{t-H+1:t},M,G,c,\mathcal T). $$

$$ p(Z_{t+1}\mid X_{\le t},M,G,c)\approx p(Z_{t+1}\mid Z_{t-H+1:t},M,G,c). $$

这里的充分性相对于可观察微观历史，不是相对于不可获得的真实相空间。严格地说，一个 task-sufficient statistic 不必自身动力学闭合；PRISM 同时要求二者。Mori–Zwanzig 投影解释了为什么被舍弃的自由度通常会留下记忆与噪声，而不保证任意有限 H 足够 [4]。

### 1.1 预算

建议记录 $C=(d,H,dH,b_M,b_{state},FLOPs,t_{init},t_{step})$：空间维数、帧数、显式历史存储、映射编码比特、额外隐状态比特、计算量、初始化时间与每步时间。报告完整 Pareto，而不是只用 K。

若 M 根据当前窗口产生，M 的选择本身可能泄露当前构象（通过高精度权重编码全部原子信息）。必须限制组支持大小、量化权重/参数、限制程序长度，记录 b_M；任何动态隐藏状态均计入成本。设置仅静态 G 生成映射的对照、M-only predictor 和同蛋白同任务跨窗口 mapping 交换实验，检查 side channel。允许 mapping 因初始状态改变，但一条 rollout 内固定；初始参考结构若来自动态帧，也应计入动态信息预算，不能假装静态。

## 2. Task DSL：描述科学问题，不提供答案

任务由可执行目标语法而不是离散任务 ID 定义：

```yaml
observable:
  op: cavity_volume
  region: [45, 46, 49, 82, 85, 91] # 示例编号，非真实蛋白
  anchor: reference_site
  units: angstrom^3
prediction:
  type: first_passage
  threshold: 150
  direction: above
  dwell_ns: 0.2
  horizon_ns: 20
condition:
  temperature_K: 300
budget:
  max_dim: 8
  max_history_ns: 2
  max_program_nodes: 32
protocol:
  observed_history_ns: 2
  stride_ns: 0.1
```

DSL 有三层：Observable AST（距离/角度/接触/体积/参考构象相似度等）、Prediction AST（未来值、路径、阈值事件、首次到达、驻留、占据、多目标逻辑）、Constraints（预算、时间尺度、误差目标、条件）。任务编译器只允许静态参考或已观测历史中的锚点；不得引用测试未来定义目标区域、阈值或归一化。独立 evaluator 在真实轨迹计算标签，不使用模型输出替代真值。

任务编码：算子 token + 数值参数编码（对时间、距离等用单位一致的连续编码）+ AST tree transformer + 对目标原子/残基的 pointer mask 与区域 embedding。任务 token 对全蛋白节点进行 cross-attention，目标区域仅是软锚点，不限制候选区域。组合任务共享 AST 原语，例如 `AND(hit(contact), hit(torsion))`，支持未见阈值、未见预测形式组合；全新不可执行 observable 不宣称 zero-shot。

避免 shortcut：同一蛋白/窗口采样多个不同目标、同一任务族随机选择不同区域、同一目标变化 horizon/threshold/budget。训练 batch 中同时出现这些反事实配对；不依赖数据集 ID 作为任务代理。评估时交换任务条件、交换 mapping 而保持目标读出正确，检验任务依赖是否真实。

## 3. Proposer：共享权重，逐步提出变量

### 3.1 表征与动作

Protein Encoder：几何 GNN/SE(3) 不变或等变网络（初始可使用 residue graph + 原子局部图）；包括原子类型、键、序列位置、稀疏空间邻居。History Encoder：共享时间编码器对 W 中抽样的几何特征进行编码，输出局部均值/波动/滞后相关等可学习特征；不得在 rollout 访问该高维动态表示。Task Encoder：第 2 节的 DSL 编码。Existing Mapping Encoder：将先前选出的变量定义、历史预算、必要的已观测值摘要编码为 set tokens。

$$ c_k=\mathrm{CrossAttn}(e_\mathcal T, h_{G,W}, e_{M_{<k}}, e_B,c). $$

$$ \pi_\theta(a_k\mid c_k)=\pi_\theta(\mathrm{STOP/ADD/BUNDLE}\mid c_k)\,\pi_\theta(o_k\mid c_k,a_k)\,\pi_\theta(S_k\mid c_k,o_k)\,\pi_\theta(w_k,\eta_k\mid c_k,o_k,S_k). $$

STOP 无后续参数；ADD 选算子、参数与若干 atom/residue groups；BUNDLE 为后期允许成组新增的动作。对组采用 pointer 或 sparse top-k attention，权重非负归一化（线性 signed mode 另有类型）；组可重叠、可非局部，不强制每个原子归属唯一 bead。组大小、程序深度、单位、旋转性质由 grammar mask 限制。初期先 residue-level 指针，再选对应原子，避免枚举 O(N²) 原子对或 O(N⁴) 四元组。

每次生成的 MappingSpec：

```yaml
id: z_003
operator: distance
args:
  - {op: center, atoms: [12, 18, 21], weights: [0.25, 0.5, 0.25]}
  - {op: center, atoms: [99, 102], weights: [0.5, 0.5]}
output: {type: scalar, unit: angstrom, dim: 1}
parameter_precision: fixed_point
provenance: {grammar: v1, proposer_checkpoint: sha256_placeholder}
```

实际系统需存储稳定 atom IDs、拓扑 hash、单位、有效域、维度、量化策略、依赖节点、编译版本和 provenance；示例权重仅说明接口。

### 3.2 渐进生成与价值评估

定义已优化动力学/读出下的综合 held-out 代价 $J^*(M,H)$，训练阶段的候选新增价值：

$$ A^*(a_k)=\min_H J^*(M_{<k},H)-\min_H J^*(M_{<k}\cup a_k,H). $$

用独立时间块的未来标签估计此值，不能把同一 future 同时用于拟合候选 predictor 和计算 oracle 收益；真实测试 future 不得用于选择任何变量。Critic $Q_\omega(c_k,a)$ 学习预测收益及不确定性。推理时依据 Q、剩余预算和可预测误差停止；达不到任务要求时输出 `insufficient_budget` 或 `low_confidence`。不要仅凭新增变量收益小就宣称充分性。

训练算法（第一版）：

```text
for episode in train:
    parse task, sample observed prefix and disjoint labeled future windows
    build legal candidates from static geometry and observed prefix only
    sample / beam-search candidate sets under d,H,program budgets
    score with stable shared dynamics + readout, using held-out training blocks
    record candidate scores and Pareto-superior sequences
train proposer with imitation / ranking loss; train utility critic
alternate updates of shared dynamics and proposer with frozen target critic
harden discrete choices; re-evaluate and fine-tune under hard mapping
```

候选搜索由训练数据提供监督，不是手工标注正确 CV。第一阶段的固定候选库是训练脚手架，不是最终 Proposer 的全部搜索空间。共享动力学需在随机合法 mapping/不同 K,H 上训练，避免 critic 只偏好先见过的映射。用 soft assignment 或 straight-through Gumbel（必要时）训练组选择；对离散动作优先 imitation/ranking、后期再考虑 REINFORCE/PPO。若训练无效，先与强 beam search 比较，不直接加 RL。

### 3.3 协同变量与避免贪心陷阱

不要求各 z 单独预测目标，也不强制正交；真正价值是联合预测与条件边际贡献。对于 XOR / 门控型机制，两个变量单独无信息，组合却足够。用 beam width 4–8（初始建议）、两变量 bundle、backward deletion 与 swap；在合成小系统做穷举 oracle，量化贪心 regret。模型可添加 target observable 本身（合法且重要的基线），也必须学会在其历史不够时添加驱动变量。若 target-only 就足够，不应为了可解释性强行保留更多。

## 4. Operator grammar：表达能力、物理性和可扩展性

### 4.1 核心原则

区分目标 observable registry 与 representation operator registry：前者能精确计算标签（允许非可微、较昂贵的工具），后者负责构造低维变量（尽量连续、可微、易演化）。两者可有重叠，但不能把每项任务都硬编码成专用 CV；target-only 对照必不可少。

采用 typed compositional grammar 而不是给 pocket/folding/allostery 分别写一个 encoder。

| 类别 | v1 可执行原语 | 输出/用途 |
|---|---|---|
| 索引与选择 | atom/residue/group, sparse weights | 可复用支持集，不是动态状态 |
| 聚合 | center, mass_center, weighted_sum, relative_vector | point/vector，集体位置 |
| 基本几何 | distance, dot, norm, cross, angle, torsion | scalar/vector；角用 sin/cos 或圆周概率 |
| 非局部联系 | soft_contact, softmin_distance, weighted_pair_pool | 局部/远端耦合 |
| 形状 | gyration, covariance eigenvalues, anisotropy | 形状与集体紧致性 |
| 基础组合 | add/subtract, product, safe_ratio, smooth nonlinear basis | 无量纲化后的组合；类型检查 |
| 参考结构 | local_frame projection, aligned displacement/mode projection | 可选；固定参考与坐标规范 |
| v1.1 扩展 | soft occupancy field, local density moments, probe accessibility, bottleneck proxy | 空腔与表面拓扑的近似 |
| v2 实验扩展 | registered differentiable field/connectivity operations, bounded residual CV | 复杂几何/残差诊断，不作为默认成功结果 |

所有 scalar CV 应满足平移、适当旋转不变性；相对位移向量/局部框架可等变，输出动力学必须遵循相应变换。不可仅用距离忽略手性：镜像点云的全距离矩阵相同；需要 signed torsion 或 scalar triple product 等定向量。局部框架退化、特征值简并、周期边界、角度绕回、分母接近零均需处理。不要直接给不同单位量做无意义加法。对相对姿态可用旋转群表示而非欧拉角裸回归。

### 4.2 能否证明算子足够？

对非退化固定 N 的构象，完备的内部坐标（或完整带标签距离及手性信息）可以区分 SE(3) 等价类；这仅说明在完整几何输入和足够表达能力下可以近似连续构象函数，不意味着小维度、小程序或有限历史对任意未来任务都充分。蛋白质的溶剂、动量、配体和稀有状态也可能不可观察，增加算子无法创造缺失信息。

采用三层覆盖检验：

1. **静态表达 oracle**：给定足够宽的程序搜索及同等 d，拟合当前 observable，检查 grammar 能否表达所需几何；和自由 neural latent、全原子 teacher 以及直接 observable 对照。
2. **动态表达 oracle**：在已知任务的训练/验证数据上搜索 M,H 并重新拟合动力学；测试 future 标签永不用于选择。若静态 oracle 成功而动态失败，优先排查缺失驱动变量、记忆和动力学容量。
3. **可观测性上界代理**：使用同样 W 的高容量全原子预测器、长历史对照与多次训练估计可预测程度；它是实证参照而非严格上界。若所有方法都失败，检查事件覆盖和观测限制，不据此断言算子缺失。

先对比固定几何原语、组合 grammar、field 扩展、unrestricted neural mapping。只有确认 grammar 存在可重复的表达缺口（而非搜索/优化/标签误差）时才注册新算子。新算子需独立测试、梯度/对称性测试、成本审计，版本冻结；不得依据冻结测试结果反复修改 grammar 后继续把该测试称为 held-out。

### 4.3 旗舰任务：隐蔽口袋开闭

一个口袋的未来开闭可能依赖入口距离、侧链扭转、铰链运动、远端接触，以及非局部的空腔连通性。仅使用两个质心的距离不够，但不必把“口袋开闭预测器”写成 operator。

可在锚定局部框架中构造平滑占据场：

$$ \rho_X(u)=\sum_i \alpha_i\exp(-\|u-r_i\|^2/2\sigma_i^2),\quad v_X(u)=\mathrm{sigmoid}((\rho_0-\rho_X(u))/\eta). $$

在固定局部网格上对 v 做体积、方向矩、入口截面、软瓶颈聚合。注意：空体积不自动等于可达空腔；连通性/可达性需从边界 flood fill、探针路径或 soft connectivity 单独评估，网格及参考框架的成本计入计算。v1 可先使用 softmin 距离与 soft contacts，不保证所有口袋都可表达。若参考 observable 使用 MDpocket/独立网格方法 [5]，应检查与 surrogate 的一致性及阈值敏感性。

示例（仅是假想可发现变量，不是监督答案）：z1 入口宽度，z2 关键侧链扭转，z3 远端界面接触，z4 局部空腔方向矩。任务目标是 first opening 或 open/close transition path；模型必须在起始关闭、未来未见的条件下产生概率及轨迹。开放位点若由 holo 结构给出，需明确是 site-conditioned 任务且所有对照使用同一参考；若用未来开口帧发现位点，只能作为探索性 retrospective oracle，不能计入零样本主指标。

## 5. 随机动力学与训练目标

将 mapping variables 视为异质 token：静态 token 含算子类型、单位、原子支持集、支持集之间的静态图关系；动态 token 只含 z 历史。共享 set/graph transformer 处理可变 K；时间编码使用显式有限窗口或受预算限制的记忆状态。初始实现使用对角/低秩随机转移或条件 mixture density，随后按需要增加联合分布。角度用 circular density 或单位圆，非负量采用合法支持；处理相互约束的 CV，不能把不可能的组合当作有效构象。

$$ Z_{s+1}\sim P_\psi(\cdot\mid Z_{s-H+1:s},M,G,c,\mathcal T),\quad \hat Y_s\sim R_\xi(\cdot\mid Z_{s-H+1:s},M,G,c,\mathcal T). $$

Readout 只能读合法 CG 状态和静态条件。可执行 target 若被保留，则直接读出；其余用受控容量读出。不要引入独立高容量未来轨迹预测器绕开 latent dynamics。训练时可 teacher force；正式 rollout 只能自回归生成。路径事件从生成的 observable 序列计算，非逐帧独立事件头替代轨迹。对观测噪声较大的 readout 使用路径一致的随机输出或联合轨迹分布，避免人为制造高频穿越事件。

$$ J=\mathcal L_{task}+\alpha\mathcal L_{closure}+\beta\mathcal L_{rollout}+\lambda_s C_{space}+\lambda_h C_{history}+\lambda_m C_{spec}. $$

- Task：未来值 NLL/CRPS、事件 Brier/NLL、离散时间 survival loss（右删失）；多任务按验证集尺度归一化，报告各任务原始单位。
- Closure：同一 M 下比较仅 CG 历史与额外全原子历史条件预测 Z_next 的 held-out NLL 差；用独立、容量足够的 probe，校准后报告正负差，不把一个弱 probe 的低差值当闭合证明。再比较 H 增加后的 residual autocorrelation。
- Rollout：多步 observable 分布、滞后相关、转移、first-passage、驻留；对非平衡折叠/高温展开不强行匹配稳态。
- Cost：实际维度、历史状态、mapping 比特和运行时间；预算是硬限制，损失权重为预注册验证集选择。

不同任务可以选择不同 M，但同一 mapping 在不同任务下的微观过程不应被预测任务改变。做 task-invariance control：去掉 dynamics 中的任务 token（保留 M）或同 mapping 跨任务重放，防止任务改变真实物理规律；主方案优先将任务用于选择与读出，动力学仅在确有条件信息时接收任务。

## 6. 数据集角色与任务生成

### 6.1 数据现实

| 数据源 | 公开原始版本 | PRISM 角色 | 限制 |
|---|---|---|---|
| ATLAS [1] | 1390 chains，3×100 ns，300 K，完整版本 10 ps 采样（另有约 100 ps 降采样） | 主要共享训练、局部及中尺度任务、未见蛋白测试 | 许多轨迹仅在天然态附近波动，不保证折叠或隐蔽口袋事件 |
| mdCATH [2] | 5398 domains，5 温度×5 replicas，320–450 K，1 ns 采样，平均约 464 ns | 跨蛋白、跨温度、长时间尺度与热展开任务；可作为第二训练源并留独立测试域 | 不能以 1 ns 数据检验 ps 事件；高温动力学不能外推为 300 K 真实动力学 |
| FastFolding [3] | 若为经典 DESRES 数据：12 种快速折叠蛋白、原始模拟 100 μs–1 ms | 小样本旗舰挑战：折叠/解折叠路径、动力学记忆、跨数据源迁移 | 实际本地版本、原子覆盖、时间间隔、温度、轨迹数均未确认；不因公开数据描述假定本地拥有全部 |

第一步只检查本地现有数据，建立 manifest，不进行大规模下载。每条 trajectory 记录 protein_id、sequence_hash、fold/family、atom mapping、replica、condition、actual stride、length、coordinate unit、PBC、reference availability、source checksum。若文件仅 Cα，不允许生成侧链/原子口袋任务。统一重建 PBC 连续坐标、原子顺序、物理单位；不要跨数据源直接拼接时序或假定等同力场。

### 6.2 任务库：18 类可由已有坐标构造的科学任务

下面的窗口和阈值是建议初值，不是已核实存在的事件。任务生成器按实际采样率、原子覆盖、事件数量和训练集统计过滤。A=ATLAS，M=mdCATH，F=FastFolding。预测类型可按合法任务组合为 future path / hit / dwell / state transition；同一 observable 不应重复计为独立科学发现。

| ID | Observable / 任务 | 目标与标签 | 优先数据 | 建议 horizon |
|---|---|---|---|---|
| T01 | 残基对距离 | 连续未来轨迹、距离分布 | A/M/F | 0.5–10 ns (A)，5–50 ns (M) |
| T02 | 局部 backbone 扭转 | phi/psi 圆周轨迹、构象 basin 转移 | A/F | 0.1–5 ns (A) |
| T03 | 侧链 rotamer 跃迁 | chi1/chi2 basin、首次转换；需要侧链原子 | A/F | 0.5–10 ns (A) |
| T04 | 局部接触形成/断裂 | 指定原子/残基对的距离阈值与持续时间 | A/M/F | 1–20 ns (A)，5–50 ns (M) |
| T05 | 氢键形成/断裂 | donor/acceptor 距离角度定义；缺 H 时明确近似 | A/F，M 慢过程 | 1–20 ns (A) |
| T06 | loop motion | 对稳定核心对齐后的指定 loop displacement | A/M | 1–20 ns (A)，5–50 ns (M) |
| T07 | 局部二级结构变化 | 固定片段 DSSP 类别、helix/strand fraction | A/M/F | 1–20 ns (A)，10–100 ns (M) |
| T08 | 局部柔性 | 未来窗口相对核心的 RMSF/波动分布 | A/M | 5–20 ns (A)，10–100 ns (M) |
| T09 | 结构域/子域张合 | 域间距离、hinge angle、相对姿态轨迹 | A/M（存在合适域时） | 5–50 ns (A)，10–100 ns (M) |
| T10 | 长程接触网络重排 | 远距离序列区域接触数/状态转换 | A/M/F | 5–50 ns (A)，10–100 ns (M) |
| T11 | 整体紧致性 | Rg、形状各向异性与阈值首次到达 | A/M/F | 5–50 ns (A)，10–100 ns (M) |
| T12 | SASA/界面暴露 | 指定区域溶剂可及面积（几何定义） | A/M/F（完整原子） | 1–20 ns (A)，5–50 ns (M) |
| T13 | 口袋入口开闭 | 指定入口的几何距离/截面积；不等同 cryptic pocket | A，M 慢过程 | 1–20 ns (A) |
| T14 | 隐蔽口袋出现/消失 | 独立 cavity + accessibility evaluator；first hit、dwell、路径 | A/M 中合格子集 | 5–50 ns (A)，10–100 ns (M) |
| T15 | Native contact formation | Q 与局部 native contact fractions；参考结构合法可见 | M/F | 10–100 ns (M)，F 数据驱动 |
| T16 | 热展开 | Q、Rg、二级结构定义的持续展开事件及 survival | M | 20–200 ns，按轨迹长度裁切 |
| T17 | 折叠/解折叠 first passage | native Q + RMSD basin，hysteresis 与 dwell | F（A/M 不默认可用） | 按训练轨迹转移时间分位数，候选 0.1–10 μs |
| T18 | 折叠路径与协同事件 | helix/contact 形成顺序、联合 first hit、transition path duration | F，M 展开变体 | 按转移路径时长及观测窗口确定 |

注：T13 是低难度 pocket proxy，T14 是真正空腔几何预测挑战（不证明可成药性）。T10 的非局部相关不等同因果变构；现有无配体/无干预轨迹不能验证药物结合、亲和力、因果变构、真实折叠速率等超出证据的问题。T16 只评价指定模拟温度下的展开动力学，不视为实验热稳定性。FastFolding 温度和时间尺度不得用猜测填充。

### 6.3 主训练任务与旗舰测试

优先主训练 T01/T02/T03/T04/T06/T07/T09/T10/T11/T12/T15。重点是同一蛋白同时具有多个可比较任务，而非每个数据集只做一类任务。T13/T14 在独立筛选之后进入主任务库或保留为挑战，T16–T18 验证长程机制。建议首批 ATLAS 50–100 条链，mdCATH 100–200 domains（先按存储与事件盘点调整），FastFolding 全部本地可用系统用于预定义拆分。先抽样缓存少量 observable，按需读取原始数据，不转换全部数据、不额外下载大型 checkpoint。

推荐三个主论文任务：

A. 同蛋白的 local vs collective：分别预测局部 rotamer/loop 与远端接触/hinge，证明表示确实随任务改变，并与匹配预算的 universal encoder 比较。

B. Pocket gate：给定已知目标区域，预测起始关闭后的开放概率、首次到达与开闭路径；比较目标 observable-only、人工局部 CV、自由 neural encoder、PRISM；远端变量消融仅证明预测贡献，不直接声称因果。

C. Folding path：用共享模型在冻结未见 fast-folding 蛋白上生成 native contact 与二级结构的随机路径，比较固定 K,H、可变 H 与联合选择。若未见蛋白转移失败，分开报告训练内蛋白的跨时间/replica 与真正零样本结果，不能混写。

### 6.4 Task factory 与事件筛查

任务从合法参考结构、已知拓扑及训练历史候选采样。训练数据可用于检查任务难度、阈值、事件比例；冻结测试任务在揭示未来前由同一规则生成。标签独立计算；不得用测试未来筛选出只包含正事件的窗口。可以有事先明确的 benchmark enrichment：用独立 discovery replica / 外部结构确定候选口袋，再在独立 test replica 验证；无独立数据的回顾性筛选单独列出。

事件采用固定 hysteresis（open/close 不同阈值）和 dwell，记录删失、起始状态与有效事件数。对于稀有事件，建议先在开发集筛查：每个任务族至少 10 个蛋白、总计 50 个相对独立事件（可按自相关间隔和 episode 去重）；这是计划门槛，不是保证。样本不足时只列案例与置信区间，不支撑总体结论；FastFolding 小样本按蛋白逐个报告，不强行套 10 蛋白门槛。对测试集仍报告无事件和删失任务，不用未来重新挑选。负例必须来自同分布的 eligible windows，避免不同数据集/蛋白 ID 直接决定标签。

### 6.5 时间尺度与初始化协议

- ATLAS 主协议：0.1 ns stride（若本地完整 10 ps 可保留更快任务单独 track），W=2 ns 时 21 帧（含两端）；候选 H={1,2,4,8,16,21}。未来 horizon 可从 1/5/10/20 ns 起步。
- mdCATH：1 ns stride，W=2 ns 只有 3 帧，H<=3。另开 long-history track，例如 W=16 ns，H={1,2,4,8,16}；不得与主协议不加区分比较。
- FastFolding：先读取真实 stride。主协议若不足以提供多帧，使用单帧或少帧且如实报告；另开按固定物理时间与折叠过程尺度的长历史 track，不能把 8 帧跨数据集当同一物理记忆。
- 跨源比较只在相同物理 stride、温度/条件合法匹配或明确 transfer 设定下成立；如用统一 1 ns stride 牺牲快事件，需要独立报告。

## 7. 数据划分与泛化实验

先按 protein sequence / family / fold 建立跨数据集去重图（建议序列 identity 30% 并检查 coverage 与结构分类），再 group split（建议 70/15/15，最终按数据量冻结）；同蛋白、同源簇与其 replicas 不得分跨 train/test 的主泛化实验。所有归一化、阈值、候选 grammar、超参只用训练/验证确定。独立 replica 测试可另设同蛋白 task 专用基线，不与零样本混淆。

| 评测轴 | Train→Test | 回答的问题 |
|---|---|---|
| Protein OOD | seen task family → unseen protein/fold | 是否能生成新蛋白 mapping |
| Region OOD | 同类型任务 → 新区域 | 是否理解 task arguments，而不是记住残基 ID |
| Task composition OOD | 已见原语 → 未见合法组合 | 是否理解任务 DSL 组合 |
| Horizon/budget OOD | 训练网格 → 未见中间值/外推值分别报告 | 是否理解时间与预算 |
| Temperature OOD | mdCATH 若干温度 → held-out temperature | 条件转移（按同蛋白与未见蛋白分别报告） |
| Dataset OOD | ATLAS/指定 mdCATH train → frozen FastFolding | 长程/协议迁移能力；温度与数据域混杂须注明 |

FastFolding 采用两条轨道：严格外部挑战（所有其同源蛋白从主训练排除）；若需要训练折叠机制，另设 leave-one-protein/family-out 轨道，所有调参仅内层 train/val，不再称为纯外部零样本。长轨迹的窗口切分以时间块为单位，中间留 W+max horizon guard，避免重叠窗口泄漏。

## 8. Baselines 与公平性

保留 v1.1 对照：uniform/Cα、random selection、PCA、TICA、VAMP、VAMP-CG、CG Autoencoder [6]、SPIB/Task-SPIB [7]、VAMPnet [8]、ASCG（按实际论文/代码确认版本）。新增 target observable-only + history、人工任务专用 CV、task-conditioned unrestricted neural slots、同 grammar 固定 K/beam search。VAMP/SPIB 的原始目标不等价于一般任务预测，需要给其相同下游随机 dynamics/readout；同时报告原始目标设置。每蛋白训练的专用 baseline 单列为 in-domain/oracle-ish 参照，不能与共享模型的严格零样本结果混淆。

外部轨迹模型：MDGen [9]，BioEmu2（以本地实现和接口核实为准），可选 ConfRover。只有支持时间演化、匹配初始化信息与物理时间的模型才能比较 kinetic metrics；只有静态 ensemble 输出时只比较静态分布。明确冻结权重/训练数据重合和 fine-tuning 情况。所有外部模型在生成轨迹后用同一个 evaluator 计算 observables，不给 PRISM 特殊标签规则。

比较分三层：

1. 相同 dynamics/readout、训练数据和预算，只改 mapping；隔离 What to Keep。
2. 相同 mapping 比较 H、closure、显式/隐式记忆；隔离 What to Remember。
3. 端到端比较，报告 task error、有效 d、总动态比特、映射成本、初始观察 W、每步运行和峰值显存。外部模型若不接受相同历史，分别报告单帧协议和历史协议，不伪造公平性。

关键消融：task ID-only vs AST；task shuffle；同蛋白 task-swap；仅静态 vs prefix-conditioned proposer；局部候选 vs 全局 pointer；无 existing mapping condition；固定 K vs STOP；greedy vs beam/bundle；无 operator composition；无 field；无 memory；固定 H；joint vs sequential optimization；M-only side-channel；teacher-forced vs free rollout。

## 9. 评价指标与验收

### 9.1 指标

- 连续路径：CRPS/NLL、分布 Wasserstein/energy distance、均值/方差及 autocorrelation；确定性 RMSE 仅辅助。
- 阈值事件：Brier、NLL、校准、AUPRC（同时报告 prevalence）；first-passage 用 survival 曲线、time-dependent Brier、删失感知指标；驻留与 transition counts。
- 动力学：滞后转移矩阵、implied timescales（足够采样时）、路径持续时间/顺序；对 unfolding 使用 time-conditioned 分布。
- 物理性：算子值域、角度规范、距离约束/可行性（若需要全原子可行性，额外做诊断，不把 CG 路径当真实坐标）；独立 rollout API 禁止原子坐标未来输入。
- 泛化与解释：同蛋白任务×映射矩阵、变量支持集/算子、逐步收益、变量及成组 ablation；映射不唯一，不要求每个 seed 找到完全同样的 CV。报告任务交叉性能而非只报告 Jaccard。
- 成本：d/H/W、bit budget、FLOPs、初始化与稳态 throughput，记录训练与候选搜索计算。

至少 3 随机种子（关键结果建议 5）；以蛋白或独立 replica 为统计单位做 paired bootstrap，报告置信区间；稀有事件的重叠窗口不是独立样本；逐任务报告并提供宏平均，避免大数据集主导。模型随机 rollout 采样数建议从 32–64 起，检查 Monte Carlo 误差是否可接受。

### 9.2 建议的预注册门槛（不是现有结果）

- Synthetic：穷举小系统的 subset × H oracle，PRISM 综合代价相对最优的 normalized regret <= 10%（用可改进区间归一化，避免零分母）；至少覆盖线性可观测、隐藏慢变量、任务特异快变量、XOR 协同、不可观测噪声及预算不足场景。
- Task conditioning：同蛋白/同预算下对角任务匹配 mapping 的宏平均 proper score 显著优于 task-shuffle / off-diagonal mapping，paired CI 不跨零；至少 3 个机制族，不能靠一个任务撑起结论。
- Spatial–temporal：匹配误差时减少总动态信息或匹配成本时降低 proper score；建议工程目标 20% 成本降低或 10% 相对改善，最终阈值由开发集冻结。必须同时与最强固定 K,H 和分别优化对照比较。
- Generalization：冻结未见蛋白，不做 test-time gradient fitting，至少在主要任务族相对最强合法同信息 baseline 有稳定优势；若无优势则限制 claim。
- Closure：独立 probe 的增益在预设容差内，长期 rollout 无系统性失稳，关键 observable 统计与真实轨迹在采样不确定度范围内或优于基线。不能以单步 NLL 代替该验收。
- Complex task：口袋/折叠至少一项达到数据覆盖门槛并在多蛋白或独立事件上优于强专用对照；若事件不足，保留为案例，不强行宣称总体优越。
- Integrity：100% mapping 可编译，所有 rollout 无未来输入，训练/测试簇无泄漏，静态定义可复现、对称性单元测试通过。

## 10. 实施路线与交付物

### P0：数据与任务审计

建立 manifest、事件覆盖表、protein/fold splits、独立 evaluator、Task DSL parser、数据时间尺度测试。输出 `dataset_inventory.json`、`task_coverage.csv`、`splits.json`、`task_registry.yaml`。只读取本地数据；记录缺失项。

### P1：合成系统与 oracle

二维/多维 OU 及非线性 coupled oscillator；隐藏 gating、XOR、不同快慢任务、不可观测驱动。用随机坐标嵌入及旋转测试，防止 model 学固定索引；穷举小候选与 H，先训练固定 mapping dynamics 并完成 Pareto 对照。未完成前不训练全 Proposer。

### P2：固定 grammar 与稳定共享动力学

实现基础算子、MappingSpec compiler、固定及随机合法映射、异质变量 token dynamics、task readout、free rollout、独立 closure probe。在少量 ATLAS 数据验证单任务和多任务，首先超过 persistence/target-only 等简单参照或解释为何不能超过。

### P3：渐进 Proposer

构造 training-only oracle/search traces，训练 task/graph/history encoder、pointer decoder、utility critic、STOP。先固定候选，再允许生成新组和组合；验证 hard mapping、task swap、unseen protein、side channel、beam regret。

### P4：联合空间–时间优化

搜索和学习 H，完成 matched-budget / matched-error 前沿，增加 memory ablation，确保 W 和 H 独立报告。冻结配置，扩展 mdCATH 的 coarse-scale 和 temperature track。

### P5：旗舰任务与泛化

执行 pocket coverage audit；必要时扩展 field grammar 并冻结新版本；在独立 test set 评价 cryptic pocket。FastFolding 执行严格外部 track 与可选 LOPO track。完整外部基线仅在接口和现有权重允许时执行；任何额外下载需单独审批预算。

### P6：论文证据与报告

输出任务–映射热图、空间–时间 Pareto、progressive marginal value curves、变量支持集可视化、event calibration / survival / transition path distributions、跨数据集结果与失败案例。使用同一份锁定评估脚本生成报告，保存配置、seed、commit 和数据 hash。

建议目录（以已有仓库为准，不要求大规模重构）：

```text
prism/
  data/              # manifest, loaders, conditions, splits
  tasks/             # AST, registry, labeler, task factory
  operators/         # typed grammar, compiler, numerical/symmetry tests
  mapping/           # MappingSpec, candidate search, execution
  proposer/          # encoders, pointer policy, critic, STOP
  dynamics/          # stochastic transition, memory, readout
  rollout/           # independent generation, input audit
  benchmark/         # synthetic oracle, baselines, metrics
configs/
reports/
```

最小接口：

```python
TaskSpec = parse_task(dsl)
MappingSpec, H = proposer.select(graph, observed_prefix, TaskSpec, condition, budget)
Z_history = executor.project(MappingSpec, observed_prefix.last(H))
paths = rollout.generate(MappingSpec, H, Z_history, static_context, rng, steps)
predictions = readout(paths, TaskSpec, MappingSpec, static_context)
metrics = evaluator.compare(predictions, independently_computed_labels)
```

`rollout.generate` 的签名不可接受完整真实轨迹。任何观察窗口适配器只能出现在 select / initialize，不能在 dynamics 中被调用。实现优先兼容旧接口与已有 checkpoint；若旧 bead-only 数据结构不能表达 typed operator，增加版本化 schema 和 adapter，不静默破坏原始结果。

## 11. 关键风险与决策树

- 数据不含足够罕见事件：降低 claim、使用更适合的窗口或外部补充数据的独立计划，绝不把稳定天然态波动包装为 cryptic opening。
- Operator 无法表达 observable：静态 oracle + 自由 encoder 对照；必要时扩展 grammar。若静态可表达但动态不行，先看驱动变量、H、模型与数据。
- Proposer 只学会复制目标：比较 target-only+H；在具有隐藏驱动的 synthetic/real task 检查边际提升，目标足够时允许 STOP。
- 搜索复杂度过高：分层 pointer、稀疏候选、缓存原语；控制搜索 FLOPs 和内存，避免全 N²/N⁴ 枚举。
- 低维变量组合不是可实现构象：用 joint dynamics、约束支持和诊断；如没有 backmapping，不宣称生成了全原子结构。
- 记忆消融被隐藏状态绕过：审计所有动态输入与状态比特；固定 precision、禁用未经核算缓存。
- 多任务模型无法泛化：区分样本不够、任务 AST 不够、静态/历史信息不足；对照 per-task specialist 与 neural slots，报告失败，不直接扩大模型掩盖。

## 12. 参考文献与来源

1. Vander Meersche et al. ATLAS: protein flexibility description from atomistic molecular dynamics simulations. Nucleic Acids Research 52, D384–D392 (2024). https://doi.org/10.1093/nar/gkad1084
2. Mirarchi, Giorgino & De Fabritiis. mdCATH: A Large-Scale MD Dataset for Data-Driven Computational Biophysics. Scientific Data 11, 1299 (2024). https://doi.org/10.1038/s41597-024-04140-z
3. Lindorff-Larsen et al. How fast-folding proteins fold. Science 334, 517–520 (2011). https://doi.org/10.1126/science.1208351 （仅在本地 FastFolding 为该数据时适用）
4. Introducing Memory in Coarse-Grained Molecular Simulations. J. Phys. Chem. B (2021). https://pubmed.ncbi.nlm.nih.gov/33982567/ （记忆投影综述）
5. Schmidtke et al. MDpocket: open-source cavity detection and characterization on molecular dynamics trajectories. Bioinformatics 27, 3276–3285 (2011). https://doi.org/10.1093/bioinformatics/btr550
6. Wang & Gómez-Bombarelli. Coarse-graining auto-encoders for molecular dynamics. npj Computational Materials 5, 125 (2019). https://doi.org/10.1038/s41524-019-0261-5
7. Wang & Tiwary. State predictive information bottleneck. J. Chem. Phys. 154, 134111 (2021). https://doi.org/10.1063/5.0038198
8. Mardt et al. VAMPnets for deep learning of molecular kinetics. Nature Communications 9, 5 (2018). https://doi.org/10.1038/s41467-017-02388-1
9. Jing et al. Generative Modeling of Molecular Dynamics Trajectories. NeurIPS (2024). https://arxiv.org/abs/2409.17808

## 最终研究判据

PRISM 的成功不是发现一个万能 CV，也不是单纯超过一个蛋白生成模型。它必须证明：在明确任务、观测协议与预算下，共享模型可以自主生成物理可执行的变量集合，并确定这些变量需要怎样的时间记忆；由此在未见系统上得到可验证的、独立演化的任务动力学，在可靠性、压缩成本或泛化上优于强对照。若结果表明某些任务无法低维闭合，这同样是有价值的边界结果。
