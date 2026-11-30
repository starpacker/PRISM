# PRISM — Discovering the Physical Mechanisms of Protein Dynamics

**Research masterplan v4.0 | 2026-11-30 | Claude Code execution specification**

本文在 PRISM Research Design v3.0 的基础上提升科学目标，并规定任务、系统接口、训练、验证与工程交付。v3.0 中与本文不冲突的实现约束继续有效；若与本文有冲突，先记录差异并以本文的科学目标和信息边界为准。本文不是已完成的实验报告。所有性能门槛均为研究目标，而非已取得结果。

## 0. Mission and non-negotiable principles

**Mission.** Develop a generalizable scientific discovery framework that autonomously identifies the minimal, physically interpretable, and dynamically sufficient degrees of freedom governing complex protein conformational processes, discovers how these mechanisms reorganize across proteins, tasks, environments and stages of evolution, and generates experimentally testable predictions for their control.

PRISM 要研究的不是如何根据文字设计或生成蛋白质结构，也不是如何让自然语言与蛋白质 embedding 对齐。任务先用可执行 DSL/AST 表达。Cross-attention 的价值是把科学问题与参与动力学的分子区域联系起来，而不是文本对齐本身。

我们追求四种科学能力：

1. **What to Keep:** 自主识别决定某个动力学过程的有效物理自由度，允许多区域、非局部、重叠、组合的映射。
2. **What to Remember:** 在给定信息预算内，自主选择需要保存的低维历史或记忆状态；检验空间自由度与时间记忆之间的关系。
3. **How Mechanisms Change:** 识别不同蛋白质、任务、环境、演化阶段下有效自由度的异质性，以及可以跨系统复用的机制原语。
4. **How to Control:** 从可执行物理变量产生可证伪的预测，借助独立 MD 干预、必要时真实实验，验证对转变概率、速率或路径的影响。

### 0.1 核心研究假说（必须允许否证）

- H1（任务相关性）：相同蛋白、环境和初态，科学问题改变后，最小充分物理表示可能改变；不是所有任务都必须不同。
- H2（非局部与组合性）：某些复杂事件无法由直接目标观测量或其短历史充分预测；额外的空间分离区域及联合变量有可复现的边际价值。
- H3（阶段依赖性）：固定物理变量的相对贡献、有效动力学耦合或记忆需求会随状态/路径阶段改变。变化必须超越固定表示或纯时间进度基线。
- H4（环境依赖性）：改变温度等物理条件，可能改变路径分布、主导耦合或动力学瓶颈，而不仅是时间尺度；需要与统一速率缩放和条件依赖但机制不变的模型比较。
- H5（时空替代）：增加变量与增加记忆可在某些系统中相互替代，也可能互补；以相同资源预算的 Pareto 前沿检验，而非默认成立。
- H6（复用与控制）：跨蛋白的复杂机制可能由有限的介观物理原语及其时序组合构成；利用这些机制可提出超出回顾性相关分析的干预假说。

即使发现机制普适而非任务特异，或更简单的坐标已经充分，也必须保留结果，不强行制造复杂机制。注意：给定 A/B 和动力学条件的 committor 本身是标量；不能声称任何复杂事件数学上都不存在单标量充分统计量。我们的目标是找到可计算、可解释、可迁移、可检验的物理组成结构。

### 0.2 预期旗舰成果

- 一个共享 Proposer 在未见蛋白、未见任务组合和不同物理环境中发现可执行的物理映射，而非为每个蛋白人工选择 CV。
- 真实的低维随机自由 rollout，能恢复联合事件、首次到达、转变路径和驻留时间分布，并有明确适用范围。
- 同蛋白不同任务、同任务不同蛋白、同蛋白不同环境、同路径不同阶段的机制比较；形成可重放、带不确定性的机制图谱。
- 至少两个具有生物物理意义的旗舰系统上提出有区分力的干预预测，包含独立验证和阴性结果；真实实验验证是更强的目标，不假定已有实验合作或结果。
- Nature-level ambition：不仅证明方法更好，更要发现新的、具有广泛意义的组织规律，并用前瞻性预测及干预验证。具体期刊取决于证据，不作为工程验收或保证。

## 1. Task benchmark: 科学问题优先于简单指标

### 1.1 核心原则

目标观测量 y=O(X) 可以很简单；**真正的挑战是它能否充分预测未来**。口袋体积可定义开闭，却未必决定开闭速率、路径或先到达概率。TaskSpec 定义科学问题，而不能把答案（调控区、关键相互作用、完整未来）交给 Proposer。

每类复杂任务应配有同源简单任务，且必须设置强 direct baseline（当前目标值、目标历史、目标局部区域、速度/驻留或合法的专用模型）。若直接模型已足够，则作为简单或负对照保留，而非旗舰机制发现证据。任务准入不得依据 PRISM 在确认集上的优势；开发集可预注册挑战子集，同时保留完整分母与简单任务结果。

### 1.2 任务族及操作化定义

| ID / Task family | Observable 与预测目标 | 需要检验的机制，而非预设答案 | 数据起点 |
|---|---|---|---|
| T01 Direct local dynamics | 指定扭角/软接触/局部形状；未来值分布、驻留 | 单变量足够的负对照；历史是否必要 | ATLAS |
| T02 Coupled conformational switching | 两个分离位点 A、B 的状态转换；同一条未来路径上的 AND、OR、顺序 A→B、相对时延 | 多区域耦合、协同变量、BUNDLE 的非加性收益 | ATLAS 已有复合任务优先 |
| T03 Non-local local instability | 指定二级结构或 loop 的持续失稳；首次失稳时间、是否恢复、哪个区域先失稳 | 远端接触网络、区域间运动、局部/全局竞争 | ATLAS、mdCATH |
| T04 Environmental mechanism reorganization | 相同蛋白、相同失稳/转变事件，不同温度；路径概率与首达分布 | 条件改变是否只改变速率，还是改变主导区域、路径、记忆 | mdCATH |
| T05 Folding/unfolding pathways | A/B basin、折叠/展开、竞争中间态、路径分支及事件顺序 | 阶段性、非局部成核、替代路径、不同阶段的有效自由度 | FastFolding、合格 mdCATH 子集 |
| T06 Cryptic pocket gating | 参考位点上的独立空腔检测、开闭与驻留；首开时间、未来开放概率、开放路径 | 入口与远端门控、区域间耦合；直接体积历史能否充分 | ATLAS 筛选，后续专项 MD |
| T07 Functional conformational switching | 有结构或功能证据的 inactive/active 或多个结构态；先达、路径、驻留 | 多域协同、不同路径的动力学瓶颈 | 合格已有数据 + 专项 MD |
| T08 Allosteric response / ligand kinetics | 指定物理扰动后的区域响应；或显式配体结合/解离事件 | 扰动传播、路径替代、溶剂与门控 | 需要含相应条件、扰动和分子实体的数据 |

T01 是必要对照而非论文主线。第一批实际研发应同步构建 T02、T03、T04、T05，T06 做筛查及候选准备；不要等所有容易任务达到最佳精度才开始复杂任务。T07/T08 的接口从一开始支持，但只有数据证据满足时才启动正式训练。没有配体/扰动的轨迹不能被标成解离或因果变构数据。普通几何切换也不能未经验证称为功能活性变化。

### 1.3 任务注册合同

```yaml
# 示例，仅为 DSL 结构；不是已验证的任务实例
schema_version: 1
family: coupled_switch
protein_id: dataset_resolved_id
observable_ast:
  type: pair
  children:
    - {type: torsion_state, atoms: [a, b, c, d], basin: A1}
    - {type: region_contact_state, groups: [B1, B2], threshold_ref: train_fitted_v1}
prediction_ast:
  type: ordered_event
  order: [A_switch, B_switch]
  dwell_ps: registered_value
  horizon_ps: registered_value
condition: {temperature_K: metadata, ensemble: metadata, dt_ps: metadata}
observation: {prefix_ps: registered_value, allowed_fields: [coordinates, topology]}
budget: {dynamic_bits: registered_value, mapping_bits: registered_value, search_evals: registered_value}
metric: {primary: brier, secondary: [joint_calibration, lag_distribution]}
label_version: independent_evaluator_v1
```

DSL 还应支持 FIRST_PASSAGE、SURVIVAL、DWELL、NEXT_BASIN、AND、OR、BEFORE、WITHIN、COMPETING_RISK。任务时限用物理单位，不能默认不同数据集的一帧等价。连续目标用 CRPS/NLL，二值事件用 Brier/NLL，时间事件处理右删失和竞争风险。联合事件必须在同一模拟路径上评价，不能把边缘概率乘积作为模型答案（可以作为独立性基线）。事件阈值、参考结构、标签算法、持续时间、可评估风险集及失效条件均注册、冻结、版本化。

### 1.4 任务覆盖矩阵与数据审计

每个蛋白尽可能配多个同前缀任务；每个任务族配多个蛋白；每个可用条件配独立 replica；每个有足够转变的系统配不同起始状态和阶段。重点生成配对样本：相同目标当前值/历史，但未来路径不同；相同蛋白不同任务；相同任务不同环境。配对不可用确认集未来来调参。

从本地 ATLAS、mdCATH、FastFolding 开始。扫描真实文件而非相信默认统计；检查拓扑、原子名、链、缺失原子、PBC、单位、温度、时间间隔、力/速度/溶剂是否实际可用、replica 和轨迹长度。ATLAS 适合短时局部/联合换态及口袋筛查；mdCATH 优先环境/温度及失稳；FastFolding 优先折叠路径，但独立蛋白数量有限，不把重叠窗口当独立样本。高温展开不能直接推断生理功能机制。每族报告总蛋白数、有效蛋白数、阳性/阴性、独立事件数、转变双向覆盖、删失率、有效样本量、每条件/阶段分布、失败原因及预估核分成本。

划分单位以蛋白同源簇/结构家族为主，并保留跨来源测试；已见蛋白独立 replica 与未见蛋白分开报告。训练内部交叉拟合候选价值；开发调参；独立校准 STOP；确认集封存一次评估。时间块至少隔离观测与预测窗口，排除重叠泄漏。训练归一化和 basin 阈值不得使用确认集未来。全同源、跨来源重复去重。任何外部预训练重叠需披露。

## 2. System architecture（唯一主链路）

```mermaid
flowchart TD
    T[TaskSpec DSL] --> TE[Task Encoder]
    P[Protein topology + allowed prefix] --> PE[Protein Encoder]
    E[Physical condition + budget] --> C[Bidirectional Cross-attention]
    TE --> C
    PE --> C
    C --> A[Sequential Proposer: region / operator / memory]
    A --> M[Typed Mapping Compiler]
    M --> J[Independent Search and Verifier]
    J -->|ADD BUNDLE REPLACE memory edit| A
    J -->|Freeze selected mapping and history| I[Reduced State Initialization]
    J -->|Uncertain or exhausted| F[Explicit Failure Status]
    I --> D[Shared Stochastic Reduced Dynamics]
    E --> D
    D --> R[Generated Physical CV Paths]
    R --> Q[Task Readout]
    T --> Q
    Q --> V[Sealed Independent Evaluation]
    R --> G[Mechanism Analysis and Hypothesis]
    M --> G
    G --> H[Independent Physical Intervention]
```

核心不变量：TaskSpec 决定关注什么，不直接决定物理时间演化。动力学只接收已选低维状态、明确物理映射结构及环境条件。未来真实轨迹只允许离线训练标签和独立评测；推理不允许完整坐标历史作为隐藏动态上下文。没有全原子 decoder 的硬性要求；生成的是有物理定义的低维轨迹，不把它称为原子级 MD 替代品。

### 2.1 Task Encoder

输入：可执行 TaskSpec AST、事件定义、区域锚点、时间语义、条件、预算。输出：任务 token，保留子句身份、操作数顺序、单位和阈值。task_id 仅登记，不可作为语义捷径。测试同义 AST、子句交换（对 AND 对称，对 BEFORE 不对称）、换区、换时限。自然语言仅可作为未来 AST adapter，本轮不实现。

### 2.2 Protein Encoder

输入：序列、拓扑、静态参考结构、许可窗口 X[t-W:t]，以及可用物理条件。输出：带稳定 residue/atom address 的 residue tokens、稀疏 interaction tokens。优先本地小型几何图网络：残基类别、局部及非局部邻接、旋转/平移不变几何、许可历史的变化和滞后。不要仅把静态序列 embedding 当成动力学编码。可使用本地已有冻结 ESM-2 作为静态对照，不能依赖大型新权重下载。所有动态特征仅留在选区阶段，不能传入自由 rollout。

### 2.3 Cross-attention（Proposer 的关键能力）

第 k 步以任务 token T、已选择变量及剩余预算 E_k 为 query，从蛋白 token P 中提取有关区域，再用任务上下文更新每个残基/相互作用的表示：

```
U_k = CrossAttention(Q=concat(T,E_k), K=P, V=P)
P_k = Norm(P + CrossAttention(Q=P, K=U_k, V=U_k))
```

保留 task clause 到 residue/interaction 的对应关系。选择可以跨整条链或多个合法链；任务锚点只是读出位点，不限制候选区域。为组合任务输出多个区域组及配对/多元交互；用稀疏指针、非局部候选、beam/组合扩展避免全原子穷举。每次 ADD 之后重新查询，体现相对当前布局的条件边际价值，而非一次性排序选 Top-K。

### 2.4 Sequential Proposer — What to Keep

每一步生成显式可执行 MappingSpec：

`M_k = (operator_AST, operand_groups, weights, parameters, units, shape, symmetry, provenance)`

`z_k(s) = Executor(M_k, X_s)`。

先选择多个 residue groups，再细化原子地址，选择兼容物理 operator，必要时组合。可重叠、不相邻、非局部。正式输出采用硬区域和量化参数。定义在 rollout 前固定，不允许每帧随意改变坐标含义。

| Grammar family | 合法原语示例 |
|---|---|
| Selection | atom/residue/group/pair, non-local subset |
| Aggregation | center of mass, weighted mean, sum, variance |
| Geometry | distance, angle, torsion sin/cos, relative orientation |
| Shape | gyration, local compactness, region displacement |
| Interaction | soft contacts, H-bond geometry proxy, salt-bridge geometry, inter-region network connectivity |
| Collective motion | reference projection, multi-region relative rotation, joint geometric modes |
| Composition | typed arithmetic, difference, product, norm, bounded transforms, graph summaries |
| Temporal | finite differences, causal persistence, EMA, lagged summaries（作为有成本的记忆状态） |
| Optional physical fields | solvent occupancy, force/energy features，仅当数据和可生成状态支持；不得以几何 proxy 冒充能量 |

语法检查 arity、单位、值域、角度周期性、刚体对称性、原子绑定、参数范围、程序深度和计算/表示预算。算子必须可在真实帧上独立 replay。组合算子不许凭空拥有不可观测物理量。用确定性 compiler/executor 与学习的 proposer 分离。对于在当前库中无法表达的任务，登记失败与表达缺口，然后扩展通用 grammar 并在新版本评估，不能为某个测试蛋白硬编码机制。

动作空间：`ADD`, `BUNDLE`, `REPLACE`, `DELETE`, `EXTEND_HISTORY`, `SHRINK_HISTORY`, `STOP_PROPOSAL`。BUNDLE 至少支持两个变量同时添加，以捕获单独无明显收益、联合有效的机制。STOP_PROPOSAL 不是自动成功，须经独立 verifier。

### 2.5 What to Remember — 同一搜索中的记忆分配

每个变量拥有可不同的历史长度 H_k 或显式可更新的有限记忆状态。H_k 受许可窗口 W 限制；初始化全部来自已观测过去，随后仅由生成值更新。优先显式 lag history；进一步可比较 EMA/驻留计数、有限隐状态或 GLE 核。GLE 是受物理动机启发的候选，而非必须先假定某种核是正确的。可变记忆须登记初始化、更新方程、精度、内存。

空间与时间共享预算：记录数值状态 bits（含历史与隐状态）、映射 metadata bits（原子地址、量化权重、动态参考）、搜索 evaluations、运行 FLOPs/时间。比较增加空间变量 vs 延长历史的等成本收益。不许以一个大 latent hidden state 免费携带完整原子信息。

### 2.6 Independent search, marginal utility and STOP

维护 layout L=(M,H)、候选轨迹、代价及不确定性。核分器用相同动力学 snapshot 对候选在训练内部交叉拟合的独立未来块上计算真实 rollout 增益；训练 learned critic 预测任务风险 R、闭合差距 Δ_clos、边际收益和置信度。部署只允许利用已冻结 critic 和许可前缀，不可读取该窗口未来。

- Task sufficiency: R 在预注册容差内，联合任务还要求各子事件质量。
- Approximate closure: 独立 probe 比较只见低维保留状态与额外见高维原子历史时的 held-out 下一步概率损失；额外信息收益低于阈值并满足多步稳定性。此为受限探针的经验证据，不是严格数学证明。
- Minimality within scope: 在登记搜索/预算范围内，无未解决的有意义增益；若存在同等充分且更小的布局，优先更小。比较单步、BUNDLE、替换、历史调整与有限穷举 oracle。

停止需在独立校准集上控制多次比较与过早停止风险。建议初始目标：认证布局的任务失败率上置信界不超过 5%（样本不足不认证）；在开发集设任务具体容差并冻结。状态包括 `stop_certified`, `continue_search`, `budget_exhausted`, `search_exhausted`, `low_confidence`, `insufficient_data`。保留最佳可行布局和失败理由；正式结果统计所有分母。不能把近似最优说成全局最优。

### 2.7 Shared stochastic dynamics — physical evolution, not task regression

对冻结映射 L，初始化 R_t = retained CV history and explicit memory state。动力学形式：

`Z_hat[s+1] ~ P_psi(· | R_s, physical_mapping_spec, static_relation_graph, physical_condition)`

`R[s+1] = causal_update(R_s, Z_hat[s+1])`。

- 同一共享参数网络支持不同变量数量、类型、区域关系和 H。建议 typed variable token + masked history encoder + relation graph + joint stochastic transition，支持角度圆周分布、非负/有界变量。可采用多元条件分布、低秩耦合噪声等方案并与独立噪声对照；避免每变量完全独立生成破坏联合事件。
- 动力学不接收 TaskSpec、task ID、选区分数、attention、原子级动态 embedding、真实未来或隐藏参考帧。环境、时间步长、静态物理关系可见；映射中的动态参数/初态参考量须量化并计入预算，做 mapping-only leakage control。
- 训练可 teacher forcing 做一步 NLL，但必须增加多步 free-rollout objectives/稳定性测试；正式评测为自由生成的多条随机路径，按路径统计概率及时间分布。记录步长、随机数、路径样本数、收敛误差和成本。
- 固定 M,H,c、初态、模型、随机种子，仅换任务，生成 CV 路径必须逐步一致；否则违反物理边界。任务改变可以改变最初选择的布局，但不能给推进器提供预测捷径。
- 不要求从 CV 完整重建所有原子。任何不能从生成路径合法读出的任务，必须添加显式 readout-support variables 或标为不可评估，不能暗中读取真实原子轨迹。若引入学习 readout，单独评估误差和校准，且只见生成 CV、静态参考和 TaskSpec。

### 2.8 Stage-dependent mechanisms — coordinate identity stays fixed

不能只给每个蛋白一张静态 importance map。主设计是冻结变量库 M_1...M_K，在共同坐标系上让动力学的状态依赖耦合和记忆贡献变化。

```
g_s = Gate(R_s, M, static_relations, physical_condition)
P_psi(Z_next | R_s, M, c; g_s)
```

Gate 是物理动力学的内部模块，不直接接收任务，不读真实未来、不读预先标好的折叠阶段。可用软 gate、稀疏 mixture of experts 或切换状态空间模型比较；阶段可由可重复的低维状态/历史推断，不能仅依赖绝对时间索引。可以为不同任务在分析层计算不同 readout-sensitive attribution，但不要混同物理 gate 与任务解释。

默认在 rollout 中始终保存并更新所选变量，gate 仅调节作用，不代表真实节省内存。若未来做硬动态裁剪，则必须定义 inactive variable 的估计、再激活、坐标切换和信息预算，不允许从真实原子帧重新取值。先比较固定耦合、状态依赖耦合、时间进度 gate、随机 gate、相同容量无 gate 模型；用阶段内变量干预和留出路径验证 gate，而非凭热图宣称机制。

### 2.9 Mechanism Reporter — from variables to testable hypotheses

每个蛋白×任务×条件输出结构化 MechanismReport：MappingSpec/原子组/单位；变量组合与选择轨迹；直接基线和增量收益；相互作用关系及其阶段变化；记忆需求与闭合证据；置信区间、重复性、等价机制/替代变量；适用域；失败与阴性结果；以及具体可干预假说。

证据级别：E0 attention 候选；E1 可重放物理定义；E2 匹配初态下预测贡献与删除/替换对照；E3 独立轨迹/条件复现及阶段验证；E4 独立物理干预支持；E5 前瞻性真实实验支持。预测贡献不等于因果；不得把 E0–E3 标成已证明的生物因果。报告可形成蛋白×任务×环境×阶段的图谱，用机制原语和耦合模式而非残基编号做跨蛋白比较，并允许多条等价路径。

## 3. Training and scientific evaluation

### 3.1 训练顺序与目标

A. 固定 mappings 的随机动力学先具备可用的核分能力：训练混合人工通用物理布局、目标支持布局、随机合法布局、组合布局和不同 H；不要提前用正确机制区域监督真实蛋白。合成系统允许已知 oracle。

B. 在训练划分内生成 search traces（单步、BUNDLE、短 beam、交换和历史竞争）。真实候选价值用冻结动力学的独立 rollout 核分；保留任务/闭合收益各自的值、成本和失败。对同等布局使用多正例，避免把单个搜索结果当唯一真值。

C. 训练双编码器、Cross-attention、region pointer、operator head 和 memory action。先 imitation/ranking/utility prediction，再考虑 RL 或其他离散优化（非硬性要求）。目标为真实 rollout 收益与闭合、成本，不给 attention 多样性或复杂性本身奖励。

D. 交替训练：冻结 dynamics → 更新候选价值/proposer → 冻结 proposer → 用其硬布局及覆盖性随机布局训练 dynamics → 重新校准 verifier。最终端到端评估冻结全模块。禁止仅以可被共同优化的代理分数作为成功证据。

E. 学习状态依赖耦合，比较同容量无 gate 等基线；对主干可靠性与新科学能力分别验收。

参考多目标风险：`R_task + λ_close R_close + λ_cost C(M,H) + λ_stability R_rollout + λ_complexity C_program`。训练可用标量优化，报告各分量和完整 Pareto，不允许权重掩盖某一主任务失败。根据开发集锁定 λ 和任务阈值。

### 3.2 强对照（每个科学命题都有独立比较）

- Direct observable current/history、dwell/survival、局部物理变量、随机同成本区域、固定通用布局、任务盲布局、same-protein task swap / region swap。
- VAMP/tICA/VAMPnets、SPIB 等反应坐标/状态方法：统一可用原子前缀、历史预算和任务；区分无监督表示与任务监督，尽可能比较相同推进器以及各自原生强实现。非线性自编码器/同维 latent、VAR 与强历史模型也纳入。
- 搜索：旧候选排序器、强 beam、oracle 小问题穷举、单步贪心 vs BUNDLE、无外置 STOP、固定维度、仅空间 vs 仅历史。
- Cross-attention：同参数无 cross-attention、query shuffle、task ID、只静态/只序列、目标附近限定 vs 全蛋白候选。
- Dynamics：同布局不同推进器、确定性 vs stochastic、独立 vs 联合噪声、无 gate vs phase/state gate、teacher forcing vs free rollout。
- BioEmu/BioEmu2、MDGen 等外部生成基线视本地权重、时间语义与输入合同审计后加入。平衡构象样本不是带物理时间的轨迹；不比较其无法定义的首达/路径指标。不同历史输入分别在同信息与原生信息两条轨道报告；不假设每个模型支持全部任务。

### 3.3 指标与统计

主指标：注册任务的 Brier/CRPS/NLL、survival/competing-risk proper scores、事件校准、联合与顺序事件误差。辅助：MFPT（删失充分处理）、路径类别分布、驻留、相关时间、CV 分布、自由 rollout 稳定性、闭合、mapping 复杂度、时空预算、实际成本。

机制证据：matched-state 区分能力；任务映射交换矩阵；边际 ADD/BUNDLE 贡献；变量删除和替换（同时报告固定模型依赖与重新拟合后的不可替代性）；同等物理基线；跨 replica 区域/机制复现及等价类；阶段内预测与干预效应；环境改变时与速率缩放零假说比较。

统计单位为蛋白簇、独立 replica 或转变路径，不把滑窗当独立 n。至少三训练种子；配对 bootstrap/适合分层数据的置信区间；稀有事件报告正负分母及不确定性；多任务/多假说控制多重比较。训练、校准、确认各自独立。

### 3.4 高目标验收（预注册，非承诺结果）

| 维度 | 旗舰研究目标 |
|---|---|
| Coverage | 本地三数据源全量审计；至少 4 个真实复杂任务族进入严格评估；同蛋白多任务与多环境配对同时存在；支持不足的任务诚实标记 |
| Prediction | 在至少 3 个合格复杂任务族上相对于最强合法直接/历史基线取得可复现的 proper-loss 改善；初始追求 ≥20% 相对改善，配对 CI 排除零，同时挑战外部强表示方法 |
| Spatial-temporal parsimony | 相同风险水平下较强通用表示明显降低动态存储；初始追求 ≥2x，完整报告 mapping/静态侧信息和计算；闭合与长期 rollout 不恶化超过预注册容差 |
| Task dependence | 相同蛋白/前缀的任务改变引起可执行布局差异；等预算映射交换有可复现的预测/闭合损失；不以差异本身作为奖励 |
| Stage/environment | 至少两个独立机制族展示超越状态不变/速率缩放等零假说的可重复机制差异，包含固定布局重拟合及路径比例校正 |
| Generalization | 未见同源簇、未见任务组合、独立 replica；对数据允许的环境外推和跨来源分别报告，不用测试数据调参 |
| Mechanism and intervention | 至少两个真实旗舰蛋白进行冻结假说后的独立 MD 干预；各包括预测方向、效应量不确定性、随机/基线/稳定性对照；努力形成可复用机制与真实实验合作 |

数字是高起点的拟定门槛，不是根据现有本地数据核定的统计功效或已取得的结果。P0 根据独立事件量确定样本量、最小效应、置信水平、算力和各族主指标，在看确认集之前锁定。不能因为模型失败事后放宽主标准；如果无法达到，报告负结果、诊断和下一条可检验假设。

## 4. Step-by-step execution plan

原则：不是做完所有简单 demo 才允许挑战真正任务。以最终架构为目标，从第一天同时准备真实复杂任务和验证 harness。每阶段有硬接口/数据验收与科研目标，科研目标不保证成功；失败后诊断、迭代并保留证据，不把代理指标当作通过。

### P0 — Data organization, task construction and audit（立即开始，第一优先级）

1. 读取仓库 AGENTS.md、现有 v2/v3 文档、代码、报告和 git 状态，建立兼容矩阵；不无故重写已经可用代码。扫描本地数据和 checkpoint，原始数据只读。禁止未经授权的大规模下载。
2. 建立 canonical ProteinRecord/TrajectoryRecord：稳定原子映射、拓扑哈希、坐标单位、时间、环境、来源、replica、可用字段；用惰性 mmap/chunked I/O，缓存索引与可复用特征。
3. 实现 TaskSpec schema/AST、编译器、独立 label evaluator、任务注册和版本。优先重新复放已有 ATLAS 单任务/双位点 AND，扩展顺序、失稳、温度、路径、口袋筛查；校验标签边界、删失、单位、状态持续性。
4. 建立全量事件索引及蛋白同源/来源切分。生成同前缀多任务采样器、同条件独立 replica 及配对挑战集。报告直接变量、历史及局部强对照的开发集难度；选挑战任务不能用确认集。
5. 按有效事件数/统计功效确定训练任务量、评测候选及高目标样本规模；所有任务族均保留实际可用和失败分母。

交付：`reports/P0_DATA_TASK_AUDIT.md`, `manifests/proteins.parquet`, `manifests/trajectories.parquet`, `tasks/registry.yaml`, `splits/frozen_v1.json`, `reports/task_coverage.*`, 单元测试和可运行 CLI。门槛：可复放、无跨 split 泄漏，明确每类有无数据；复杂任务不足则准备专项数据方案，而不是悄悄用简单替代。

### P1 — Physics grammar, simulator/oracle and baselines（与 P0 后半并行）

实现 typed MappingSpec/Executor、预算账本、provenance、同一窗口标签和 rollout harness。合成系统至少包括隐藏驱动/记忆、多区域 AND 的联合增益、状态切换、同一机制仅速率变化的负对照、相同目标状态不同未来的案例。oracle 仅用于合成系统或有限搜索，不把已知真实蛋白机制提供给模型。

实现 direct/history、局部、固定通用布局、随机、VAR/强推进器和首批 VAMP/tICA/SPIB 比较。先证明任务与搜索有辨识能力，而不是让 baseline 故意弱。门槛：合成已知机制/负对照均能识别；compiler 对刚体变换、周期角度、量纲、原子 ID 及成本记账测试通过。

交付：grammar registry、unit/integration tests、synthetic oracle report、baseline runner、统一 evaluation contract。

### P2 — Shared stochastic dynamics and free-rollout engine

实现 ragged layout batching、按变量类型历史编码、静态关系图、联合随机转移、稳定支持和 task-independent rollout。训练多种固定/随机布局，首先覆盖真实 T02/T03/T04 可用子集和合成系统。训练一步 NLL、自由多步稳定性；实现所有独立 task readouts，拆解 mapping、dynamics、readout 误差。与 VAR、强历史模型、同布局推进器比较。不要把任务预测 head 直接接蛋白 encoder。

门槛：固定布局跨任务相同种子路径一致；冻结后的独立自由 rollout 可复放，支持联合事件和时间分布；实际性能若弱于历史基线，不能用 teacher forcing 的结果宣布成功。

交付：checkpoint、rollout/eval CLI、性能/校准/成本报告、泄漏测试。

### P3 — Cross-attention and compositional Proposer

实现 Task Encoder、Protein Encoder、双向 Cross-attention、区域指针、多区域算子与 ADD/BUNDLE/REPLACE/DELETE/记忆动作。用训练内搜索生成真实增量 traces，训练排序、imitation 和 utility critic；对多等价最优布局采用多正例；正式生成硬布局。接独立 STOP verifier 并校准。

以同一 ATLAS 前缀的 A/B/A AND B/顺序任务为首条完整验收轨，但并行引入真实复杂机制任务。验收任务换区、query shuffle、联合收益、历史竞争、映射交换和过早停止。禁止任何人工指定远端真值或硬编码测试蛋白残基。交付 search traces、model、STOP 可靠性、等预算消融、失败清单。

### P4 — Joint spatial-memory learning and phase-dependent dynamics

交替训练 Proposer 与推进器，重新核分/校准。做空间-记忆 Pareto；引入状态依赖耦合/gate，并与无 gate、时间 gate、随机 gate 等对照。在 FastFolding 与 mdCATH 中独立发现阶段/路径差异；在同蛋白多温度比较统一速率缩放 vs 机制重组，排除样本覆盖和路径比例变化造成的假象。

门槛：真实自由 rollout 的改善，且 matched-budget 对照成立；阶段证据不能来自时间编号或 attention；任何隐藏状态均入账。交付 memory/phase/environment reports、重放 trace 和机制报告原型。

### P5 — Scale, generalization and mechanism atlas

扩大可用蛋白和任务组合，使用冻结 split 与嵌套训练规模，评估未见同源簇、任务组合、独立 replica、条件外推和独立来源。候选 cache、分布式任务核分、混合精度和 H800 实际资源剖析；不能为速度放宽信息边界。部署外部基线时优先本地已有权重、记录成本。建立按原语、相互作用图、阶段、记忆和条件组织的机制图谱；对结构相近/不同机制、结构不同/相似机制提出可否证假说，验证跨系统复用收益。

交付：完整统计表、coverage/failure 分母、atlas 数据与图、可复现模型版本。目标至少四个复杂任务族，不能只在容易族展示单个最好样例。

### P6 — Flagship prospective physical discovery

按开发证据选择至少两个独立真实旗舰系统（优先有足够独立转变和实验可行性者；cryptic pocket、构象开关、折叠/温度机制均可）。候选 TEM-1 β-lactamase、adenylate kinase、Src kinase、PDZ、FastFolding 蛋白仅为筛查起点，未核实本地事件覆盖；不要将名单当成已有标签或确定机制。

冻结 MappingSpec、机制假说、干预部位、预测方向/效应量范围、实验 protocol 和统计方案。对匹配目标值及局部状态的构象进行多起点、多随机速度 shooting；committor 估计限定 A/B、环境、速度分布、时限/删失。再设计接触稳定/削弱、局部约束或突变等独立 MD 干预。比较未干预、sham、性质匹配随机区域、基线方法选择区域；检查整体稳定性/能量/构象分布等混杂因素。区分机制特异效应与整体变性。干预使用相同物理条件和合理采样，若有偏置明确其含义，不能直接将偏置路径解释为天然速率。

预测干预的方向应来自独立物理假说或明确具备干预能力的校准模型，不能直接将相关性或删变量得分转成因果效应。若模型未学到突变或外场响应，先提出候选假说，不输出无依据精确效应。正式干预可由独立 MD 引擎及实验合作实施；真实湿实验需要人类资源与批准，不虚构完成。

交付：冻结假说、盲测预测、MD protocol、独立验证结果、阴性结果及下一轮实验建议。若成立，再扩到前瞻真实实验，如适合具体系统的 NMR/HDX-MS、FRET、动力学测量等；测量设计由合作方确认。

### P7 — Frozen confirmatory evaluation and paper-quality evidence

冻结任务、切分、模型、阈值、种子、评测脚本后运行独立确认集一次。主要报告包含：总体方法、复杂任务对照、时空压缩 Pareto、阶段/环境机制证据、泛化与复用、旗舰干预和失败/适用域。论文图表来自真实工件，不用假想热图作为结果。对每条结论登记支撑证据等级和反证；若未满足主目标，不更换主指标或隐藏失败。

## 5. Engineering contracts and reproducibility

建议结构（优先兼容现有代码）：

```text
PRISM/
  configs/                 # frozen protocol, seeds, resource profiles
  data/                    # lightweight indices; original datasets external/read-only
  manifests/               # topology, trajectory and event manifests
  splits/                  # frozen homology/source/replica splits
  tasks/                   # AST, task registry, independent labeling
  prism/
    encoders/              # task and protein encoders, cross-attention
    grammar/               # MappingSpec, compiler, executor
    proposer/              # actions, region pointer, search, critic
    verifier/              # risk/closure/STOP calibration
    dynamics/              # stochastic transition, memory, gate, rollout
    readout/               # path-based task evaluator (predictions)
    mechanism/             # reports, ablations, hypotheses
  baselines/               # common info-budget adapters
  experiments/             # synthetic and real registered harness
  tests/                   # unit, integration, leakage, reproducibility
  reports/                 # actual results, audit, decisions
  artifacts/               # checkpoints, traces, predictions, run manifests
```

最小 API（可用 dataclasses/Pydantic + tensor batch 实现，不强制语言细节）：

```python
task = compile_task(task_ast, registry)
labels = evaluator.label(task, sealed_reference)       # offline, isolated
context = encode(task, protein_static, allowed_prefix, condition, budget)
actions = proposer.propose(context, partial_layout, budget)
layout, status, trace = search_and_verify(actions, context, calibration)
state = executor.initialize(layout, allowed_prefix)
paths = dynamics.rollout(state, layout.physical_spec, static_relations,
                         condition, rng, n_steps)
forecast = readout(paths, task, layout.physical_spec, static_relations)
seal(forecast, layout, status, trace, run_manifest)
metrics = evaluator.score(sealed_forecast, sealed_reference)
report = mechanism.analyze(layout, trace, sealed_paths, independent_tests)
```

实际部署时 evaluator.label/score 不在 Proposer 或 rollout 调用栈中；通过隔离进程/数据权限及测试保证。n_steps 是生成长度，不是未来标签或任务 embedding；同条件同初态同布局同随机数的共享路径前缀不应依赖总预测长度。每个预测保留 protein/task/split IDs、数据哈希、许可时间索引、映射、记忆、动作、STOP 状态、模型版本、rng、预测、成本、失败原因。不得仅保存最好 run。原始数据不进 git，大工件用路径/哈希管理。

### 5.1 开发优先级和资源边界

- 先复用已存在的代码、数据、本地权重及报告；做现状审计。已有 v3.0 文档报告的 120 个 ATLAS 训练蛋白簇、旧选择器及 rollout/STOP 问题须重新核验，不能当作当前仓库已验证的结果。保留已知强历史模型作为诊断基线。
- 使用本地 H800 等可用算力，实际探测 GPU 数、显存、磁盘和数据格式。未获许可不下载大数据/权重，不上传私有数据，不修改/删除原始轨迹。必须记录预计下载与存储成本。
- 开发先做小批量 smoke tests 验证合同，但小 demo 不作为终点；随后扩到注册的真实复杂任务、真实训练与独立 rollout。每一步保持可续跑、可重放、可独立评估。
- 并行推进 data/task、grammar/oracle、baseline/dynamics、proposer 四条工作流，合并时以共享 schema、split 和评测合同为准。不要为追求速度让任何一条绕过信息边界。
- Claude Code 有权在保留主科学目标的前提下选择合理网络大小、优化器和工程方法、诊断并修复失败；变更任务语义/主指标/信息边界/确认集/下载预算属于重大变更，必须明确记录并取得必要授权。

## 6. Claude Code — initial execution directive

Read this document, the existing PRISM design documents, repository instructions, source code, experiment reports and local dataset inventory. Treat this as an ambitious scientific research program, not a toy implementation or a collection of disconnected demos.

Start with P0 immediately: organize and audit the existing ATLAS, mdCATH and FastFolding datasets, construct and register meaningful multi-region, multi-stage and environment-dependent tasks, establish independent labels, quantify the true event coverage, and freeze leakage-safe splits. Reuse and verify existing tasks and implementations. Then build and integrate the full physical mechanism discovery pipeline, including compositional task-conditioned variable proposal, adaptive memory allocation, independent search and calibrated stopping, task-independent stochastic free rollout, state-dependent dynamical coupling, and reproducible mechanism analysis.

Prioritize complex real protein dynamics early. Do not reduce the scientific objective to direct-coordinate prediction, fixed latent representations, attention visualization, natural-language alignment, or task-specific regression. Do not hard-code the controlling residues of test proteins. Every claim must be tied to a registered comparison, real independent predictions, and the appropriate level of physical evidence. Treat unsuccessful experiments as information: diagnose the cause, improve the system, rerun under a controlled protocol, and preserve the negative result.

Maintain a research ledger with hypotheses, experiments, baselines, evidence, failures, and next decisions. For each phase, deliver actual runnable code, tests, measured results, reproducible artifacts and an honest go/no-go report. Do not claim success because a pipeline compiles or a smoke test runs. Do not fabricate experimental data, biological mechanisms or results. Do not silently weaken the goals or change the evaluation protocol to make results look better.

**Ultimate goal:** move from predicting how proteins move to discovering why they move, how their dynamical mechanisms reorganize, and how those mechanisms can be tested and controlled.

---

## Source and scope notes

Architecture continuity: PRISM_Research_Design_v3.0.md (2026-11-28), prior v2.0 design and What to Keep / What to Remember plan, and project discussions on complex, task/environment/stage-dependent mechanisms. v4.0 additions include higher scientific goals, expanded task registry, explicit state-dependent dynamics with a task-independent gate, prospective mechanism intervention, evidence tiers, and quantitative aspirational gates. Local datasets and current code were not directly executed or audited in writing this specification; P0 explicitly verifies them. Novelty relative to the literature and external baseline capabilities should be independently reviewed before publication; no claims of priority or journal acceptance are made here.
you can also read prior_work.md to acknowledge how other people do similar works.