# What to Keep and What to Remember: Learning Task-Sufficient Representations for Physical Dynamics

**Research plan v1.1 | 2026-11-26 | 目标：ICML 方法论论文**  
**文档用途：** 项目启动、研发实施、实验验收和论文组织。  
**状态：** 研究设计，所有数值门槛、超参数和结果图均为预注册建议或待验证假设，不是已有实验结果。  
**现有资源：** ATLAS、mdCATH；可利用现有蛋白质动力学代码及 GPU 基础设施（先检查兼容性，不假设任何模块已实现）。

---

## 0. Executive summary：我们究竟要做什么？

一个高维物理系统并不需要一套对所有科学问题都相同的低维表示。为预测某种可观测量，有些空间自由度应被保留，有些可以消去；然而消去自由度通常会引入记忆效应。因此，最合适的粗粒化表示不仅涉及 **what to keep（保留哪些空间自由度）**，还涉及 **what to remember（保留多少历史信息）**。

我们将构建一个 task-conditioned projector，接收系统描述、目标可观测量、预测时间尺度和预算，自主选择物理上可解释的粗粒化坐标及历史长度；共享随机动力学模型仅利用所选坐标及其历史生成独立轨迹；受约束的 readout 从粗粒化轨迹得到目标物理量。系统通过任务信息保留、动力学闭合和 rollout 统计量共同训练，在实际计算预算下优化目标物理精度。

**论文必须回答三个问题：**

1. 对同一系统、同一预算，不同目标是否确实需要不同表示？与强通用表示相比是否存在可测量优势？
2. 空间自由度与时间记忆是否能相互补偿？如何自动选择两者，而不是由研究人员人工指定？
3. 选择出的表示能否支持真正的独立随机动力学 rollout，在新系统、新任务或新预算下仍有优势？

**核心贡献候选：**（i）任务路径分布约束下的空间—时间联合表示学习问题；（ii）基于预测充分性与动力学闭合诊断的预算条件化选择算法；（iii）合成物理系统与真实蛋白质上的可复现、成本对齐的生成动力学评测。是否能作为原创贡献，仍需与相关文献及实际结果对照。

**推荐实施边界：** 第一版只处理固定映射、离散时间随机动力学、有限历史；不要求恢复全原子轨迹，不开发新的通用 MD 力场，不做复杂的在线分辨率切换。先完成核心机制，再决定是否升级至 GLE、真实力场或罕见生物功能事件。

### 项目不可违反的原则

- Task head 不能直接预测未来轨迹或从全原子状态偷取信息；projector 决定的信息瓶颈必须真实存在。
- 训练可以使用全原子数据、监督和 teacher，部署时只允许选中的坐标、明确声明的历史及静态系统描述。rollout 中不能再读取真实后续帧。
- 不以静态重建、one-step MSE 或 VAMP score 代替生成动力学的正确性。
- 在等成本、等数据、等模型容量和等初始化信息条件下比较；同时报告原始精度、压缩比例和端到端实际成本。
- 不预设“更少空间自由度必然需要更多记忆”。这是可以被证伪的假设，而不是算法中硬编码的结论。

---

## 1. Scientific question 与研究假设

### 1.1 为什么需要任务条件化？

同一蛋白质的全局尺寸波动、特定接触变化、局部构象门控、远距离协同运动可能分别依赖不同的慢变量或局部自由度。传统固定映射为每个残基分配相同的分辨率，不一定适合所有目标。我们希望模型能对任务重新分配有限的表示资源，而不是仅改变同一表示后的预测 head。

但“所有任务的最优表示一定不同”是不成立的：如果存在一个低维共享充分状态，或者预算足够大，通用映射可以同时满足多个任务。本文只检验有限预算下任务条件化是否更有效，以及在哪些条件下不再有效。

### 1.2 假设与证伪标准

| ID | 假设 | 支持证据 | 反例/失败条件 |
|---|---|---|---|
| H1 | 有限预算下最优映射依赖目标可观测量、时间尺度 | 任务交叉矩阵、目标映射优于同预算强通用映射 | 通用映射在所有任务上无明显劣势；任务差异仅由 head 引起 |
| H2 | 空间与历史可以在部分系统中互相补偿 | 固定任务与精度下存在多个不同 (K,H) 可行组合；解析系统能解释其机制 | 扩展历史无收益，或收益仅来自更多初始真实帧；某些随机隐变量无法由历史恢复 |
| H3 | 联合选择比固定历史或固定映射更有效 | 联合方法的精度—成本 Pareto frontier 优于两种单边选择 | 收益与强固定 baseline 相当，或增加的模型计算抵消压缩收益 |
| H4 | 所选表示可支持独立生成动力学 | 自由 rollout 复现目标分布、时间关联及可测事件统计 | 只有 teacher-forced 预测准确，长 rollout 漂移或动力学错误 |
| H5 | 任务条件化策略可以共享并迁移 | 未见蛋白质/目标位置/预算泛化，少样本优于独立训练 | 每个任务需要完全重训，或 task-conditioned 模型只是记住训练任务 ID |

### 1.3 论文定位

不是「自动学习粗粒化映射」的首次工作，也不是「首次利用记忆刻画粗粒化动力学」。核心定位是 **learning budget-aware, task-sufficient spatial-temporal representations with autonomous rollouts**。把表示选择、闭合误差、时间记忆和目标路径统计放进同一个可运行的学习框架，并给出充分的反事实/消融证据。

---

## 2. Mathematical formulation

### 2.1 系统、任务与表示

令 $S_t$ 为完整微观动力学状态（例如含坐标、速度及环境的扩展状态），$X_t$ 为数据中可用的蛋白坐标，$G$ 为序列、拓扑、质量、固定参考结构等静态信息。区分完整微观状态和数据集可观测状态；ATLAS/mdCATH 不一定包含完整相空间、溶剂或积分器状态。

定义任务：

$$q=(O,\tau,B,\epsilon),\qquad c=(T,\Delta t,\text{simulation protocol}).$$

- $O$：可观测量，优先采用结构化算子及其目标残基/区域，而非单纯任务 ID。
- $\tau=L\Delta t$：目标未来路径的物理时间尺度。
- $B$：资源预算；可用 bead 数上限、历史长度上限或经实测标定的计算成本。
- $\epsilon$：目标误差容限（可作为实验外部指定，不一定进入 v1 网络）。
- $c$：温度、物理采样间隔、数据/模拟条件；不可把这些物理条件与任务混为一谈。

选择器输出 $(M,H)=f_\phi(G,q,c)$，其中 $K$ 为映射产生的 bead 数。历史长度 $H$ **包含当前帧**，故 $H=1$ 表示只使用当前坐标。

$$Z_t=M X_t,\qquad R_t=(Z_{t-H+1},\ldots,Z_t).$$

$M$ 在一次 rollout 开始前确定并冻结，不能根据未来轨迹改变。$v1$ 不使用隐藏的无限记忆 RNN；若后续加入 recurrent state，则必须计入其维度、更新成本和初始化信息。

共享 stochastic transition：

$$\hat Z_{t+1}\sim p_\theta(\cdot\mid \hat Z_{t-H+1:t},G_M,c),\qquad \hat Y_t=g_\psi(\hat Z_t,G_M,O).$$

$G_M$ 是粗粒化 bead 的物理描述。默认动力学不直接接收目标未来量，也不使用可以绕过映射的 task-specific 动力学 head；其物理条件来自映射本身和 $c$。可以把直接 task conditioning 作为明确标记的额外对照，而非主方法。

### 2.2 目标函数：目标可观测量的路径分布

理想问题不是重建全部原子，而是在资源约束下复现目标路径：

$$\min_{\phi,\theta,\psi}\; \mathbb E_{G,q,c}\left[\mathcal D_q\left(P_{\rm ref}(Y_{0:L}\mid I),P_{\rm CG}(\hat Y_{0:L}\mid I)\right)\right],\quad \mathcal C(M,H,\theta)\le B.$$

也可以固定容许误差 $\epsilon$，求最低成本。$I$ 是统一声明的初始条件协议，例如来自 held-out replica 的起点及允许使用的观测历史。条件路径比较必须共享相同初始化协议；边缘路径统计不能冒充条件预测。

$\mathcal D_q$ 不直接以高维路径 KL 作为唯一训练目标（难估计）。v1 用任务读出误差、概率 proper scoring rule、独立 rollout 统计量和闭合辅助损失近似。评价采用多种互补的、事先固定的物理指标。

### 2.3 统计力学基础与物理边界

对于固定映射和平衡系综，粗粒化边缘分布与 PMF 为：

$$p_M(z)=Z^{-1}\int e^{-\beta U(x)}\delta(z-Mx)\,dx,\quad A_M(z)=-k_BT\log p_M(z)+C.$$

这里 $x$ 应包含所需积分消去的自由度，$U$ 对应参考系综；若只观察溶质坐标，理解为对完整系综的进一步边缘化。非平衡高温 unfolding 轨迹不能不加检验地用于估计平衡 PMF。

改变映射会同时改变有效自由能、惯性、耗散及噪声。Mori–Zwanzig 投影说明低维动力学一般存在记忆；线性形式的 GLE 只是示意，实际体系可有状态依赖、张量记忆和有色噪声：

$$m_M\ddot z_t=-\nabla A_M(z_t)-\int_0^t K_M(t-s)\dot z_s\,ds+\eta_M(t).$$

**第一版的物理声明：** 我们学习的是特定 $\Delta t$ 下可独立采样的有效随机过程，而不是严格的连续时间 GLE 或传统可积分力场。若未实施平衡详细平衡、涨落耗散关系或力匹配，不宣称满足这些性质，也不宣称可直接在任意时间步长模拟。

---

## 3. Theory：预测充分性、闭合与时空权衡

### 3.1 Representation deficiency（任务信息缺失）

令 $Y=O(X_{t+1:t+L})$（可以是未来向量、终态或事件）。设 $F_t$ 为可用的完整参考历史，且 $R_t$ 为其确定性函数。平方损失下最优预测风险满足：

$$R^*(R_t)-R^*(F_t)=\mathbb E\left[\|\mathbb E[Y\mid F_t]-\mathbb E[Y\mid R_t]\|^2\right]\ge0.$$

该结论由条件期望的正交分解得到。用对数损失且条件分布可比较时，对应差值为条件互信息 $I(Y;F_t\mid R_t)$。这是已知统计恒等式，不是论文原创定理。实际 teacher 只访问数据可用的参考历史，不是全物理状态的 oracle；模型估计的风险差也不一定是理论下界。

### 3.2 Closure deficiency（动力学闭合不足）

为区分任务信息保留与状态推进闭合，固定映射 $M$，比较短历史 $R_H$ 与更长参考历史 $R_{H_{\max}}$。目标选择两个诊断：

$$D_{\rm task}(M,H)=I(Y_{t+1:t+L};Z_{t-H_{\max}+1:t-H}\mid R_H),$$

$$D_{\rm dyn}(M,H)=I(Z_{t+1};Z_{t-H_{\max}+1:t-H}\mid R_H).$$

第一个是目标相关的剩余历史信息，第二个是投影坐标下一步的剩余历史信息。它们含义不同：即使目标预测不依赖长历史，非目标坐标的演化仍可能有记忆，进而影响递归 rollout。

**可实现 surrogate（v1）：** 在固定 mapping 下，训练两个容量受控、同样概率输出形式的 probe（短历史和长历史），用独立验证窗口估计 NLL/CRPS 差值。对 task 与 state 分别测量，并与真实 $H_{\max}$ 的自回归 rollout 对比。正值提示增加历史可能有益；负值也应原样报告，它可能是有限样本、优化或容量误差。历史增加不保证能恢复随机隐藏变量。

- Task probe 的输出在各映射间相同，可比较目标风险；state probe 仅在同一映射下比较历史，避免不同维度、尺度、坐标变换造成的 NLL 不可比。
- 训练 probe 用训练集，选择/诊断用独立验证集；最终测试不参与 mapping 选择。
- 对选择器更新时冻结 probe 参数但允许梯度通过输入，或采用候选配置风险表和离散选择；不能让两个 probe 为了最小化 gap 而一起退化。
- 若目标为确定性或退化变量，优先标准化 MSE、Brier score、CRPS 或有明确噪声模型的 NLL，避免无界密度与尺度投机。
- 一旦 $H=H_{\max}$，相对于这个参照的 gap 为零，只说明没有更多已提供历史可利用，不证明真实动力学严格马尔可夫。

### 3.3 三类误差不是天然可加的

| 诊断 | 实验操作 | 结论边界 |
|---|---|---|
| Task information loss | full-observation teacher vs same-capacity reduced predictor | 信息缺失与估计误差共同影响实测差值 |
| Closure loss | 同一映射下长/短历史预测与 rollout 比较 | 衡量额外观测历史的价值，不是完整 Mori–Zwanzig 核 |
| Model fitting error | 固定 M,H，增加数据或动力学容量；对比合成系统 oracle | 若容量增加解决问题，不应归咎于表示不足 |

不宣称三者构成严格可加的误差分解。论文用 controlled intervention 来定位瓶颈。

### 3.4 解析 sanity check：线性 Gaussian 系统

采用稳定 Ornstein–Uhlenbeck 系统或其精确离散形式：

$$S_{t+1}=A S_t+\xi_t,\quad \xi_t\sim\mathcal N(0,Q),\quad Y_t=C_qS_t,\quad Z_t=MS_t.$$

由 Lyapunov 方程 $\Sigma=A\Sigma A^\top+Q$ 得到稳态协方差。对于固定 $(M,H)$，通过联合 Gaussian 协方差或 Kalman filter 计算条件均值、条件协方差及未来路径预测风险。例如单个未来时刻有：

$$\mathrm{Cov}(Y_{t+L}\mid R_H)=\Sigma_{YY}-\Sigma_{YR}\Sigma_{RR}^{\dagger}\Sigma_{RY}.$$

对小规模系统枚举全部候选坐标子集与 $H$，得到受限映射族中的 oracle Pareto frontier。它是模型选择算法的参照，不是一般非线性蛋白质最优性的证明。

必须覆盖三种机制：可观测的隐藏慢变量（历史可能补偿）、独立随机驱动（记忆无法完全补偿）、所有任务共享慢模态（通用表示应接近最优）。避免只构造有利于方法的物理世界。

---

## 4. Framework design：不大修原方案，明确工程接口

```text
  Static system G       Task q = (O, tau, B)      Condition c
         |                       |                    |
         +-----------------------+--------------------+
                                 |
                  Task-conditioned selector f_phi
                  /                              \
     spatial projector M                         H (history)
                  \                              /
                 selected physical representation R_t
                                 |
                   mapping-aware shared dynamics p_theta
                                 |
                  independent stochastic CG rollout
                                 |
                 instantaneous task readout g_psi / O
                                 |
           path-level losses + closure probe + resource cost
```

### 4.1 Task representation：可泛化的输入，不是任务编号

任务注册表统一定义算子类型、查询位置、目标时间尺度、预算和损失。针对蛋白质，使用 operator embedding + target residue masks/pair lists + physical horizon/budget encoding。目标位置属于静态查询信息；不允许输入该蛋白未来的平均值、未来构象或由测试轨迹计算出的动态特征。训练集估计的全局标准化参数可使用，测试集不得反向进入模型。

```python
TaskSpec = {
    'operator': 'pair_distance' | 'contact' | 'radius_of_gyration' | 'contact_fraction',
    'targets': residue_ids_or_pairs,
    'horizon_ns': float,
    'budget': {'max_beads': int, 'max_history': int, 'cost_cap': float_or_none},
}
Condition = {'temperature_K': float, 'dt_ns': float, 'protocol_id': str}
```

第一版仅实现距离、接触、Rg、接触比例；更复杂任务从上述操作组合而来。先在同一算子下 hold out 查询位置，而不是声称对任意未见物理算子 zero-shot。

### 4.2 Spatial projector：可解释、稀疏、固定的物理聚合

基本形式：

$$z_i=\sum_j W_{ij}x_j,\quad W_{ij}\ge0,\quad \sum_jW_{ij}=1.$$

为避免全局稠密权重带来的隐蔽信息通道，主方法先限定为**硬的、局部、无重叠的分区**。每个原子或预处理后的 basic unit 属于一个 bead，使用质量加权质心。所有 bead 的描述包括质量、成员残基、类型、聚合层级、相连拓扑及静态参考几何。这样节点位置对刚体旋转和平移等变，且可检查真实自由度数。

**推荐映射族：分层 split/merge tree。**

- Level 0：连续序列片段/参考结构局部连通残基块；禁止将遥远无关的原子拼为一个 bead。
- Level 1：残基质心（也可以使用固定 Cα 作为 baseline）。
- Level 2：主链质心、侧链质心；Gly 等无可用侧链分支时保留合法节点。
- Level 3（可选）：目标附近的更细粒度重原子组；核心实验完成后再开启。

由参考结构及拓扑构造固定层级，训练任务条件化 split score，每次选择一个合法的 tree cut，保证覆盖、互斥、预算和连通性。初版采用 greedy split 或 knapsack/动态规划的 constrained hard search；用 Gumbel/straight-through 或软门控进行训练近似，推理必须使用真实 hard mapping。若所有可选分区节点数不可达到恰好 K，统一比较可达的 K 或实际成本；不偷偷补空 bead。

为什么选择层级，而非直接训练自由 $N\times K$ 矩阵？它提供可控搜索空间、跨不同蛋白长度共享的 split 规则、稳定的物理解释和有效的硬预算；缺点是最优性局限于该映射族，论文应明确。软聚合与全局投影仅作为额外 baseline 或扩展。

**选择器输入：** 序列/残基类型、静态拓扑、参考结构距离图、任务目标 mask、$\tau$、$B$、$c$。可选 pretrained sequence embedding，但必须记录其来源及可能的数据泄漏，v1 不依赖大模型。用轻量 GNN（例如 3 层、hidden 128）输出各 tree node 的分裂优先级及 H 的分类 logits。所有参考结构来自可部署的输入，不能由测试轨迹统计得到。

**必须实现的测试：** 每个 basic unit 恰好被分配一次；权重行和为 1；旋转/平移等变；K 满足预算；batch padding 不计为 bead；相同系统和任务下 mapping hash 固定；不同任务可产生不同 hash；训练与推理 hard mapping 的表现分别记录。

### 4.3 Temporal selector：历史不是免费资源

候选 $H\in\{1,2,4,8,16\}$，长历史诊断可扩展到 32，但仅在足够长的数据中使用。定义物理历史跨度 $T_{\rm hist}=(H-1)\Delta t$。

同一 frame 数在 ATLAS 与 mdCATH 中意义完全不同，因此历史选择器使用真实时间跨度和数据步长，不能把两套数据的八帧视为等价。

v1 用因果、有限窗口 history encoder：每个 bead 计算过去位移及时间间隔，使用共享 temporal convolution / attention，严格 mask 早于 H 的帧。对齐处理时，所有帧使用同一 reference frame 变换或等变运算，不逐帧旋转到各自最佳配准后再假装保留原始动力学。rollout 时 history queue 只能由自身生成帧推进。

两个初始化协议必须区分：

1. **Observed-history protocol：** 所有方法从同一最长历史截止时刻开始，可访问各自配置允许的最后 H 帧；报告输入信息量、历史观测成本和推理成本。H=1 的方法不能偷偷使用额外真实帧。
2. **Cold-start protocol：** 只有一帧（及统一静态结构）；H>1 通过模型自身 burn-in 或学习的初始化分布得到历史，记录成本、误差和未观测历史的不确定性。不得用未来真实帧填满队列。

若方法只在 protocol 1 有优势，结论限定为存在历史观测时的预测/模拟，而不是任意单帧初始化的替代 MD。

### 4.4 Shared physical dynamics：先离散随机模型，后 GLE

主模型：mapping-aware E(3)/SE(3)-equivariant stochastic transition GNN。图边由 coarse topology + 当前几何邻域构造；节点特征为聚合质量、残基类型统计、聚合范围及层级；历史编码为因果输入；温度与 $\Delta t$ 条件化。对内部坐标移除整体漂移，旋转一致性由等变模型或明确坐标系保证。

可运行 MVP：

$$\Delta z_t=\mu_\theta(R_t,G_M,c)+\sigma_\theta(R_t,G_M,c)\odot\varepsilon_t,\quad \varepsilon_t\sim\mathcal N(0,I).$$

$\mu$ 为等变向量场，v1 使用每 bead 标量方差（正值、下限约束），固定质心 gauge 时噪声也需投影到相同内部子空间；训练密度/评分应与此一致。初版可以用 energy score/CRPS 的采样训练避开奇异全空间 Gaussian 的 NLL。若独立噪声不能复现相关波动，再增加共享低秩噪声或条件 flow/diffusion，而不是第一天直接开发大型生成模型。

加入 coarse bond-distance/参考接触等软约束仅限于合法局部几何，不能把参考结构冻结以阻止真实 unfolding。用验证集设定异常轨迹判据并报告失败率，不允许不断 reset 来掩盖不稳定。

**共享含义：** 同一 $\theta$ 可处理不同 K、mapping、蛋白与任务；不是假设不同 mapping 对应同一个未条件化势能。对照组使用独立模型和同参数规模的共享模型，分别报告参数、训练成本和样本效率。

**GLE/力匹配（扩展）：** 只有在主实验成立、需要连续时间物理解释时开展。mdCATH 中有瞬时力，但 1 ns 间隔不足以解析 ps 记忆核；只能在验证力映射与系综条件后用作静态平均力辅助监督。对不重叠质心分区，满足相应虚功条件时可采用组内力求和；一般线性投影必须使用满足 $B_f M^\top=I$ 的力映射并考虑约束/质量与实际数据定义，不能直接把 $MF_x$ 当作普适正确的 CG 力。若使用 GLE，另测 FDT/详细平衡（在适用系综）、速度自相关及数值积分稳定性；不把这些作为 v1 未完成的硬门槛。

### 4.5 Task readout：不能用 head 掩盖动力学缺陷

当目标直接可由选中坐标计算，例如已保留目标残基质心的 pair distance，采用确定性几何算子。否则使用共享的小型即时 readout $g_\psi$，只输入当前生成坐标、静态 membership 和目标描述。可采用每个查询残基到所属 bead 的静态 offset + 小型等变 decoder，或标量回归/概率读出。

禁止 readout 读取：后续真实帧、未选择的当前原子坐标、真实未来标签、全蛋白动态 embedding 或额外未计价历史。主方法 readout 不直接生成未来事件；事件由生成路径上逐帧即时读出定义。

三个关键控制：

- 以真实投影坐标运行 readout，报告 oracle-input readout error（只用于诊断，不计入主 rollout）。
- 对不同 mapping 采用同类 head、相同训练预算及输出定义；优先共享训练；可用重新拟合的同容量 head 排除 head 不适配造成的交叉矩阵假象。
- 对需要随机 readout 的观测量，逐帧独立随机解码可能引入虚假快速跳跃，因此优先选可由几何直接计算或重建误差低的任务；若必须引入有记忆 decoder，计入其状态和计算成本。

### 4.6 资源约束与选择器训练

维护成本向量：

$$C=(K,\;3K H,\;\text{edges},\;\text{FLOPs},\;\text{ms/step},\;\text{peak memory},\;\text{initialization cost}).$$

$3KH$ 是存储的坐标标量数代理，不是独立物理自由度数量（整体刚体自由度、约束、相关性均会影响真实维数）。若有 latent/cache/decoder state，另计入成本。先用 K 和 H 的硬约束验证原理，再以实际 GPU profile 拟合 $\widehat C(K,H,E)$，根据物理模拟长度 $L$ 计算总成本。最终用实际 wall-clock 验证代理排名。

**推荐第一版算法（不从头端到端硬搜）：**

1. Sample legal mappings and H across budgets；用共享 dynamics/readout 建立 multi-resolution supernet，充分覆盖各配置。
2. 对小规模系统枚举，蛋白质用 beam/greedy split、随机分区、task-only、VAMP 与 learned selector proposal 构成候选集合；固定权重快速评估 validation task/closure/rollout risk。
3. 为每个训练系统、任务及预算得到候选 Pareto set；选择器学习最优可行配置的排序/分裂决策及 H 分类（候选表是近似 teacher，不称全局最优）。
4. 使用选择器产生 hard mapping，交替更新 dynamics/readout 和 selector（straight-through / candidate ranking / policy gradient 三选一；优先 ranking + 硬候选局部搜索，避免引入高方差 RL）。
5. 用小批次自由 rollout 与闭合诊断进行联合微调；再冻结选择器，在未见配置上评估泛化。

训练数据内分出 inner-fit / inner-select（按 replica 或非重叠时间块）以构建候选 teacher；外部 validation 调超参数，test 完全锁定。supernet 候选排序可能有权重共享偏差，最终对 top configurations 与 baseline 做相同训练预算的独立复训检查。

---

## 5. Training objective 与具体训练流程

### 5.1 损失定义

$$\mathcal L=\lambda_y\mathcal L_{\rm readout}+\lambda_p\mathcal L_{\rm pred}+\lambda_z\mathcal L_{\rm trans}+\lambda_r\mathcal L_{\rm rollout}+\lambda_c\mathcal L_{\rm closure}+\lambda_g\mathcal L_{\rm geom}+\lambda_b\mathcal L_{\rm budget}.$$

| Loss | 计算内容 | 注意事项 |
|---|---|---|
| readout | 当前真实 Z 的目标 O(X) 重建/分类误差 | 区分读出瓶颈与动力学瓶颈 |
| pred | 从 R_H 预测目标未来分布，与 full teacher/真实 Y 比较 | 仅辅助 probe；不能代替生成模型 |
| trans | 一步随机转移 proper score，坐标尺度与 K 归一化 | 不只拟合 conditional mean；测试方差校准 |
| rollout | 从真实初始历史自由生成 L 步，比较目标路径及分布 | 不用后续 teacher forcing；随机预测不以逐条路径 MSE 为唯一损失 |
| closure | 长/短历史 cross-fit 风险差的正部或其候选排名 | task gap + state gap（state gap 仅同 M 可比）；不能通过退化 mapping 最小化 |
| geom | 合法拓扑/物理几何约束、漂移/异常惩罚 | 不限制真实构象变化 |
| budget | 超预算 hinge 或硬筛选 | 推理一定满足硬约束，成本代理不代替实测 |

第一版使用 multi-step energy score（随机生成 K_s 条样本，与参考目标向量比较，同时包含生成样本间距离）及可微统计量，如分段滞后相关、目标方差。对于接触/阈值事件，训练用 soft contact，评价使用冻结的 hard threshold。各 loss 在训练集尺度下归一，闭合项不单独优化。

### 5.2 训练顺序和建议参数（初始值，不是调参结论）

| 阶段 | 工作 | 建议设置 |
|---|---|---|
| T0 | 数据与固定映射 baseline smoke test | 8–16 个小系统，1–2 个任务，H=1/8 |
| T1 | 固定 M,H 训练 stochastic dynamics + readout | 3–5 层 GNN、hidden 128；AdamW lr 3e-4；batch 以有效 bead/frame 数控制；先 1–5 万 updates |
| T2 | 多配置共享预训练 | K 为可达预算网格；H=1,2,4,8,16；任务/系统分层采样；配置信息显式传入 |
| T3 | 候选评估和 closure probes | 合成系统用 oracle；蛋白质每任务先 8–16 个候选；独立短/长 probe；冻结候选 evaluator |
| T4 | 训练 selector | hard ranking / split supervision；H categorical；cross-validated candidate labels |
| T5 | 交替微调 | 先短 rollout 4、8、16 步，再按验证稳定性增加到 32/64；每次只更新一部分模块 |
| T6 | 冻结与最终评测 | 固定 config/checkpoint/seed；所有 baseline 同样协议；不得根据 test 改任务或指标 |

学习率、隐藏层规模、训练步数及 rollout curriculum 都是起点。记录 validation curves 和有效训练样本；不能因为某方法较慢就给予不公平的训练更新数。主报告应同时给训练预算匹配与推理预算匹配结果。

### 5.3 训练/推理合同伪代码

```python
# Training: static context and task do not include future labels.
M, H = selector.select(graph, task, condition, hard=True)
Z = project(M, X_window)  # train only; reference window includes supervised future
Gm = build_coarse_graph(graph, M)
init = Z[past_end - H + 1 : past_end + 1]
y_ref = observable(X_future, task)

loss_readout = score(readout(Z_current, Gm, task), y_current)
loss_trans = transition_score(dynamics, Z, Gm, condition, H)
Z_hat = rollout(dynamics, init, Gm, condition, steps=L, n_samples=S)
y_hat = readout_path(Z_hat, Gm, task)  # instantaneous readout only
loss_path = proper_path_score(y_hat, y_ref)
# closure diagnostics from held-out / frozen probes, budget from hard mapping

# Inference: only initial observed frames or a single-frame initializer.
M, H = selector.select(graph, task, condition, hard=True)
state = initialize_from_allowed_observations(M, H, x_init, protocol)
for step in range(L):
    state = dynamics.sample_and_advance(state, Gm, condition)
    save(state.current, readout(state.current, Gm, task))
# Never project a new reference frame after initialization.
```

---

## 6. Data plan：ATLAS 与 mdCATH 如何真正发挥优势

### 6.1 数据事实与角色分工

| 数据集 | 公开版本关键性质 | 本项目定位 |
|---|---|---|
| ATLAS [1] | 常用公开数据约 1,390 条蛋白链；每链 3 条 100 ns 独立 replica；原始坐标保存间隔 10 ps；论文的生产模拟温度为 300 K | 主蛋白质动力学 benchmark；局部/全局任务、亚 ns 到数 ns 的时空权衡、同温度重复轨迹泛化 |
| mdCATH [2] | 5,398 domains；5 个温度（320–450 K）各 5 个 replica；坐标与瞬时力每 1 ns；平均轨迹 464 ns；总量约 3.3 TB | 较粗时间尺度的跨蛋白/多温度迁移；320 K 主分支，高温 unfolding 作为额外的非平稳挑战；可选力监督 |

上述为公开数据描述，**尚未检查用户服务器上的实际文件版本、stride、是否仅有 Cα/主链、是否有力及 topology**。正式第一步必须生成 inventory，不应根据论文直接假设本地完整性。

ATLAS 与 mdCATH 的力场、温度、结构覆盖、时间分辨率和采样协议可能不同；不能把两者的轨迹首尾拼接，不能将 mdCATH 的 320 K 当作 ATLAS 的 300 K，也不能将高温 unfold 的累计频率称作室温平衡概率。若跨域微调，显式条件化并分别评估；主结果不依赖混合训练。

### 6.2 Phase D0：本地数据 inventory（必须先做）

生成 `data_manifest.parquet`，每一行对应一个 replica：

```text
dataset, source_version, protein_id, domain_id, chain_id, seq_hash,
cath_id_or_family, temperature_K, replicate_id, n_residues, n_atoms,
atom_selection, topology_path, trajectory_path, force_available,
coordinate_unit, force_unit, dt_ns, n_frames, duration_ns,
protocol_id, quality_flags, split, file_checksum
```

检查：文件能否打开；原子顺序/残基编号是否一致；PBC unwrap/reimage；缺失原子与 chain break；单位统一为 nm/ns/K（或 Å/ns/K，但只能选一套）；轨迹步长是否真实；力和坐标是否对应同帧；NaN；明显异常/短轨迹；可用参考结构与序列；不同库是否存在同蛋白或同源 domain。不要提前把 TB 级数据全部复制为 NumPy；优先 lazy HDF5/trajectory reader，cache 低成本 basic-unit coordinates 和 observable arrays。

建议创建 `scripts/audit_data.py`、`reports/data_inventory.md`、`data_manifest.parquet`。记录可用的温度、实际 dt 分布、蛋白长度分布、存储和每批加载速度。原始数据只读，所有衍生数据有版本与 manifest checksum。

### 6.3 Phase D1：严格切分与泄漏控制

- 先按照 sequence cluster（例如 MMseqs2 30% identity 且适当 coverage，初值 70–80%；记录实际规则）做 protein-group split，结合 CATH superfamily/结构相似性检查。ATLAS 与 mdCATH 联合去重/聚类；同一蛋白的不同温度、replica 与 domain 重叠不能进入不同蛋白 split。
- 建议 70/15/15 train/validation/test，按 cluster 切分，并保存固定 ID 清单。比例仅为初始方案，实际按数据可用性调整并在训练前锁定。
- 另设 within-protein replica split：ATLAS 两条用于拟合/内部选择、第三条最终测试；内部选择在训练 replica 中按时间块划分并 purge 重叠窗口。mdCATH 可用 3/1/1 replica 划分。该协议与 unseen-protein test 独立报告。
- 若切时间块，边界隔离至少 $H_{\max}+L_{\max}$ 帧，禁止相邻重叠窗口跨 split；更长 decorrelation block 由训练集自相关确定。标准化、阈值、参考接触、TICA/VAMP 变换与 task 采样规则只在训练/静态参考结构上拟合。
- 未见蛋白 test 仅可提供静态 G 与允许的初态历史；zero-shot 不允许测试 replica 拟合参数。few-shot 单独规定 adaptation replica 和 evaluation replica，固定 0/少量数据的数量与梯度步数。

### 6.4 Phase D2：先 pilot 再扩充数据规模

| 版本 | ATLAS | mdCATH | 用途 |
|---|---|---|---|
| smoke | 8–16 个蛋白 | 8–16 domains，320 K | 数据管线、mapping、rollout 测试 |
| pilot | 约 40–80 个蛋白 | 约 80–160 domains，320 K | 按长度/家族分层，寻找任务差异与时空权衡 |
| main | 约 200–400 个蛋白（含独立 test） | 约 300–800 domains，先 320 K | 泛化、Pareto、统计显著性 |
| scale-up | 更大可用子集 | 多温度 | 仅在核心机制已成立、I/O/GPU 可承受时推进 |

以上是资源规划的建议数量，不是必须达到的规模；最终 main test 建议至少 30 个独立蛋白/cluster，并给出实际功效与不确定性。先按预注册标准随机分层选取，不能看到 test 上效果再挑有利蛋白。候选任务可以依据训练/验证的方差和事件支持率筛选，但测试结果要按实际支持率全量报告。

### 6.5 Phase D3：真实时间尺度设置

- ATLAS：先测试 $\Delta t=0.1$ ns（原始 10 ps 时每 10 帧取一帧），在 10 ps/0.1 ns 两种采样分辨率上做子集敏感性；$H=1,2,4,8,16$ 对应历史跨度 0、0.1、0.3、0.7、1.5 ns。推荐评估 horizon 1、5、10 ns（分别 10、50、100 步）。
- mdCATH：原始 $\Delta t=1$ ns，$H$ 同网格意味着历史跨度 0、1、3、7、15 ns；评估 5、10、25 ns（受可用轨迹长度限制）。不插值制造不存在的亚 ns 动力学。
- 可对 ATLAS 下采样至 1 ns，作为 matched-stride transfer 的辅助实验，但仍保留温度/模拟协议差异。
- 100 ns 参考轨迹不自动提供微秒级平衡/动力学真值。超出可验证时间尺度的 rollout 可以展示稳定性，不能宣称准确预测未观测罕见跃迁。

---

## 7. Benchmark task library：第一版明确做哪些物理任务

采用同一蛋白上的多任务和不同查询位置，确保“任务不同”不是“蛋白不同”的混杂效应。任务标签必须从原始参考坐标按固定规则生成。

| ID | Task | Instantaneous observable | Path metrics | 优先级 |
|---|---|---|---|---|
| Q1 | Global size / shape | 溶质质心的质量加权 Rg；可扩展形状张量 | 边缘 W1、均值/方差、ACF | P0 |
| Q2 | Local contact motion | 两残基质心距离、接触指示 $1[d<d_0]$ | 距离 W1、ACF、状态转移概率 | P0 |
| Q3 | Regional contact network | 给定区域的参考接触比例 $Q_A$；局部/远端不同查询 | 分布、ACF、contact fraction 变化 | P0 |
| Q4 | Coupled regional motion | 两个区域的距离/接触量构成的向量 | 交叉相关、联合分布、滞后关联 | P1 |
| Q5 | Local gating proxy | 指定残基组间距或几何开合指标 | first-passage/survival、占有率、dwell | P1（支持足够时） |
| Q6 | High-temperature unfolding | 全局参考接触比例或 Rg，按初态和温度条件化 | 非平稳时间曲线、首次越阈值生存曲线 | P2（mdCATH） |

**任务设计细节：**

- Q2 用距离为主要连续量，同时定义 frozen contact threshold。示例 $d_0=0.8$ nm 对残基质心仅是初始选项，应根据化学定义与训练集预注册；所有模型共用同一阈值。排除相邻序列残基及无波动的恒定 contact（按 train/validation 规则），不要在测试集按表现过滤。
- Q3 的参考接触从初始结构、固定距离阈值及最小序列间隔（例如 |i-j|≥4）确定；为每个蛋白生成多个局部区域，使任务有不同空间位置。
- Q4 研究的是统计耦合，不是直接证明变构因果机制；若要宣称 allostery，另做受控扰动/实验。
- Q5 是 gating proxy，不等同于真实隐藏口袋功能。真正 pocket volume / solvent accessibility 需要原子级几何、验证 readout 与可靠事件采样；不把它作为最初 ICML 验收。
- Q6 不假定高温轨迹已平衡；按起点、温度及 elapsed time 比较，不直接用其静态边缘分布作为 PMF。

最少任务集合：Q1 + Q2 + Q3，其中 Q2/Q3 每个蛋白至少两个不同查询。可观测量的当前值与时间相关量必须同时比较。平衡态性质与动力学性质可以在同一算子下改变任务 horizon/目标指标来验证独立的时间尺度效应。

---

## 8. Experimental plan：先用可控物理验证机制，再做真实蛋白

### E0. Data and implementation sanity checks（阻塞一切后续实验）

输入 inventory、unit tests、固定 mapping + H=1 baseline。验证至少 8 个系统的原始轨迹、coarse projection、target values、模型训练、自由 rollout、结果存储均可端到端复现。必须检查 SE(3) 变换、一致 PBC、原子顺序、history mask、随机种子、无真值泄漏。保存一个 reference window 的手工可核验结果和 rollout trace，证明预测循环不访问未来帧。

**通过标准：** 所有关键 contract tests 通过；manifest 与实际轨迹一致；固定基线能在简单系统上稳定生成；否则停止扩展模型。

### E1. Linear Gaussian oracle benchmark（理论与算法正确性）

- 构造 8–12 维可枚举的小系统，3–4 个目标 $C_q$，不同 coupling、噪声强度和 timescale separation；另用 32–64 维测试扩展性。
- 预算 $K\in\{2,4,6\}$（按系统维度调整），$H\in\{1,2,4,8,16\}$。小系统枚举所有合法 coordinate subsets；计算解析条件协方差及预测风险，模拟轨迹测试独立 rollout。
- 训练在不同 $A,Q,C_q$ 的系统集，测试未见耦合矩阵/目标；对共享慢模态、强噪声隐藏变量给负对照。
- Baselines：full-state oracle、fixed random/sensor selection、task-only optimal linear prediction、PCA、TICA/VAMP、goal-oriented linear projection（若允许密集投影，则单独标明映射族）、固定 H 的空间选择、固定 K/M 的历史选择、联合搜索 oracle。

**必须产出：** 解析风险与经验风险一致性；oracle Pareto gap；K×H heatmap；不同任务选中变量；何时历史有效/无效的解释。建议初始门槛：合成系统上 learned feasible regret 不高于同一映射族 oracle 与强固定 baseline 之间差距的 20%，或者清楚解释失效；不把此门槛当作数学保证。

### E2. Nonlinear dynamics benchmark（验证不是 Gaussian 特例）

建立 2–3 类小系统：耦合 Langevin 振子链；含局部双稳态势垒的耦合粒子；带独立噪声隐藏驱动的多自由度系统。物理参数可变，任务为局部开关、远端响应及整体尺度。所有轨迹用可信求解器生成，检查步长收敛，独立种子划分；可重复生成足够长的 reference 估计事件分布。

比较相同 K/H 下任务交叉矩阵、独立 rollout、首达时间分布和 memory ablation。通过改变耦合强度或隐藏噪声控制历史信息可恢复性。特别检验联合算法在不存在时空补偿的系统中能否退回较合理的方案。

### E3. ATLAS pilot：最重要的 go/no-go

在约 40–80 个蛋白质、Q1/Q2/Q3、两个压缩预算与 H=1/8 上进行以下四组对照：固定均匀映射、强通用学习映射、task-only 学习映射、task+closure 学习映射。动力学骨干相同，读出公平，训练数据一致。先从 within-protein replica protocol 开始，然后做小规模 unseen-protein。

**先验验收建议：** 在至少两类任务、多个系统中 task-conditioned 比 universal baseline 有可重复的目标路径误差改善；相同映射下至少一部分任务的 H>1 能改善目标路径，而不是只改善 one-step score。效应量与 AA replica noise 一起报告。若没有信号，先检查任务可辨识性、readout error、baseline 是否已充分覆盖、历史物理跨度，而不是盲目升级网络。

### E4. Full task cross evaluation（验证 H1）

训练/生成各任务 $q_i$ 的 mapping $M_i$，固定 K,H 及相同模型容量。对每个 $q_j$，使用相同读出协议评价独立 rollout。交叉矩阵行是选用的 mapping，列是评价任务。固定映射比较和共享/重新训练同类 head 两种协议均报告；重新训练只能用训练数据。

同时对同一算子的不同目标位置做交叉评测，减少不同指标单位的混杂；不同任务统一报告以强通用基线为参照的相对误差，而不是任意混合原始单位。

**必须产出：** 每个 K 下 cross-task matrix；与 universal baseline 配对置信区间；可解释的 mapping 可视化、任务间分区差异（如 variation of information），以及任务位置改变时分辨率如何重新分配。映射差异本身不算优势，必须对应下游物理改善。

### E5. Spatial–temporal Pareto surface（文章核心实验，验证 H2/H3）

选择可达 K 网格（例如 K/R = 0.25、0.5、1、1.5，受合法分区限制），H=1,2,4,8,16。对固定任务、同一采样步长、同一评估 horizon 建立 K×H 表；记录任务分布/动力学误差、成本、闭合诊断和稳定性。至少 3 个不同任务类型或查询组、多个蛋白/seed。

画出满足预设目标误差的 feasible frontier，报告实际 GPU 成本。比较：

- 空间固定，自动选 H；H 固定，自动选空间；两者联合选择；强 universal mapping + H 搜索；可行的候选枚举/网格 search 上界（只在 validation 选择）。
- 移除 closure 项，保留任务监督与 rollout；移除 rollout 项，保留 one-step；移除预算项；固定 task conditioning；替换 history 为时间顺序打乱的历史（同输入大小，检验是否利用时序信息）。
- 对有意义的 H 做 observed-history 与 cold-start 两种初始化。对所有模型比较相同 physical horizon 与实际模拟成本。

**必须产出：** 可行区域热图；误差—延迟 Pareto 曲线；自动选中 (K,H) 与候选最佳之间差距；闭合风险差与实际 rollout 改善的关系。不是只展示某个好看的 K/H 配对。若曲线不单调，保留真实结果并解释。

### E6. Independent rollout fidelity（验证 H4）

训练轨迹与测试 replica 独立。从每个 test system 的不重叠起点生成例如 16–32 条随机轨迹（按开销和统计功效调整）。短、中、长 horizon 分别报告；整个 rollout 不重置到真实坐标，不在生成中 backmap 后读取真值。以同长度、同初始化规则的 reference path windows 对照；条件预测仅使用实际有对应初态的参考，边缘统计与条件分布分开报告。

评估目标的边缘分布、ACF、转移统计、跨区域相关（有数据支持时）、几何稳定性、失败率。随机过程不要求复现某条微观轨迹的每一个细节；将样本分布校准和平均预测误差分开。

**必须产出：** 代表性真实/生成时间序列、聚合物理指标与置信区间、最长可验证时长、失败案例。至少证明主结果不是通过直接预测终态事件而得来。

### E7. Generalization and few-shot（验证 H5）

| 设定 | Train | Test | 关键对照 |
|---|---|---|---|
| New protein | train family clusters | held-out clusters | fixed mapping、universal、task-conditioned |
| New query | 距离/接触/区域的部分 query | 未见残基对/区域 | task ID 模型、structured task embedding |
| New budget | K/H 网格部分点 | 未见合法预算 | interpolation 与固定模型搜索 |
| New horizon | 部分时间尺度 | 未见 horizon | 相同 dt、独立目标路径 |
| Few-shot | 共享预训练 | 新任务/蛋白少量独立适配数据 | 从头训练、冻结 selector、冻结 dynamics、全量微调 |

优先完成 new protein + new query + new budget；unseen horizon 可在时间允许时追加。对于 few-shot，用 0、1、5、10 ns（ATLAS，视 dt 和数据）或 0、5、10、25 ns（mdCATH）真实适配长度，并记录独立 replica 的数量、帧数、更新步数与实测训练成本。不能仅用数百万高度重叠窗口充当独立样本。

### E8. mdCATH secondary validation（外部真实性与多温度挑战）

先单独训练/评估 320 K、1 ns stride 的子集，复用同一算法与任务类型。再做 ATLAS 1 ns stride → mdCATH 320 K 的 transfer，分别报告 zero-shot、少量 fine-tuning、从头训练；温度和 protocol 显式输入，且两库 cluster split 无交叉泄漏。最后可尝试较高温度 unfolding task，使用非平稳生存统计，不混入平衡主结果。

**必要结果：** 至少一项核心结论（任务依赖或空间—历史联合优势）在独立数据域复现，而非必须训练全 mdCATH。若 ATLAS 结果好而 mdCATH 不成立，首先区分 stride、温度、domain 截断、采样支持和模型迁移的影响，诚实报告边界。

---

## 9. Metrics and statistics：如何判断物理结果真的正确？

### 9.1 指标体系

| 维度 | 主要指标 | 备注 |
|---|---|---|
| Task instantaneous information | 标准化 MAE/RMSE、contact Brier、oracle-input readout | 不作为独立 rollout 的替代指标 |
| Marginal statistics | W1/训练尺度、均值/方差误差、联合 energy distance | 静态好不代表动力学好 |
| Temporal statistics | lag grid 上 ACF RMSE、cross-correlation error | 明确物理 lag；去均值/归一方法冻结，常量信号单独标记 |
| Transition | 固定 lag 两状态转移概率矩阵误差 | 使用同阈值和相同时间间隔；支持数与 CI 同时报告 |
| Event | Kaplan–Meier survival distance、first-passage、dwell distribution | 右删失保留，不把未发生事件设为最大时长的真实跃迁 |
| Conditional prediction | CRPS、energy score、Brier score、coverage | 初态条件可比时使用；与边缘统计分开 |
| Stability | 数值异常率、几何异常率、漂移、有效完成率 | 所有失败轨迹保留计数，不只报告幸存者 |
| Efficiency | ms/step、ns simulated per wall-clock hour、peak VRAM、参数量、预处理/初始化/训练成本 | 同 GPU、batch、precision、horizon 与采样数；包含映射/readout/历史更新 |

如果主指标需要一个统一标量，预注册：连续任务采用等权的 normalized W1 + ACF RMSE（每项先独立标准化/报告）；事件任务另用转移矩阵误差及 survival distance。不能为了赢 baseline 事后调权。也可以直接使用多指标 Pareto 而不强行合并。

### 9.2 AA–AA noise floor 与采样限制

参考轨迹之间本身有误差。对同一蛋白同一条件的独立 AA replica 或不重叠的等长度 reference blocks 计算同一组指标，作为 reference reproducibility/noise floor。用于标记目标精度容限，例如在有足够数据时以验证集 AA–AA discrepancy 的量级定义可接受误差；有限 replica 的估计带不确定性，不是严格物理误差下界。

如果独立 reference 本身不一致，不能说生成模型“失败”或“已经复现真实平衡”而不说明统计误差；可将该系统标为低支持，并报告数量、原因以及全部系统结果。对于 event，建议至少 20 次可用转变作为初筛（在验证集定规则；考虑相关性和删失），不足时以探索性/NA 标识，不提供稳定的速率结论。

### 9.3 统计单位与公平性

- 合成系统：以独立物理系统/随机 seed 为单位；蛋白质：以 protein 或 sequence cluster 为主要配对统计单位。采用 hierarchical bootstrap（protein/cluster → replica 或 trajectory block），避免把相关帧和同一模型的数千个 rollout 起点当作独立蛋白样本。
- 每个关键模型建议 3 个训练 seed；报告 mean/median、95% CI、paired effect size、完整失败率。对少量预注册 primary comparisons 进行多重比较控制（如 Holm），探索性结果清楚标注。
- 选择模型和精度容限只能使用 train/validation；最终 test 数据一次冻结评估，不能挑 seed、任务、protein 或 horizon。
- 对所有 baseline 使用相同任务定义、采样间隔、参考初态、读出信息、训练样本、模型容量级别、训练预算及 hardware；改变任一项需独立标注。
- 真实 wall-clock：warm-up 后 GPU synchronize；至少重复 3 次；分别测 batch=1 与代表性批量；禁止把 padding 省略的速度误认为有效 sparse speedup。物理时间模拟速度仅适用于同一有效离散步长和误差容限，不主张相对传统 MD 的加速，除非做了同任务同精度的直接 benchmark。

---

## 10. Baseline matrix：表示学习、动力学生成与应用竞争力

本节是可执行的 baseline specification。P0 = 主文必做（包括明确的适用性审计）；P1 = 强烈建议，资源不足时降至附录；P2 = 扩展。不要把所有方法塞进一个排行榜：A 测表示选择，B 测端到端生成，C 测内部因果消融。AA MD 是有限采样的物理参考，不是学习模型。所有方法在 test 解锁前冻结配置。

### 10.1 Benchmark A：Representation learning / coarse-graining（论文主体）

| ID | 方法 | 具体运行方式 | 优先级 |
|---|---|---|---|
| B0 | Full available coordinates | 无压缩，同骨干、同历史和 readout；全残基与可用全原子分别标注 | P0 |
| B1 | Uniform partition / Cα / backbone-sidechain | 同 K 的合法均匀分区；天然分辨率另列 | P0 |
| B2 | Random legal partition | 同映射族/K，多随机种子 | P0 |
| B3 | CG Autoencoder [3] | 原生 reconstruction mapping 或同映射族重建目标复现；冻结映射再训练同动力学 | P0 |
| B4 | VAMP-CG / Slicing and Dicing [4] | 同合法候选空间，最大化 VAMP-2，接入同动力学 | P0 |
| B4a | PCA / TICA / linear VAMP [9] | 训练集内坐标特征上的连续 latent；统一 latent simulator | P0 |
| B4b | VAMPnet [10] | 非线性状态表示、原生转移矩阵；可选连续 latent adapter | P1 |
| B9 | SPIB [5] | 原生 reaction coordinate + kinetic model；另做任务条件化预测瓶颈和 rollout adapter | P0 |
| B10 | ASCG [6] | 有真实力数据的小规模 mdCATH 或作者示例；原生投影及动力学 | P1 |
| B11 | Candidate-search oracle | 小系统精确受限 oracle；大系统 validation 搜索上界参照，非全局最优 | P0 |

**VAMP 必须有两个不同实现，不能用 TICA 代替全部 VAMP 对照。** [4] 已直接研究选择 CG mapping 以保留慢模态，并提供分析代码。它是本研究最接近的已发表物理 mapping baseline。

- B4 (VAMP-CG): 复现作者小体系结果，再在我们的 hierarchy/合法分区上计算各候选的训练轨迹距离特征，使用同一候选池、相同 K、固定 score rank r（不超过所有候选的有效秩）、相同 lag 与正则化。计算 $S_2=\|C_{00}^{-1/2}C_{01}C_{11}^{-1/2}\|_F^2$ 的截断版本；协方差只用 train，validation 选择 lag/候选。常数模态处理一致。每个 replica 独立构造 lagged pairs。小系统枚举，大系统使用与 ours 相同候选数量/搜索开销的搜索或可微优化；额外记录原生方法与适配的区别。选出 M 后冻结，训练与 ours 相同的 mapping-aware dynamics、readout；H=1、固定长 H、validation 最优 H 三种对照。另加任务加权 VAMP 或目标相关特征的 VAMP-CG（明确为我们实现的强变体，非原论文）。
- B4a: 使用 deeptime PCA/TICA/VAMP 或 sklearn PCA；输入共同的训练集内特征（距离、接触、必要时 torsion sin/cos），按训练集标准化；在各物理 lag 上验证 latent rank。TICA 适用于相应平衡/可逆近似，非平稳数据优先 VAMP。可用 `deeptime.decomposition.VAMP`。连续 latent 接统一随机 latent transition（如同容量 MLP/GRU），再从生成 latent 读出 O。不能将 latent 直接输入需要粒子坐标的 SE(3) GNN，也不能将 latent 维度 d 称为 bead 数。
- B4b: 使用 VAMPnet 的 soft state assignment 及转移矩阵生成 state trajectory；训练集估计每个状态的 observable emission，在测试轨迹上计算相同可观测量统计（仅有合法 emission 时）。检查 implied timescale/CK test；不把状态概率视为原子坐标。

**SPIB 必须作为 P0，而不是可选附录。** SPIB 通过压缩当前构象并预测延迟后的状态学习反应坐标；其预测延迟不是输入历史长度，正是本文需要明确区分的概念。官方 PyTorch 实现及 pip 包见 [5,11]。

- Native SPIB: 使用相同训练轨迹特征，训练集聚类产生初始状态，保留原生状态迭代/refinement；搜索 latent d、IB 权重 beta、预测 lag，记录状态数、state prediction NLL、VAMP/CK 等诊断。按最终 encoder 产生 latent，仅在初始化时使用真实轨迹。原生 state/MSM 生成与适配后的 latent rollout 分列。
- Task-SPIB（本文适配，不能称原作者方法）: 将 Q2/Q3 的 contact/gating 状态或 Q1/Rg 的 train-defined 分箱作为未来状态标签；为每个 q 训练或使用结构化 q 条件，保留 IB 正则；不允许测试标签参与 refinement。连续任务同时报告不分箱的公共物理指标，必要时用训练集 emission/readout；可另做连续目标的 variational predictive bottleneck（VIB），不能称原生 SPIB。给它同样的 H 搜索和预算，不人为限制竞争者为 H=1。
- Latent rollout: 以冻结的 encoder 生成 train latent sequences，拟合与 PCA/TICA/VAMP 相同的 stochastic latent transition，比较相同 d、H 和实测成本。可用 state transition + emission 作为较轻原生对照。readout 统一参数级别、训练协议、相同 observable；输出不是原子坐标就不评估全原子几何。状态 emission 的时间独立性若破坏 ACF，应作为模型限制而非隐藏。

**CG-AE / ASCG:** [3] 学习离散 CG 映射与重建/力场；在 ATLAS 缺真实力标签时只进行坐标重建目标的 mapping 复现，命名 CG-AE-mapping + shared dynamics，而不是声称复现其完整力场。ASCG [6] 是力驱动的非粒子线性投影及有效方程方法；先复现作者示例，再确认本地 mdCATH force 数组定义、时间对应、单位和样本支持；不得用坐标差分冒充原子力。若不兼容，记录原因和实际复现范围，不能声称击败完整 ASCG。

### 10.2 Benchmark B：External trajectory generators（应用验证）

| ID | 外部模型 | 原生能力 / 使用协议 | 优先级 |
|---|---|---|---|
| X1 | MDGen, NeurIPS 2024 [12] | ATLAS checkpoint，首帧条件 forward simulation，400 ps stride；整段生成 | P0 |
| X2 | BioEmu2 [13] | 指定初态和 lag 的随机传播；1 ns 及以上共同 lag，真实 time-ordered rollout | P0 |
| X3 | ConfRover, NeurIPS 2025 [14] | ATLAS 自回归动力学、序列历史；以官方 checkpoint/config 支持的 stride 与上下文为准 | P1，兼容时升 P0 |
| X4 | AA reference MD | 同 protein/温度/protocol 的独立 replica；不是待击败的模型 | P0 |
| X5 | Persistence / empirical stationary sampling | 保持初态、从 train empirical ensemble 独立采样；后者不具有真实 kinetics | P0，廉价 sanity checks |

**X1 MDGen（主外部 baseline）**。作者公开了 ATLAS 训练流程、splits、模型权重和 `sim_inference.py`。官方 ATLAS 配置 stride=40 × 10 ps = 400 ps，250 frames、crop=256（训练配置，不等同于推理硬长度限制）。在本地数据审计后使用 ATLAS 版本 `atlas.ckpt`，而非 tetrapeptide checkpoint。官方入口为 `python sim_inference.py --sim_ckpt atlas.ckpt --data_dir <prepared_atlas> --num_frames 250 --num_rollouts 1 --split <split.csv> --suffix _R1 --out_dir <out>`（原生示例，实际重复数与初态 adapter 需按本 benchmark 调整）。官方 ATLAS 示例不使用 `--xtc`；检查输出拓扑及帧数，转换统一 schema。仅使用首帧条件 forward 模式，不用未来终点 TPS、upsampling 或 inpainting 作为 forecasting baseline。审计脚本是否读取 reference 后续帧作为非条件输入或长度信息；只允许合法静态元数据/初态。先跑官方示例，再改为共享起点列表并验证未来帧替换不会改变生成条件。整段生成的成本按整段计，不强行改为逐帧推理；若拼接超过原生窗口，作为单独协议验证边界效应。旧依赖建议独立环境并测试 H800 兼容性，禁止直接污染主环境。公开权重与代码见 [12]。

**X2 BioEmu2**。采用 `EmuSession.propagate()` 或 `simulate_trajectory()`，后者生成有时间顺序的轨迹；单次从同一初态采样多个 endpoint 不等同于连续轨迹。官方推荐 lag 为 1–1000 ns；主比较采用 1 ns，必要时另测 10 ns（参考支持充足时）。固定无粒子重采样 sampler 和默认设置，缓存静态 embedding，分别计 cold/warm 成本；不使用 task steering。统一完整原子初态/拓扑映射；不擅自补齐缺失原子并忽略其误差。保存 physicality 报告和所有失败帧。平衡采样只进入静态表，不参与 ACF/转移排名。公开接口见 [13]。

**X3 ConfRover**。与本研究的时间记忆最相关的现代神经轨迹 baseline。先核验作者公开实现、checkpoint、训练集清单、默认 stride、上下文帧数、采样步数与可支持长度；按 native autoregressive 配置生成，不把其 diffusion decoder 或 temporal module 关闭作为主对照。若支持相同历史窗口，增加 history-matched track；否则按 native 信息量独立报告。论文确认在 ATLAS 上实验，但本次调研尚未确认可直接运行的公开权重与推理接口，因此不得把它写成已部署；M0 必须记录复现状态，失败时仍保留 MDGen 与 BioEmu2 主对照。

### 10.3 三套时间网格与数据公平性

| Track | 数据 / dt | 比较对象 | 计划 horizon（按参考支持冻结） |
|---|---|---|---|
| A-native | ATLAS 原始或 10/100 ps 等内部 stride | ours、VAMP/SPIB、固定/学习映射 | 按 E3–E6 原计划 |
| B-MDGen | ATLAS 0.4 ns | ours、MDGen、同骨干 full/fixed | 10、20、约 100 ns 原生窗口内（以实际帧时间为准） |
| B-BioEmu2 | ATLAS 1 ns；mdCATH 1 ns 可独立复现 | ours、BioEmu2、同骨干 full/fixed | 10、20、50 ns；不超出参考支持 |
| B-common（补充） | ATLAS 2 ns 输出评测网格 | MDGen 每 5 帧、BioEmu2 每 2 步、ours 对应采样 | 同一物理时长，例如 20 ns |

B-common 只是共同输出网格，生成模型内部仍使用各自合法 stride，不能宣称相同内部动力学步长；不得用插值创造高频动力学。H 个连续观测帧的实际历史跨度为 $(H-1)\Delta t$；同时记录 H 和 history_ns。外部模型比较至少有两条独立协议：single-frame cold start（所有模型仅给共同 x0，ours 的历史由自身生成/合法初始化）与 observed-history（仅同等信息模型直接配对，原生单帧模型作为不同信息条件的参考）。不得将多帧观察的收益算作算法优势。生成中禁止 teacher forcing 与 reference 重置；轨迹间隔/初态时刻一致，burn-in 与失败处理预注册。

**两条数据公平口径：** (i) matched-training：同一 cluster split、训练轨迹、可用信息与训练预算，重训方法学对照；(ii) published-checkpoint：保留原生训练成本与数据差异，比较实际应用性能，不据此声称纯算法优越。MDGen 官方 ATLAS splits 应下载并与本地序列聚类交叉核验；ConfRover 和 BioEmu2 也检查可获得的训练/验证名单。分别标记 confirmed held-out、known overlap、unknown；主泛化结论只来自可验证 held-out，unknown 仅应用对照。不能用仅更换 replica 证明未见蛋白。若同一系统在不同 force field/温度下生成，注明外部模型没有条件控制时的域偏移。

**共同 observable 是硬约束。** Q1–Q3 原定义采用质量加权原子/残基几何；外部模型可能只输出 backbone/Cα 或不完整原子。保留原任务定义用于内部实验；另冻结共同 Cα 版本 Q1c (Cα Rg)、Q2c (Cα pair distance/contact)、Q3c (Cα reference contact fraction)；所有方法及 AA 参考使用同一版本及索引，ours 用同样训练条件的几何 readout。不得把 Cα Rg 与质量加权全原子 Rg 混比。缺乏可验证 readout 则标 NA；若外部模型提供共同完整原子可额外做原定义比较。每个方法报告 oracle-input/readout error（适用时）与 rollout error，不能用额外真实帧纠正读出。

### 10.4 Benchmark C：内部消融与强对照

| ID | 空间 | 时间 | 目的 |
|---|---|---|---|
| B5 | Universal learned mapping | 同 H / validation 搜索 H | 任务条件化是否必要 |
| B6 | Task-conditioned mapping | 固定或独立验证选择 H | 空间选择独立贡献 |
| B7 | Fixed / universal mapping | Task-conditioned H | 时间选择独立贡献 |
| B8 | Independent task-specific models | 各自优化 | 共享参数/少样本迁移价值 |
| B12 | Task-conditioned mapping | 先优化 M 再优化 H，及反向顺序 | 联合优化是否优于串行 |
| B13 | 同一 selector | no closure / no rollout loss | 闭合与路径损失贡献 |
| B14 | Full resolution | 与 ours 相同历史预算 | 检验粗粒化是否真正经济 |
| Ours | Task-conditioned M | Task-conditioned H | 完整算法 |

均为 P0，B8 可小规模。固定 H 不能只选择弱 H=1，应包含 validation 最优固定 H；universal 模型应以全部任务训练并同样调参；对 VAMP/SPIB/CG-AE 的适配版同样允许 validation 搜索 H。提供同参数量/训练预算、同实际推理预算两个互补比较。空间预算报告实际独立标量数、bead 数、latent d、历史缓存、隐藏状态与静态上下文成本；d 与 K 不直接等价，物理映射内 matched K，跨表示族以实测成本/有效维度为主。

### 10.5 实施与验收：外部 baseline 不应阻塞核心模型研发

- M0 (Day 1–3)：建立 baseline manifest（repo URL、commit、license、weight hash、训练集/split、native dt、input/output atoms、history、硬件兼容性）；并行部署 deeptime、SPIB、MDGen、BioEmu2；ConfRover/ASCG 检查复现前提。对已存在的本地权重先搜索，不重复下载。独立环境及最小 smoke test，保存日志。
- M1：VAMP-CG 复现受限系统上的 score 排序；SPIB 在合成双稳态系统跑通；PCA/TICA/VAMP latent adapter、native kinetic state model 与统一评测单元测试。避免把未来标签作为输入。
- M2：ATLAS pilot 选 8–12 个可共同运行的验证蛋白（按长度、波动和可用性预先分层），每个 Q2/Q3 至少两个 query；先每起点 4 条 rollout、至少 4 个起点（资源允许增加），用同一 reference 支持与起点清单。此为工程 pilot，不作为最终统计证据。MDGen/BioEmu2 跑通首帧条件与输出一致性测试，记录实际 GPU 时间；确认 ConfRover 是否进入主表。
- M3–M4：全量 baseline A/C 训练与 K×H 风险图，主方法对 B4、B9、B5 的配对比较。外部模型保存原始 rollout，一次生成可重用多任务 readout，但同时报告单任务与多任务摊销成本（ours 每任务重新 rollout 时也计入）。
- M5–M6：冻结 B 外部 benchmark 子集（建议至少 20–50 个 held-out 蛋白，数量按 pilot 成本与统计支持确定；不可按 test 表现挑选），每蛋白目标 8–16 个起点、每起点 8–16 条 rollout；实际规模依据 reference 有效支持及预注册 compute cap 调整。统一 batch=1 与吞吐量设置，包含 featurization、MSA/embedding、projection、历史初始化、生成、readout、必要的 CPU/GPU 传输；训练成本独列。mdCATH 外部泛化仅在模型支持温度/结构与数据可核验时做，不强制套用 ATLAS 权重。
- M7：三张主表：A（同预算 representation quality + path fidelity）、B（外部生成模型同 observable 的 accuracy/cost）、C（消融 + generalization）；每个主要比较给 per-protein 配对 bootstrap CI；不可用 NA 填零，不能丢弃失败轨迹。所有配置、原始输出与分析脚本可追溯。

**必要证据：** (1) 同物理映射族、同成本下，ours 相对 VAMP-CG 和最强调优 universal 映射有任务特异优势；(2) 与 native SPIB / task-SPIB + latent simulator 比较，明确连续/状态任务与成本差异，证明优势不只是预测未来标签；(3) 联合 M/H 优于强单边和串行搜索，或诚实缩小 claim；(4) 在共同物理 observable 上给出 MDGen 和 BioEmu2 的实际 rollout、精度与速度，争取至少部分任务在预注册误差容限下成本更低，或同成本精度更高；不要求全面击败全构象生成模型；(5) 公开负结果及 overlap/NA/失败统计。外部模型超越 ours 不否定表示学习假设，但若没有任何可测端到端效率收益，不应宣传实用加速。

---

## 11. 必须得到的结果：ICML submission checklist

以下为拟议验收指标，不是承诺结果。建议在 pilot 结束后、最终 test 解锁前冻结阈值。若未达到，保留失败结果，不通过修改指标来达标。

| Result | 论文关键证据 | 初始 go/no-go 建议 |
|---|---|---|
| R1 解析机制 | 受限 oracle Pareto 与学习结果吻合；可解释的正/负对照 | E1 有清楚的可行配置差异；相对 oracle 的 gap 可量化 |
| R2 任务依赖 | 同预算 cross-task matrix + universal 对照 | 至少 2 类任务的配对误差改善；目标相对改善约 10–15% 作为研发目标，95% CI 支持非零改善 |
| R3 联合时空选择 | K×H surface + 真正的 Pareto 改进 | 相对最强单边选择在预定误差容限下成本降低约 20%，或同成本误差降低约 10%；不要求所有系统满足 |
| R4 物理生成性 | 独立 rollout 的边缘统计及时间统计均改善/不劣化 | 不能仅改善静态指标；主要 temporal metric 改善，完成率高且失败不被过滤 |
| R5 泛化性 | unseen protein + unseen query/budget | 至少两种未见条件下保有优势；置信区间与效应量可见 |
| R6 外部有效性 | mdCATH 独立复现 | 至少一个核心效应复现；域差异有明确讨论 |
| R7 消融 | no closure / no rollout / fixed M/H / universal | 证明核心算法组件有独立贡献；若 closure 无贡献则不应保留为主创新 |
| R9 外部 baseline | VAMP-CG、SPIB、MDGen、BioEmu2 的实际对照 | 按 §10 分轨报告；相同任务与成本下的优势及不成立的边界均明确 |
| R8 成本 | end-to-end wall-clock 与初态信息成本 | 真实开销改善或明确说明仅有自由度压缩；不宣称无测量的 MD 加速 |

### Figure plan（所有图待实测）

1. **Fig. 1 — What to keep and what to remember.** 同系统、不同物理目标/时间尺度下的空间分区与记忆；方法流程图。
2. **Fig. 2 — Controlled physical systems.** Gaussian oracle 与非线性动力系统；真实的 K×H 风险热图、失败反例。
3. **Fig. 3 — Task specificity.** ATLAS cross-task transfer matrix、映射可视化及与通用表示的统计对照。
4. **Fig. 4 — Spatial–temporal Pareto frontier.** 主图：等精度成本、等成本任务误差、选择的 H 与 K、闭合诊断及 observed/cold-start 对照。
5. **Fig. 5 — Autonomous physical rollouts.** Reference 与 generated 分布、ACF、转移或 survival；整体稳定性；AA–AA noise floor。
6. **Fig. 6 — Transfer.** 未见 protein/query/budget，few-shot curves，mdCATH 外部复现。
7. **External benchmark figure/table.** MDGen、BioEmu2、可运行的 ConfRover 与 ours 的共同 observable accuracy–cost frontier；VAMP-CG/SPIB 的方法学对照单列。
8. **Table 1 / Appendix.** 主要数值、真实 GPU 成本、消融、所有系统与 seed、失败和数据支持情况。

### 主表数据 schema（空值必须为 NA，不能填入模拟数字）

```text
method, dataset, split, system_id, task_id, operator, condition,
seed, mapping_hash, K, H, history_ns, dt_ns, horizon_ns,
init_protocol, n_starts, n_rollouts, ref_effective_support,
readout_error, marginal_error, acf_error, transition_error,
survival_error, path_score, closure_task_gap, closure_state_gap,
failed_rollouts, ms_per_step, peak_vram_mb, init_ms, train_gpu_hours,
baseline_track, checkpoint_hash, training_overlap_status, native_dt_ns,
output_dt_ns, observable_variant, latent_dim, history_init_cost_ms,
wall_ms_total, n_valid_rollouts, failure_reason
```

---

## 12. Step-by-step execution roadmap（约 8 周的冲刺规划）

这不是官方会议截稿日期保证，而是面向下一轮 ICML 的内部工作节奏。正式投稿 deadline、AI 使用披露与格式要求须以届时官方通知为准。不要为了追 deadline 牺牲验证。

| 里程碑 | 时间 | 必须完成 | Go/no-go |
|---|---|---|---|
| M0 | Day 1–3 | repo、manifest、数据切分、task registry、解析系统、unit tests、外部 baseline 环境审计 (§10.5) | 数据可读、单位/stride 清楚、无泄漏 |
| M1 | Day 4–7 | E1 oracle + E2 最小系统；固定 baseline 与 K×H 网格 | 任务/记忆的物理机制在正负对照中可识别 |
| M2 | Week 2 | ATLAS pilot，fixed/learned mappings + stochastic rollout；VAMP/SPIB 与 MDGen/BioEmu2 smoke test；最小 closure probes | 同预算任务优势与自由 rollout 的信号；无则优先诊断 |
| M3 | Week 3 | shared supernet、候选评估、selector ranking、hard budget | 自动选 M,H，性能接近可行候选最佳；硬约束通过 |
| M4 | Week 4 | ATLAS main，E4/E5 cross matrix/Pareto，profile | 主要贡献不依赖单一蛋白或偶然 seed |
| M5 | Week 5 | E6 独立 rollout、消融及初始化公平性；外部模型共同 observable 测评 | 物理时间统计成立，真实成本清楚 |
| M6 | Week 6 | E7 泛化，mdCATH 320 K 复现，选择性的 transfer | 至少核心跨系统结论复现；不盲目多温度扩规模 |
| M7 | Week 7 | 固定测试、统计、图表、理论证明与文献定位 | 全量结果和失败可追踪；不修改 test 规则 |
| M8 | Week 8 | 写作、复现、审阅、补充最重要的实验 | 主 claim 与证据一一对应；未验证的内容降级为讨论 |

### 第一周的具体执行顺序（不要并行开发过多新模块）

**Step 1 / Day 1：** 创建 repo 与环境，定位 ATLAS/mdCATH 真实本地目录，运行 inventory 和抽样加载。输出 `reports/M0_data_audit.md`；只在确认原始数据实际 schema 后写完整 loader。

**Step 2 / Day 2：** 实现 canonical data schema、单位转换、PBC 处理、splits、Q1–Q3 task registry；保存 reference labels 和简单验证样例。写 test，确保同一蛋白跨 dataset 不泄漏。

**Step 3 / Day 3：** 实现 linear OU benchmark、analytic conditional covariance 和 exhaustive subset search，绘出 oracle K×H 图。先观察任务差异是否存在，而非训练大模型。

**Step 4 / Day 4：** 实现合法 hierarchical projector、uniform/random/VAMP 候选和历史窗口 mask。合成系统上使用线性随机模型跑通 free rollout。

**Step 5 / Day 5：** ATLAS 小样本上固定 mapping 的 stochastic GNN + readout，检查 one-step vs rollout、参考统计、显存和速度；记录失败轨迹。

**Step 6 / Day 6：** 运行 matched-K cross-task candidates、H=1/8 两档和长/短 closure probes；产生第一版 Pareto grid。

**Step 7 / Day 7：** 输出第一周技术报告，包含具体数字、图、失败案例与下一周唯一主要目标。若 fixed baseline 还不稳定，不开启 selector 训练；若 oracle 不支持关键假设，重新检查任务/映射族，而非强行造出下降曲线。

### 优先级管理

- P0：E0–E6 的核心部分 + 新蛋白泛化 + mdCATH 小规模复现。先证明存在任务依赖和真实联合收益。
- P1：完整 few-shot、未见预算/horizon、多种 baseline、cold-start 扩展、非线性复杂机制。
- P2：GLE、严格力场、原子级 backmapping、真实 cryptic pocket、全 mdCATH 预训练、高温多条件通用模型。

若时间不足，优先砍掉 P2，再减少 P1；不要砍掉 independent rollout、强 universal baseline、相同预算对照或解析 sanity check。观察历史的公平性和 cold-start 边界声明仍须保留，即使 cold-start 大规模实验延后。

---

## 13. Engineering organization（建议目录，按现有代码实际调整）

```text
what-to-keep-and-remember/
├── README.md
├── configs/
│   ├── data/{atlas,mdcath,synthetic}.yaml
│   ├── tasks/                     # operator and thresholds
│   ├── model/                     # mapping/history/dynamics/readout
│   └── experiments/               # E0–E8, immutable resolved configs
├── data/                          # symlinks / manifests, never commit raw MD
│   ├── manifests/
│   ├── splits/
│   └── cache/                     # versioned basic units / observables
├── src/
│   ├── datasets/                  # AtlasDataset, MdCathDataset, SyntheticDataset
│   ├── tasks/                     # TaskSpec, Observable, metric definitions
│   ├── projector/                 # hierarchy, legality, scorer, hard selection
│   ├── memory/                    # finite history, initialization protocols
│   ├── dynamics/                  # shared stochastic transitions + rollout
│   ├── readout/                   # instantaneous geometry / small decoder
│   ├── closure/                   # probes and candidate gap diagnostics
│   ├── baselines/                 # fixed, random, VAMP, SPIB, CG-AE, universal
│   ├── external/                  # MDGen, BioEmu2, ConfRover adapters
│   ├── training/                  # pretrain, candidate search, selector, finetune
│   └── evaluation/                # path metrics, bootstrap, cost profiling
├── scripts/
│   ├── audit_data.py
│   ├── prepare_splits.py
│   ├── run_oracle.py
│   ├── train_dynamics.py
│   ├── evaluate_candidates.py
│   ├── train_selector.py
│   ├── rollout.py
│   ├── evaluate.py
│   └── make_figures.py
├── tests/                         # data, mapping, equivariance, history, leakage
├── runs/                          # checkpoint, config, commit, seed, logs
├── results/                       # metrics parquet, raw rollout metadata, plots
├── reports/                       # milestone reports, negative results
└── paper/                         # manuscript, appendix, references
```

### 13.1 Runtime interface requirements

```python
projector.select(G, task, condition, budget) -> MappingSpec
projector.apply(MappingSpec, xyz) -> coarse_xyz
memory.initialize(initial_frames, H, protocol) -> HistoryState
dynamics.step(HistoryState, CoarseGraph, condition, rng) -> next_xyz
rollout.generate(model, initial_state, n_steps, n_samples) -> RolloutResult
readout.evaluate(coarse_xyz, mapping, task) -> observable
metrics.evaluate(reference, generated, TaskSpec, protocol) -> MetricRecord
```

`MappingSpec` 包含 membership、weights、masses、coarse edges、K、H、mapping_hash、static feature provenance；`RolloutResult` 包含物理时间、采样间隔、init protocol、失败标志、seed、checkpoint ID。所有图由结果文件再生成，不允许手工复制数值。

### 13.2 Reproducibility and compute

每个 run 保存 git commit、resolved config、manifest hash、split IDs、random seeds、依赖版本、GPU 型号/数量、precision、训练时长、checkpoint、评测版本。记录候选 search 与训练成本；不要只统计推理。

优先使用 HDF5/轨迹按需读取、按蛋白长度 bucket batching、混合精度（稳定性与概率 loss 需测试）、稀疏图及并行 CPU observable 预计算。用 smoke run 测得 throughput 后再估算 GPU-hour；本计划没有实际服务器 profile，不能给出可信精确耗时。先用单卡进行主 pipeline，若数据 I/O 或训练成为瓶颈再扩多卡。

### 13.3 给 coding agent 的工作约束

本文件定义目标和验收，不规定每一个 class 必须按建议命名。Agent 应先审查现有 repository 与数据，输出与本文件的差异、可复用模块和最小改动方案；避免重写已有可用功能。每个 milestone 结束提交独立 commit + report；报告实际执行的命令、指标、失败和证据路径。不要把 toy 模拟数值当作蛋白质结果，不得自行改动 primary metric 或数据切分以满足门槛。

---

## 14. Risk register：最可能失败的地方及应对

| 风险 | 诊断 | 应对 / 降级 |
|---|---|---|
| 不同任务的最优表示几乎相同 | 强 universal 与 task-conditioned 持平 | 在固定合法映射族、受限 K、不同查询和时间尺度下复查；若仍持平，承认 H1 不支持，不强造任务差异 |
| 历史只增加输入信息，不改善真正模拟 | observed-history 优势，cold-start 无优势 | 分开报告；研究初始化不确定性或限定使用场景 |
| closure probe gap 不可靠 | probe 容量/训练 seed 改变结论；预测与 rollout 不相关 | cross-fit、合成 oracle 验证、冻结 probe；若无贡献，保留诊断而非主算法 |
| head 绕过映射或信息不足 | oracle-input readout 很差/很强却 rollout 差 | 限制输入和容量，优先几何可测任务；同预算 head 对照 |
| 生成动力学坍缩或漂移 | 静态分布、方差、ACF/几何异常 | 先固定映射修 stochastic backbone；增加相关噪声/短 rollout curriculum，报告失败 |
| 候选搜索过慢 | 每个任务枚举配置成本过大 | 层级约束、共享 supernet、small candidate bank、profile；与强搜索 baseline 同时报告训练成本 |
| K 减少但实际并不加速 | padding、历史、dense decoder 抵消收益 | ragged batching、稀疏图、限制 decoder；若未实测提速，仅声称压缩 |
| ATLAS / mdCATH 事件不足或数据域不兼容 | AA–AA 差异大、转变少、跨库失效 | 用连续任务与相关统计作主指标；分域、分温度，必要时补少量针对性 MD，不能虚构真值 |
| 新颖性不足 | 已有工作同时做 task, spatial mapping, memory selection 与 rollout | 早期查证；将贡献收窄至可证明的闭合驱动预算选择、oracle 对照及跨任务泛化，必要时调整投稿定位 |

**停止条件：** 如果 Week 2–3 后，解析与非线性系统、ATLAS pilot 都不能稳定区分强通用 mapping 和联合方法，不扩大到 TB 级数据；先判定任务定义、模型能力、参考数据支持还是核心假设本身导致失败。

---

## 15. Paper narrative 与 novelty audit

### 15.1 推荐论文结构

1. Introduction：科学问题决定哪些自由度重要；空间消去引入记忆；现有固定表示和仅优化一种目标的方法不足以解释预算条件化的选择。
2. Problem formulation：任务路径分布、资源约束、预测充分性与闭合诊断。
3. Method：结构化任务描述、层级物理 projector、历史选择、共享随机动力学、候选学习与联合训练。
4. Controlled systems：解析可计算风险与受限 oracle，正/负机制对照。
5. Protein dynamics：ATLAS 的任务依赖、Pareto、独立 rollout；mdCATH 与泛化。
6. Limitations：离散时间、固定映射族、有限参考轨迹、数据域/温度、读出误差与部署初态限制。

### 15.2 Related work 必须正面比较

| 工作 | 已知贡献 | 本文拟检验的区别 |
|---|---|---|
| Goal-oriented model reduction [7] | 根据目标输出和动力学约束优化降阶投影 | 数据驱动的任务条件化映射/有限历史联合选择，跨任务共享及随机路径评测 |
| CG autoencoders [3] | 联合学习离散映射、重建、有效力场 | 不以全原子重建为主，直接优化目标路径和历史成本 |
| Slicing and Dicing [4] | 利用 VAMP 选择保留慢动力学的 CG mapping | 多种目标/时间尺度、自动选择记忆、可运行的共享动力学 |
| SPIB [5] | 预测未来状态以学习反应坐标；时间延迟影响表示 | 物理粒子聚合、历史预算和自主生成；目标不局限于状态分类 |
| ASCG [6] | 联合学习映射、有效相互作用、运动方程 | 不同科学任务下的时空预算分配；在同条件、同任务上严格评测 |
| Many-body non-Markovian CG [8] | 基于投影与记忆学习有效耗散动力学 | 记忆长度与空间选择联动，任务充分性和计算预算为优化目标 |
| MDGen [12] | 条件化整段轨迹生成及多种生成任务 | 任务充分低维表示、时空预算选择及真实成本 |
| BioEmu2 [13] | 生物分子平衡采样和时间传播 | 专用低维物理模拟与通用生成模型的任务成本权衡 |
| ConfRover [14] | 自回归时序模块及构象生成 | 显式任务条件化的空间与历史选择 |

这些文献足以说明“首次自动选择粗粒化表示”“首次将映射与动力学联合学习”“首次考虑粗粒化记忆”均不可作为本文 claim。本次文献核查不是系统综述，尤其还需搜索 predictive state representations、observable-oriented model reduction、adaptive/multiresolution CG、joint sensor selection and history/delay embedding、task-conditioned dynamical bottleneck。M0 应维护 novelty matrix：每篇文章是否具备 task spec、mapping selection、memory selection、shared simulator、budget、independent rollout、transfer。对最接近工作建立可运行对照或明确不兼容原因。

### 15.3 参考资料（可核验入口）

[1] Vander Meersche et al. *ATLAS: protein flexibility description from atomistic molecular dynamics simulations*. Nucleic Acids Research (2024). https://pmc.ncbi.nlm.nih.gov/articles/PMC10767941/ ; 数据站 https://www.dsimb.inserm.fr/ATLAS/ 。

[2] Mirarchi, Giorgino & De Fabritiis. *mdCATH: A Large-Scale MD Dataset for Data-Driven Computational Biophysics*. Scientific Data 11, 1299 (2024). https://doi.org/10.1038/s41597-024-04140-z ; 数据 https://huggingface.co/datasets/compsciencelab/mdCATH 。

[3] Wang & Gómez-Bombarelli. *Coarse-graining auto-encoders for molecular dynamics*. npj Computational Materials 5, 125 (2019). https://doi.org/10.1038/s41524-019-0261-5 。

[4] *Slicing and Dicing: Optimal Coarse-Grained Representation to Preserve Molecular Kinetics*. ACS Central Science (2023). https://doi.org/10.1021/acscentsci.2c01200 ; code https://github.com/ClementiGroup/cg-mapping 。

[5] Wang & Tiwary. *State predictive information bottleneck*. Journal of Chemical Physics 154, 134111 (2021). https://doi.org/10.1063/5.0038198 。

[6] Wojnar, Pankavich & Pak. *Active subspace learning for coarse-grained molecular dynamics*. Journal of Chemical Physics 164, 174109 (2026). https://doi.org/10.1063/5.0316662 ; code https://gitlab.com/pak-group/ascg_m01 。

[7] Bui-Thanh, Willcox, Ghattas & van Bloemen Waanders. *Goal-oriented, model-constrained optimization for reduction of large-scale systems*. Journal of Computational Physics 224, 880–896 (2007). https://doi.org/10.1016/j.jcp.2006.10.026 。

[8] Lyu & Lei. *Construction of Coarse-Grained Molecular Dynamics with Many-Body Non-Markovian Memory*. Physical Review Letters 131, 177301 (2023). https://doi.org/10.1103/PhysRevLett.131.177301 。


[9] deeptime VAMP documentation: https://deeptime-ml.github.io/latest/notebooks/vamp.html ; API https://deeptime-ml.github.io/latest/api/generated/deeptime.decomposition.VAMP.html 。

[10] Mardt et al. *VAMPnets for deep learning of molecular kinetics*. Nature Communications (2018). https://doi.org/10.1038/s41467-017-02388-1 。

[11] SPIB official implementation: https://github.com/tiwarylab/State-Predictive-Information-Bottleneck ; documentation https://spib.readthedocs.io/en/latest/ 。

[12] Jing, Stärk, Jaakkola & Berger. *Generative Modeling of Molecular Dynamics Trajectories*. NeurIPS 2024. https://arxiv.org/abs/2409.17808 ; code/config/splits https://github.com/bjing2016/mdgen ; weights https://huggingface.co/bjing-mit/mdgen 。

[13] Microsoft Research AI for Science. BioEmu2 official repository https://github.com/microsoft/bioemu2 ; propagation documentation https://github.com/microsoft/bioemu2/blob/main/docs/propagation.md 。

[14] Shen et al. *Simultaneous Modeling of Protein Conformation and Dynamics via Autoregression*. NeurIPS 2025. https://proceedings.neurips.cc/paper_files/paper/2025/hash/9e1b570c9f8df9ea884b3307e86a7810-Abstract-Conference.html 。公开 checkpoint 与推理入口尚待实际确认。

---

## 16. Final acceptance：项目最终要交付什么？

一套可复现的系统，输入新蛋白静态结构、目标可观测量、时间尺度、预算和允许的初态观测，输出合法的物理 mapping、历史长度及独立粗粒化轨迹；一套经解析系统验证的闭合与充分性诊断；一套可用 ATLAS 与 mdCATH 复现的任务 benchmark；以及针对强通用映射、固定空间/历史、候选搜索的完整对照；§10 的 VAMP-CG、SPIB、MDGen、BioEmu2 实测结果与复现记录。

**最高优先级不是造出最强的蛋白质动力学模型，而是证明机器可以学会根据科学问题分配空间自由度和时间记忆，并以实际的物理轨迹及成本验证这种分配的价值。**

如果联合选择在某些系统中有效、在另一些系统中无效，且能够解释其物理原因，这仍可能是一项有价值的研究。如果结果只证明不同任务需要不同 head，或在训练轨迹上有较低拟合误差，则本项目的核心问题尚未回答。
