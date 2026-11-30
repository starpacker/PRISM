# **PRISM Related Work — 文献调研与科研定位**

截至 2026 年 11 月，我调研了 Nature、Science、Nature Computational Science、Nature Communications、Nature Chemical Biology，以及部分统计物理和分子动力学领域的重要论文。

这次调研主要围绕五条研究主线：

| 研究主线             | 对 PRISM 的意义               |
| ---------------- | ------------------------- |
| 蛋白质动力学与能量景观的科学发现 | 确定科学价值和顶刊成果标准             |
| 变构机制与非局域相互作用     | 构建复杂任务与独立验证体系             |
| 自动发现物理变量与反应坐标    | 确定 Proposer 的创新边界         |
| 非马尔可夫动力学与记忆效应    | 建立 What to Remember 的理论基础 |
| 通用蛋白质动力学 AI 模型   | 确定竞争关系与外部基线               |

调研中有一个非常值得重视的结论：

**PRISM 的各个子问题都已经有相当优秀的前人工作，甚至部分研究已经非常接近我们设想中的 Proposer。但是，把任务依赖的物理变量发现、时空粗粒化、阶段依赖机制以及跨蛋白泛化统一起来，仍然是值得探索的研究方向。**

尤其值得关注的是两篇 2026 年的论文：ESMDynamic 和 Learning the committor without collective variables。它们比 BioEmu 更接近 PRISM 的核心技术问题。

# **一、Nature 和 Science：我们真正应该追求的科学成果**

## **1. Large-scale discovery, analysis and design of protein energy landscapes**

Nature · 2026

[阅读原文](https://www.nature.com/articles/s41586-026-10465-z?utm_source=chatgpt.com)

**这是我目前最推荐你阅读的一篇文章，也是 PRISM 最值得参考的科学叙事之一。**

作者希望回答：即使两个蛋白质具有相似的天然结构和整体折叠稳定性，它们的内部构象涨落和能量景观是否仍然存在显著差异？

他们开发了一套高通量氢氘交换质谱实验方法：

- 测量了 5,778 个小型蛋白质结构域。
- 比较不同序列、结构家族的局部构象涨落能量。
- 对其中 13 个结构域进行了位点分辨的 NMR 分析。
- 结合计算建模，设计能够抑制局部结构涨落的突变。

最重要的科学发现是：相同 fold、相近整体稳定性的蛋白质，仍然可以具有显著不同的局部能量景观；部分构象涨落涉及整个二级结构元件，而非孤立残基。

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature



**对 PRISM 的启发**

这篇文章研究的是构象涨落的能量，而我们可以进一步研究构象转变的动力学机制。

例如：

\\[ P_A(Y_t)\approx P_B(Y_t) \\]

两个蛋白质具有近似的目标状态平衡分布，却可能满足：

\\[ P_A(Y\_{t+\tau}\mid X_t) \ne P_B(Y\_{t+\tau}\mid X_t) \\]

即相似的热力学行为不一定意味着相似的动力学行为。

PRISM 可以尝试发现这种差异究竟来自不同的控制区域、区域耦合、记忆效应，还是不同的转变路径。

这比单纯展示不同蛋白质提取出了不同的残基更有科学意义。

## **2. The energetic and allosteric landscape for KRAS inhibition**

Nature · 2024 · Weng et al.

[阅读原文](https://www.nature.com/articles/s41586-023-06954-0?utm_source=chatgpt.com)

这篇文章与我们提出的 **Task-dependent Mechanism Discovery** 高度相关。

作者研究同一个 KRAS 蛋白质与六种不同相互作用伙伴的结合，通过超过 26,000 种突变，推断出超过 22,000 个自由能变化，构建了大规模的变构调控图谱。

研究发现，KRAS 的中央 β-sheet 是重要的变构传播结构，而且一些远端突变不仅能够抑制结合，还能够改变 KRAS 对不同结合伙伴的选择性。

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature



这意味着，同一个蛋白质对于不同的功能需求，确实可能拥有不同的调控区域。

**对 PRISM 的启发**

我们可以将不同结合伙伴的动力学行为定义为不同 Task：

| 输入任务             | 希望 PRISM 发现的内容 |
| ---------------- | -------------- |
| KRAS 与伙伴 A 的相互作用 | 控制该相互作用的物理区域   |
| KRAS 与伙伴 B 的相互作用 | 不同的区域与耦合关系     |
| KRAS 的局部构象转变     | 控制状态切换的自由度     |
| KRAS 的口袋开放       | 控制口袋门控的非局部机制   |

该论文的实验数据和分析代码已经公开，可以成为 PRISM 变构机制验证的重要外部资源：

- [KRAS experimental dataset — MAVEdb](https://www.mavedb.org/score-sets/urn:mavedb:00000115?utm_source=chatgpt.com)
- [KRAS analysis code — GitHub](https://github.com/lehner-lab/krasddpcams?utm_source=chatgpt.com)

不过，必须明确区分：突变引起的结合自由能变化不是动力学速率变化，也不能单独确定信号传递路径。我们需要将其用于独立的热力学和功能验证，而不是直接当作时间机制标签。

## **3. How fast-folding proteins fold**

Science · 2011 · Lindorff-Larsen, Piana, Dror & Shaw

[阅读原文](https://doi.org/10.1126/science.1208351?utm_source=chatgpt.com)

这就是经典 FastFolding 数据背后最重要的论文之一。

研究通过 100 μs 至 1 ms 的全原子分子动力学模拟，分析了 12 种具有不同结构类型的快速折叠蛋白质，并观察到反复的自发折叠。

作者发现了一些跨蛋白质的共同规律：折叠早期通常已经出现类似天然态的骨架拓扑，部分二级结构及少量非局部接触随之形成。多数研究对象存在一条主导折叠路径，其结构形成顺序与未折叠状态中的局部结构形成倾向相关。

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

PubMed



**对 PRISM 的启发**

这篇文章非常适合作为阶段依赖性机制发现的科学基础。

我们不应该仅仅训练 PRISM 预测蛋白质是否折叠，而应要求它自主发现：

1. 哪些结构区域首先形成。
2. 哪些非局部接触决定后续路径。
3. 不同阶段的主导自由度如何变化。
4. 哪些动力学原理在不同蛋白质之间可以复用。

Shaw 团队已经通过长时间模拟与分析发现了一些普遍折叠规律。如果 PRISM 能够自动复现这些规律，并且发现此前没有被总结出来、可以进一步验证的新规律，那才是真正具有科学意义的结果。

## **4. Seven complete comparative maps of allosteric mutations in a protein family**

Nature Communications · 2026 · Martí-Aranda & Lehner

[阅读原文](https://www.nature.com/articles/s41467-026-71005-x?utm_source=chatgpt.com)

这篇文章几乎直接对应 PRISM 的一个核心科学假说：**即使是同一个蛋白质家族，也可能具有不同的远端调控机制。**

作者针对五种同源人类 PDZ domain 和七种蛋白质—配体相互作用，测量了：

- 9,064 个折叠稳定性自由能变化；
- 12,738 个结合自由能变化；
- 合计 21,802 个自由能变化。

研究发现了两种同时存在的现象：

一方面，不同蛋白质具有相似的远距离能量耦合衰减规律；另一方面，每个蛋白质都拥有自身特有的变构调控位点。

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature



这给 PRISM 提出了一个更精确的科学问题：

**蛋白质是否具有共享的物理机制核心，以及能够随蛋白质和功能需求改变的外围调控机制？**

共享物理核心

特异性机制

概念示意：共享的能量耦合核心与蛋白质特异性的外围机制。

如果 PRISM 进一步从时间演化的角度发现类似的组织规律，那么我们可以将研究目标从 Mechanism Discovery 提高到 **Mechanism Organization Principles**。

## **5. The ensemble nature of allostery**

Nature · 2014 · Review

[阅读原文](https://www.nature.com/articles/nature13001?utm_source=chatgpt.com)

这是理解变构机制非常重要的一篇综述。

它强调，变构调控并不一定意味着蛋白质存在一条固定的机械信号传递路径。构象布居、涨落、无序性和统计相互作用同样可以产生远端功能调控。

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature



这对 PRISM 有一个重要警示：**不要预设所有蛋白质动力学过程都能够被解释为 A → B → C 的线性机制。**

我们还需要允许：

- 多条竞争性路径；
- 多个区域共同参与的集体运动；
- 构象布居重新分配；
- 没有明显平均结构改变的动态变构；
- 不确定或不唯一的机制解释。

# **二、最直接的竞争工作：AI 自动发现物理变量**

这一部分应该由 Claude Code 优先仔细阅读。它们直接决定 PRISM 的方法创新是否足够。

## **6. ESMDynamic: Fast and accurate prediction of protein dynamic contact maps from single sequences**

Nature Communications · 2026 年 8 月

[阅读原文](https://www.nature.com/articles/s41467-026-76361-2?utm_source=chatgpt.com)

**这是本次调研中发现的一个非常直接的竞争工作。**

ESMDynamic 基于 ESMFold，从蛋白质序列直接预测动态接触信息，包括接触概率、接触占据率以及接触形成和解离的粗粒化动力学信息。

它使用的评测数据也包含我们现有的 ATLAS 和 mdCATH。

其中特别重要的一点是：作者已经利用预测出的动态接触，自动选择集体变量并构建 Markov State Model。在水稻 SWEET2b 转运蛋白案例中，他们利用 145 μs 的 MD 轨迹进行分析，自动选择的 CV 可以恢复专家所识别的主要转变机制。

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature



#### **ESMDynamic Pipeline**

Protein Sequence

ESMFold-based Model

**Dynamic Contact Maps**

接触概率、占据率、粗粒化动力学

Contact Clustering & CV Selection

tICA + Markov State Model

### **PRISM 与 ESMDynamic 的区别**

| 维度    | ESMDynamic | PRISM 目标      |
| ----- | ---------- | ------------- |
| 条件输入  | 蛋白质序列及预测条件 | 蛋白质、科学任务、环境   |
| 变量来源  | 动态接触       | 多类型物理算符的组合    |
| 区域组织  | 接触及接触聚类    | 多区域、多体相互作用    |
| CV 选择 | 基于预测动态接触   | 针对目标任务逐步搜索    |
| 历史记忆  | 非主要研究目标    | 联合优化空间变量与时间记忆 |
| 动力学   | 下游 MSM     | 共享随机低维演化      |
| 科学目标  | 动态接触预测及应用  | 发现任务与阶段依赖的机制  |

这篇工作说明：**仅仅声称我们能够自动选择物理区域或集体变量，已经不足以构成很强的创新。**

PRISM 必须证明，通过任务驱动和多算符组合，能够发现单纯动态接触选择方法无法充分表达的机制。

## **7. Learning the committor without collective variables**

Nature Computational Science · 2026 年 2 月

[阅读原文](https://www.nature.com/articles/s43588-026-00958-2?utm_source=chatgpt.com)

这篇论文通过基于 Geometric Vector Perceptron 的图神经网络，直接从原子坐标预测 committor function。

Committor 是反应动力学中非常重要的物理量：

\\[ q_B(x)=P_x(\tau_B<\tau_A) \\]

表示系统从状态 \\(x\\) 出发，先到达 B 而不是 A 的概率。

作者的方法不需要人工提前构建 CV，并且能够识别复杂转变中具有重要作用的重原子，同时估计动力学速率常数。

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature



这篇文章意味着，**从原子坐标出发自动识别重要原子，并预测目标事件的动力学，已经是有直接先例的研究。**

PRISM 应该比它多实现三个层次：

- 从重要原子识别进一步走向显式物理变量组合。
- 从特定转变过程的 committor 学习走向跨蛋白、跨任务的统一 Proposer。
- 从静态预测重要性走向有限记忆、状态依赖的动力学机制。

特别是第一个区别。我们希望输出的是可以直接重算、验证和干预的物理量，而不只是原子重要性。

## **8. Iterative variational learning of committor-consistent transition pathways using artificial neural networks**

Nature Computational Science · 2025 年 6 月

[阅读原文](https://www.nature.com/articles/s43588-025-00828-3?utm_source=chatgpt.com)

作者提出 PCCANN，同时学习 committor function 和与之相容的转变路径，可以区分复杂系统中多条相互竞争的动力学路径，并在 Chignolin 蛋白折叠等系统中进行验证。

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature



概念示意：同一初态和终态可以通过不同路径连接，其主导物理机制也可能不同。

这项工作非常适合指导 PRISM 的多路径任务构建。

我建议直接使用它的 Chignolin 案例进行独立比较：

[公开代码、轨迹及配置文件](https://doi.org/10.24433/CO.0567117.v1?utm_source=chatgpt.com)

PRISM 不仅应该预测最终的折叠概率，还应能够区分不同折叠路径分别由哪些区域和变量控制。

## **9. From Enhanced Sampling to Human-Readable Representations of Protein Dynamics**

Journal of Chemical Theory and Computation · 2026 年 9 月

[阅读原文](https://doi.org/10.1021/acs.jctc.6c00914?utm_source=chatgpt.com)

这篇较新的工作尤其值得注意。作者从增强采样轨迹出发，利用动态交叉相关矩阵识别协同运动的残基与结构域，将复杂 CV 转化为人类可理解的结构域距离，并在 KRAS、HIV-1 protease 等五个蛋白质上进行验证。

[image](https://www.google.com/s2/favicons?domain=https://pubs.acs.org\&sz=32)

ACS Publications



它与 PRISM 的 physical operator 思想很接近。

但它的主要路径是：

先获得动力学轨迹及复杂 CV，再进行人类可读的物理解释。

PRISM 则应尝试：

**从一开始就搜索显式物理表示，让发现的物理变量直接承担动力学建模任务，而不是事后解释一个黑盒。**

# **三、What to Keep & What to Remember 的理论基础**

这一部分是我认为 PRISM 最有物理深度的地方。前人已经证明，记忆效应不仅是一个机器学习建模技巧，而是能够实质性改变蛋白质动力学行为的物理因素。

## **10. Memory kernel minimization-based neural networks for discovering slow collective variables of biomolecular dynamics**

Nature Computational Science · 2025 · Liu et al.

[阅读原文](https://www.nature.com/articles/s43588-025-00815-8?utm_source=chatgpt.com)

**MEMnets 是我认为与 PRISM 原始研究思想最接近的一篇论文。**

传统 CV 学习方法通常倾向于寻找能够很好描述慢动力学的低维变量，并近似假设低维动力学满足 Markov 性质。

MEMnets 则从非马尔可夫动力学出发，基于 integrative generalized master equation 理论，将记忆核纳入动力学描述，并通过最小化时间积分记忆核的上界寻找优质的 CV。

作者在 FIP35 WW domain 折叠过程中识别出了两条平行折叠路径，并进一步研究了细菌 RNA polymerase 的夹钳开放运动。

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature



### **与 PRISM 的物理联系**

假设我们选择了一组粗粒化变量：

\\[ Z_t=\xi(X_t) \\]

消去其余高维自由度之后，动力学可以具有类似以下的记忆结构：

\\[ \begin{aligned} \dot Z_t={}&F(Z_t)\\\ &+\int_0^t K(Z\_{t-s},s)\\,\mathrm ds\\\ &+\eta_t \end{aligned} \\]

这是示意性的投影动力学表达，具体记忆核形式取决于投影与建模假设。

MEMnets 的基本研究策略是寻找使记忆效应较小、能够描述慢过程的 CV。

而 PRISM 可以提出一个不同的、更广义的问题：

**我们为什么一定要尽可能消除记忆？能否主动在保留更多物理变量与保留更多时间记忆之间寻找最优权衡？**

PRISM 拟研究的时空粗粒化 Pareto 前沿。曲线是研究假说示意，不是已验证的普遍规律。

MEMnets 可以成为我们非常重要的外部 baseline，也可以借鉴其记忆核评价方式，作为独立 Verifier 的组成部分。

作者公开了数据与代码：

- [MEMnets source code](https://doi.org/10.5281/zenodo.15292592?utm_source=chatgpt.com)
- [MEMnets MD data and models](https://doi.org/10.5281/zenodo.15267362?utm_source=chatgpt.com)

## **11. Fast protein folding is governed by memory-dependent friction**

PNAS · 2023 · Dalton et al.

[阅读原文](https://doi.org/10.1073/pnas.2220068120?utm_source=chatgpt.com)

这篇文章研究了八种快速折叠蛋白质。

作者以天然接触比例 \\(Q\\) 为反应坐标，从 MD 轨迹中提取广义 Langevin 方程的摩擦记忆核，发现：

- 在所研究的系统中，摩擦对折叠速率的影响比自由能势垒更加显著。
- 记忆效应能够显著缩短折叠时间。
- 某些系统中，相较于无记忆摩擦模型，预测的折叠时间可相差约一个数量级。

  [image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

  PubMed



这个发现非常有意思。

通常我们会直觉地认为，蛋白质折叠速率主要取决于自由能势垒：

\\[ k\sim A\exp(-\beta\Delta F^\ddagger) \\]

然而前因子 \\(A\\) 本身就与动力学摩擦和记忆性质有关。

因此，两个蛋白质可能拥有相似的自由能景观，却具有完全不同的动力学速率。

### **我希望 PRISM 进一步研究**

这些记忆效应究竟来自哪里？

例如，某个反应坐标 \\(Q\\) 遗漏了远端接触网络的状态，那么将这一接触网络作为一个新的物理变量加入系统后，所需要的记忆长度是否会缩短？

\\[ Z^{(1)}\_t=(Q_t) \\]

\\[ Z^{(2)}\_t=(Q_t,C\_{\mathrm{distal},t}) \\]

我们可以比较两组变量的动力学预测误差、记忆核以及首次到达时间。

如果这个实验在多个蛋白质上成立，PRISM 就可能帮助解释：**哪些具体的空间自由度被投影消去后，表现为了低维动力学中的时间记忆。**

不过，记忆核不是某个被消去残基的唯一指纹；这种归因仍需要额外的消融和物理干预验证。

## **12. Non-Markovian modeling of protein folding**

PNAS · 2021

[阅读原文](https://doi.org/10.1073/pnas.2023856118?utm_source=chatgpt.com)

该研究以形成 α-helix 的短肽为案例，比较 Markovian 与 non-Markovian 动力学描述，发现 GLE 可以更准确地复现 MD 中的折叠及解折叠动力学，而无记忆模型难以同时描述两者。

[image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

PubMed Central (PMC)



这篇论文适合用于 PRISM 的动力学模块验收：不能只验证短时间 MSE，还必须验证正反向转变速率和完整的首次到达时间分布。

## **13. Past–future information bottleneck for sampling molecular reaction coordinate simultaneously with thermodynamics and kinetics**

Nature Communications · 2019 · Wang, Ribeiro & Tiwary

[阅读原文](https://www.nature.com/articles/s41467-019-11405-4?utm_source=chatgpt.com)

PIB 的研究思想与我们原来的 What to Keep and What to Remember 非常接近。

核心是寻找一个最小的低维表示，使得它尽可能保留历史轨迹中对未来有预测价值的信息。

可以概括为：

\\[ \min\_{\xi} I(Z;X\_{\mathrm{past}}) -\beta I(Z;X\_{\mathrm{future}}) \\]

论文进一步将这种信息瓶颈框架用于反应坐标学习和增强采样，研究慢动力学过程的热力学与动力学性质。

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature



所以我们不能宣称 PRISM 首次使用 predictive information bottleneck 研究蛋白质动力学。

但可以在这个基础上发展一个更严格的 **Task-conditioned Physical Information Bottleneck**：

\\[ \min\_{\Phi,M} \mathcal L\_{\mathrm{future}}^{(q,e,\tau)} +\lambda\_{\Phi}C(\Phi) +\lambda_M C(M) \\]

其中：

- \\(\Phi\\)：由显式物理算符与残基区域构成的表示。
- \\(M\\)：所保留的有限历史记忆。
- \\(q\\)：研究任务。
- \\(e\\)：物理环境。
- \\(\tau\\)：目标时间尺度。

我认为这可以成为 PRISM 统一各个模块的数学目标。

## **14. State predictive information bottleneck**

Journal of Chemical Physics · 2021 · Wang & Tiwary

[阅读原文](https://doi.org/10.1063/5.0038198?utm_source=chatgpt.com)

SPIB 进一步利用未来的亚稳态信息学习反应坐标，并建立了与 committor 的联系。其预测时间延迟可以控制亚稳态划分的粗粒化程度。

[image](https://www.google.com/s2/favicons?domain=https://ngdc.cncb.ac.cn\&sz=32)

National Genomics Data Center (CNCB-NGDC)



SPIB 应成为 PRISM 的必选 baseline，而不仅仅出现在 Related Work 中。

## **15. VAMPnets for deep learning of molecular kinetics**

Nature Communications · 2018 · Mardt et al.

[阅读原文](https://doi.org/10.1038/s41467-017-02388-1?utm_source=chatgpt.com)

VAMPnets 将分子特征、降维、状态识别和动力学建模整合成一个可训练的端到端框架，是现代数据驱动分子动力学建模的重要基础。

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

doi



对于 PRISM，我们既可以将 VAMPnet 作为竞争模型，也可以将 VAMP score 作为评估候选低维表示动力学信息保留程度的辅助指标。

不过，VAMP 倾向于识别慢动力学过程，而特定科学任务的关键变量不一定对应整个蛋白质最慢的自由度。这正是 PRISM 任务条件化的重要意义。

# **四、隐蔽口袋与变构机制发现**

我专门调研了 Gregory Bowman 团队的工作。他们在这方面已经形成了一条很完整的科研路线：

从 MD 采样、识别协同运动、发现隐蔽口袋，到实际实验验证和功能调控。

## **16. Discovery of multiple hidden allosteric sites by combining Markov state models and experiments**

PNAS · 2015 · Bowman et al.

[阅读原文](https://doi.org/10.1073/pnas.1417811112?utm_source=chatgpt.com)

通过 Markov State Model 探索蛋白质微秒至毫秒尺度的构象涨落，作者发现了 TEM-1 β-lactamase 中多个潜在隐蔽变构位点，并通过硫醇标记实验进行验证。

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

PubMed



这篇文章证明：MD 与低维动力学分析确实能够引导真实生物物理发现。

## **17. Cooperative Changes in Solvent Exposure Identify Cryptic Pockets, Switches, and Allosteric Coupling**

Journal of Chemical Theory and Computation · 2019

[阅读全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC6400826/?utm_source=chatgpt.com)

**这是一篇与 PRISM 的 Region Discovery 高度相关的工作。**

作者提出 exposon 概念，将溶剂暴露行为具有协同性的残基组织为不同区域，并进一步研究区域之间的相互关系。

利用这些区域，研究者能够发现构象开关、隐蔽口袋和远端变构耦合，还在两种 β-lactamase 中进行了实验验证。

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

PubMed



这给我们一个非常具体的启发：

PRISM 的物理区域不应该只是序列上连续的 residues，也不应该只通过空间距离定义。

**一个物理区域可以是多个空间分离、但具有共同动力学行为的残基构成的功能集合。**

Proposer 应支持这种区域结构。

## **18. Opening of a cryptic pocket in β-lactamase increases penicillinase activity**

PNAS · 2021

[阅读原文](https://doi.org/10.1073/pnas.2106473118?utm_source=chatgpt.com)

这篇工作进一步将隐蔽口袋开闭与酶活性联系起来，说明我们不能停留在口袋体积和开闭概率的预测，而应逐步走向口袋动力学与功能之间的联系。

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

PubMed



如果 PRISM 未来选择隐蔽口袋作为旗舰应用，我建议完整阅读上述三篇论文，而不仅仅关注最新 AI 蛋白质模型。

# **五、通用蛋白质动力学模型**

这部分不是 PRISM 最核心的竞争方向，但我们必须了解它们已经具备的能力，才能证明我们提供了不同的科学价值。

| 论文                                                                                                                                                                  | 期刊及年份                      | 主要研究内容                   |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | ------------------------ |
| [Scalable emulation of protein equilibrium ensembles with generative deep learning](https://doi.org/10.1126/science.adv9817?utm_source=chatgpt.com)                 | Science 2025               | BioEmu，通用平衡构象系综生成        |
| [Navigating protein landscapes with a machine-learned transferable coarse-grained model](https://www.nature.com/articles/s41557-025-01874-0?utm_source=chatgpt.com) | Nature Chemistry 2025      | 跨蛋白可迁移的粗粒化力场             |
| [Machine learning coarse-grained potentials of protein thermodynamics](https://www.nature.com/articles/s41467-023-41343-1?utm_source=chatgpt.com)                   | Nature Communications 2023 | 基于统计力学的粗粒化势能学习           |
| [AlphaFold Meets Flow Matching for Generating Protein Ensembles](https://proceedings.mlr.press/v235/jing24a.html?utm_source=chatgpt.com)                            | ICML 2024                  | AlphaFlow、ESMFlow 构象系综生成 |
| [Generative Modeling of Molecular Dynamics Trajectories](https://arxiv.org/abs/2409.17808?utm_source=chatgpt.com)                                                   | 2024 预印本                   | MDGen，多任务动力学轨迹生成         |

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

PubMed+4

其中值得我们重点阅读的是 Nature Chemistry 2025 的 transferable coarse-grained model。

它已经实现了在训练集之外的蛋白质上开展粗粒化模拟，预测折叠态、未折叠态及中间态的能量景观。

所以，PRISM 的创新不能仅仅是 **transferable coarse-graining**，而应该是：

**Transferable discovery of task-relevant physical degrees of freedom.**

传统粗粒化力场主要关心如何在给定映射下建立正确的有效物理相互作用；PRISM 更关心面对不同科学问题，究竟应该选择什么映射、什么物理变量以及什么历史信息。

# **六、现有工作与 PRISM 的创新边界**

经过这次调研，我建议我们重新审视 PRISM 的 novelty，不能过度乐观地认为已有研究都只是在做黑盒预测。

事实上，很多组成部分已经有非常强的前人工作。

| 方法            | 自动变量发现 | 显式物理解释      | 记忆建模     | 跨蛋白学习 | 机制研究        |
| ------------- | ------ | ----------- | -------- | ----- | ----------- |
| VAMPnets      | ✓      | 部分          | 非重点      | 非重点   | ✓           |
| SPIB          | ✓      | 部分          | 非重点      | 非重点   | ✓           |
| MEMnets       | ✓      | 部分          | ✓        | 非重点   | ✓           |
| qGNN          | ✓      | 原子级         | 非重点      | 多系统验证 | ✓           |
| PCCANN        | ✓      | 路径级         | 非重点      | 多系统验证 | ✓           |
| ESMDynamic    | ✓      | 接触级         | 非重点      | ✓     | ✓           |
| Exposons      | ✓      | 区域级         | 非重点      | 多系统验证 | ✓           |
| BioEmu        | 非重点    | 部分          | 非重点      | ✓     | ✓           |
| **PRISM（目标）** | **✓**  | **组合式物理变量** | **联合优化** | **✓** | **任务与阶段依赖** |

这张表是根据各论文的主要研究目标整理的，并不是严格的实验性能比较。PRISM 一行代表尚待实现和验证的能力。

我认为我们真正值得研究的创新主要有四个。

### **Innovation 1 — Task-conditioned Physical Variable Discovery**

现有许多 CV 方法主要关注慢动力学、给定亚稳态之间的转变或者特定反应过程。

PRISM 希望训练一个可以面对不同蛋白质、不同科学任务的通用 Proposer：

\\[ \Phi=\mathcal P\_\theta(X,q,e,\tau) \\]

例如对于完全相同的蛋白质：

**Same Protein**

相同的初始结构与可用历史

口袋开放

A + C

局部解折叠

B + D

Loop 切换

A + D

假想示意：科学任务决定需要保留的有效物理区域，而不改变蛋白质本身的微观物理规律。

我们必须证明这种任务条件化不是简单地更换预测 head，而是真的改变了物理自由度的选择。

### **Innovation 2 — Compositional Physical Representation**

PRISM 不只是发现某个残基的重要性，也不仅仅是选择一组距离变量。

我们希望能够发现：

\\[ z_1=\operatorname{Contact}(S_A,S_B) \\]

\\[ z_2=\operatorname{Orientation}(S_B,S_C) \\]

\\[ z_3=\operatorname{Cooperativity}(z_1,z_2) \\]

最终构成具有明确物理含义的变量集合。

这使 PRISM 与 atom-level attribution、contact map prediction、普通 latent learning 产生区别。

尤其要研究变量之间的联合价值：某两个变量单独都没有足够信息，但组合后能够解释某种动力学过程。

### **Innovation 3 — Joint Spatial–Temporal Coarse-graining**

这是我认为最有可能形成独立理论贡献的部分。

MEMnets、GLE 和 PIB 已经为我们的思想提供了很好的基础，但 PRISM 可以进一步自主决定：

- 保留哪些显式自由度。
- 消去哪些自由度。
- 为哪些变量保留历史。
- 保留多长的历史。
- 不同变量之间需要怎样的记忆耦合。

最终构建任务相关的时空粗粒化机制。

### **Innovation 4 — Dynamic Mechanism Discovery**

传统 CV 的定义往往在整个动力学过程中保持一致，这本身没有问题。

但是，不同阶段真正主导系统演化的变量可能不同。

PRISM 可以保留统一的物理变量库，同时研究不同阶段的动力学贡献与耦合结构是否发生重组。

#### **阶段依赖的物理变量贡献**

研究假说示意。贡献应通过独立预测、动力学敏感性与物理干预等方式衡量，而非直接使用 attention 权重。

需要强调，阶段依赖性、竞争路径等现象本身并不是新的物理发现。创新在于我们能否建立一个具有泛化能力的框架，自主发现这些机制，并进一步揭示此前未知的组织规律。

# **七、我建议 PRISM 加入的 Baseline**

基于这次文献调研，我会调整我们之前的 baseline 优先级。

| 优先级 | 方法                          | 比较目的            |
| --- | --------------------------- | --------------- |
| P0  | Direct Observable + History | 证明目标变量本身不充分     |
| P0  | tICA / VAMPnets             | 与经典慢变量发现比较      |
| P0  | SPIB                        | 与未来状态驱动的表示学习比较  |
| P0  | MEMnets                     | 与非马尔可夫 CV 学习比较  |
| P0  | ESMDynamic-based CV         | 与通用动态接触变量发现比较   |
| P1  | qGNN                        | 与原子级反应机制识别比较    |
| P1  | PCCANN                      | 与多路径动力学机制发现比较   |
| P1  | Exposons                    | 与协同残基区域识别比较     |
| P1  | AMINO + SGOOP               | 与自动物理特征筛选比较     |
| P2  | BioEmu / AlphaFlow          | 与平衡构象系综预测比较     |
| P2  | MDGen                       | 与兼容的时序动力学预测任务比较 |

其中，AMINO 已经能够通过互信息和聚类，从大量候选物理序参量中筛选具有代表性、冗余较小的变量。

[image](https://www.google.com/s2/favicons?domain=https://pubs.rsc.org\&sz=32)

皇家化学会出版社



外部模型不必全部在所有任务上运行。应根据每种方法的输入输出、训练资源和研究目标选择公平的比较协议。

**我现在反而认为，PRISM 在第一阶段击败 SPIB、MEMnets 和动态接触选择方法，比击败 BioEmu 更能证明我们核心思想的价值。**

# **八、能够直接转化为科研任务的文献资源**

以下几套数据或研究案例值得 Claude Code 在 P0 阶段建立资源索引。

| 研究资源                              | 可用于 PRISM 的任务   |
| --------------------------------- | --------------- |
| Nature 2026 蛋白质能量景观               | 局部稳定性与结构涨落验证    |
| Nature 2024 KRAS 变构图谱             | 任务依赖性、远端突变效应    |
| Nature Communications 2026 PDZ 图谱 | 同源蛋白质机制差异       |
| Shaw FastFolding                  | 阶段依赖机制、折叠路径     |
| MEMnets FIP35                     | 记忆效应、多条折叠路径     |
| MEMnets RNA polymerase            | 大蛋白多区域运动        |
| PCCANN Chignolin                  | Committor 与竞争路径 |
| Bowman TEM-1                      | 隐蔽口袋、非局部变构      |

我不建议立即下载所有相关数据。先使用现有的 ATLAS、mdCATH 和 FastFolding 训练与验证，再根据科研需要补充这些外部资源。

# **九、PRISM 冲击 Nature 的最佳科学叙事**

阅读这些文章之后，我认为单纯提出以下几个主张是不够的：

- 我们能够自动发现 collective variables。
- 我们能够发现重要的 residues。
- 我们能够考虑 non-Markovian dynamics。
- 我们能够发现多个 folding pathways。
- 我们能够实现跨蛋白质粗粒化。

因为这些方向都已经存在直接或相近的先例。

但我看到了三个值得我们集中攻克的科学假说。

## **Hypothesis I — Dynamical degeneracy**

**相似的结构与平衡分布，可以对应显著不同的动力学机制。**

例如两个蛋白质拥有几乎相同的局部稳定性和构象分布，却具有不同的转变速率和控制区域。

这将能量景观研究进一步拓展到动力学机制层面。

## **Hypothesis II — Spatial–temporal exchangeability**

**被消去的空间自由度，可以在低维动力学中表现为时间记忆；合理增加物理变量可能降低对历史信息的需求。**

PRISM 需要在大量蛋白质、不同任务和时间尺度上，定量研究这种关系是否成立、何时成立以及何时失效。

这可能成为一项有统计物理深度的研究。

## **Hypothesis III — Conserved primitives, diverse mechanisms**

**复杂蛋白质动力学机制可能由有限种类的介观物理原语组合而成，但不同蛋白质、任务、环境和阶段具有不同的组合结构。**

如果 PRISM 能够发现这样的机制原语，并且在完全未见过的蛋白质上预测它们的组合方式，甚至据此指导动力学操控，这将是一个非常有意义的成果。

不过，这也是三个假说中最不确定、最需要深入研究的一个。我们不能预先定义几类算符，然后因为模型使用了这些算符，就宣称发现了普遍物理机制。

必须证明这些组合具有独立的预测、解释和干预能力。

# **十、优先阅读清单**

如果你近期只有时间阅读八篇论文，我建议按照这个顺序。

### **PRISM 核心阅读计划**

0 / 8 已读

1\. Large-scale discovery, analysis and design of protein energy landscapes

Nature · 2026

科学目标与论文叙事



2\. Memory kernel minimization-based neural networks

Nature Computational Science · 2025

时空粗粒化与直接竞争



3\. ESMDynamic

Nature Communications · 2026

通用物理变量发现



4\. Learning the committor without collective variables

Nature Computational Science · 2026

原子级机制识别



5\. Fast protein folding is governed by memory-dependent friction

PNAS · 2023

记忆效应的物理意义



6\. The energetic and allosteric landscape for KRAS inhibition

Nature · 2024

任务依赖的变构机制



7\. Seven complete comparative maps of allosteric mutations

Nature Communications · 2026

共享机制与蛋白特异性



8\. How fast-folding proteins fold

Science · 2011

跨蛋白质物理规律发现



&#x20;复制文献清单

## **最后的判断**

这次文献调研让我对 PRISM 的科学价值更加明确，但也提高了我对这个项目的验收要求。

特别是 MEMnets、ESMDynamic 和 qGNN，已经做到了我们此前认为很有创新性的部分内容。这意味着我们必须继续向前走，而不是简单地将几种已有思想进行工程组合。

我建议将 PRISM 的研究定位浓缩为以下一句话：

> **Discovering the physical organization of protein dynamics through task-conditioned spatial and temporal coarse-graining.**

从研究成果上，我希望最终论文包含三层贡献：

**方法贡献：** 一个通用的、能够自主提出组合式物理变量与历史记忆的科学发现框架。

**物理贡献：** 揭示蛋白质动力学中空间自由度、时间记忆与环境依赖机制之间的关系。

**生物学贡献：** 发现此前未知的功能调控机制，并利用这些机制实现可验证的动力学操控。

这次是针对核心相关工作的定向调研，而不是穷尽式系统综述；部分订阅论文主要依据官方摘要和公开材料分析，尚未逐篇复现其算法。因此，这些创新边界还需要 Claude Code 在正式研发时结合全文、代码及实验进一步核验。

但我认为，我们应该从第一天就把这三个层次都作为 PRISM 的目标。

**不要仅仅做一个更好的蛋白质动力学模型。我们应该尝试用 AI 发现蛋白质动力学背后的物理学。**