# PRISM v2 测评开发版

ATLAS T02 的正式参考现采用校正后的物理二面角，原 7,896 个窗口与原子四元组逐项保留。mdCATH T07 增加一条独立的 128 簇开发轨，320、413、450 K 均已达到原先的覆盖门槛。后文初次注册数字保留为各版本的历史分母。[T02 物理参考](ATLAS_T02_PHYSICAL_V2.md) · [T07 扩展](MDCATH_T07_UNSEEN_EXPANSION_V1.md)

## 训练使用的固定版本

[开发协议索引](../results/benchmark/development_tasks_release_v1/index.json) 将三个来源的八条协议放在同一入口。每条记录给出任务、时钟、起点定义所在文件、原单位主指标及既有评分。ATLAS 同前缀的三项任务与 T03 自身风险集分别列出；mdCATH 的 16 ns 历史和 2 ns 历史属于不同协议。新模型沿用这些登记，按各自物理时钟取样。新提出的任务或更改过的评分进入新版本。原始数据仍由已有只读加载器按需访问。

在仓库根目录运行 `sha256sum --check --quiet results/benchmark/development_tasks_release_v1/SHA256SUMS`，可一次检查索引和所列 29 个已有文件，包括 canonical 切分、物理算子与计分实现、任务登记、开发资料及 ATLAS 静态确认册。正式确认的风险窗、预测和分数尚待模型、强对照与统计规则锁定。[文件指纹](../results/benchmark/development_tasks_release_v1/SHA256SUMS)

## 数据与任务

当前可冻结为模型迭代底座的任务目录如下。三来源各自保存物理时钟，联合训练可共享参数；各任务沿用自身单位、主指标与风险集。

| 数据与角色 | 可评分任务 | 分组与边界 |
|---|---|---|
| ATLAS 主开发 | T01 连续残基距离、T02 主链扭转路径、T03 侧链 χ1 换态首达、T04 接触形成或断裂、T11 回转半径首达 | T02/T04/T11 有 962 个共同开发起点。T03 的 2,961 个风险窗独立登记；每条轨两个静态位点、111 条开发轨、1,033 个首达。各轨与独立副本分别报告。[共同起点与物理读出](ATLAS_PHYSICAL_TORSION_PROJECTOR_V2.md) · [T03 风险集](ATLAS_T03_ROTAMER_V1.md) · [T03 声明式任务全量重放](ATLAS_T03_TASKSPEC_V1.md) |
| mdCATH 温度和蛋白转移 | T07 区域二级结构变化；T01、T11 作为既有迁移对照 | T07 新队列的 128 个未见簇、三个温度、2,203 个合格窗达到原有事件门槛。封存的确认簇另行管理。[多温度开发轨](MDCATH_T07_UNSEEN_EXPANSION_V1.md) · [320 K 距离与首达的同窗强对照](MDCATH_NEURAL_PHYSICAL_TRANSFER_V1.md) |
| FastFolding 跨来源 | T01 连续距离，T17/T18 折叠与展开保留为挑战 | 三个蛋白可评分距离，已有 ATLAS 训练模型的真实迁移对照。长时折叠的独立母轨和事件覆盖仍不足。[线性迁移](FASTFOLDING_T01_TRANSFER_V1.md) · [共享神经模型迁移](FASTFOLDING_NEURAL_DISTANCE_V1.md) · [母轨盘点](FASTFOLDING_MOTHER_SOURCES_V1.md) |

ATLAS 另有 128 个经来源与同源关系筛查的确认蛋白，3 个副本共 384 条轨迹登记；只有静态任务与文件身份已核实，窗、风险和事件待最终独立评分。mdCATH 的 120 个预留确认簇单列。[前瞻确认册](ATLAS_CONFIRMATION_ROSTER_V1.md)

首轮按 [v2 长期推进计划](../docs/superpowers/plans/2026-11-28-prism-v2-roadmap.md) 建立开发基准。统一入口读取已冻结训练和开发组，使用已有任务口径。预留确认集及历史测试的原轨迹未被本次重放打开。同蛋白独立 R2 与未见蛋白开发组分开登记。

| 协议 | 物理时钟和任务 | 合法开发窗 | 对齐归档分数 |
| --- | --- | ---: | ---: |
| ATLAS T01 | 0.1 ns 采样，2 ns 前史，5 ns 连续 Cα 距离 | 252 | 1,512 |
| ATLAS T11 | 0.1 ns 采样，2 ns 前史，5 ns 回转半径首达 | 496（36 事件） | 1,984 |
| mdCATH T01 | 1 ns 采样，16 ns 可见前史，10 ns 连续 Cα 距离 | 108 | 648 |
| mdCATH T11 | 1 ns 采样，16 ns 可见前史，10 ns 回转半径首达 | 564（58 事件） | 2,256 |

同窗重训目标量历史 VAR 和重放持久性对照，归档可配对的 6,400 条逐窗分数最大绝对差为 1.39×10⁻¹⁶。mdCATH T11 统一用第一个空上下文对应的随机流，只记一个科学目标，另生成了 564 条持久性开发分数。归档没有完整连续样本路径，核验对象是逐窗分数。ATLAS 来源属性为此次读取得到的文件身份，mdCATH 读取前校验了已有来源记录。结果保存了冻结协议、来源属性与源码指纹、逐窗分数、候选及风险分母和实测时间。[协议](../results/benchmark/replay_v1.config.json) · [逐窗结果](../results/benchmark/replay_v1.json)

开发版另登记了 ATLAS **T02 主链 φ/ψ 路径**和 **T04 接触形成与断裂**。首次覆盖核验使用 6 个训练蛋白、同蛋白 6 条 R2 和 51 个未见开发蛋白。在 51 个未见开发蛋白上，T02 有 2,856 个完整窗，T04 有 2,297 个风险窗和 999 个查询事件，按轨迹内非重叠起点去重后有 576 个事件起点。首次训练与同蛋白 R2 的蛋白覆盖仅 6 个，按冻结事件覆盖规则留待扩样。新任务的指标、风险起点和驻留规则在读取轨迹前冻结。[任务与窗口](../results/benchmark/task_coverage_atlas_t02_t04_config.json) · [标签与覆盖](../results/benchmark/task_coverage_atlas_t02_t04_raw.json)

扩样从 canonical 训练折按静态规则增加 24 个序列簇的 R1/R2，沿用上述任务和评分，未见开发组维持 51 个序列簇。T02 的训练、独立 R2 与未见开发组分别有 **1,680、1,680、2,856** 个完整窗。T04 分别有 **1,320、1,323、2,297** 个风险窗及 **364、372、576** 个去重正事件起点。形成与断裂两个方向在三组均达到冻结的覆盖门槛。原轨迹实际读入 48 条新 replica，63 条旧记录通过窗口身份校验后复用。[扩样协议](../results/benchmark/task_coverage_atlas_t02_t04_v2_config.json) · [逐窗覆盖](../results/benchmark/task_coverage_atlas_t02_t04_v2_raw.json)

两个新任务的对照已在 **8,156 个匹配开发窗**上运行，零评分执行失败。T02 用正弦、余弦状态拟合随机 VAR，未见开发蛋白的圆周能量分数从持久性的 **0.16917** 降至 **0.11050**，差值 95% 区间 **[−0.07800, −0.04103]**。T04 用对数距离状态生成路径，在同一未见开发队列将事件 Brier 从训练发生率对照的 **0.25047** 降至 **0.17965**，差值区间 **[−0.09210, −0.04942]**。同蛋白独立 R2 的两项对比同向，统计单位是序列簇。这些比较给出下一阶段必须匹配的目标历史参考。[冻结配置](../results/benchmark/atlas_controls_t02_t04_v1_config.json) · [逐窗绩效与成本](../results/benchmark/atlas_controls_t02_t04_v1_raw.json)

沿用原 30 个训练蛋白的静态任务，新登记独立 R3。30 条轨迹通过时钟、序列和来源核验，每个 R3 文件与对应的 R1、R2 文件分离。T02 共 **1,680 个合格窗**，T04 共 **1,323 个风险窗、664 个阳性窗及 368 个按轨迹起点去重的正窗**。形成和断裂都通过原覆盖门槛。读取 R3 前已锁定同一 Projector 检查点及 T04 正确任务对错配任务的主比较。[R3 注册](../results/benchmark/projector_atlas_r3_v1.config.json) · [R3 逐窗覆盖](../results/benchmark/projector_atlas_r3_v1.coverage.json) · [独立 R3 评分](ATLAS_PROJECTOR_R3_V1.md)

用系统、replica 与起始帧连接冻结任务后，T02 和 T04 的共享起点在训练 R1、未见蛋白、独立 R2、独立 R3 分别为 **417、714、420、419** 个。同一物理时钟下，已有 T11 回转半径首达还在未见蛋白的 **40 个序列簇、496 个起点**上与这两类任务共用前缀。历史 T01 同样有未见蛋白 42 个、独立 R2 84 个共享起点。T01/T11 的连接逐条核对 XTC 文件名、文件大小和修改时间。三任务正式登记后，共有训练 R1 229 个、独立 R2 226 个和独立 R3 240 个共同起点。已对其中的三条开发轨运行共享排序器的任务交换及编号改写审计，保留各任务的标签与主分数。[原 T01/T11 协议](../results/benchmark/replay_v1.config.json) · [原逐窗重放](../results/benchmark/replay_v1.json) · [三任务复验](ATLAS_MULTITASK_PROJECTOR_V1.md)

mdCATH **T07 区域二级结构持续失稳**沿用原子级分支的冻结事件定义和 2 ns 观察、16 ns 预测。修正 HDF5 可变长 ASCII DSSP 解码后，624 条轨迹完成只读覆盖审计，抽查与既有实现的 432 个标签完全一致。训练组有 **21,596 个合格窗和 2,353 个去重事件**。未见蛋白开发组在 320、413、450 K 分别有 **12、20、28** 个去重事件，各温度保持开发证据状态。首次读取失败和修复后的结果均保留。[冻结定义](../results/benchmark/mdcath_t07_coverage_v2_config.json) · [覆盖结果](../results/benchmark/mdcath_t07_coverage_v2_raw.json)

T07 的 **244 个未见蛋白风险窗**已运行同窗对照。三帧目标历史的生成 VAR 在三个温度都改善末帧 VAR。轨道还提供同源合法目标历史的直接 HGB，以及按温度和静态区域类别拟合的训练发生率。[T07 同窗开发对照](MDCATH_T07_CONTROLS_V1.md)

FastFolding 的 12 个蛋白名、26 个编号目录实读 1,040 个快照，覆盖每目录五段八帧抽样。2JOF 的派生 XTC 有 8,363 帧，全程时间和步号相同，编号索引有 77 处非相邻跳变。两个独立赋速的 CLN025 另行开发分支各有可核实的 20 ns 时钟，共享一个起始构象。它们提供两条 16 ns 开发窗，展开 0/2，折叠方向无合格起点。[FastFolding 初次审计](../results/benchmark/fastfolding_readiness.json)

随后将原始 CLN025 快照与本地带时钟的派生文件按原子身份和构象逐帧对应。冻结的 8 个窗共 **728/728 帧**通过核验，采样间隔为 **0.2 ns**，可见前史 2 ns，未来 16 ns，均来自同一母轨迹。现有候选二态事件在该协议中折叠 **0/1**、展开 **0/6**，另一个窗对两个方向均无合格起点。该结果给出一条明确的原始 FastFolding 开发轨，正式长时 T17/T18 及其他原始运行时钟仍待核实。[时钟链接配置](../results/benchmark/fastfolding_cln025_native_v1.config.json) · [逐窗核验](../results/benchmark/fastfolding_cln025_native_v1.json)

CLN025 沿原有 8 个预先登记的起点核验了 **4,088/4,088 帧**，每窗包含 2 ns 观察和 100 ns 未来，原 16 ns 的资格和事件标签全部重放一致。候选字典的 20 ns 主时距仍为折叠 **0/1**、展开 **0/6**。附加的 100 ns 覆盖轨道为折叠 **0/1**、展开 **1/6**。展开事件在 41.2 ns 进入目标态，43.2 ns 确认 2 ns 驻留。8 窗互不重叠，来自同一母轨迹。逐窗物理变量与标签独立归档，100 ns 的展开无转移对照 Brier 为 **1/6**。[扩展配置](../results/benchmark/fastfolding_cln025_long_v1.config.json) · [覆盖与来源](../results/benchmark/fastfolding_cln025_long_v1.summary.json) · [前缀](../results/benchmark/fastfolding_cln025_long_v1.prefix.json) · [参考未来](../results/benchmark/fastfolding_cln025_long_v1.truth.json)

FastFolding **T01 连续 Cα 距离**另接入 1FME-1、UVF-0 与 UVF-1 的三个来源目录。沿用既有 T01 静态残基分位选取规则，在独立登记的 0.2 ns 轨道上使用 2 ns 观察和 16 ns 未来。六个冻结候选窗有 **5 个完整通过**，共 455 个原始帧和 10 个任务实例。UVF-1 有一窗缺少一帧时钟文件，保留为排除记录。模型前缀与参考未来分文件保存。持久性按来源等权的 CRPS 为 **0.13559 nm**，样本用于开发跑通。[冻结配置](../results/benchmark/fastfolding_t01_linked_native_v1.config.json) · [时钟准入](../results/benchmark/fastfolding_t01_linked_native_v1.json) · [持久性分数](../results/benchmark/fastfolding_t01_linked_native_v1.persistence.json)

在四个已建立时钟链接的来源内部固定均匀抽取 48 个新起点。**42 个新窗、84 个距离任务实例**完整通过准入，分别来自 1FME 12 窗、CLN025 12 窗、UVF 18 窗。UVF-1 的六个排除窗保存了缺失时钟文件的帧号。两个 UVF 来源按同一蛋白组报告。按蛋白组等权汇总的持久性 CRPS 为 **0.15319 nm**，0.2 ns 网格、2 ns 许可历史和 16 ns 评测都复用 T01 协议。[扩展配置](../results/benchmark/fastfolding_t01_expanded_v1/fastfolding_t01_linked_native_v1.config.json) · [按来源准入](../results/benchmark/fastfolding_t01_expanded_v1/fastfolding_t01_linked_native_v1.json) · [按蛋白分数](../results/benchmark/fastfolding_t01_expanded_v1/fastfolding_t01_linked_native_v1.summary.json)

同窗评测只用 ATLAS R1 拟合的目标量推进器。11 帧 VAR 和两标量一步模型的等蛋白组 CRPS 分别为 **0.11634 nm、0.11724 nm**，两者在 1FME、CLN025、UVF 各组均改善持久性。该跨来源轨道已可运行冻结的距离推进对照。[迁移报告](FASTFOLDING_T01_TRANSFER_V1.md)

## 复现入口

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.v2_replay_benchmark --out results/benchmark/replay_v1_repeat.json
python -m scripts.v2_audit_fastfolding --help
python -m scripts.v2_benchmark_task_coverage --help
python -m scripts.v2_benchmark_atlas_controls --help
```

复现入口要求新的输出文件名。原始轨迹采用本地路径只读访问。基准验收覆盖窗与事件定义、预测前缀与标签隔离、已有目标历史和持久性对照的逐窗计分。新模型的优化与独立确认需使用各自冻结的训练协议、模型和评分记录。
