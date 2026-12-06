# PRISM

PRISM 研究蛋白质构象变化需要保留哪些物理坐标和多少历史，以及这些变量能否支持独立动力学生成和可检验的机制预测。

从[项目总览](PROJECT_OVERVIEW.md)了解终极目标、已验证进展和顶刊投稿所需的证据。逐项实验见[项目状态](PROJECT_STATUS.md)，阶段验收依据为[研究计划](RESEARCH_PLAN.md)，机制发现目标见 [v4.0 总纲](PRISM_Research_Masterplan_v4.0.md)。

## 本地复现

使用服务器已有的 Python、原始数据、MMseqs2 和模型环境。路径见 `configs/local.toml`。以下命令在仓库根目录运行。

```bash
OPENBLAS_NUM_THREADS=1 python -m pytest -q
OPENBLAS_NUM_THREADS=1 python -m scripts.audit_data
/opt/conda/aevum_confrover_env/bin/python -m scripts.export_manifest
OPENBLAS_NUM_THREADS=1 python -m scripts.run_e0
OPENBLAS_NUM_THREADS=1 python -m scripts.prepare_splits
OPENBLAS_NUM_THREADS=1 python -m scripts.run_gaussian
OPENBLAS_NUM_THREADS=1 python -m scripts.run_nonlinear
OPENBLAS_NUM_THREADS=1 python -m scripts.run_atlas_pilot
```

运行审计脚本会更新结果文件。可给 `scripts.audit_data` 传 `--out` 在临时路径验证目录。归档结果的 Git 版本和清单哈希保存在结果文件内。外部模型 smoke 需要指定已有本地资源，报告中记录相应版本。

## 证据核验和 PRISM 部署

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.run_prism_pilot
OPENBLAS_NUM_THREADS=1 python -m scripts.analyze_atlas
OPENBLAS_NUM_THREADS=1 python -m scripts.check_evidence
```

全库分组的缓存可选。要复现本次采用的本地 canonical 序列，向 `scripts.prepare_splits` 传 `--mdcath-index` 指向本地审计 FASTA 和元数据目录，指定 `--out data/splits/global_canonical.json`。冻结版本见该 JSON 的 Git 引用。整个项目可从初始审计到候选实验逐一复核。先前工作版本的原始结果保留了与当时运行一致的清单和 Git 引用。

`python -m scripts.prism_rollout --help` 显示部署接口。环境需读取本地 checkpoint 和模型配置。输入为匹配蛋白原子顺序的 nm 坐标 NPY。Observed-history 使用选中的最后 H 帧，cold-start 使用最后一帧。任务可以使用注册名，或提供包含 operator 与零基残基 pair 的 JSON。结果保存粗粒化坐标、物理时间、当前帧几何读出、哈希和实测开销。

M3 先导 checkpoint 只在 ATLAS 300 K、0.1 ns 网格上训练。部署所支持的预测时长为 1 和 5 ns。

## 第二阶段实测

[任务充分性诊断](reports/PHASE2_TASK_SUFFICIENCY.md) 记录 Q1 内部质量矩、Q2 精确保留端点、递推历史、原生标量距离基线和空间上下文的验证。运行 `python -m scripts.analyze_phase2` 可重新核对聚类边界及结果哈希并生成蛋白配对汇总。同系统的 8 个新验证蛋白用于方法评估，最终 8 个测试序列组保持冻结。

## v2 开发基准

[测评与数据准入](reports/BENCHMARK_V1.md) 记录 ATLAS、mdCATH、FastFolding 的冻结开发轨道、覆盖和基线结果。[流式记忆实验](reports/MEMORY_DEVELOPMENT_V1.md) 记录固定物理映射后的长短历史和多步拟合比较。[查询投影对照](reports/QUERY_PROJECTOR_V1.md) 记录 TaskSpec 到可执行变量与原子支持的核验。各报告提供本地复算命令，输出采用新文件名。

## 从新蛋白生成物理路径

用 `python -m scripts.v2_forecast` 提供单构象 PDB、只含许可帧的 XTC、任务 DSL、冻结模型与预算，可直接得到带物理时钟的采样路径、具名原子、逐变量记忆长度与开销。两处预登记的新位点已用该命令重放。[可运行的示例、输入单位和输出字段](reports/NEW_PDB_FORECAST_CLI_V1.md) · [多步模型及同窗开发结果](reports/DEPLOYED_PRISM_ATLAS_V2.md)

可用 `--history-policy results/benchmark/atlas_conditional_history_v1/fit.json` 在空间变量选定后分配各自的保留帧数。输出同时记录编解码预算、实际持久标量和字节数。[两个位点的端到端重放](results/benchmark/forecast_cli_conditional_history_v1/audit.json)
