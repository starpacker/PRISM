# PRISM

按任务、物理时间尺度与计算预算研究动力学的空间保留和有限历史。研究规范见 [RESEARCH_PLAN.md](RESEARCH_PLAN.md)，当前状态见 [PROJECT_STATUS.md](PROJECT_STATUS.md)。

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
