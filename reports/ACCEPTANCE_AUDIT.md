# M0–M3 证据核验

| 用户目标 | 证据 |
| --- | --- |
| 读取本地真实 ATLAS/mdCATH、锁定切分 | 96 replica manifest 的采样结果和 Parquet roundtrip。全库 6,787 个系统的 joint sequence/PDB connected components。 |
| 可控物理系统、解析 oracle、任务交叉和 K×H | 四个 Gaussian 机制、30,240 条候选风险、三随机种子重复、两种 Langevin 流程和 measured CPU rollout。 |
| ATLAS 独立 stochastic rollout | E0 8 系统、M2 12 系统的 R3 结果、当前坐标即时读出、参考 replica 差异、完整 resolution 短例。 |
| VAMP/SPIB 等对照与外部资源 | 本地 VAMP-CG、原生 SPIB 和本地适配，MDGen、BioEmu2 和 ConfRover 实测及文件哈希。失败与受限项目见基线表。 |
| M3 按任务、时间、预算选择 K/M/H | 可部署选择器、共享转移、四个新系统的实测与冷启动 smoke。对照中硬预算违规数为零。 |
| 保留复现实验与科研结论 | 配置、种子、源码 Git 版本、结果哈希、M0–M3 报告与图表。综合报告保留阴性结果并给出 NO-GO/GO。 |

验证命令为 `python -m pytest -q` 与 `python -m scripts.check_evidence`。后者核对全库与工程分组交叉、实验结果和原始样本摘要、外部结果哈希、已保存选择器与部署输出。Parquet 读取结果逐值与 JSONL 互验。此审计覆盖阶段约定的先导数据规模。后续论文级对照及独立跨域验证保留在研究计划中。
