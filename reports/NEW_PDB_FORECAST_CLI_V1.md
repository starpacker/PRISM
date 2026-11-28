# 新蛋白从 PDB 和任务描述到独立生成路径

公共入口接受单构象 PDB、只含许可历史的 XTC、任务 DSL、冻结选择器与推进器、预算和种子。程序按 PDB 链和残基号或指定链内的位置绑定原子，用真实 XTC 时间戳核对观察范围，输出保留变量的物理轨迹。每个任务的目标占最后一轴的第零列，可执行的映射、操作数原子、逐变量保留帧数、随机种子和模型哈希保存在输出包内。命令无需实验系统编号、训练时的布局表或预选动作。[公共接口](../prism/v2/deployment.py) · [独立命令](../scripts/v2_forecast.py)

在仓库根目录可用已封存的开发前缀重放第一项新位点查询。输出文件名须为新路径。

```bash
python -m scripts.v2_forecast \
  --pdb /liuyutian/protein_jepa/datasets/ATLAS/1ptq_A/1ptq_A.pdb \
  --prefix results/benchmark/forecast_cli_novel_atlas_v1/observed.xtc \
  --task results/benchmark/forecast_cli_novel_atlas_v1/site_1_name.json \
  --model results/benchmark/atlas_relational_dynamics_v1/seed_20261231.json \
  --policy results/benchmark/atlas_open_progressive_v1/fit.json \
  --state-budget 6 --draws 32 --seed 20270111 --out /tmp/prism_1ptq_forecast.npz
```

`paths` 的轴依次是采样、未来时间步、变量。距离以 nm 表示，扭转与夹角以弧度表示。时间数组 `time_ns` 从第一个正提前量起计。首达任务另给出按驻留规则确认后的首次进入累积概率。接口可接收不同种类、数量及逐变量历史长度的坐标，当前发行的关系推进器训练步长为 0.1 ns。XTC 的原子顺序必须与输入 PDB 一致；对于链和残基号有歧义的结构，入口会显式返回错误。研究用错配接口只转移辅助变量，并按原科学任务重绑目标、历史与读出。[记忆与算子实现](../prism/v2/relational_dynamics.py) · [训练配额与实存](ATLAS_RELATIONAL_DYNAMICS_V1.md)

## 新开发蛋白的实测

采用预登记 1ptq_A 的第一个起点，分别查询 A 链作者编号 14 和 38 的主链 φ。每个位点各用作者编号与链内位置写两条等价 DSL。四次独立启动 CLI，每次从相同的 2 ns 前缀生成 32 条 5 ns 路径，逐种子同位点的两种写法路径哈希相同。第一位点绑定四个原子 231、233、235、242，第二位点为 578、580、582、594。根据 R1 校准的第一版策略均选 STOP，扭转坐标保留最近三帧，旧正余弦口径为六个标量，本推进器每条路径实际缓存三个双精度角。[两种位点及静态登记](../results/benchmark/forecast_cli_novel_atlas_v1/config.json) · [四次实际运行](../results/benchmark/forecast_cli_novel_atlas_v1/forecasts.json)

系统调用跟踪在每个预测子进程中捕获 839 个带路径的文件打开项，在 ATLAS 原始数据目录中只打开静态 PDB。输入使用另行导出的 64,400 字节 XTC 前缀，重编码与源坐标的最大差为 0.000401 nm。第一次导出把 10 ps 原生帧号误作了 100 ps 评测帧号，入口在生成前拒绝了时间戳；按实测原生步长抽取后才放行。独立 MDTraj 扭转角与公共入口在正确前缀上的最大误差为 2.10 × 10⁻⁷ rad。[首次失败记录](../results/benchmark/forecast_cli_novel_atlas_v1/prefix_attempt.json) · [原生与系统调用核验](../scripts/v2_audit_forecast_cli.py)

四份预测在打开原始未来前归档。按原圆周能量分数，两个位点分别为 0.20202、0.22866，同起点持久性分别为 0.20732、0.12489。两个位点来自同一个蛋白、同一个起点。完整多蛋白对照另用原风险窗和独立副本计分。[独立未来计分](../results/benchmark/forecast_cli_novel_atlas_v1/score.json) · [完整开发对照](DEPLOYED_PRISM_ATLAS_V1.md)

## 多步核和独立的记忆策略

同一条命令可将 `--model` 设为 `results/benchmark/atlas_relational_multistep_v2/seed_20261231.json`、`--policy` 设为 `results/benchmark/atlas_open_relational_projector_v2/fit.json`，并增加 `--history-policy results/benchmark/atlas_conditional_history_v1/fit.json`。记忆策略收到当前任务、固定的物理变量、静态结构及许可前缀，返回逐变量帧数。运行记录分别给出动作、编码预算和实际持久存储。[公共部署实现](../prism/v2/deployment.py) · [多步核开发比较](DEPLOYED_PRISM_ATLAS_V2.md)

在上述两个位点、两种等价地址上，用多步核与两份学习策略各生成 32 条 5 ns 路径，同位点两种地址得到完全相同的物理路径。两处均选取纯目标并保留三个角度，实际占 24 字节，按原正余弦协议计六个编码标量。初次运行遇到动作日志将编码成本误标为实际量，修正后逐值核对了四份完整路径；输入、决策和采样结果都可由归档命令重放。该项验证只使用截断前缀，用于检查部署接口。[命令、输入哈希与每个输出的核验](../results/benchmark/forecast_cli_conditional_history_v1/audit.json)

若采用严格匹配实际存储的训练版本，可将 `--history-policy` 指向 `results/benchmark/atlas_runtime_matched_history_v1/fit.json`。入口从权重文件读取所用的历史分配规则。在第一处纯扭转目标上，严格等存储只允许 H=3，实测 32 条路径与同 H 的主策略逐值一致。[严格等存储命令及输出核对](../results/benchmark/forecast_cli_conditional_history_v1/runtime_matched.audit.json)
