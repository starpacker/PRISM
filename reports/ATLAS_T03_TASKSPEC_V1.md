# ATLAS 侧链 χ1 首达任务的可执行定义

通用 `parse_task` 现在接受 `circular_first_passage`。任务指定弧度单位的核心中心、每个核心的半宽、初态连续观测帧数和未来驻留时长，四原子几何由原有扭转算子执行。登记文件给出 222 个开发位点的完整 DSL、源轨身份、四元组及任务指纹。同一构造函数也能从旧静态登记编译全部 30 个训练 R1 簇的 60 个位点。[解析器](../prism/v2/taskspec.py) · [位点与任务定义](../results/benchmark/atlas_t03_taskspec_v1/config.json) · [静态登记与重放程序](../scripts/v2_replay_t03_taskspec.py)

T03 的三个核心分别以 −60°、60° 和 180° 为中心，包含 45° 边界。21 帧观测历史的末两帧必须落在同一核心。未来有 50 帧，新核心连续出现两次就将第一帧记为进入时间。第 50 帧可确认第 49 帧进入。通用真实标签逐帧跟踪连续驻留，生成读出以滑窗计算累计概率。两者分别接收真实序列与生成路径。生成读出只使用许可前缀确定初态，并支持从静态拓扑和生成的 Cartesian 坐标直接计算四元组的 χ1。主指标仍是 49 个可识别提前量的平均累计 Brier，终点 Brier 为次指标。[真实标签](../prism/v2/labels.py) · [事件读出与评分](../prism/v2/benchmark_scores.py) · [环绕、边界、间隙及刚性几何测试](../tests/test_v2_circular_passage.py)

| 开发轨道 | 登记窗 | 合格窗 | 首达 | 阳性簇 / 全部簇 | VAR21 | 直接 HGB |
|---|---:|---:|---:|---:|---:|---:|
| 未见蛋白 | 1,428 | 1,347 | 422 | 49 / 51 | 0.14527 | 0.14847 |
| 同蛋白独立 R2 | 840 | 815 | 287 | 28 / 30 | 0.15919 | 0.15564 |
| 同蛋白独立 R3 | 840 | 799 | 324 | 27 / 30 | 0.16548 | 0.15466 |

重放阶段只用静态 DSL、登记的 21 帧前缀和冻结的 R1 参数。按三个原始种子重放 VAR21、圆周 Markov 和含驻留时间的模型，每个模型每颗种子 32 条路径，共 **852,768 条 50 帧角度路径**。另重算持久性、初态分层发生率和直接 HGB。六臂共 **1,741,068 个累计概率**，与基准档案逐值一致。逐窗产物保存各臂概率和每个随机模型各颗种子的路径 SHA-256。真实的旧模型生成角度坐标；Cartesian 输入适配器的覆盖来自合成四元组几何单测。[冻结预测](../results/benchmark/atlas_t03_taskspec_v1/forecasts.json.gz) · [旧预测参照](../results/benchmark/atlas_t03_rotamer_v1/forecast.json.gz)

预测封存后，独立几何程序用原生 XTC、固定 MDTraj 四元组和投影外键法，得到 **222,222 个原生角度**。通用真实标签与独立区间分类及首次驻留计算对齐所有 3,108 个完整窗，得到 2,961 个合格窗和 1,033 个事件。另有 222 个前缀不完整的尾段。35,532 个逐窗主次 Brier 的最大绝对差为 1.11×10⁻¹⁶，36 个宏分和 30 项配对簇比较及其区间的最大差为 2.78×10⁻¹⁷。四个单线程 CPU worker 重放预测用时 14.36 秒，独立参照和逐窗评分用时 4.50 秒，本轮训练用时为零。各轨独立汇总。[逐窗评分](../results/benchmark/atlas_t03_taskspec_v1/scores.json.gz) · [汇总、成本及指纹](../results/benchmark/atlas_t03_taskspec_v1/summary.json)

重放可在项目根目录用下列三个阶段依次输出到同一个新目录。配置记录了实现版本、依赖源码、旧基准、原始预测及模型文件指纹。原 T03 实验脚本按 SHA-256 `75b3de12555426e638199920fe0ab2ae3277bed440478069f287b979c9271e8b` 固定。确认轨始终封存。[独立原生审计](../scripts/v2_audit_atlas_rotamer_native.py) · [原基准实验](../reports/ATLAS_T03_ROTAMER_V1.md)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.v2_replay_t03_taskspec register --out /tmp/prism-t03-dsl-replay
python -m scripts.v2_replay_t03_taskspec forecast --out /tmp/prism-t03-dsl-replay
python -m scripts.v2_replay_t03_taskspec evaluate --out /tmp/prism-t03-dsl-replay
```
