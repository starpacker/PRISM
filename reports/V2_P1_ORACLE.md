# P1 报告：合成系统与穷举 oracle（设计 v2.0 §10）

- 运行代码：HEAD `6827e1aa`，工作区 dirty（v2 全部为未提交文件）。
  当前源码 sha256 = `50ec44367e20…`（含 §5 的 CI 符号修复、§3 的 gain CI 与 §6 的旋转测试）。
- 结果文件：`results/v2/p1/oracle_seed20261127.json`，`result_hash=d2740390…edc408`。
- 配置：`n_traj=48`、`n_steps=260`、`L=8`、`H∈{1,2,4,8}`、`search_windows=400`、`seed=20261127`。
- 划分：轨迹级三段切分（train 36 / val 6 / test 6），选择只用 val，test 只打分一次。
- 共评估 1008 个 subset×H 配置，6 个系统、9 个任务。

## 1. 目的与判定标准

设计 §9.2 对 P1 预注册的门槛是：

1. 穷举 oracle 相对最优的 normalized regret ≤ 10%（用可改进区间 `persistence − oracle` 归一化）；
2. 覆盖线性可观测、隐藏慢变量、任务特异快变量、XOR 协同、不可观测噪声、预算不足六类机制；
3. 在训练固定 mapping dynamics 前先完成 Pareto 对照。

本报告只回答这三条，不涉及任何真实轨迹。

## 2. 六个系统各自的受控机制

| 系统 | 机制 | 目标 | 是否可观测 |
|---|---|---|---|
| `ou_modes` | 独立 OU 模态，`max_dim=2` | 4 个任务：慢模态、组合、差分、乘积 | 部分（每个任务需要不同子集） |
| `hidden_slow` | 一个慢隐变量驱动 3 个噪声观测 | 慢隐变量本身 | **否**（负对照） |
| `oscillator` | 位置可见、速度隐藏 | 慢位置 | 间接（需推断速度） |
| `xor_gate` | 目标 = 两坐标乘积（符号） | 符号乘积 | 仅通过非线性组合 |
| `unobservable` | 目标由独立驱动产生 | 独立驱动 | **否**（负对照） |
| `budget_three` | 需要 3 个模态，预算只允许 2 | 三模态之和 | 是，但预算不足 |

## 3. 主结果

CRPS 越低越好；`gain = persistence − oracle`，正值表示优于 persistence。
`test CI` 是 oracle CRPS 的轨迹级 bootstrap 区间；`gain CI` 是同一批窗口上
persistence 与 oracle 的**配对** bootstrap 区间——显著性判断只看后者。

| 系统 / 任务 | oracle 配置 | val | test | test 95% CI | persistence | gain | gain 95% 配对 CI |
|---|---|---|---|---|---|---|---|
| ou_modes / slow | `x3\|H=8` | 0.5658 | 0.5572 | [0.535, 0.580] | 1.1027 | **+0.5455** | [+0.525, +0.567] |
| ou_modes / combo | `x0+sum01\|H=2` | 0.5962 | 0.5871 | [0.572, 0.602] | 0.9802 | **+0.3931** | [+0.372, +0.414] |
| ou_modes / middle_diff | `x1+diff12\|H=2` | 0.7401 | 0.7102 | [0.679, 0.742] | 1.3358 | **+0.6257** | [+0.596, +0.659] |
| ou_modes / product01 | `sum01+tanh01\|H=4` | 0.3738 | 0.3917 | [0.359, 0.428] | 0.6392 | **+0.2475** | [+0.208, +0.285] |
| xor_gate / signed_product | `prod+tanhprod+sum\|H=2` | 0.3361 | 0.3372 | [0.323, 0.351] | 0.5501 | **+0.2128** | [+0.204, +0.222] |
| budget_three / sum_of_three | `x0+x1\|H=2` | 0.9149 | 0.9135 | [0.858, 0.965] | 1.6977 | **+0.7842** | [+0.724, +0.835] |
| oscillator / slow_position | `x0\|H=8` | 0.0037 | 0.0037 | [0.004, 0.004] | 0.0283 | **+0.0246** | [+0.014, +0.039] |
| hidden_slow / latent | `x1+mean\|H=8` | 0.1998 | 0.2342 | [0.185, 0.288] | 0.1692 | **−0.0650** | [−0.121, −0.015] |
| unobservable / independent_driver | `x1\|H=1` | 0.6272 | 0.5209 | [0.437, 0.615] | 0.3278 | **−0.1931** | [−0.281, −0.119] |

七个可预测任务的 gain 配对 CI 全部严格位于 0 以上；两个负对照的 CI 全部严格位于 0 以下，
即"显著优于 persistence"与"显著劣于 persistence"都不是噪声。仅在 6 条测试轨迹上
做轨迹级重采样，区间宽度反映的是轨迹间差异，不是窗口数。

### 3.1 regret 门槛

四类搜索基线（greedy / beam4 / sequential / fixed_hand）相对穷举 oracle 的 normalized regret：

- `ou_modes` 四个任务：greedy/beam/sequential 均 ≤ 0.0004；`fixed_hand` 在 product01 上 0.131、middle_diff 0.005、slow 0.002、combo 0.000。
- `xor_gate`：greedy/beam/sequential 0.000，`fixed_hand` 0.243。
- `budget_three`：全部 0.000（预算只有 24 个配置，搜索空间太小）。
- `oscillator`：全部 0.000。

即 **7 个可预测任务、28 个 strategy×task 组合里，只有 2 个超过 10% 门槛，且都来自
`fixed_hand`**：`xor_gate` 0.243、`product01` 0.131——这正是设计用来暴露"固定手选映射不够"
的系统与任务。greedy / beam4 / sequential 在全部 7 个任务上 regret 均为 0
（`budget_three` 只有 24 个配置、`oscillator` 候选极少，搜索空间太小，这两处 0 不可外推）。
greedy 在所有任务上都没有输给穷举，说明在当前小候选空间里，逐步贪心已经足够；
这一点要在 P3 放到更大候选空间后重测，不能外推。

## 4. 两个负对照为什么"输给 persistence"：机制诊断

这不是实现 bug，而是 hypothesis class 的真实失败方式，值得记录：

- **`unobservable`**：目标与观测在生成上独立。正确预测应是目标自身的无条件分布，
  CRPS 下界约为 `0.234·σ(Y)`。但模型把观测的平稳协方差反推成预测方差，
  而观测是目标之外的噪声过程，于是预测均值随观测漂移、方差又被压缩到观测尺度，
  整体比"直接用 y_start"更差。**问题出在把不可观测变量错误地当作可由历史外推的量**。
- **`hidden_slow`**：三个观测是同一个慢隐变量的噪声版本。模型在观测空间拟合 VAR，
  衰减了慢成分（errors-in-variables），再用它外推 8 步；预测均值的漂移超过了
  隐变量在一个窗口内的真实变化。persistence 之所以更强，是因为该目标在 8 步内几乎不动。
  **问题出在观测噪声没有被建模为测量误差，而被当作动力学本身**。

正确结论：在这两个机制上，"任意可允许 mapping + 线性高斯 rollout"都不可预测，
任务应当在 P2 被标为超出当前 hypothesis class，而不是靠调超参去硬赢 persistence。

## 5. 任务条件化（H1）结果：弱支持

`ou_modes` 四个任务在同预算（`max_dim=2`）、同观测、同划分下比较：

- 逐任务最优 mapping 是 **4 个互不相同的配置**（设计预期成立）；
- 用"跨任务平均 val CRPS"选出的单一共享 mapping 为 `x0+sum01|H=2`；
- 共享 mapping 相对逐任务最优的代价（`gain = shared − per_task`，正值表示逐任务更好）：

| 任务 | per-task | shared | gain | 95% paired CI |
|---|---|---|---|---|
| combo | 0.5919 | 0.5919 | +0.0000 | [0.000, 0.000] |
| middle_diff | 0.7122 | 0.7159 | +0.0037 | [−0.000, +0.007] |
| product01 | 0.3919 | 0.4250 | **+0.0330** | **[+0.014, +0.051]** |
| slow | 0.5583 | 0.5594 | +0.0010 | [+0.000, +0.002] |
| 宏平均 | — | — | +0.0094 | — |

结论必须谨慎：四个任务确实需要不同的 mapping，但**共享 mapping 只在 product01 上
付出统计可分辨的代价**（0.033 CRPS，约为该任务可改进区间的 5%）。其余三个任务的
CI 紧贴零。因此 P1 对"任务条件化必要"只提供**弱支持**：机制存在，量级不大。
本次共享映射对照覆盖 1 个多任务族。后续的 [P1 等预算任务切换复验](V2_P1_TASK_SWITCH.md) 覆盖三个机制族，逐族比较匹配与错配映射，并单独报告结果。

> 发现并修复的实现缺陷：`run_family` 的 paired CI 原本把
> `per_task − shared` 交给 bootstrap，而 `gain_per_task` 是 `shared − per_task`，
> 导致所有 family CI 符号翻转（例如 +0.033 的增益配 CI [−0.051, −0.014]）。
> 已修正为同向，并新增回归测试 `test_family_gain_and_ci_use_the_same_sign`。
> 修正前记录的 family CI 一律作废。

> 另一处自查：初版报告用 `test_crps_ci` 论证"显著优于 persistence"，但那个区间
> 是 oracle CRPS 自身的区间，两者不是同一个量。现已在 `run_system` 中计算真正的
> 配对 gain CI（per-window persistence CRPS = `|y_start − Y|` 对 horizon 取均值，
> 与 oracle per-window CRPS 在同一批窗口上配对），新增回归测试
> `test_oracle_gain_ci_is_a_paired_test_against_persistence`，并重跑得到
> `result_hash=94f484ae…`。表中 `gain 95% 配对 CI` 列即修正后的量。

## 6. 随机坐标旋转：防止模型学"固定索引"（§10 P1 要求）

设计 §10 要求"用随机坐标嵌入及旋转测试，防止 model 学固定索引"。做法：
对每个系统用随机正交阵 $Q$ 变换可观测量 $X \to XQ$，**候选库、任务、预算、
划分全部不变**，只换基。变换后原本恰是某一坐标的目标变成稠密混合
（例如 `slow` 不再等于任何一列），因此"靠索引对齐"的捷径会立刻失效。

| 系统 / 任务 | canonical 最优 | 旋转后最优 | CRPS 膨胀 | 旋转后仍胜 persistence |
|---|---|---|---|---|
| ou_modes / slow | `x3\|H=8` | `tanh01\|H=4` | ×1.002 | 是 |
| ou_modes / combo | `x0+sum01\|H=2` | `x0+x3\|H=2` | ×1.023 | 是 |
| ou_modes / middle_diff | `x1+diff12\|H=2` | `x2+sum01\|H=2` | ×1.006 | 是 |
| ou_modes / product01 | `sum01+tanh01\|H=4` | `x2+tanh01\|H=4` | ×1.082 | 是 |
| xor_gate / signed_product | `prod+tanhprod+sum\|H=2` | `prod+tanhprod+diff\|H=2` | ×1.012 | 是 |
| budget_three / sum_of_three | `x0+x1\|H=2` | `x1+x2\|H=2` | ×1.005 | 是 |
| oscillator / slow_position | `x0\|H=8` | `sum+diff\|H=8` | ×1.001 | 是 |
| hidden_slow / latent | `x1+mean\|H=8` | `x0+mean+diff02\|H=8` | ×1.001 | 否（负对照） |
| unobservable / independent_driver | `x1\|H=1` | `prod+sum\|H=1` | ×1.000 | 否（负对照） |

结论：最优映射在旋转基下**完全换了一组坐标**（`x3`→`tanh01`、`x0+x1`→`x1+x2`），
但 CRPS 几乎不变（7 个可预测任务 ×1.001–×1.082）。这说明分数来自数据中的动态信息，
而不是"第 3 列就是慢变量"这种索引先验。

需要诚实说明的是：膨胀之所以小，是因为旋转后的 OU 过程仍是 4 维线性系统，
选择 2 个旋转坐标、8 步滞后（16 个预测子）足以重构原来 4 维的隐状态
（可观测性由滞后补足），所以线性 oracle 的信息并没有真正丢失。
**这不是"旋转无影响"的证据，而是"线性 oracle 在任意基下都能恢复信息"的证据**；
对非线性或高维情况不能外推，P3 的 proposer 必须在同样协议下重做。
`product01` 膨胀最大（×1.082，H=4），与它是唯一需要非线性读出的任务一致。

## 7. 探针：维度 vs 历史各自贡献多少

- **单坐标探针**（把 oracle 的 mapping 换成最好的单个候选坐标，H 不变）：
  - `xor_gate` +0.0062、`ou_modes/combo` +0.0416、`budget_three` +0.0135，
    说明组合多个坐标确有增益；
  - `xor_gate` 的单坐标最优恰好是 `tanhprod`（本身已含乘积），所以"单坐标"并不便宜。
- **H=1 探针**（保留 oracle 的 mapping，只把历史长度压到 1）：
  - `oscillator` +0.0173（4.7× oracle 的 CRPS）——速度必须从历史推断；
  - `hidden_slow` +0.1448——但两臂都输给 persistence，不作为正面证据；
  - 其余任务 ≤ 0.0006，说明在这些 OU 模态上，一步历史已足够，H 的收益主要来自
    product01 这类需要更长记忆的任务（oracle 选 H=4）。

这条对 P4 的 H 搜索有直接含义：**H 的价值是任务特异的，不能全局固定**；
但在多数一阶 OU 任务上，H>1 几乎没有增益，因此 P4 的前沿很可能由少数任务驱动。

## 8. 成本与可复现性

- 单次 P1 全量运行约 3 分钟（单进程，未用 GPU）；1008 个配置 × 400 个搜索窗口。
- 所有随机性来自 `seed=20261127`；`dataset()` 对同一 seed 逐位可复现（有测试覆盖）。
- 结果 JSON 记录 `code_commit`、`dirty`、`dirty_paths`、`source_hash`，
  因为 v2 代码尚未提交，仅记录 HEAD 不足以复现。
- 63 个 v2 单元测试覆盖 grammar/DSL/label/合成/oracle/inventory
  （`pytest tests/test_v2_*.py` = 63 passed；仓库全部测试另计）。

## 9. 对 P2 的直接约束

1. 真实数据上的首要对照仍是 persistence 与 target-only，且必须先做负对照
   （不可预测的 observable 对）以证明评测不会"凭空产生增益"。
2. `hidden_slow` 的失败说明**测量误差必须进入模型**，否则慢变量会被系统性低估。
   P2 的共享动力学需要显式的观测噪声项，而不是纯确定性线性 rollout。
3. 任务条件化在 P2 只能作为"待验证假设"，不能作为已确认机制引用。
4. 下一步：P0 审计产出真实的数据/任务覆盖，再按 P2 实现固定 grammar 与共享动力学，
   在少量 ATLAS 系统上先打 persistence 基线。
