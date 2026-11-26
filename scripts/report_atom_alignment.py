"""Build the per-task Chinese handoff from already evaluated artifacts."""
import csv
import json
import numpy as np
from pathlib import Path

from scripts import run_atom_alignment as ex

NAMES=("全局回转半径变化","天然接触保持比例","相邻片段间距变化","全局持续失稳","指定残基对距离",
       "指定接触持续改变","跨区域接触网络持续丢失","指定结构片段持续失稳","指定区域 A 先失稳","指定结构片段恢复")
METHODS={"observable":"任务量历史树","direct":"坐标历史树","wide":"全原子 GLE","universal":"通用选择器",
         "markov":"无辅助记忆","persistence":"持续态"}
def read(p):
    return json.loads(p.read_bytes())

def number(x):
    return "—" if x is None else f"{x:.4f}"

def ci(block):
    lo,hi=block["gain_ci95"]
    return f"{number(block['gain'])} [{number(lo)}, {number(hi)}]"

def main():
    res,art=ex.RESULT,ex.ART
    full=read(res/"summary.json")["folds"]
    fit=read(art/"cohort.json")
    selection=read(art/"selection.json")
    blocks=full["unseen_protein"]
    won=sum(b["beats_all_baselines_holm_0.05"] for b in blocks.values())
    text=["# PRISM 原子级任务对齐实验", "",
          f"48 个未见蛋白域上，**{won}/10 项**在 Holm 校正后逐项显著超过全部六个注册对照。"
          f"训练使用 96 个域、{fit['train_traces']} 条轨迹和 {sum(r['n'] for r in fit['train_cases'].values()):,} 个合格查询窗口。"
          "每个预测只读取 2 ns 历史，生成 16 ns 未来。所有连续任务用 CRPS，事件用 Brier，越低越好。", "",
          "## 未见蛋白的逐任务验收", "",
          "强对照取该任务在六种注册方法中观察到的最低分。差值为对照减 PRISM，正值有利。"
          "区间为蛋白序列簇配对的点态 95% bootstrap 区间，显著性以对全部六个对照的 60 项 Holm 检验为准。", "",
          "| 未来任务 | 可评分窗口／命中 | 蛋白域 | PRISM | 最强注册对照 | 对照分数 | 差值 [95% CI] |",
          "|---|---:|---:|---:|---|---:|---:|"]
    for t,name in enumerate(NAMES):
        b=blocks[str(t)]
        m=b["strongest_baseline"]
        support=f"{b['cases']}／{b['events']}" if b["events"] is not None else str(b["cases"])
        text.append(f"| {name} | {support} | {b['proteins']} | {number(b['methods']['aligned']['score'])} | "
                    f"{METHODS[m]} | {number(b['methods'][m]['score'])} | {ci(b['comparisons'][m])} |")
    text+=["","## 泛化与消融","","下表每格是该协议的 PRISM 分数／最强注册对照分数。未见查询只评价能产生多个区域或残基对实例的任务。"
           "未见组合是预留的 β 结构恢复。每列仍使用真实独立轨迹。","",
           "| 未来任务 | 训练蛋白独立 R4 | 同蛋白 R3 留出查询 | 同蛋白 R3 留出组合 |","|---|---:|---:|---:|"]
    for t,name in enumerate(NAMES):
        cells=[]
        for fold in ("replica","unseen_query","unseen_composition"):
            b=full[fold][str(t)]
            m=b["strongest_baseline"]
            cells.append(f"{number(b['methods']['aligned']['score'])}／{number(b['methods'][m]['score'])}" if m else "—")
        text.append("| "+" | ".join([name,*cells])+" |")
    text+=["","同一未见蛋白上的消融差值以下均取“消融分数减完整模型分数”。通用选择和无记忆模型各自独立训练、按验证集选架构。"
           "后三项干预固定完整模型的权重和生成噪声。snapshot 仅使选择器看到重复的当前帧，GLE 仍接收真实的三帧选中坐标。","",
           "| 任务 | 通用选择 | 无辅助记忆 | 错误查询 | 选择器仅看当前帧 | 移除槽 0 |",
           "|---|---:|---:|---:|---:|---:|"]
    for t,name in enumerate(NAMES):
        c=blocks[str(t)]["comparisons"]
        text.append("| "+" | ".join([name,*[number(c[m]["gain"]) for m in ("universal","markov","swapped","snapshot","slot0")]])+" |")
    text+=["","## 预算和模型选择","",
           "| 模型 | 入选架构 | 首版验证分数 | 加入参考构象及辅助训练的验证分数 |","|---|---|---:|---:|"]
    for mode,v in selection.items():
        text.append(f"| {mode} | {v['chosen']} | {v['validation']['original']:.4f} | {v['validation']['rich']:.4f} |")
    costs={}
    for label,folder in (("original",art),("rich",art/"rich")):
        entries=[read(folder/f"{mode}_{seed}.json") for mode in ex.CFG["modes"] for seed in ex.CFG["seeds"]]
        costs[label]=(sum(x["updates"] for x in entries),sum(x["seconds"] for x in entries))
    eval_seconds=read(res/"evaluation.json")["seconds"]
    text+=["",f"首版累计 {costs['original'][0]:,} 次更新、{costs['original'][1]/3600:.2f} 个训练进程小时。"
           f"参考构象版累计 {costs['rich'][0]:,} 次更新、{costs['rich'][1]/3600:.2f} 个训练进程小时。"
           "两种子可并行，进程小时包括验证与 I/O。另有一次在首个验证点前中止的设计检查，以及一次静态元数据缓存故障消耗两种子各 600 次更新，两者均未产生入选权重。"
           f"主评估所有方法累计 {sum(eval_seconds.values())/60:.1f} 个进程分钟，包含评分记录开销。",
           "","## 可追溯材料","",
           "- [原子支持、槽重叠、替换频率、灵敏度和消融区间](ATOM_INTERPRETABILITY.md)",
           "- [分组、模型输入、复现命令和观察预算](ATOM_ALIGNMENT_PROTOCOL.md)",
           "- [逐任务配对、统计区间及调整后检验](../results/atom_alignment/analysis.md)",
           "- [已有片段模型和既有基线的同窗口比较](../results/atom_alignment/legacy_comparison.json)",
           "- [全原子直接神经预测对照](../results/atom_alignment/direct_nn/per_task.csv)",
           "- [四分类事件顺序和恢复首达时间](../results/atom_alignment/secondary.json)",
           "- [同映射的 GLE 自由推进与记忆诊断](../results/atom_alignment/dynamics_diagnostic.json)",
           "- [未来 16 步原始粗粒轨迹示例](../results/atom_alignment/example_rollouts.json.gz)",
           "- [逐窗口预测与分数](../results/atom_alignment/scores.csv.gz)",
           "- [开发集表示容量检查](../results/atom_alignment/capacity_probe.json)"]
    supports=read(res/"support.json")
    def both_endpoints(task):
        rows=[r for r in supports if r["task"]==task]
        both=sum(1 in np.asarray(r["role"]) and 2 in np.asarray(r["role"]) for r in rows)
        return f"{both}/{len(rows)}"
    neural={int(row["task"]):row for row in csv.DictReader((res/"direct_nn/per_task.csv").read_text().splitlines())
            if row["fold"]=="unseen_protein"}
    secondary=[r for r in read(res/"secondary.json")["comparisons"] if r.get("temperature")==None and
               r["fold"]=="unseen_protein" and r.get("methods")]
    audit=read(res/"dynamics_diagnostic.json")["folds"]["unseen_protein"]["tasks"]
    ratios=[r["full_relative_persistence"] for r in audit if r["horizon_ns"]==16]
    win_note=["","## 原子选择与动力学的瓶颈","",
        f"逐一核对两个端点，距离任务仅 {both_endpoints(4)} 个查询同时选到 A、B 两侧任一原子，接触变化任务为 {both_endpoints(5)}。"
        "这项检查按预测起点 2 ns、413 K、首个种子统计。同一蛋白换局部查询算子时 99.86% 的原子集合会变化，"
        "同一算子换目标区域时为 85.56%。对于距离任务，仅交换选择器的任务，未来 CRPS 的变化约为 0.000002。"
        "远端原子的替换测试未显示稳健增益。单看权重变化容易高估模型真正用到的信息。","",
        "举例而言，2oudA00 的 19–23 残基对距离查询（拓扑零基索引）在槽 0 选择了 PRO359 的 HD1、HA 和 HB1。"
        "同一蛋白多个问题中反复出现 ARG372 的 HH21、HH22。解释报告逐槽保存了原子名、坐标扰动方向和导数。"
        "这些数值能够解释模型对哪些局部运动敏感，尚不能把某个槽解释为可迁移的物理反应坐标。","",
        "开发集固定同一映射后，直接从压缩历史、或从 GLE 生成路径预测，四个连续任务的分差都小于 0.001。绕过 encoder，"
        "直接用同一批原子的精确距离训练探针，十项任务中五项改善、五项变差，全部落后于任务量历史。"
        "单纯增加末端读出容量难以补足目前选中的原子遗漏的几何信息。","",
        f"动力学另在预先指定的前 12 个未见蛋白上进行审计。相对保持初态粗粒坐标，16 ns GLE 条件均值的潜坐标 MAE "
        f"为其 {min(ratios):.1f}–{max(ratios):.1f} 倍（任务间范围，各任务的实际可用域数有差别）。"
        "分母是同一固定映射下的真实潜坐标变化，缓慢变化的潜坐标可放大比值。保留或清零初始辅助记忆的影响依任务而异。"
        "终点任务的预测损失并没有保证中途生成的坐标跟得上真实的粗粒动力学。","",
        "## 补充强对照与复杂事件","",
        "| 未见蛋白任务 | PRISM | 全原子直接神经预测 | 直接预测减 PRISM 的配对 95% 区间 |",
        "|---|---:|---:|---:|"]
    for t,name in enumerate(NAMES):
        r=neural[t]
        win_note.append(f"| {name} | {float(r['aligned']):.4f} | {float(r['direct']):.4f} | "
                        f"[{float(r['ci_low']):.4f}, {float(r['ci_high']):.4f}] |")
    win_note.extend(["","该直接模型使用相同训练域、物理历史和查询，可访问全部原子、原子名和静态 PDB。"
                     "区间是补充比较的点态区间。原始评分与注册的 60 项主检验分别存档。","",
                     "| 次要任务 | 窗口数 | PRISM | 任务量历史 |","|---|---:|---:|---:|"])
    for r in secondary:
        label="A 先／B 先／并列／两者均未发生，四分类 Brier" if r["task"]==8 else "恢复首达时间，1–16 ns 积分 Brier"
        win_note.append(f"| {label} | {r['rows']} | {r['methods']['aligned']['score']:.4f} | "
                        f"{r['methods']['observable']['score']:.4f} |")
    previous=[r for r in read(res/"legacy_comparison.json")["comparisons"] if r["fold"]=="unseen_protein" and
              r["starts"]=="all" and r["method"]=="context"]
    win_note+=["","项目历史报告中的片段模型也在本轮相同窗口重评。其训练使用 160 个域、1,440 条轨迹。"
               "本轮原子模型使用 96 个域、576 条轨迹。旧模型对全局任务拥有首帧几何参考。","",
               "| 同窗口任务 | 原子模型 | 既有片段模型 |","|---|---:|---:|"]
    for r in previous:
        win_note.append(f"| {NAMES[r['task']]} | {r['aligned']:.4f} | {r['legacy']:.4f} |")
    at=text.index("## 可追溯材料")
    text[at:at]=win_note+[""]
    Path("reports/ATOM_ALIGNMENT.md").write_text("\n".join(text)+"\n")

if __name__=="__main__":
    main()
