"""Build the per-task Chinese handoff from already evaluated artifacts."""
import json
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
    Path("reports/ATOM_ALIGNMENT.md").write_text("\n".join(text)+"\n")

if __name__=="__main__":
    main()
