"""Interpret frozen atom supports, paired interventions, and local slot-coordinate derivatives."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path
import tomllib

import numpy as np
import torch

from prism.atom_data import TASKS, load_traces
from prism.atom_model import AtomModel
from scripts.analyze_atom_alignment import analyze


ART = Path("artifacts/atom_alignment")
RESULT = Path("results/atom_alignment")
MANIFEST = Path("data/splits/atom_alignment.json")
CONFIG = Path("configs/atom_alignment.toml")
CONTROLS = ("swapped", "replace", "slot0")
TEMP = 413
ORIGIN = 2
PAIR_STEP = .001


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_completed(art, result, manifest):
    for path in (art / "frozen.json", result / "evaluation.json"):
        if not path.is_file():
            raise FileNotFoundError(f"Completed evaluation requires {path}")
    evaluation = json.loads((result / "evaluation.json").read_bytes())
    if evaluation["split"] != digest(manifest):
        raise ValueError("Evaluation split differs from supplied manifest")
    return json.loads((art / "frozen.json").read_bytes()), json.loads(manifest.read_bytes())


def jaccard(first, second):
    union = first | second
    return len(first & second) / len(union) if union else None


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def by_protein(values):
    within = defaultdict(list)
    for protein, value in values:
        within[protein].append(value)
    return mean(mean(v) for v in within.values())


def unpack(row):
    slots, roles, labels = [], {}, {}
    for ids, role, names in zip(row["indices"], row["role"], row["slots"], strict=True):
        valid = [(i, r) for i, r in zip(ids, role, strict=True) if i >= 0]
        atom_ids = {i for i, _ in valid}
        if len(atom_ids) != len(valid):
            raise ValueError(f"Repeated atom within a slot for {row['protein']} {row['query']}")
        slots.append(atom_ids)
        for (i, r), label in zip(valid, names, strict=True):
            if r not in (0, 1, 2) or roles.setdefault(i, r) != r or labels.setdefault(i, label) != label:
                raise ValueError(f"Inconsistent selected atom {i} for {row['protein']} {row['query']}")
    return slots, roles, labels


def support_statistics(rows):
    by_task = defaultdict(lambda: defaultdict(list))
    representations = defaultdict(dict)
    names = defaultdict(dict)
    frequencies = defaultdict(Counter)
    for row in rows:
        protein, task, query = row["protein"], int(row["task"]), row["query"]
        slots, roles, labels = unpack(row)
        atoms = set(labels)
        if (task, query) in representations[protein]:
            raise ValueError(f"Duplicate support for {protein} {query}")
        representations[protein][task, query] = (slots, atoms)
        frequencies[protein].update(atoms)
        for index, label in labels.items():
            if names[protein].setdefault(index, label) != label:
                raise ValueError(f"Inconsistent atom label for {protein} index {index}")
        group = by_task[str(task)]
        group["unique_atoms"].append((protein, len(atoms)))
        group["within_slot_pair_jaccard"].append(
            (protein, mean(jaccard(a, b) for a, b in combinations(slots, 2))))
        for number, which in enumerate(("background", "operand_A", "operand_B")):
            fraction = mean(role == number for role in roles.values()) if task >= 4 else None
            group[f"{which}_fraction"].append((protein, fraction))
        region_fraction = mean(r > 0 for r in roles.values()) if task >= 4 else None
        group["selected_operand_fraction"].append((protein, region_fraction))
        for s, ids in enumerate(slots):
            for t, other in enumerate(slots[:s]):
                group[f"slot_{t}_{s}_jaccard"].append((protein, jaccard(other, ids)))

    switches = defaultdict(list)
    task_pairs = defaultdict(list)
    for protein, queries in representations.items():
        for ((a, _), (a_slots, a_set)), ((b, _), (b_slots, b_set)) in combinations(queries.items(), 2):
            if a < 4 and b < 4:
                kind = "global_global"
            elif min(a, b) < 4:
                kind = "global_local"
            else:
                kind = "local_same_operator" if a == b else "local_different_operator"
            score = jaccard(a_set, b_set)
            aligned_slots = mean(jaccard(s, t) for s, t in zip(a_slots, b_slots, strict=True))
            entry = (protein, score, aligned_slots, a_set != b_set)
            switches[kind].append(entry)
            task_pairs[f"{min(a,b)}-{max(a,b)}"].append(entry)

    def switch_summary(entries):
        return {
            "pairs": len(entries), "proteins": len({e[0] for e in entries}),
            "union_jaccard": by_protein((e[0], e[1]) for e in entries),
            "same_slot_jaccard": by_protein((e[0], e[2]) for e in entries),
            "fraction_union_changed": by_protein((e[0], e[3]) for e in entries),
        }

    tasks = {}
    for task, measures in by_task.items():
        entries = measures["unique_atoms"]
        tasks[task] = dict(proteins=len({p for p, _ in entries}), queries=len(entries),
                           **{k: by_protein(v) for k, v in measures.items()})
    atom_frequency = {}
    for p, counts in frequencies.items():
        denominator = len(representations[p])
        atom_frequency[p] = [dict(index=i, label=names[p][i], queries=n, query_fraction=n/denominator)
                             for i, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
    return dict(tasks=tasks, switches={k: switch_summary(v) for k, v in switches.items()},
                operator_pairs={k: switch_summary(v) for k, v in task_pairs.items()},
                selected_atom_frequencies=atom_frequency, proteins=len(representations), rows=len(rows))


def differential(model, inputs, fixed, labels, **metadata):
    """Two-component Jacobian of each slot at the final observed frame, with IDs clamped."""
    xyz = inputs[0].detach().clone().requires_grad_(True)
    other = inputs[1:]

    def code(value):
        return model(value, *other, intervention=fixed, horizon=1, draws=1, **metadata)[2][0]

    latent = code(xyz)
    positions = xyz.detach()[0, -1]
    support = sorted(set(fixed[fixed >= 0].tolist()))
    output = []
    for slot, selected in enumerate(fixed[0].tolist()):
        ids = [i for i in selected if i >= 0]
        components = latent[2*slot:2*slot+2]
        gradients = torch.stack([
            torch.autograd.grad(c, xyz, retain_graph=True)[0][0, -1] for c in components])
        norm = gradients.square().sum(dim=(0, 2)).sqrt()
        atom = max(support, key=lambda i: float(norm[i])) if support else None
        best = None
        for i, j in combinations(ids, 2):
            vector = positions[j] - positions[i]
            length = float(vector.norm())
            if length == 0:
                continue
            direction = vector / length
            derivative = ((gradients[:, j] - gradients[:, i]) * direction).sum(-1) / 2
            magnitude = float(derivative.norm())
            if best is None or magnitude > best["norm"]:
                best = dict(indices=[i, j], labels=[labels[i], labels[j]], separation_nm=length,
                            axis=direction.tolist(), derivative=derivative.tolist(), norm=magnitude)
        if best is not None:
            i, j = best["indices"]
            step = torch.zeros_like(xyz)
            movement = positions.new_tensor(best["axis"]) * PAIR_STEP / 2
            step[0, -1, i], step[0, -1, j] = -movement, movement
            with torch.no_grad():
                delta = (code(xyz + step) - code(xyz - step)) / (2*PAIR_STEP)
            best["finite_difference"] = delta[2*slot:2*slot+2].tolist()
        output.append(dict(slot=slot, atom_indices=ids, atom_labels=[labels[i] for i in ids],
                           code=components.detach().tolist(), top_atom=(None if atom is None else
                           dict(index=atom, label=labels[atom], jacobian_norm=float(norm[atom]),
                                in_own_slot=atom in ids)), top_within_slot_pair=best))
    return output


def chosen_model(art, lock, seed):
    selection = art / "selection.json"
    if digest(selection) != lock.get("selection.json"):
        raise ValueError("Architecture selection differs from frozen digest")
    family = json.loads(selection.read_text())["aligned"]["chosen"]
    if family == "rich":
        from prism.atom_rich import AtomRichModel
        model = AtomRichModel()
        folder = art / "rich"
    elif family == "original":
        model = AtomModel()
        folder = art
    else:
        raise ValueError(f"Unknown aligned architecture {family}")
    checkpoint = folder / f"aligned_{seed}.pt"
    sha = digest(checkpoint)
    if sha != lock.get(str(checkpoint.relative_to(art))):
        raise ValueError("Aligned checkpoint differs from frozen digest")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    return model.eval(), family, sha


def change_counts(fixed, changed):
    before = fixed[0].tolist()
    after = changed[0].tolist()
    counts = [len({a for a in x if a >= 0} - {a for a in y if a >= 0})
              for x, y in zip(before, after, strict=True)]
    return sum(n > 0 for n in counts), sum(counts)


def replacement_frequency(registry, cfg, model, support_rows):
    """Replay the evaluated distal intervention on each saved support and observed origin."""
    from scripts.run_atom_alignment import batch

    root = tomllib.loads(Path("configs/local.toml").read_text())["paths"]["mdcath"]
    by_id = {r["system"]: r for r in registry["folds"]["unseen_protein"]}
    by_protein_rows = defaultdict(list)
    for r in support_rows:
        by_protein_rows[r["protein"]].append(r)
    tasks = defaultdict(Counter)
    for p, rows in by_protein_rows.items():
        tr = next(load_traces(root, [by_id[p]], [TEMP], [cfg["test_replica"]], frames=ORIGIN+1))
        queries = {q.key: q for q in tr.queries}
        for row in rows:
            q = queries[row["query"]]
            xyz, elem, _, role, *_ = batch([(tr, q, ORIGIN, 0.)], "cpu")
            fixed = torch.tensor(row["indices"], dtype=torch.int64)[None]
            with torch.no_grad():
                changed = model._replace_distal(xyz, elem, role, fixed)
            n_slots, atoms = change_counts(fixed, changed)
            totals = tasks[str(q.task)]
            totals.update(queries=1, slots=fixed.shape[1], slots_changed=n_slots,
                          queries_changed=int(n_slots > 0), atoms_replaced=atoms)
    return {task: dict(totals, fraction_queries_changed=totals["queries_changed"]/totals["queries"],
                       fraction_slots_changed=totals["slots_changed"]/totals["slots"])
            for task, totals in tasks.items()}


def representative(registry, cfg, net, family, checkpoint_sha, support_rows):
    from scripts.run_atom_alignment import args_for_intervention, batch

    row = registry["folds"]["unseen_protein"][0]
    root = tomllib.loads(Path("configs/local.toml").read_text())["paths"]["mdcath"]
    rep = cfg["test_replica"]
    tr = next(load_traces(root, [row], [TEMP], [rep], frames=ORIGIN+1))
    seed = cfg["seeds"][0]
    documented = {r["query"]: r for r in support_rows if r["protein"] == tr.protein}
    records = {}
    for task in range(len(TASKS)):
        choices = sorted((q for q in tr.queries if q.task == task and not q.heldout
                          and not q.composition_holdout), key=lambda q: q.key)
        if not choices:
            records[str(task)] = {"status": "no seen query defined by static topology"}
            continue
        q = choices[0]
        rows = [(tr, q, ORIGIN, 0.)]
        inputs = batch(rows, "cpu")
        metadata = {}
        if family == "rich":
            from scripts.refine_atom_alignment import extras, static_metadata
            static_metadata(rows)
            metadata = extras(rows, "cpu")
        with torch.no_grad():
            _, fresh, _ = net(*inputs, horizon=1, **metadata)
        audit = documented.get(q.key)
        fixed = torch.tensor(audit["indices"])[None] if audit else fresh
        if audit:
            slots, roles, labels = unpack(audit)
            if any(tr.atom_labels[i] != name or int(q.mask[i]) != roles[i] for i, name in labels.items()):
                raise ValueError(f"Saved support/topology mismatch for {tr.protein} {q.key}")
        deviations = {}
        for method in CONTROLS:
            with torch.no_grad():
                _, changed, _ = net(*inputs, horizon=1, **metadata, **args_for_intervention(method, rows, inputs, "cpu"))
            edits = []
            for before, after in zip(fresh[0].tolist(), changed[0].tolist(), strict=True):
                original, final = {i for i in before if i >= 0}, {i for i in after if i >= 0}
                edits.append({"removed": [tr.atom_labels[i] for i in sorted(original-final)],
                              "added": [tr.atom_labels[i] for i in sorted(final-original)]})
            deviations[method] = edits
        records[str(task)] = {
            "status": "evaluated", "query": q.key,
            "support_source": "saved evaluation" if audit else "router on observed history",
            "cpu_matches_saved_ids": bool(torch.equal(fresh, fixed)) if audit else None,
            "routing_changes_from_cpu_aligned": deviations,
            "slots": differential(net, inputs, fixed, tr.atom_labels, **metadata),
        }
    return dict(protein=tr.protein, manifest_position=0, seed=seed, family=family, checkpoint_sha256=checkpoint_sha,
                replica=rep, temperature_K=TEMP, origin_ns=ORIGIN, physical_history_ns=[0, 1, 2],
                pair_step_nm=PAIR_STEP, tasks=records)


def fmt(value):
    return "—" if value is None else f"{value:.4g}"


def report(data):
    stats, rep = data["supports"], data["representative"]
    lines = [
        "# Interpreting the frozen atom projection", "",
        f"The support audit covers {stats['rows']} scorable queries across {stats['proteins']} "
        f"unseen proteins at {TEMP} K and origin {ORIGIN} ns using the {rep['family']} architecture and training seed {rep['seed']}. "
        "Within each task or switch category, queries or query pairs are averaged within each protein "
        "before averaging proteins. The statistics describe this checkpoint, temperature, and origin. "
        + ("The selected rich universal comparator uses a task-independent atom selector and a "
           "query-role-aware encoder." if data["universal_family"] == "rich" else
           "The selected original universal comparator uses a task-independent selector and encoder."), "",
        "| Task | Proteins | Queries | Distinct atoms across slots | Mean interslot Jaccard | Operand A | Operand B | Background |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, name in enumerate(TASKS):
        v = stats["tasks"].get(str(i), {})
        vals = [name] + [fmt(v.get(k)) for k in ("proteins", "queries", "unique_atoms",
                                                 "within_slot_pair_jaccard", "operand_A_fraction",
                                                 "operand_B_fraction", "background_fraction")]
        lines.append("| " + " | ".join(vals) + " |")
    lines.extend(["", "Jaccard is intersection size divided by union size. The operand fraction counts "
                  "distinct selected atoms in either local query region. Regional interpretation depends on "
                  "operand size and topology. The global tasks label the full protein as the operand.", "",
                  "## Support changes on the same protein and observed history", "",
                  "| Query switch | Proteins | Pairs | Union Jaccard | Matched-slot Jaccard | Fraction with changed union |",
                  "|---|---:|---:|---:|---:|"])
    for kind, values in stats["switches"].items():
        vals = [kind.replace("_", " ")] + [fmt(values[k]) for k in
               ("proteins", "pairs", "union_jaccard", "same_slot_jaccard", "fraction_union_changed")]
        lines.append("| " + " | ".join(vals) + " |")
    lines.extend(["", "## Paired forecast changes on unseen proteins", "",
                  "Each entry gives the intervention score minus the aligned score and its pointwise "
                  "95% cluster-bootstrap interval. Positive values indicate a higher score after the "
                  "intervention. Swap changes the router prompt and operand mask. Distal replacement "
                  "changes a qualifying background atom per slot where a matched atom exists. "
                  "Slot removal empties slot 0. These descriptive changes include queries for which "
                  "an intervention kept the same atom identities.", "",
                  "| Task | Swap | Distal replacement | Slot 0 removal |", "|---|---|---|---|"])
    for i, name in enumerate(TASKS):
        vals = [name]
        for method in CONTROLS:
            comp = data["contrasts"][str(i)].get(method, {})
            interval = comp.get("gain_ci95")
            vals.append(fmt(comp.get("gain")) + (
                f" [{fmt(interval[0])}, {fmt(interval[1])}]" if interval else ""))
        lines.append("| " + " | ".join(vals) + " |")

    lines.extend(["", "The following counts replay the element- and role-matched distal replacement "
                  "on the saved support identities and observed coordinates for the 413 K audit. "
                  "Each query contributes once to the query denominator and once per slot to the slot denominator.", "",
                  "| Task | Changed / audited queries | Changed / audited slots | Fraction of queries changed |",
                  "|---|---:|---:|---:|"])
    for task, counts in sorted(data["replacement_frequency"].items()):
        lines.append(f"| {TASKS[int(task)]} | {counts['queries_changed']} / {counts['queries']} | "
                     f"{counts['slots_changed']} / {counts['slots']} | {fmt(counts['fraction_queries_changed'])} |")
    lines.extend(["", f"## Initial-coordinate sensitivity for {rep['protein']}", "",
                  f"The representative is entry 0 of the frozen unseen-protein manifest, replica "
                  f"{rep['replica']}, {TEMP} K. The first lexicographic training-eligible query identity "
                  "for each task was chosen from the static topology. Evaluation eligibility and scores "
                  "did not enter this choice. The only observed coordinates were frames 0, 1 and 2 ns. "
                  "The model holds all selected atom identities fixed at the evaluation support where "
                  "available and at the reconstructed CPU support otherwise.", "",
                  "Each row gives the pair within a slot with the largest local change in its two "
                  "latent coordinates per nm of pair extension. The two atoms move equally in opposite "
                  "directions along their connecting line at 2 ns. The vector in parentheses gives "
                  "the two signed partial derivatives. Other pair distances involving these atoms can "
                  "also change. The named pairs describe the model’s local sensitivity. Establishing "
                  "a physical pathway would require independent perturbation evidence.", ""])
    counts = stats["selected_atom_frequencies"].get(rep["protein"], [])
    if counts:
        frequent = ", ".join(f"{c['label']} ({c['query_fraction']:.0%})" for c in counts[:5])
        lines.extend([f"The most frequently selected atoms for this protein, by fraction of audited "
                      f"queries selecting each atom in any slot, were {frequent}.", ""])
    lines.extend(["| Static query | Slot | Atom pair | Derivative per nm | Norm per nm |",
                  "|---|---:|---|---|---:|"])
    for t, item in rep["tasks"].items():
        if item["status"] != "evaluated":
            lines.append(f"| {TASKS[int(t)]} | — | {item['status']} | — | — |")
            continue
        for slot in item["slots"]:
            p = slot["top_within_slot_pair"]
            names = " / ".join(p["labels"]) if p else "—"
            deriv = ", ".join(map(fmt, p["derivative"])) if p else "—"
            lines.append(f"| {item['query']} | {slot['slot']} | {names} | ({deriv}) | "
                         f"{fmt(p['norm']) if p else '—'} |")
    lines.extend(["", "The machine-readable audit includes all selected atom frequencies by protein, "
                  "operator-pair and slot-pair overlaps, the clamped coordinates for every representative "
                  "slot, central finite differences with a 0.001 nm step, and individual atom sensitivity "
                  "norms for the most responsive atom in the union of selected supports. "
                  "[Interpretability data](../results/atom_alignment/interpretability.json)."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/ATOM_INTERPRETABILITY.md"))
    args = parser.parse_args()
    lock, registry = read_completed(ART, RESULT, MANIFEST)
    if registry["config_sha"] != digest(CONFIG):
        raise ValueError("Experiment configuration differs from frozen digest")
    raw = json.loads((RESULT / "support.json").read_bytes())
    score_file = RESULT / "scores.csv.gz"
    summary_path = RESULT / "summary.json"
    summary = json.loads(summary_path.read_bytes()) if summary_path.is_file() else analyze(score_file)
    if summary["input"]["sha256"] != digest(score_file):
        raise ValueError("Paired summary differs from current scores")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    contrasts = {t: {m: block["comparisons"][m] for m in CONTROLS if m in block["comparisons"]}
                 for t, block in summary["folds"]["unseen_protein"].items()}
    cfg = tomllib.loads(CONFIG.read_text())
    model, family, checkpoint_sha = chosen_model(ART, lock, cfg["seeds"][0])
    universal_family = json.loads((ART / "selection.json").read_bytes())["universal"]["chosen"]
    data = {"supports": support_statistics(raw), "contrasts": contrasts, "universal_family": universal_family,
            "replacement_frequency": replacement_frequency(registry, cfg, model, raw),
            "representative": representative(registry, cfg, model, family, checkpoint_sha, raw),
            "sha256": {p.name: digest(p) for p in (MANIFEST, RESULT / "evaluation.json", RESULT / "support.json")},
            "scores_sha256": summary["input"]["sha256"]}
    (RESULT / "interpretability.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report(data))


if __name__ == "__main__":
    main()
