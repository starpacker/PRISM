"""Check how much reliable candidate ordering the frozen Q3 menu contains."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from scripts import v3_q3_subgroup_proposer as run


STATIC = ("boundary", "hub", "swap")
OUTPUT = run.DEST/"rank_transfer.json"


def summarize_queries(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(*row["identity"], row["task"])].append(row)
    queries = {}
    for key, seeds in groups.items():
        if len(seeds) != 3 or len({s["seed"] for s in seeds}) != 3:
            raise ValueError("candidate oracle must use all three paired seeds")
        queries[key] = dict(cluster=seeds[0]["cluster"], risks=np.mean([r["candidate"] for r in seeds], 0),
                          references={p: float(np.mean([r["risks"][p] for r in seeds])) for p in run.POLICIES})
    return queries


def oracle(cfg, queries):
    results = {}
    for track in cfg["tracks"]:
        rows = [row for k, row in queries.items() if k[0] == track]
        controls = ("attention", "finite_search", "shared_boundary", "fixed_boundary")
        values = run.q3.support.equal_clusters((r["cluster"], [min(r["risks"]), *[r["references"][p] for p in controls]]) for r in rows)
        rng = np.random.default_rng(cfg["seed"])
        pick = rng.integers(len(values), size=(cfg["bootstrap_draws"], len(values)))
        means = values.mean(0)
        differences = values[:, :1]-values[:, 1:]
        ci = np.quantile(differences[pick].mean(1), [.025, .975], axis=0)
        results[track] = dict(queries=len(rows), oracle_risk=float(means[0]),
            gap={a: dict(delta=float(differences[:, j].mean()), ci95=ci[:, j].tolist(),
                       relative_gain=float(1-means[0]/means[j+1])) for j, a in enumerate(controls)},
            winners=dict(Counter(run.ROLES[int(np.argmin(r["risks"]))] for r in rows)))
    return results


def replica(queries, prefix):
    left = {key[1:2]+key[3:]: row for key, row in queries.items() if key[0] == "validation_replica"}
    right = {key[1:2]+key[3:]: row for key, row in queries.items() if key[0] == "validation_replica_3"}
    if set(left) != set(right) or len(left) != 60:
        raise ValueError("R2 and R3 do not have the same original protein and query pairs")
    positions = [run.ROLES.index(k) for k in STATIC]
    metrics = []
    signs = {f"{l}-{r}": [] for l, r in combinations(STATIC, 2)}
    for system, task in sorted(left):
        k = system, task
        a, b = left[k]["risks"], right[k]["risks"]
        if prefix[system, 2, task]["residues"].keys() != prefix[system, 3, task]["residues"].keys():
            raise ValueError("replica candidate menu changed")
        if any(prefix[system, 2, task]["residues"][role] != prefix[system, 3, task]["residues"][role] for role in STATIC):
            raise ValueError("static subgroup addresses changed across replicas")
        pa, pb = a[positions], b[positions]
        cor = float(np.corrcoef(rankdata(pa), rankdata(pb))[0, 1]) if len(set(pa)) > 1 and len(set(pb)) > 1 else None
        metrics.append(dict(system=system, task=task, static_rank_correlation=cor,
            same_static_winner=bool(pa.argmin() == pb.argmin()), same_role_winner=bool(a.argmin() == b.argmin()),
            same_toggling_binding=prefix[system, 2, task]["residues"]["toggling"] == prefix[system, 3, task]["residues"]["toggling"],
            same_collective_binding=prefix[system, 2, task]["residues"]["collective"] == prefix[system, 3, task]["residues"]["collective"]))
        for l, r in combinations(STATIC, 2):
            ia, ib = run.ROLES.index(l), run.ROLES.index(r)
            signs[f"{l}-{r}"].append((float(a[ia]-a[ib]), float(b[ia]-b[ib])))
    return dict(queries=metrics, static_rho=float(np.mean([r["static_rank_correlation"] for r in metrics if r["static_rank_correlation"] is not None])),
        matches={key: sum(r[key] for r in metrics) for key in metrics[0] if key.startswith("same_")},
        pair_signs={key: dict(n=len(values), agree=sum(bool(np.sign(a) == np.sign(b)) for a, b in values),
            correlation=float(np.corrcoef(np.asarray(values).T)[0, 1])) for key, values in signs.items()})


def audit():
    cfg = run.config()
    run.q3.committed(run.RAW, run.SUMMARY)
    queries = summarize_queries(run.READZ(run.RAW))
    if len(queries) != 222:
        raise ValueError("post-scoring diagnostic received different queries")
    prefix = {(r["identity"][1], r["identity"][2], name): q for r in run.READZ(run.DEV_PREFIX)["rows"] for name, q in r["queries"].items()}
    run.WRITE(OUTPUT, dict(scores=run.DIGEST(run.RAW), prefix=run.DIGEST(run.DEV_PREFIX),
        scope="Retrospective labels describe realized opportunity and replica agreement only. No model uses this output.",
        oracle=oracle(cfg, queries), replica=replica(queries, prefix)))


if __name__ == "__main__":
    audit()
