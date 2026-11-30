"""H4c sealed-test confirmation (confirm_spec_v1.json). One-shot.

Collects split=test with the frozen spec_v1 rules and the unchanged read_one, writes a
separate blob, then evaluates the frozen predictions P1-P5 with the unchanged analysis
functions. Refuses to run if the output already exists (no second look).
"""

import gzip
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

import scripts.v4_h4_reorganization as h4
import scripts.v4_h4_composition as comp
import scripts.v4_h4_attribution_degree as deg

DEST = Path("results/v4/h4_reorganization")
CSPEC = DEST / "confirm_spec_v1.json"
RAW = DEST / "signatures_test_v1.json.gz"
OUT = DEST / "confirm_result_v1.json"


def main():
    if OUT.exists() or RAW.exists():
        raise SystemExit("confirmation already run; refusing a second look")
    cspec = json.loads(CSPEC.read_bytes())
    s = h4.spec()
    t = perf_counter()
    rows, cpu = h4.collect("test", 300, 64)
    wall = perf_counter() - t
    RAW.write_bytes(gzip.compress(json.dumps({"splits": {"test": rows}}).encode()))
    doms = rows

    # P1 / P4: frozen summarize on the primary pair
    prim = h4.summarize(doms, (413, 450), "hard", s)
    tol = h4.summarize(doms, (413, 450), "tol", s)
    # P2 / P3: composition-stratified residual slopes (unchanged functions)
    from multiprocessing import Pool
    root = h4.toml_mdcath()
    ok = [d for d in doms if h4.usable(d)]
    with Pool(48) as p:
        cm = dict(p.map(comp._comp, [(d["system"], root) for d in ok]))
    cfail = [k for k, v in cm.items() if "failure" in v]
    cm = {k: v for k, v in cm.items() if "failure" not in v}
    counts = {}
    for c in cm.values():
        counts[comp.label(c)] = counts.get(comp.label(c), 0) + 1
    groups = {}
    for gname, group in [("mainly_alpha", {"mainly_alpha"}), ("mainly_beta", {"mainly_beta"}), ("mixed", {"mixed"})]:
        g = {}
        for cls in ("H", "E"):
            r = comp.slopes(ok, cm, cls, group)
            if r:
                g[cls] = dict(n=len(r), resid_slope=comp.bootstrap([x["slope"] - x["mq_slope"] for x in r]),
                              q_slope=comp.bootstrap([x["slope"] for x in r]))
        groups[gname] = g
    # P5: degree-controlled attribution; same loop as v4_h4_attribution_degree.collect on the test blob
    cols = {k: [] for k in ("dr", "helix", "strand", "nsep", "deg", "dom")}
    for di, d in enumerate(ok):
        r = h4.analyze_pair(d, (413, 450), "hard", s)
        if r is None:
            continue
        cell = r["cell"]
        tabs = {T: h4.replica_table(d, T, "hard") for T in (413, 450)}
        sig = {T: np.asarray([tabs[T][rp][cell]["residual"] for rp in tabs[T]
                              if tabs[T][rp][cell]["n"] >= s["bins"]["min_frames_per_replica"]]).mean(0)
               for T in (413, 450)}
        classes, mean_sep, degree = deg.meta(d["system"], root)
        cols["dr"].append(sig[450] - sig[413]); cols["helix"].append(classes["H"].astype(float))
        cols["strand"].append(classes["E"].astype(float)); cols["nsep"].append(mean_sep)
        cols["deg"].append(degree); cols["dom"].append(np.full(len(mean_sep), di))
    dd = {k: np.concatenate(v) for k, v in cols.items()}
    reg = deg.fit(dd, ["helix", "strand", "nsep", "deg"])

    he = prim["delta_he"]
    mx = groups["mixed"]
    P1 = he is not None and he["mean"] < 0 and he["ci"][1] < 0
    P2 = ("H" in mx and "E" in mx and mx["H"]["resid_slope"][1][1] < 0 and mx["E"]["resid_slope"][1][0] > 0)
    ma = groups["mainly_alpha"].get("H")
    P3 = ma is not None and ma["resid_slope"][1][0] <= 0 <= ma["resid_slope"][1][1]
    P4 = prim["ci_D"][0] <= 0 <= prim["ci_D"][1]
    P5 = reg["helix"]["beta"] < 0
    result = dict(
        confirm_spec_sha256=sha256(CSPEC.read_bytes()).hexdigest(), spec_sha256=sha256(h4.SPEC.read_bytes()).hexdigest(),
        raw_sha256=sha256(RAW.read_bytes()).hexdigest(), cost=dict(wall_s=wall, worker_s=cpu, n_read=len(rows)),
        n_failed=sum(not h4.usable(d) for d in doms), composition_failures=cfail, class_counts=counts,
        primary={k: v for k, v in prim.items() if k != "per_domain"}, tolerant_D=dict(mean=tol.get("mean_D"), ci=tol.get("ci_D")),
        tolerant_delta_he=tol.get("delta_he"), groups=groups, regression=reg, n_residues=int(len(dd["dr"])),
        predictions=dict(P1=P1, P2=P2, P3=P3, P4=P4, P5=P5),
        decision="CONFIRMED" if (P1 and P2) else "NOT_CONFIRMED")
    OUT.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("cost", "n_failed", "class_counts", "predictions", "decision")}, indent=1))
    print("delta_HE", he, "| D", prim["mean_D"], prim["ci_D"], "| tol dHE", tol.get("delta_he"))
    for gname, g in groups.items():
        for cls, v in g.items():
            print(gname, cls, v["n"], "resid/K", v["resid_slope"])
    print("regression", {k: (round(v["beta"], 5), [round(x, 5) for x in v["ci"]]) for k, v in reg.items()})


if __name__ == "__main__":
    main()
