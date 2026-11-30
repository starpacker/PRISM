"""Fix 1 for the one-shot confirmation: P2/P3 were evaluated on empty groups because the
in-memory test rows had integer temperature keys and comp.class_curve looks up str(T).
Recompute only the composition groups from the saved test blob (JSON round-trip gives str
keys, identical data). Predictions, thresholds and functions are unchanged. P1 had already
been seen as failed when this bug was found; this is disclosed in the result."""
import gzip, json
from multiprocessing import Pool
from pathlib import Path
import scripts.v4_h4_reorganization as h4
import scripts.v4_h4_composition as comp

DEST = Path("results/v4/h4_reorganization")
r = json.loads((DEST / "confirm_result_v1.json").read_bytes())
doms = [d for d in json.loads(gzip.decompress((DEST / "signatures_test_v1.json.gz").read_bytes()))["splits"]["test"] if h4.usable(d)]
root = h4.toml_mdcath()
with Pool(48) as p:
    cm = {k: v for k, v in p.map(comp._comp, [(d["system"], root) for d in doms]) if "failure" not in v}
groups = {}
for gname in ("mainly_alpha", "mainly_beta", "mixed"):
    g = {}
    for cls in ("H", "E"):
        rows = comp.slopes(doms, cm, cls, {gname})
        if rows:
            g[cls] = dict(n=len(rows), resid_slope=comp.bootstrap([x["slope"] - x["mq_slope"] for x in rows]),
                          q_slope=comp.bootstrap([x["slope"] for x in rows]))
    groups[gname] = g
mx, ma = groups["mixed"], groups["mainly_alpha"].get("H")
P2 = "H" in mx and "E" in mx and mx["H"]["resid_slope"][1][1] < 0 and mx["E"]["resid_slope"][1][0] > 0
P3 = ma is not None and ma["resid_slope"][1][0] <= 0 <= ma["resid_slope"][1][1]
r["fix1"] = dict(reason=__doc__, groups=groups, P2=P2, P3=P3, seen_before_fix=["P1=False", "P4=True", "P5=True"])
r["predictions"].update(P2=P2, P3=P3); r["groups"] = groups
r["decision"] = "CONFIRMED" if (r["predictions"]["P1"] and P2) else "NOT_CONFIRMED"
(DEST / "confirm_result_v1.json").write_text(json.dumps(r, indent=1))
print(r["predictions"], r["decision"])
for gname, g in groups.items():
    for cls, v in g.items():
        print(gname, cls, v["n"], "resid/K", v["resid_slope"], "q/K", round(v["q_slope"][0], 6))
