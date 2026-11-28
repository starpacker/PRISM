"""Verify fixed-state VAR and direct references on every registered multistep evaluation window."""
from collections import defaultdict
import inspect
from hashlib import sha256

import numpy as np

from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_evaluate_relational_multistep as study

DEST=study.DEST


def main():
    cfg=study.one.read(DEST/"config.json")
    live={k:sha256(inspect.getsource(getattr(study.ev,k)).encode()).hexdigest() for k in cfg["functions"]}
    if live!=cfg["functions"]:
        raise ValueError("one or more native/score helper implementations changed after registration")
    records=study.unpack(DEST/"scored.json.gz")["rows"]
    oldfile=study.one.DEST.parent/"atlas_joint_retention_v1/raw.json.gz"
    source={controls._window_key(r):r for r in study.unpack(oldfile)["rows"]}
    direct={r["index"]:r for r in study.unpack(study.ev.DEST/"scored.json.gz")["rows"]}
    groups=defaultdict(list)
    error=0.
    n=0
    for r in records:
        key=controls._window_key(r)
        previous=source[key]
        h=study.fit.lengths(r["family"],"single")[0]
        cost=previous["state_costs"]["target_long"]
        if cost["H"]!=h:
            raise ValueError("fixed retained lengths differ")
        r["scores"]["fixed_VAR_H"]=float(np.mean(previous["action_scores"]["target_long"]))
        matched=direct[r["index"]]
        for name in ("hgb_ema_rms3","direct_hgb"):
            if name in matched["scores"]:
                r["scores"][name]=matched["scores"][name]
        for seed in study.fit.SEEDS:
            v=r["seeded"]["single_one"][str(seed)]
            ref=[matched["seeded"]["target_only"][f"{seed}_{j}"] for j in range(3)]
            error=max(error,float(np.max(np.abs(np.asarray(v)-ref))))
            n+=len(v)
        groups[(r["track"],r["family"])].append(r)
    if len(records)!=2886 or error>1e-10:
        raise ValueError("independent per-seed score mismatch")
    contrasts={f"{t}/{f}":{f"{l}_multi-minus-{b}":study.ev.compare_group(g,f"{l}_multi",b)
        for l in study.fit.LAYOUTS for b in ("fixed_VAR_H","hgb_ema_rms3","direct_hgb") if b in g[0]["scores"]}
        for (t,f),g in groups.items()}
    study.one.save(DEST/"fixed_baseline_audit.json",dict(comparisons=contrasts,
        provenance="supplementary registered-window lookup of pre-existing strong references following the frozen primary analysis; no refit",
        helper_hashes=live,reference_sha256=study.one.digest(oldfile),native_comparison_seed_scores=n,
        max_abs_single_one_independent_score_error=error,failures=[]))


if __name__=="__main__":
    main()
