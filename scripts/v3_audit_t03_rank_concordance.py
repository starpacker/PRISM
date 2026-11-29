"""Audit agreement of the frozen T03 rank references without changing either gate."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scripts import v3_score_t03_censored_dwell as run


OUT = run.DEST/"reference_concordance.json"


def conflict_bound(n_a, n_b, conflicts, maximum):
    """Count the least unresolved conflicts when all nonconflicts resolve correctly."""
    def best(k):
        a, b, remaining = n_a-k, n_b-k, conflicts-k
        return min(max(i/a if a else 0., (remaining-i)/b if b else 0.) for i in range(remaining+1))

    worst = best(0)
    omitted = next(k for k in range(conflicts+1) if best(k) <= maximum)
    return dict(minimum_worst_rate_if_all_resolved=worst, minimum_unresolved_to_meet_both=omitted)


def compute(cfg, rows):
    rc = cfg["rollout"]
    cut = rc["criteria"]["material_brier"]
    maximum = rc["criteria"]["rank_reversal_max"]
    a,b = run.LAYOUTS
    tracks = {}
    for track, n in rc["tracks"].items():
        selected = [r for r in rows if r["track"] == track]
        cluster = sorted({r["cluster"] for r in selected})
        if len(cluster) != n:
            raise ValueError("concordance audit changed the original rank denominator")

        def margin(method):
            return run.artifact.support.equal_clusters((r["cluster"],
                    np.mean(r["scores"][a][method]["all"])-np.mean(r["scores"][b][method]["all"])) for r in selected)

        ar = margin("ar_var")
        feature = run.artifact.support.equal_clusters((r["cluster"],r["representation_delta"]) for r in selected)
        valid_ar, valid_feat = abs(ar)>=cut, abs(feature)>=cut
        both = valid_ar&valid_feat
        agrees = both&(ar*feature>0)
        conflicts = both&~agrees
        states = {}
        for model in ("dwell","dwell_frozen_activity",*run.ARMS):
            score = margin(model)
            same, mismatched, unresolved = {}, {}, {}
            for subset, mask in (("agree",agrees),("conflict",conflicts)):
                material = mask&(abs(score)>=cut)
                same[subset] = int((material&(score*ar>0)).sum())
                mismatched[subset] = int((material&(score*ar<0)).sum())
                unresolved[subset] = int((mask&~material).sum())
            states[model] = dict(with_ar=same, against_ar=mismatched, unresolved=unresolved)
        counts = dict(ar_var=int(valid_ar.sum()),representation=int(valid_feat.sum()),both=int(both.sum()),
                      agree=int(agrees.sum()),conflict=int(conflicts.sum()))
        bounds = conflict_bound(counts["ar_var"],counts["representation"],counts["conflict"],maximum)
        tracks[track] = dict(material=counts,conditional_bound=bounds,models=states,
            conflict_clusters=[dict(cluster=k,ar_var=float(x),representation=float(y))
                               for k,x,y,m in zip(cluster,ar,feature,conflicts,strict=True) if m])
    return dict(criteria=dict(material_brier=cut,maximum_reversal_fraction=maximum),
        purpose="Exploratory concordance diagnostic from already scored development clusters; old gates are unchanged. "
                "The bound treats both reference margins as fixed, resolves all nonconflicts correctly, and "
                "allows abstention only on their material disagreements. The full-resolution rates use the "
                "original per-reference material denominators.",
        raw_sha=run.digest(run.RAW),source_sha=run.digest(Path(__file__)),tracks=tracks)


def audit(verify=False):
    cfg = run.registered()
    run.artifact.committed(run.RAW,run.SUMMARY)
    result = compute(cfg,run.readz(run.RAW))
    if verify:
        if result!=run.base.read(OUT):
            raise ValueError("T03 reference-concordance diagnostic changed")
    else:
        run.write(OUT,result)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    audit(parser.parse_args().verify)
