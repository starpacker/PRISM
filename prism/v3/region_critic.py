"""Equal-search controls and cluster-fold risk ranking for physical layouts."""

from collections import Counter, defaultdict

import numpy as np

from prism.v2.proposer_probes import ridge_prediction
from prism.v3 import auxiliary_opportunity as previous
from prism.v3.conditional_auxiliary import encode


def matched_pool(sparse, extra, kinds):
    """Substitute query candidates while keeping the sparse count of each operator."""
    result = []
    for kind in sorted(set(kinds)):
        old = [i for i in sparse if kinds[i] == kind]
        added = [i for i in extra if kinds[i] == kind]
        n = min(len(added), (len(old) + 1) // 2)
        retained = sorted(np.rint(np.linspace(0, len(old) - 1, len(old) - n)).astype(int))
        result.extend(old[i] for i in retained)
        result.extend(added[:n])
    return tuple(sorted(result))


def fit_foreign_fold(rows, folds, held, *, ridge, design="design"):
    """Fit the history comparator and ranker without the named protein fold."""
    cases, cluster_count = defaultdict(list), Counter()
    for row in rows:
        if folds[row["cluster"]] != held:
            cases[row["family"]].append(row)
            cluster_count[row["family"], row["cluster"]] += 1
    result = {}
    for family, entries in cases.items():
        weights = np.asarray([1 / cluster_count[family, row["cluster"]] for row in entries])
        history = np.average(np.asarray([row["history"] for row in entries]), axis=0, weights=weights)
        counts = np.asarray([len(row["gain"]) for row in entries])
        if np.any(counts < 1):
            raise ValueError("each ranked query needs a legal layout")
        w = np.repeat(weights / counts, counts)
        w /= w.sum()
        x = np.concatenate([row[design] for row in entries])
        y = np.concatenate([row["gain"] for row in entries])
        cap = max(float(np.quantile(abs(y), .95)), 1e-9)
        y = np.clip(y, -cap, cap)
        center = w @ x
        scale = np.sqrt(w @ (x - center)**2)
        scale[scale < 1e-7] = 1.
        z = (x - center) / scale
        offset = float(w @ y)
        gram = (z * w[:, None]).T @ z + ridge * np.eye(z.shape[1])
        coefficient = np.linalg.solve(gram, z.T @ (w * (y - offset))) / scale
        result[family] = dict(history=int(history.argmin()), history_risks=history.tolist(),
                              coefficient=coefficient.tolist(), intercept=float(offset-center @ coefficient), cap=cap)
    return result


def risks(series, kinds, layouts, fit, score, yfit, truth, family, *, draws, order, ridge):
    if order == 2:
        return previous.probe_risks(series, kinds, layouts, fit, score, yfit, truth, family,
                                    draws=draws, ridge=ridge)
    if order != 1 or len({sum(h for _, h in layout) for layout in layouts}) != 1:
        raise ValueError("linear critic batch requires a common scalar budget")
    encoded = np.stack([encode(kind, s) for kind, s in zip(kinds, series, strict=True)])
    event = family not in ("T01", "T02")
    current = series[0, fit, None]
    y = yfit if event else yfit - current
    if family == "T02":
        y = encode("torsion", y).reshape(len(fit), -1)
    fit_x, score_x = previous._features(encoded, layouts, fit, score)
    width = 2 * sum(h for _, h in layouts[0])
    fitted, prediction = ridge_prediction(fit_x[..., :width], np.broadcast_to(y, (len(layouts), *y.shape)),
                                          score_x[..., :width], ridge=ridge)
    if event:
        p = np.maximum.accumulate(np.clip(prediction, 0., 1.), axis=-1)
        return ((p - truth)**2).mean(axis=-1)
    return previous._continuous_risk(family, series[0, score, None], current, fitted, prediction, yfit, truth, draws)
