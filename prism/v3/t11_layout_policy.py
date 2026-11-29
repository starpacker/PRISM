"""Rank one auxiliary T11 layout action by an out-of-fold risk difference."""

import numpy as np


def features(rg, peer, static, threshold, roles, mode):
    increments = np.diff(rg, axis=1) / threshold[:, None]
    common = np.column_stack((rg[:, -1] / threshold, increments,
                              np.sqrt(np.mean(np.square(increments), axis=1)), static))
    regional = {name: peer[..., i] for i, name in enumerate(("global", "outer", "inner"))}
    if mode == "swap":
        regional["outer"], regional["inner"] = regional["inner"], regional["outer"]
    none = np.zeros((len(rg), 3))
    rows = []
    for role in roles:
        own = regional.get(role, none) if mode != "target" else none
        rows.append(np.column_stack((common, own[:, -1], own[:, -1] - own[:, -2], own.mean(1))))
    return np.stack(rows, axis=1)


def fit(design, risks_, weights, *, ridge):
    design, risks_, weights = map(np.asarray, (design, risks_, weights))
    weights = weights / weights.sum()
    center = np.einsum("w,waf->af", weights, design)
    spread = np.maximum(np.sqrt(np.einsum("w,waf->af", weights, np.square(design - center))), 1e-8)
    x = np.clip((design - center) / spread, -5., 5.)
    relative = risks_ - risks_[:, :1]
    offset = weights @ relative
    gram = np.einsum("w,wai,waj->aij", weights, x, x) + ridge * np.eye(x.shape[-1])
    cross = np.einsum("w,waf,wa->af", weights, x, relative - offset)
    coef = np.linalg.solve(gram, cross[..., None])[..., 0]
    return dict(center=center.tolist(), spread=spread.tolist(), offset=offset.tolist(), coef=coef.tolist())


def risks(params, design):
    x = np.clip((design - params["center"]) / params["spread"], -5., 5.)
    return np.einsum("waf,af->wa", x, params["coef"]) + params["offset"]
