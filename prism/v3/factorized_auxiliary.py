"""Separate a legal auxiliary region proposal from the physical operator decision."""

from dataclasses import dataclass

import numpy as np

from prism.v2.relational_dynamics import chart

OPERATORS = ("torsion", "distance", "angle", "soft_contact")


@dataclass(frozen=True)
class RegionOffer:
    candidate: int
    score: float
    margin: float


def propose_regions(features, operators, eligible, rankers):
    """Return one executable offer per type; scores compare regions of that type only."""
    matrix = np.asarray(features, dtype=float)
    operators = np.asarray(operators)
    eligible = np.asarray(eligible, dtype=bool)
    if matrix.ndim != 2 or operators.shape != (len(matrix),) or eligible.shape != operators.shape:
        raise ValueError("expected one feature row, operator and legal flag per candidate")
    offers = {}
    for kind in OPERATORS:
        indices = np.flatnonzero(eligible & (operators == kind))
        if not len(indices):
            continue
        scores = np.asarray(rankers[kind].predict(matrix[indices]))
        if scores.shape != indices.shape or not np.isfinite(scores).all():
            raise ValueError("within-type score must be finite and aligned with legal candidates")
        rank = np.argsort(-scores, kind="stable")
        first = rank[0]
        margin = float(scores[first] - scores[rank[1]]) if len(rank) > 1 else 0.
        offers[kind] = RegionOffer(int(indices[first]), float(scores[first] - np.median(scores)), margin)
    if not offers:
        raise ValueError("no legal auxiliary operator")
    return offers


def operator_rows(features, offers):
    """Compare proposed operators on one row each with explicit typed interactions."""
    kinds = tuple(kind for kind in OPERATORS if kind in offers)
    if not kinds:
        raise ValueError("at least one offer is required")
    rows = []
    for kind in kinds:
        entry = offers[kind]
        typed = np.asarray([candidate == kind for candidate in OPERATORS], dtype=float)
        base = np.r_[features[entry.candidate], entry.score, entry.margin]
        rows.append(np.r_[base, typed, np.outer(base, typed).ravel()])
    return kinds, np.stack(rows)


def select_operator(features, offers, ranker):
    kinds, rows = operator_rows(features, offers)
    scores = np.asarray(ranker.predict(rows))
    if scores.shape != (len(kinds),) or not np.isfinite(scores).all():
        raise ValueError("operator scores do not match the set of offers")
    selected = kinds[int(scores.argmax())]
    return selected, offers[selected], dict(zip(kinds, map(float, scores), strict=True))


def contact_probe_features(kinds, histories, direction):
    """Bounded features of the legal retained distance layout for terminal Brier."""
    if not kinds or kinds[0] != "distance" or len(kinds) != len(histories) or direction not in ("above", "below"):
        raise ValueError("contact risk requires a distance layout and native threshold direction")
    frames = tuple(np.asarray(history, dtype=float) for history in histories)
    if tuple(row.shape for row in frames) not in (((3,),), ((4,),), ((3,), (1,))):
        raise ValueError("contact risk requires H3, H4 or H3 with one auxiliary sample")
    target = np.tanh(chart("distance", frames[0][-3:]))
    peer = [0., 0.]
    kind = None
    if len(frames) == 2:
        kind = kinds[1]
        latent = float(chart(kind, frames[1][0]))
        peer = [np.sin(latent), np.cos(latent)] if kind == "torsion" else [np.tanh(latent), 0.]
    elif len(frames[0]) == 4:
        kind = "distance"
        peer = [np.tanh(chart("distance", frames[0][0])), 0.]
    return np.r_[target, peer, np.arange(len(OPERATORS)) == (OPERATORS.index(kind) if kind else -1),
                 direction == "above"]
