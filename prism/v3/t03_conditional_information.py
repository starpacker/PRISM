"""Physical features and proper scores for conditional T03 representation probes."""

import numpy as np

from prism.v2.relational_dynamics import KINDS, chart
from prism.v3 import t03_dwell_feedback as dwell
from prism.v3.t03_dwell_reference import observation_features


def target_features(history, static, basin, reference, *, age_cap, decay):
    """Keep identical target inputs within each conditional comparison."""
    retained = observation_features(history, static=static, target_reference=reference, basin=basin,
                                    age_cap=age_cap, decay=decay)
    state = dwell.initialize(history, dict(age_cap=age_cap, decay=decay, signed=True), None)
    return dict(short=retained["H3"], state=retained["state"],
                fast=np.column_stack((retained["state"], state[:, 3])),
                full=np.column_stack((retained["H21"], retained["state"][:, -5:], state[:, 3])))


def peer_features(kind, reference, current, atoms, target_residue, *, dynamic):
    """Expose the same static operator, anchor and support in both arms."""
    supports = {tuple(address) for group in atoms for address in group}
    residues = {(chain, resseq) for chain, resseq, _ in supports}
    if not residues:
        raise ValueError("a physical peer requires a named support")
    separation = np.asarray([r - target_residue for _, r in residues])
    topology = [np.log1p(len(supports)), np.log1p(len(residues)), np.log1p(np.min(np.abs(separation))),
                np.log1p(np.max(np.abs(separation))), np.log1p(np.ptp(separation)),
                bool(np.any(separation == 0))]
    anchor = float(chart(kind, reference))
    encoded_anchor = (np.sin(anchor), np.cos(anchor)) if kind == "torsion" else (np.tanh(anchor), 0.)
    observed = (0., 0.)
    if dynamic:
        relative = float(chart(kind, current)) - anchor
        if kind == "torsion":
            observed = (np.sin(relative), np.cos(relative)-1.)
        else:
            observed = (relative, np.tanh(relative))
    return np.r_[[v == kind for v in KINDS], encoded_anchor, topology, observed]


def onset_nll(cdf, onset):
    """Log score for an event at its exact onset or censoring after the last lead."""
    cdf = np.asarray(cdf, dtype=float)
    onset = np.asarray(onset)
    if (cdf.ndim != 2 or onset.shape != (len(cdf),) or np.any(onset != np.rint(onset))
            or np.any((onset < 1) | (onset > cdf.shape[1]+1))
            or not np.isfinite(cdf).all() or np.any((cdf < 0.) | (cdf > 1.))
            or np.any(np.diff(cdf, axis=1) < 0.)):
        raise ValueError("invalid registered CDF or first-onset label")
    probabilities = np.diff(cdf, axis=1, prepend=0., append=1.)
    chosen = probabilities[np.arange(len(cdf)), onset.astype(int)-1]
    return -np.log(np.maximum(chosen, 1e-15))
