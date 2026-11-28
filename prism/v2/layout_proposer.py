"""Progressive one- and two-coordinate proposals at fixed physical retention."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np

from prism.v2.operators import MappingSpec, Variable, execute
from prism.v2.proposer_probes import ridge_prediction
from prism.v2.sidechain_proposer import SidechainRegionProposer, expanded_bank, feature_rows

MAX_OPTIONS = 6


def retained(indices):
    return {1: (3,), 2: (2, 1)}[len(indices)]


def mapping_for(candidates, chosen):
    return MappingSpec(tuple(Variable(f"z{i+1}", candidates[k].node) for i, k in enumerate(chosen)))


def action_pairs(candidates, ranked, budget, stride_ns):
    return tuple((a, b) for a, b in permutations(map(int, ranked[:MAX_OPTIONS]), 2)
                 if budget.allows(mapping_for(candidates, (a, b)), stride_ns))


def choose_layout(first, pairs, scores, threshold):
    if not len(pairs):
        return (first,), "STOP"
    best = int(np.argmax(scores))
    if scores[best] <= threshold:
        return (first,), "STOP"
    pair = tuple(pairs[best])
    return pair, "ADD" if first in pair else "BUNDLE"


def pair_features(features, series, candidates, pairs):
    """All inputs are descriptor rows and the bounded observed prefix."""
    result = []
    for a, b in pairs:
        left, right = series[a], series[b]
        left = left - left.mean(axis=0)
        right = right - right.mean(axis=0)
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        coherence = float(np.linalg.norm(left.T @ right) / denominator) if denominator > 1e-10 else 0.
        atoms = set(candidates[a].atoms) | set(candidates[b].atoms)
        overlap = len(set(candidates[a].atoms) & set(candidates[b].atoms)) / len(atoms)
        result.append(np.r_[features[a], features[b], np.abs(features[a] - features[b]), coherence, overlap])
    return np.asarray(result)


def layout_history(series, pairs, origins, *, temporal=True):
    a, b = np.asarray(pairs).T
    columns = [series[a[:, None], origins]]
    if temporal:
        columns.append(series[a[:, None], origins-1])
    columns.append(series[b[:, None], origins])
    return np.concatenate(columns, axis=-1)


def joint_probe(series, pairs, dimensions, context, train, held, task_train, task_held, target,
                response_train, response_held, *, event):
    """Measure two-variable readout, forecast proxy, and conditional next-state NLL."""
    if not len(pairs) or train[-1] + 1 >= held[0] - 2 or task_train[-1] + 50 >= task_held[0] - 2:
        raise ValueError("joint probes need distinct chronological fit and measurement blocks")
    var = max(float(np.sum(np.var(target[task_train], axis=0))), 1e-6)
    current = ridge_prediction(layout_history(series, pairs, task_train, temporal=False),
        np.broadcast_to(target[task_train], (len(pairs), len(task_train), target.shape[-1])),
        layout_history(series, pairs, task_held, temporal=False))[1]
    geom = np.mean(np.sum((current - target[task_held])**2, axis=-1), axis=-1) / var
    forecast = ridge_prediction(layout_history(series, pairs, task_train),
        np.broadcast_to(response_train, (len(pairs), *response_train.shape)),
        layout_history(series, pairs, task_held))[1]
    if event:
        future = np.mean((np.clip(forecast, 0., 1.) - response_held)**2, axis=(1, 2))
    else:
        future = np.mean((forecast - response_held)**2, axis=(1, 2)) * target.shape[-1] / var
    used = np.asarray(pairs)
    mask = (np.arange(2) < np.asarray(dimensions)[used, None]).reshape(len(pairs), -1)
    y_train = layout_history(series, pairs, train+1, temporal=False)
    y_held = layout_history(series, pairs, held+1, temporal=False)
    own_train, own_held = layout_history(series, pairs, train), layout_history(series, pairs, held)

    def context_at(origins):
        extra = [np.where((used == c).any(axis=1)[:, None, None], 0., series[c, origins][None])
                 for c in context]
        return np.concatenate(extra, axis=-1)

    def nll(a, b):
        baseline, predicted = ridge_prediction(a, y_train, b)
        variance = np.maximum(np.mean((y_train - baseline)**2, axis=1), 1e-6)
        score = .5 * (np.log(variance) + np.mean((y_held - predicted)**2, axis=1) / variance)
        return np.where(mask, score, 0.).sum(axis=1) / mask.sum(axis=1)

    closure = nll(own_train, own_held) - nll(np.concatenate((own_train, context_at(train)), axis=-1),
                                              np.concatenate((own_held, context_at(held)), axis=-1))
    total = future + .25 * geom + .05 * np.clip(closure, 0., 5.)
    return np.column_stack((geom, future, closure, total))


def physical_encodings(values, candidates):
    data = np.zeros((*values.shape, 2))
    for i, candidate in enumerate(candidates):
        if candidate.node.op == "torsion":
            data[i] = np.column_stack((np.sin(values[i]), np.cos(values[i])))
        else:
            data[i, :, 0] = values[i]
    return data


@dataclass(frozen=True)
class ProgressiveLayout:
    first: SidechainRegionProposer
    pair: object
    threshold: float

    def propose(self, task, reference, observed):
        candidates = expanded_bank(reference, limit=self.first.anchor_limit)
        values = np.stack([execute(c.node, observed) for c in candidates])
        features = feature_rows(task, reference, observed, candidates, values=values)
        scores = self.first.ranker.predict(features)
        ranked = [int(i) for i in np.argsort(-scores, kind="stable")
                  if task.budget.allows(mapping_for(candidates, (i,)), 2 * task.protocol.stride_ns)
                  and observed.n_frames >= 3]
        if not ranked:
            return None, dict(action="insufficient_budget", history=())
        pairs = action_pairs(candidates, ranked, task.budget, task.protocol.stride_ns)
        estimates = self.pair.predict(pair_features(features, physical_encodings(values, candidates),
                                                    candidates, pairs)) if pairs else ()
        chosen, name = choose_layout(ranked[0], pairs, estimates, self.threshold)
        return mapping_for(candidates, chosen), dict(action=name, history=retained(chosen), ids=chosen,
            support=[[[str(reference.chain_id[i]), int(reference.residue_index[i]), str(reference.atom_name[i])]
                      for i in candidates[j].atoms] for j in chosen])
