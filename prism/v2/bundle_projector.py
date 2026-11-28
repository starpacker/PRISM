"""Two-variable BUNDLE decisions for the bounded progressive physical Projector."""

from dataclasses import dataclass, replace

import numpy as np

from prism.v2.context_projector import GainRanker
from prism.v2.operators import execute
from prism.v2.progressive_projector import (
    ProgressiveProjector, bounded_proposals, feature_batch, materialize, proposal_bank, support_key,
)


def bundle_features(first, second):
    """Preserve the ordered first action and its conditional follow-up features."""
    return np.concatenate((first, second), axis=-1)


def choose_bundle(gains, *, greedy_gain, threshold):
    """Require joint utility above the learned cut and the accepted greedy route."""
    if not gains:
        return None
    best = max(gains, key=gains.__getitem__)
    return best if gains[best] > max(greedy_gain, threshold) else None


@dataclass(frozen=True)
class BundleProjector:
    greedy: ProgressiveProjector
    ranker: GainRanker | None
    support: dict
    threshold: float

    @classmethod
    def from_state(cls, checkpoint):
        greedy = ProgressiveProjector.from_state(checkpoint["policy"])
        bundle = checkpoint["bundle"]
        if greedy.proposal_limit != 2:
            raise ValueError("bundle policy requires the bounded physical candidate bank")
        weights = bundle["ranker"]
        ranker = (GainRanker(*(np.asarray(weights[k], dtype=float) for k in ("mean", "scale", "coef")),
                            float(weights["intercept"])) if weights is not None else None)
        threshold = float(bundle["threshold"])
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("expected a finite nonnegative bundle threshold")
        return cls(greedy, ranker, dict(bundle["support"]), threshold)

    def project(self, task, reference, observed, *, state_budget, max_adds=2):
        greedy = self.greedy.project(task, reference, observed, state_budget=state_budget, max_adds=max_adds)
        target_width = 2 if task.observable.op == "torsion" else 1
        if (max_adds < 2 or self.ranker is None or task.budget.max_dim < 3
                or state_budget < target_width + 2 or not self.support):
            return greedy

        initial = proposal_bank(task, reference, observed)
        first_options = bounded_proposals(initial, (), 2)
        target = execute(task.observable, observed)[None]
        measured = {}
        pairs = []
        rows = []
        for first in first_options:
            following = bounded_proposals(proposal_bank(task, reference, observed, (first,)), initial, 2)
            eligible = [second for second in following if support_key(task, (first,), second) in self.support]
            if not eligible:
                continue
            if first.node not in measured:
                measured[first.node] = execute(first.node, observed)[None]
            previous = measured[first.node]
            f = feature_batch(task, reference, greedy.target_atoms, (), first, target, previous)[0]
            for second in eligible:
                if second.node not in measured:
                    measured[second.node] = execute(second.node, observed)[None]
                g = feature_batch(task, reference, greedy.target_atoms, (first,), second,
                                  target, measured[second.node], previous)[0]
                rows.append(bundle_features(f, g))
                pairs.append((first, second))

        if not pairs:
            return greedy
        gains = {i: float(gain) for i, gain in enumerate(self.ranker.predict(np.stack(rows)))}
        greedy_gain = sum(step["gain"] for step in greedy.trace if step["action"] == "ADD")
        choice = choose_bundle(gains, greedy_gain=greedy_gain, threshold=self.threshold)
        if choice is None:
            return greedy
        selected = pairs[choice]
        if tuple(candidate.node for candidate in selected) == tuple(candidate.node for candidate in greedy.auxiliaries):
            return greedy
        trace = (dict(action="BUNDLE", gain=gains[choice], threshold=self.threshold,
                      greedy_gain=greedy_gain, supported_pairs=len(pairs),
                      variables=[dict(name=c.name, atoms=c.atoms, operator=c.node.op) for c in selected]),
                 dict(action="STOP", reason="configured_limit"))
        return replace(materialize(task, reference, observed, selected, state_budget=state_budget), trace=trace)
