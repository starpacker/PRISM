import itertools
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')


@pytest.fixture()
def pointer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from v2_p3_mdcath_pointer import LIBRARY, Pointer

    torch.manual_seed(7)
    return LIBRARY, Pointer(8).eval()


def _all():
    return [()] + [(i,) for i in range(4)] + list(itertools.combinations(range(4), 2))


def brute_force(logp, i):
    best = None
    for subset in _all():
        total = 0.
        for k, a in enumerate(subset):
            total += logp[subset[:k]][i][a]
        total += logp[subset][i][4]
        if best is None or total > best:
            best = total
    return best


def test_beam_map_matches_exhaustive_enumeration(pointer):
    LIBRARY, model = pointer
    from v2_p3_mdcath_pointer import choose, logits_and_utility

    truth = torch.zeros(3, len(LIBRARY))
    held = (torch.randn(3, 5, 6), torch.rand(3, 5, 5), torch.tensor([0, 1, 0]), truth)
    logp, utility = logits_and_utility(model, held)
    ids = choose(logp, utility, beam=len(LIBRARY))
    assert len(LIBRARY) == 11
    for i, j in enumerate(ids):
        selected = sum(logp[LIBRARY[j][:k]][i][a] for k, a in enumerate(LIBRARY[j])) + logp[LIBRARY[j]][i][4]
        assert selected == pytest.approx(brute_force(logp, i), abs=1e-6)
        assert len(LIBRARY[j]) <= 2


def test_greedy_returns_reachable_subset(pointer):
    LIBRARY, model = pointer
    from v2_p3_mdcath_pointer import choose, logits_and_utility

    held = (torch.randn(4, 5, 6), torch.rand(4, 5, 5), torch.tensor([0, 1, 0, 1]), torch.zeros(4, 11))
    logp, utility = logits_and_utility(model, held)
    ids = choose(logp, utility, beam=1)
    assert all(0 <= j < len(LIBRARY) and len(LIBRARY[j]) <= 2 for j in ids)
    assert all(len(set(LIBRARY[j])) == len(LIBRARY[j]) for j in ids)


def test_zero_history_feature_mask(pointer):
    LIBRARY, model = pointer
    from v2_p3_mdcath_pointer import logits_and_utility

    x = torch.randn(2, 5, 6)
    held = (x, torch.rand(2, 5, 5), torch.tensor([0, 1]), torch.zeros(2, 11))
    full = logits_and_utility(model, held)[0]
    blind = logits_and_utility(model, held, blind_history=True)[0]
    assert any(full[s][i] != blind[s][i] for s in ((), (0,)) for i in range(2))
    static_only = held[0].clone()
    static_only[:, :, 2:5] = 0.
    static = logits_and_utility(model, (static_only, held[1], held[2], held[3]))[0]
    assert static == blind
    assert torch.equal(held[0][:, :, :2], x[:, :, :2])