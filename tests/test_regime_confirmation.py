import numpy as np
import pytest

from scripts.regime_confirmation import paired_tasks


def rows():
    specs = []
    for task in range(10):
        for protein in range(8):
            specs.append(("p"+str(protein), "cl"+str(protein), task, protein % 2))
    return specs


def test_every_task_required_and_cluster_pairing_uses_same_group():
    ids = rows()
    baseline = np.ones(len(ids))
    contender = baseline - .25
    result = paired_tasks(ids, contender, baseline, draws_seed=27)
    assert len(result) == 10
    assert all(np.isclose(v["gain"], .25) for v in result.values())
    assert all(v["clusters"] == 8 and v["holm"] >= v["one_sided_p"] for v in result.values())
    with pytest.raises(ValueError, match="every registered task"):
        paired_tasks(ids[:-8], contender[:-8], baseline[:-8], draws_seed=27)
