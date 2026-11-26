from collections import defaultdict

from scripts import run_atom_alignment as ex


def test_frozen_test_excludes_training_and_replicas_share_only_training_sources():
    folds=ex.REG["folds"]
    groups={name:{r["cluster"] for r in rows} for name,rows in folds.items()}
    assert groups["train"].isdisjoint(groups["validation"] | groups["unseen_protein"])
    assert groups["validation"].isdisjoint(groups["unseen_protein"])
    assert groups["replica"] <= groups["train"]
    assert not set(ex.CFG["train_replicas"]) & {ex.CFG["query_replica"],ex.CFG["test_replica"]}
    assert ex.REG["config_sha"] == ex.sha(ex.Path("configs/atom_alignment.toml"))
