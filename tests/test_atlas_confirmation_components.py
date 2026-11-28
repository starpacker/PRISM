from scripts import v2_freeze_atlas_confirmation as holdout


def test_transitive_source_bridges_protect_confirmation_and_previously_exposed_groups():
    def row(name, cluster, split, seq, dataset="ATLAS"):
        return dict(system=name, cluster=cluster, dataset=dataset, split=split, seq_hash=seq, n_residues=80)
    rows = [row("1abc_A", "first", "test", "a"), row("1abc_B", "second", "test", "b"),
            row("2def_A", "second", "test", "c"), row("2defB07", "other", "train", "d", "mdCATH"),
            row("3ghi_A", "clear", "test", "e"), row("4jkl_A", "alias", "test", "e"),
            row("5mno_A", "older", "test", "f")]
    selected, audit = holdout.select(rows, {"older"}, set(), set())
    assert len(selected) == 1
    assert selected[0]["component_clusters"] == ["alias","clear"]
    assert audit["protected_crosssplit"] == 1
    assert audit["protected_project_exposure"] == 1
