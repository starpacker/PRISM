from dataclasses import replace

import numpy as np
import pytest

from prism.v2.operators import compile_mapping
from prism.v2.taskspec import parse_task


PDB = """ATOM      1  CA  ALA A  41       1.000   0.000   0.000  1.00  0.00           C
ATOM      2  CA  GLY A  47       7.000   0.000   0.000  1.00  0.00           C
END
"""


def contact_task():
    return parse_task(dict(observable=dict(op="distance", a="A:41:CA", b="A:47:CA"),
                           protocol=dict(stride_ns=.1, observed_history_ns=.2),
                           prediction=dict(type="first_passage", horizon_ns=.4, dwell_ns=.2,
                                           threshold=.8, direction="above", unit="nm")))


def prefix(tmp_path):
    from prism.v2.deployment import structure_from_pdb

    pdb = tmp_path / "reference.pdb"
    pdb.write_text(PDB)
    static = structure_from_pdb(pdb)
    coords = np.repeat(static.xyz_nm, 3, axis=0)
    coords[:, 1, 0] += [0, .01, .02]
    return static, replace(static, xyz_nm=coords)


def test_pdb_forecast_retains_numeric_resseq_and_serializes_executable_mapping(tmp_path):
    from prism.v2.deployment import prepare_forecast

    static, observed = prefix(tmp_path)
    state = prepare_forecast(contact_task(), static, observed, [5., 5.1, 5.2],
                             policy=None, state_budget=2, max_adds=0)
    assert state.kinds == ("distance",)
    assert state.retained_frames == (2,)
    assert state.state_scalars == 2
    assert np.allclose(state.histories[0], [.61, .62])
    assert state.references == pytest.approx((.6,))
    assert not state.histories[0].flags.writeable
    meta = state.metadata()
    assert compile_mapping(meta["mapping"]).hash == state.mapping.hash
    assert [a["resseq"] for a in meta["variables"][0]["atoms"]] == [41, 47]
    assert meta["observed_frames"] == 3
    observed.xyz_nm[:] = 0
    assert state.histories[0][-1] == pytest.approx(.62)


def test_deployment_rejects_foreign_topology_and_bad_clock_before_selection(tmp_path):
    from prism.v2.deployment import prepare_forecast

    static, observed = prefix(tmp_path)
    for bad, times, reason in (
        (replace(observed, atom_name=np.array(["N", "CA"])), [5., 5.1, 5.2], "topology"),
        (observed, [5., 5.1, 5.4], "clock"),
        (observed, [5., 5.1, float("nan")], "clock"),
        (replace(observed, xyz_nm=observed.xyz_nm[:2]), [5., 5.1], "prefix"),
    ):
        with pytest.raises(ValueError, match=reason):
            prepare_forecast(contact_task(), static, bad, times, policy=None, state_budget=2, max_adds=0)


def test_standalone_readout_reports_dwell_onset_and_preserves_censoring():
    from prism.v2.deployment import readout_paths

    paths = np.array([[.9, .9, .7, .7], [.8, .9, .9, .7], [.7, .9, .7, .9]])
    out = readout_paths(contact_task(), paths)
    assert out["onset_cdf"] == pytest.approx([1/3, 2/3, 2/3])
    assert out["event_probability"] == pytest.approx(2/3)


def test_circular_readout_uses_only_registered_initial_core_and_generated_angles():
    from prism.v2.deployment import readout_paths

    raw = dict(protocol=dict(stride_ns=.1, observed_history_ns=.2),
               observable=dict(op="torsion", a="A:1:N", b="A:1:CA", c="A:1:CB", d="A:1:CG"),
               prediction=dict(type="circular_first_passage", horizon_ns=.4, dwell_ns=.2, unit="rad",
                               circular_cores=dict(centers_rad=[-2.,0.,2.], half_width_rad=.25,
                                                   initial_dwell_frames=2)))
    task=parse_task(raw)
    paths=np.array([[0., 0., -2., -2.], [1., 2., 2., 0.]])
    outcome=readout_paths(task, paths, initial_core=1)
    assert outcome["onset_cdf"] == pytest.approx([0., .5, 1.])
    with pytest.raises(ValueError, match="initial core"):
        readout_paths(task, paths)


def test_cli_reads_only_a_short_xtc_and_exports_replayable_physical_paths(tmp_path):
    import json
    import mdtraj as md
    from prism.v2.relational_dynamics import FEATURE_COUNT, KINDS
    from scripts.v2_forecast import main

    static, observed = prefix(tmp_path)
    pdb = tmp_path / "reference.pdb"
    clip = tmp_path / "allowed.xtc"
    topology = md.load_pdb(str(pdb)).topology
    md.Trajectory(observed.xyz_nm, topology, time=[5000., 5100., 5200.]).save_xtc(str(clip))
    typed = np.zeros((len(KINDS), FEATURE_COUNT)).tolist()
    shared = np.zeros(FEATURE_COUNT).tolist()
    ckpt = tmp_path / "model.json"
    ckpt.write_text(json.dumps(dict(schema="prism-relational-physical-state-v1", kinds=KINDS,
                                    stride_ns=.1, parameters=dict(drift=shared, typed_drift=typed,
                                    log_variance=shared, typed_log_variance=typed))))
    spec = tmp_path / "task.json"
    spec.write_text(json.dumps(contact_task().raw))
    args = ["--pdb", str(pdb), "--prefix", str(clip), "--task", str(spec), "--model", str(ckpt),
            "--max-adds", "0", "--state-budget", "2", "--seed", "19", "--draws", "8"]
    out = tmp_path / "forecast.npz"
    main([*args, "--out", str(out)])
    with np.load(out, allow_pickle=False) as artifact:
        physical = artifact["paths"].copy()
        assert physical.shape == (8, 4, 1) and (physical > 0).all()
        assert artifact["time_ns"] == pytest.approx([5.3, 5.4, 5.5, 5.6])
        metadata = json.loads(artifact["metadata_json"].item())
        assert metadata["persistent_bytes_per_path"] == 16
        assert set(metadata["sha256"]) == {"model", "pdb", "prefix", "task"}
        assert len(artifact["onset_cdf"]) == 3
    with pytest.raises(FileExistsError):
        main([*args, "--out", str(out)])
    md.Trajectory(np.concatenate((observed.xyz_nm, static.xyz_nm)), topology,
                  time=[5000.,5100.,5200.,5300.]).save_xtc(str(clip), force_overwrite=True)
    with pytest.raises(ValueError, match="prefix"):
        main([*args, "--out", str(tmp_path / "bad.npz")])


def test_separate_history_policy_changes_retention_with_the_same_executable_target(tmp_path):
    from prism.v2.deployment import prepare_forecast
    from prism.v2.progressive_projector import materialize

    class OneFrame:
        def project(self, task, reference, observed, auxiliaries, *, state_budget):
            return materialize(task, reference, observed, auxiliaries, state_budget=1)

    static, observed = prefix(tmp_path)
    options = dict(policy=None, state_budget=3, max_adds=0)
    full = prepare_forecast(contact_task(), static, observed, [.1,.2,.3], **options)
    short = prepare_forecast(contact_task(), static, observed, [.1,.2,.3], history_policy=OneFrame(), **options)
    assert short.mapping.hash == full.mapping.hash
    assert full.retained_frames == (3,) and short.retained_frames == (1,)
    assert short.histories[0][0] == full.histories[0][-1]
    assert short.state_budget == 3 and short.state_scalars == short.persistent_scalars == 1
    assert any(row["action"] == "SET_HISTORY" for row in short.trace)


def test_history_checkpoint_restores_the_trained_allocation_rule(tmp_path):
    import json
    from prism.v2.conditional_history import ConditionalHistoryPolicy
    from prism.v2.runtime_matched_history import RuntimeMatchedHistoryPolicy
    from scripts.v2_forecast import load_history_policy

    path = tmp_path / "fit.json"
    state = dict(schema=1, fixed={}, family_fixed={}, supported=[], threshold=0.)
    doc = dict(policy=state)
    path.write_text(json.dumps(doc))
    assert type(load_history_policy(path)) is ConditionalHistoryPolicy
    doc["class_name"] = "prism.v2.runtime_matched_history.RuntimeMatchedHistoryPolicy"
    path.write_text(json.dumps(doc))
    assert type(load_history_policy(path)) is RuntimeMatchedHistoryPolicy
    doc["class_name"] = "unknown.policy"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="history policy class"):
        load_history_policy(path)
