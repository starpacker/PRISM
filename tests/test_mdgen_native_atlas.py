import json
from pathlib import Path

import numpy as np
import pytest

from scripts import v2_run_mdgen_native as native


def test_native_seed_identity_and_publication_order():
    assert native.seed_for("7ead_A", 20, 0) == 1414127136
    assert len({native.seed_for(system, origin, draw) for system in ("7ead_A", "6jpt_A")
                for origin in (20, 91) for draw in (0, 1)}) == 8


def test_native_audit_binds_single_anchor_time_and_empty_atom_slots(tmp_path):
    system = "test"
    out = tmp_path / "sample"
    out.mkdir()
    anchor = np.ones((1, 1, 14, 3), dtype=np.float16)
    anchor[:, :, 8:] = 0
    arc = tmp_path / "anchors.npz"
    np.savez(arc, test=anchor)
    path = out / "registered.npz"
    cfg_path = out / "config.json"
    job = dict(system=system, origin=20, draw=0, index=0, seed=111, path=str(path))
    leads = [round(0.4 * i, 1) for i in range(13)]
    cfg_path.write_text(json.dumps(dict(jobs=[job], systems={system: dict(sequence="N", mapped_heavy_atoms=8)},
                                      nominal_leads_ns=leads, anchor_archive=str(arc))))
    (out / "session_1.json").write_text("{}")
    xyz = np.broadcast_to(anchor, (13, 1, 14, 3)).astype(np.float32) / 10
    fields = dict(seed=111, system=system, origin=20, draw=0, time_ns=leads, session=1, elapsed_seconds=1.,
                  peak_allocated_bytes=1, frame0_ca_rmsd_no_align_nm=0.,
                  anchor_sha256=native.sha256(anchor.tobytes()).hexdigest(), config_sha256=native.checksum(cfg_path))
    bad = xyz.copy()
    bad[8, 0, 8, 0] = 1.
    np.savez(path, atom14_nm=bad, **fields)
    with pytest.raises(ValueError, match="output geometry"):
        native.inspect(out, "pilot")
    np.savez(path, atom14_nm=xyz, **dict(fields, time_ns=leads[::-1]))
    with pytest.raises(ValueError, match="provenance"):
        native.inspect(out, "pilot")
    np.savez(path, atom14_nm=xyz, **fields)
    native.inspect(out, "pilot")
    audit = json.loads((out / "pilot.json").read_bytes())
    assert audit["rows"][0]["sha256"] == native.checksum(path)
    assert audit["total_inference_seconds"] == 1.0


def test_native_length_audit_readouts_use_named_support_and_mass_weighting():
    from scripts import v2_run_mdgen_length_readout as audit

    atoms = audit.MatchedAtoms(source_index=np.arange(3), residue=np.array([0,0,1]),
        name=np.array(["C","O","CA"]), slot=np.array([0,1,0]), mass=np.array([1.,1.,6.]))
    xyz = np.zeros((1,3,3))
    xyz[0,:,0] = [0.,2.,4.]
    residue_centers = {"op":"distance","quantize":-1,"a":{"op":"center","select":{"residues":[0]}},
                       "b":{"op":"center","select":{"residues":[1]}}}
    assert audit.physical_values("T04",residue_centers,xyz,atoms).item() == 3.
    assert audit.physical_values("T11",{"op":"gyration"},xyz,atoms).item() == pytest.approx(np.sqrt(1.9375))


def test_native_length_scores_compare_wraparound_torsions_and_empirical_distributions():
    from scripts import v2_run_mdgen_length_readout as audit

    torsions = np.array([[np.pi-.1],[np.pi+.1]])
    result = audit.direct_score("T02",torsions,np.array([-np.pi]))
    assert result["draw0"] == pytest.approx(2*np.sin(.05))
    assert result["ensemble"] == pytest.approx(2*np.sin(.05) - .5*np.sin(.1))
    scalar = audit.direct_score("T11",np.array([[0.,4.],[2.,8.]]),np.array([1.,6.]))
    assert scalar == {"draw0":1.5,"ensemble":.75}
