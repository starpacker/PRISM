import pickle

import numpy as np
import pytest

from prism.v2.fastfolding_clock_link import read_linked_frame


def _pdb_frame():
    return "".join(
        f"ATOM  {i:5d} {'CA':>4s} ALA A{i:4d}    {x:8.3f}{0.:8.3f}{0.:8.3f}"
        "  1.00  0.00           C  \n"
        for i, x in enumerate((0., 3.8, 6.2), start=1)
    ).encode()


def _sidecar(x, residues=(1, 2, 3)):
    return pickle.dumps({
        "bb_positions": np.array([(v, 0., 0.) for v in x]),
        "bb_mask": np.ones(3),
        "aatype": np.zeros(3, dtype=int),
        "residue_index": np.array(residues),
        "chain_index": np.full(3, 26, dtype=int),
    }, protocol=5)


def test_clock_link_requires_geometry_and_topology_at_exact_time():
    frame = _pdb_frame()
    clock_filename = "protein_frame10020_4200ps.pkl"
    xyz, error = read_linked_frame(
        frame, frame, _sidecar((4., 7.8, 10.2)), clock_filename,
        raw_index=20, index_offset=10000, step_ps=200, first_time_ps=200,
        tolerance_angstrom=.005,
    )
    assert xyz.shape == (3, 3)
    assert error < 1e-10

    for bad_name in ("protein_frame10020_4400ps.pkl", "protein_frame10021_4200ps.pkl"):
        with pytest.raises(ValueError, match="clock"):
            read_linked_frame(
                frame, frame, _sidecar((4., 7.8, 10.2)), bad_name,
                raw_index=20, index_offset=10000, step_ps=200, first_time_ps=200,
                tolerance_angstrom=.005,
            )
    with pytest.raises(ValueError, match="geometry"):
        read_linked_frame(
            frame, frame, _sidecar((4., 7.8, 10.3)), clock_filename,
            raw_index=20, index_offset=10000, step_ps=200, first_time_ps=200,
            tolerance_angstrom=.005,
        )
    with pytest.raises(ValueError, match="identity"):
        read_linked_frame(
            frame, frame, _sidecar((4., 7.8, 10.2), residues=(1, 2, 5)), clock_filename,
            raw_index=20, index_offset=10000, step_ps=200, first_time_ps=200,
            tolerance_angstrom=.005,
        )


def test_clock_link_rejects_non_numpy_pickle_globals():
    malicious_type = pickle.dumps(Exception("no constructor needed"))
    with pytest.raises(ValueError, match="pickle"):
        read_linked_frame(
            _pdb_frame(), _pdb_frame(), malicious_type, "protein_frame10020_4200ps.pkl",
            raw_index=20, index_offset=10000, step_ps=200, first_time_ps=200,
            tolerance_angstrom=.005,
        )


def test_clock_link_normalizes_protonated_histidine_names():
    frame = _pdb_frame().replace(b'ALA', b'HIE')
    sidecar = pickle.dumps({
        'bb_positions': np.array([(v,0.,0.) for v in (0.,3.8,6.2)]),
        'bb_mask':np.ones(3),'aatype':np.full(3,8),
        'residue_index':np.arange(1,4),'chain_index':np.full(3,26)},protocol=5)
    xyz,error=read_linked_frame(frame,frame,sidecar,'protein_frame10000_200ps.pkl',
        raw_index=0,index_offset=10000,step_ps=200,first_time_ps=200,tolerance_angstrom=.005)
    assert xyz.shape==(3,3) and error<1e-10
