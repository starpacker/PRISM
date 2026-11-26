import h5py
import numpy as np
import pytest


def api():
    from prism import atom_data
    return atom_data


def sample_query(task, values, components=None):
    return api().Query(task=task, key="test", mask=np.array([1]), y=np.asarray(values, dtype=float),
                       event=task in (3, 5, 6, 7, 8, 9), components=components)


@pytest.mark.parametrize(("task", "values", "expected"), [
    (0, [1, 2, 3, 4], (True, 4.)),
    (3, [.24, .25, .3, .25], (True, 1.)),
    (3, [.25, .4, .4, .4], (False, 0.)),
    (7, [.0, .3, .3, 0], (True, 0.)),
    (5, [1, 0, 0, 0], (True, 1.)),
    (5, [0, 1, 1, 1], (True, 1.)),
    (5, [0, 1, 0, 1], (True, 0.)),
    (9, [.25, 0, .24, 0], (True, 1.)),
    (9, [.24, 0, 0, 0], (False, 0.)),
    (6, [0, .3, np.nan, .3], (False, 0.)),
])
def test_window_eligibility_and_dwell(task, values, expected):
    assert api().targets(None, sample_query(task, values), 0, 3) == expected


def test_order_distinguishes_ties_and_censoring():
    for values, expected in [
        ([[0, 0], [1, 0], [1, 1], [1, 1], [0, 1]], "A_first"),
        ([[0, 0], [0, 1], [1, 1], [1, 1], [1, 0]], "B_first"),
        ([[0, 0], [1, 1], [1, 1], [1, 1], [0, 0]], "tie"),
        ([[0, 0], [1, 0], [1, 1], [0, 1], [1, 0]], "neither"),
        ([[0, 0], [1, 0]], "right_censored"),
    ]:
        values = np.array(values)
        query = sample_query(8, values[:, 0] - values[:, 1], values)
        assert api().order_class(query, 0, 4) == expected
        assert api().targets(None, query, 0, 4) == (expected != "right_censored", float(expected == "A_first"))


def test_reference_segments_do_not_span_chain_breaks_or_loops():
    segments = api().reference_segments(np.array(list("CHHHHEEECCEEEEHHH")),
                                        np.array([0] * 12 + [1] * 5))
    assert [(kind, tuple(reg)) for kind, reg in segments] == [
        ("H", (1,2,3,4)), ("E", (5,6,7)), ("H", (14,15,16))]


def test_loader_reads_all_atoms_in_nm_and_freezes_query_masks(tmp_path):
    n = 32
    atoms = ["N", "CA", "C", "O", "H"]
    pdb, reference = [], []
    for r in range(n):
        for i, atom in enumerate(atoms):
            x, y, z = 2.5*(r % 8), 3.3*(r // 8), 0.15*i
            pdb.append(f"ATOM  {len(pdb)+1:5d} {atom:>4s} ALA A{r+11:4d}    "
                       f"{x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{0:6.2f}          {atom[0]:>2s}")
            reference.append([x, y, z])
    static = np.asarray(reference, np.float32)
    backbone = np.arange(len(pdb)).reshape(n,5)[:, :3]
    row = {"system":"fixture", "file":"fixture.h5", "backbone":backbone.tolist()}
    with h5py.File(tmp_path/row["file"], "w") as f:
        f.attrs["layout"] = "mdcath-only-protein-v1.0"
        g = f.create_group(row["system"])
        g.attrs["numProteinAtoms"], g.attrs["numResidues"] = len(pdb), n
        g.create_dataset("pdbProteinAtoms", data="\n".join(pdb).encode())
        for replica in (0,1):
            t = g.create_group(f"320/{replica}")
            raw = np.stack([static*(1 + k*.03 + replica*.4) for k in range(5)])
            t.create_dataset("coords", data=raw).attrs["unit"] = "Angstrom"
            t["dssp"] = np.full((5,n), b"H")
    a,b = api().load_traces(tmp_path,[row],[320],[0,1],frames=4)
    assert (a.protein, a.replica, b.replica, a.temp) == ("fixture",0,1,320)
    assert a.xyz.shape == (4,n*5,3) and a.xyz.dtype == np.float32
    assert a.elem.dtype.kind in "iu" and np.all((a.elem >= 0) & (a.elem < 16))
    assert np.array_equal(a.resid, np.repeat(np.arange(n), 5))
    assert len(a.residue_labels) == n and len(a.atom_labels) == n*5
    np.testing.assert_allclose(a.xyz[0], static/10, atol=1e-6)
    from prism.instability_data import make_geometry
    base = make_geometry(a.xyz[:,backbone],12)[2]
    for task in range(3):
        np.testing.assert_allclose(a.queries[task].y, base[:,task], atol=1e-6)
    for task in (4,5,6):
        qa,qb = [[q for q in t.queries if q.task == task] for t in (a,b)]
        assert len(qa) == 4 and [q.heldout for q in qa] == [False,False,False,True]
        assert [q.key for q in qa] == [q.key for q in qb]
        for u,v in zip(qa,qb,strict=True):
            np.testing.assert_array_equal(u.mask,v.mask)
            assert set(u.mask) == {0,1,2}
