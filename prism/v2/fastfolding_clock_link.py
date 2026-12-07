"""Verify an explicit clock-labelled export against the original local PDB frames."""

from collections import defaultdict
from importlib import import_module
import io
import pickle
import re
import string

from Bio.SeqUtils import seq1
import numpy as np

from prism.v2.fastfolding_audit import _pdb_atom_keys


_TIME_FILE = re.compile(r"protein_frame(\d+)_(\d+)ps\.pkl")
_AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
_CHAIN_ORDER = string.ascii_letters + string.digits + " "


class _FeatureArrays(pickle.Unpickler):
    """Admit only the array and container constructors used by these old exports."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "defaultdict"):
            return defaultdict
        if (module, name) == ("builtins", "list"):
            return list
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if name == "_frombuffer" and module in {"numpy.core.numeric", "numpy._core.numeric"}:
            return import_module(module)._frombuffer
        raise ValueError(f"Unsupported clock-sidecar pickle class: {module}.{name}")


def _ca_geometry(positions):
    return np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)


def read_linked_frame(pdb, reference_pdb, sidecar, sidecar_filename, *, raw_index,
                      index_offset, step_ps, first_time_ps, tolerance_angstrom):
    """Return PDB coordinates in Å only if time, topology and geometry agree."""
    match = _TIME_FILE.fullmatch(sidecar_filename)
    expected_time_ps = first_time_ps + raw_index * step_ps
    if not match or tuple(map(int, match.groups())) != (raw_index + index_offset, expected_time_ps):
        raise ValueError("Inconsistent clock filename")
    keys = _pdb_atom_keys(pdb)
    if keys != _pdb_atom_keys(reference_pdb):
        raise ValueError("PDB atom identity differs from the fixed reference topology")
    if len(sidecar) > 1_000_000:
        raise ValueError("Clock-sidecar pickle exceeds the expected small-feature size")
    try:
        features = _FeatureArrays(io.BytesIO(sidecar)).load()
    except (pickle.PickleError, EOFError, TypeError) as exc:
        raise ValueError("Invalid clock-sidecar pickle") from exc
    if not isinstance(features, dict):
        raise ValueError("Clock-sidecar pickle must contain feature arrays")

    xyz = np.array([[float(line[j:j + 8]) for j in (30, 38, 46)]
                    for line in pdb.splitlines() if line.startswith(b"ATOM  ")])
    ca_indices, residues, chains, residues_aa = [], [], [], []
    for i, (atom_residue, resname, atomname, _, _, _) in enumerate(keys):
        if atomname == b"CA":
            ca_indices.append(i)
            residues.append(int(atom_residue[1:5]))
            chains.append(_CHAIN_ORDER.index(atom_residue[:1].decode("ascii")))
            residues_aa.append(_AA_ORDER.index(seq1(resname.decode("ascii"), custom_map={"HSD":"H","HSE":"H","HSP":"H","HID":"H","HIE":"H","HIP":"H"})))
    identities = {"residue_index": residues, "chain_index": chains, "aatype": residues_aa,
                  "bb_mask": [1] * len(ca_indices)}
    if not ca_indices or any(not np.array_equal(features.get(key), value)
                             for key, value in identities.items()):
        raise ValueError("Clock-sidecar backbone identity differs from the PDB")
    reference_ca = np.asarray(features.get("bb_positions"), dtype=float)
    actual_ca = xyz[ca_indices]
    if reference_ca.shape != actual_ca.shape or not np.isfinite(reference_ca).all():
        raise ValueError("Invalid clock-sidecar backbone geometry")
    max_error = float(np.max(np.abs(_ca_geometry(reference_ca) - _ca_geometry(actual_ca))))
    if max_error > tolerance_angstrom:
        raise ValueError(f"Clock-sidecar C-alpha geometry differs by {max_error:.6g} Å")
    return xyz, max_error
