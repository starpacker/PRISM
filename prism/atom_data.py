"""Read-only, full-protein mdCATH trajectories and frozen task queries (nm, ns).

Query identity and masks use only the embedded reference PDB. Legacy global
targets retain their trajectory-specific frame-zero normalization. Regional
DSSP is anchored to the regular class in the shared reference PDB. Regional
contact edges come from frame zero of the evaluated replica within the two
fixed reference regions. Query labels are for scoring and observable baselines.
"""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import h5py
import mdtraj as md
import numpy as np

from prism.data import md_group, md_residue_keys, mdcath_pdb_records
from prism.instability_data import classify_dssp

TASKS = ("radius", "native_contact", "block_distance", "instability", "pair_distance",
         "pair_change", "network_loss", "regional_instability", "A_first", "recovery")
ELEMENTS = ("unknown", "H", "C", "N", "O", "S", "P", "F", "CL", "BR", "I", "SE", "FE", "ZN", "MG", "CA")


@dataclass
class Query:
    task: int
    key: str
    mask: np.ndarray
    y: np.ndarray
    event: bool
    heldout: bool = False
    composition_holdout: bool = False
    components: np.ndarray | None = None


@dataclass
class AtomTrace:
    xyz: np.ndarray
    elem: np.ndarray
    resid: np.ndarray
    protein: str
    replica: int
    temp: int
    queries: list[Query]
    atom_labels: tuple[str, ...]
    residue_labels: tuple[str, ...]

    @property
    def temperature(self):
        return self.temp


def _first_dwell(condition):
    """Index of first complete three-sample dwell within future-only samples."""
    starts = np.flatnonzero(condition[:-2] & condition[1:-1] & condition[2:])
    return int(starts[0]) if len(starts) else None


def order_class(query, time, horizon=16):
    """A_first, B_first, tie, neither, right_censored or ineligible at origin."""
    if time < 0 or horizon <= 0 or query.components is None:
        raise ValueError("ordered query requires two component series and a valid origin/horizon")
    window = query.components[time:time+horizon+1]
    if not len(window) or not np.isfinite(window[0]).all() or (window[0] >= .25).any():
        return "ineligible"
    future = window[1:]
    invalid = np.flatnonzero(~np.isfinite(future).all(axis=1))
    if len(invalid):
        future = future[:invalid[0]]
    a, b = (_first_dwell(series >= .25) for series in future.T)
    if a is None and b is None:
        return "neither" if len(future) == horizon else "right_censored"
    if a == b:
        return "tie"
    return "A_first" if b is None or (a is not None and a < b) else "B_first"


def targets(trace, query, time, horizon=16):
    """Return (scorable, target). Endpoint value or occurrence in (t, t+h].

    Binary scoring requires a complete observed future window for every class.
    For order tasks use order_class for the full competing-outcome label.
    """
    if time < 0 or horizon <= 0:
        raise ValueError("invalid decision time/horizon")
    window = query.y[time:time+horizon+1]
    if len(window) != horizon + 1 or not np.isfinite(window).all():
        return False, 0.
    if not query.event:
        return True, float(window[-1])
    if query.task == 8:
        outcome = order_class(query, time, horizon)
        return outcome not in ("ineligible", "right_censored"), float(outcome == "A_first")
    if query.task == 5:
        condition = window[1:] != window[0]
    elif query.task == 9:
        if window[0] < .25:
            return False, 0.
        condition = window[1:] < .25
    else:
        if window[0] >= .25:
            return False, 0.
        condition = window[1:] >= .25
    return True, float(_first_dwell(condition) is not None)


def reference_segments(codes, chains):
    """Contiguous helix/strand runs of at least three static residues."""
    boundaries = np.flatnonzero((codes[1:] != codes[:-1]) | (chains[1:] != chains[:-1])) + 1
    return [(str(codes[ix[0]]), ix) for ix in np.split(np.arange(len(codes)), boundaries)
            if len(ix) >= 3 and codes[ix[0]] in ("H", "E")]


def _metadata(domain, row):
    records = mdcath_pdb_records(domain)
    keys = md_residue_keys(records)
    resid = np.r_[0, np.cumsum([a != b for a, b in zip(keys[1:], keys[:-1], strict=True)])]
    if resid[-1]+1 != domain.attrs["numResidues"]:
        raise ValueError(f"residue count mismatch: {domain.name}")
    atom_names = [line[12:16].strip() for line in records]
    xyz = np.asarray([[line[p:p+8] for p in (30,38,46)] for line in records], np.float32)*.1
    elements = [line[76:78].strip().upper() for line in records]
    elem = np.array([ELEMENTS.index(e) if e in ELEMENTS else 0 for e in elements], np.int64)
    ca = np.flatnonzero(np.array(atom_names) == "CA")
    if not np.array_equal(resid[ca], np.arange(resid[-1]+1)):
        raise ValueError(f"C-alpha inventory mismatch: {domain.name}")
    if "backbone" in row and not np.array_equal(np.array(row["backbone"])[:,1], ca):
        raise ValueError("reference disagrees with frozen C-alpha indices")
    residue_labels = tuple(f"{keys[i][0]}:{keys[i][1].strip()}:{records[i][17:20].strip()}:{keys[i][2]}" for i in ca)
    atom_labels = tuple(f"{residue_labels[r]}:{name}" for r, name in zip(resid, atom_names, strict=True))
    # Rebuild only the static backbone; keep the complete coordinate inventory for model input.
    top = md.Topology()
    chain_ids, coords = [], []
    for i, name in enumerate(atom_names):
        if i == 0 or resid[i] != resid[i-1]:
            if i == 0 or keys[i][:2] != keys[i-1][:2] or np.linalg.norm(xyz[ca[resid[i]]] - xyz[ca[resid[i]-1]]) > .55:
                chain = top.add_chain()
            res = top.add_residue(records[i][17:20].strip(), chain)
            chain_ids.append(chain.index)
        if name in ("N", "CA", "C", "O", "OT1", "O1"):
            normal = "O" if name in ("OT1", "O1") else name
            top.add_atom(normal, md.element.get_by_symbol(normal[0]), res)
            coords.append(xyz[i])
    codes = md.compute_dssp(md.Trajectory(np.asarray(coords)[None], top), simplified=True)[0]
    return ca, xyz[ca], elem, resid, atom_labels, residue_labels, reference_segments(codes,np.asarray(chain_ids))


def _plans(ref, segments):
    """Build static pair, two-region network, secondary-structure and order queries."""
    n = len(ref)
    left, right = np.triu_indices(n, 4)
    dist = np.linalg.norm(ref[left] - ref[right], axis=-1)
    pairs = []
    for target in (.65,.75,.85,.95):
        # Distinct pairs with native distances on both sides of the contact boundary.
        for j in np.argsort(abs(dist-target), kind="stable"):
            pair = (int(left[j]), int(right[j]))
            if pair not in pairs:
                pairs.append(pair)
                break

    # Disjoint sequence blocks define the endpoints; within a query both
    # endpoints must contain at least one cross-block contact in the static PDB.
    blocks = np.array_split(np.arange(n), max(2, (n+7)//8))
    membership = np.empty(n,int)
    for i, block in enumerate(blocks):
        membership[block] = i
    network = []
    for i,j in combinations(range(len(blocks)),2):
        count = np.count_nonzero((membership[left] == i) & (membership[right] == j) & (dist < .8))
        if count:
            network.append((-count, i, j))
    networks = [(blocks[i],blocks[j]) for _,i,j in sorted(network)[:4]]
    # Prefer the longest runs and interleave helix and strand so both can be queried.
    helix, strand = (sorted([s for s in segments if s[0] == code],key=lambda s:(-len(s[1]),s[1][0]))
                     for code in ("H","E"))
    picked = [s for i in range(max(len(helix),len(strand))) for group in (helix,strand)
              if i < len(group) for s in (group[i],)][:4]
    # Keep the held-out region out of training order questions as well.
    ordered = [*combinations(range(max(0,len(picked)-1)),2)][:3]
    if len(picked) >= 2:
        ordered.append((len(picked)-2,len(picked)-1))
    return pairs, networks, picked, ordered


def _queries(ca, dssp, resid, plans):
    pairs, networks, regions, ordered = plans
    n = ca.shape[1]
    centered = ca - ca.mean(1,keepdims=True)
    radial = np.linalg.norm(centered,axis=-1)
    radius = np.sqrt((radial**2).mean(1))
    blocks = np.array_split(np.arange(n), 12)
    centers = np.stack([ca[:,k].mean(1) for k in blocks],axis=1)
    sep = np.linalg.norm(np.diff(centers,axis=1),axis=-1).mean(1)
    i, j = np.triu_indices(n,4)
    native = np.linalg.norm(ca[0,i]-ca[0,j],axis=-1) < .8
    i,j = i[native],j[native]
    if not len(i):
        raise ValueError("no native contacts")
    retained = np.linalg.norm(ca[:,i]-ca[:,j],axis=-1) < .8
    base = (radius/radius[0]-1,retained.mean(1),sep/max(.01,sep[0])-1,classify_dssp(dssp))
    masks = np.ones(len(resid),np.int8)
    queries = [Query(task,TASKS[task],masks,y.astype(np.float32), task==3) for task,y in enumerate(base)]

    def add(task, tag, a, b, y, hold, composition=False, components=None):
        roles = np.zeros(n,np.int8)
        roles[a] = 1
        if b is not None:
            roles[b] = 2
        queries.append(Query(task, f"{TASKS[task]}/{tag}", roles[resid], np.asarray(y,np.float32),
                             task >= 5, hold, composition, components))

    for k,(a,b) in enumerate(pairs):
        d = np.linalg.norm(ca[:,a]-ca[:,b],axis=-1)
        for task,y in ((4,d),(5,d < .8)):
            add(task,f"{a}-{b}",a,b,y,k == len(pairs)-1)
    for k,(a,b) in enumerate(networks):
        selected = (i >= a[0]) & (i <= a[-1]) & (j >= b[0]) & (j <= b[-1])
        loss = 1 - retained[:,selected].mean(1) if selected.any() else np.full(len(ca),np.nan)
        add(6, f"{a[0]}-{a[-1]}_{b[0]}-{b[-1]}", a,b,loss,k == len(networks)-1)
    losses, tags = [], []
    for k,(code,region) in enumerate(regions):
        same = np.isin(dssp[:,region], [b"H",b"G",b"I"] if code == "H" else [b"E",b"B"])
        loss = (1 - same.mean(1)).astype(np.float32)
        tag = f"{code}{region[0]}-{region[-1]}"
        losses.append(loss)
        tags.append(tag)
        for task in (7,9):
            add(task,tag,region,None,loss,k == len(regions)-1,task == 9 and code == "E")
    for k,(a,b) in enumerate(ordered):
        comp = np.stack([losses[a],losses[b]],axis=1)
        add(8,f"{tags[a]}_{tags[b]}",regions[a][1],regions[b][1],comp[:,0]-comp[:,1],
            k == len(ordered)-1, components=comp)
    return sorted(queries,key=lambda q:q.task)


def load_traces(root, rows, temperatures, replicas, frames=101):
    """Iterate one real trajectory at a time. Only requested raw frames are read."""
    if frames <= 0:
        raise ValueError("frames must be positive")
    temperatures, replicas = tuple(temperatures), tuple(replicas)
    for row in rows:
        with h5py.File(Path(root)/row["file"], "r") as f:
            domain = md_group(f)
            ca, ref, elem, resid, atoms, residues, segments = _metadata(domain,row)
            plans = _plans(ref,segments)
            for temp in temperatures:
                for replica in replicas:
                    tr = domain[str(temp)][str(replica)]
                    source = tr["coords"]
                    if (source.attrs.get("unit") != "Angstrom" or source.shape[1:] != (len(elem),3)
                            or tr["dssp"].shape != (source.shape[0],len(ca))):
                        raise ValueError(f"invalid trajectory schema: {tr.name}")
                    xyz = source[:frames].astype(np.float32,copy=False)
                    xyz *= .1
                    if not len(xyz) or not np.isfinite(xyz).all():
                        raise ValueError(f"invalid coordinates: {tr.name}")
                    queries = _queries(xyz[:,ca],tr["dssp"][:frames],resid,plans)
                    yield AtomTrace(xyz,elem,resid,row["system"],int(replica),int(temp),queries,atoms,residues)
