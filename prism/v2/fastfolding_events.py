"""Deterministic episode extraction; no file I/O or physical-clock assumptions."""
import numpy as np


def extract_episodes(labels, dwell_frames):
    """Extract alternating basin passages from a discrete label sequence.

    Labels 0/1 denote candidate unfolded/folded basin membership, -1 the
    intermediate region and -2 invalid/missing data. Entry requires a run of
    dwell_frames consecutive basin labels. A brief visit never establishes a
    new origin. Returning to the established origin resets the path departure
    to its last observed exit, even if that return is brief (recrossing rule).
    Invalid frames terminate observation and require a fresh qualified origin.

    Arrival is the first frame of the qualifying destination run; confirmed is
    its final dwell frame. Path length is arrival-departure, hence direct
    adjacent-basin passages have zero observed intermediate frames. These are
    observed episode counts, not a claim of statistical independence or ESS.
    """
    x = np.asarray(labels)
    if (not isinstance(dwell_frames, (int, np.integer)) or isinstance(dwell_frames, bool)
            or dwell_frames < 1 or x.ndim != 1 or not np.isin(x, [-2,-1,0,1]).all()):
        raise ValueError('Require one-dimensional labels in {-2,-1,0,1} and positive integer dwell')
    episodes, gaps = [], []
    origin = None
    departure = None
    run_label, run_start, run_length = None, 0, 0
    unresolved = 0
    pending_left = 0
    for i, label in enumerate(x):
        label = int(label)
        if label == -2:
            if origin is not None:
                gaps.append(dict(source=origin, departure=i if departure is None else departure, end=i))
            else:
                unresolved += pending_left
            origin, departure = None, None
            run_label, run_length, pending_left = None, 0, 0
            continue
        if origin is None:
            pending_left += 1
        elif label == origin:
            departure = None
        elif departure is None:
            departure = i
        if label in (0,1):
            if label == run_label:
                run_length += 1
            else:
                run_label, run_start, run_length = label, i, 1
        else:
            run_label, run_length = None, 0
        if run_length == dwell_frames:
            if origin is None:
                unresolved += pending_left - dwell_frames
                pending_left = 0
                origin = label
            elif label != origin:
                episodes.append(dict(source=origin, target=label, departure=departure,
                                     arrival=run_start, confirmed=i, path_frames=run_start-departure))
                origin, departure = label, None
    unresolved += pending_left
    right = None
    if origin is not None:
        right = dict(source=origin, departure=len(x) if departure is None else departure, end=len(x))
    return dict(episodes=episodes, right_censored=right, gap_censored=gaps,
                left_unresolved_frames=unresolved)


def geometry_observables(xyz_nm, reference_nm):
    """C-alpha geometry for a bounded chunk; inputs and outputs use nm.

    Native contacts: |i-j| >= 4 and reference distance < 0.8 nm;
    formation: distance <= 1.2 times its native distance. Regions are
    contiguous sequence thirds, with no secondary-structure interpretation.
    Empty contact sets yield NaN, never a zero-contact basin label.
    Reference must be a separately registered static native structure.
    This function neither selects nor validates a native reference.
    """
    x, ref = np.asarray(xyz_nm, dtype=float), np.asarray(reference_nm, dtype=float)
    if (x.ndim != 3 or x.shape[2] != 3 or ref.shape != x.shape[1:]
            or len(ref) < 4 or not np.isfinite(x).all() or not np.isfinite(ref).all()):
        raise ValueError('Require finite (frames,residues,3) and matching reference, >=4 residues')
    n, t = len(ref), len(x)
    centered = x - x.mean(axis=1, keepdims=True)
    target = ref - ref.mean(axis=0)
    u, _, vh = np.linalg.svd(centered.transpose(0,2,1) @ target)
    correction = np.broadcast_to(np.eye(3), (t,3,3)).copy()
    correction[:,2,2] = np.linalg.det(u @ vh)
    aligned = centered @ (u @ correction @ vh)
    pairs = np.array([(i,j) for i in range(n) for j in range(i+4,n)], dtype=int).reshape(-1,2)
    native_dist = np.linalg.norm(ref[pairs[:,0]]-ref[pairs[:,1]], axis=-1)
    pairs, native_dist = pairs[native_dist < .8], native_dist[native_dist < .8]
    formed = np.linalg.norm(x[:,pairs[:,0]]-x[:,pairs[:,1]], axis=-1) <= 1.2*native_dist
    regions = np.array_split(np.arange(n), 3)
    membership = np.empty(n, dtype=int)
    for k, indices in enumerate(regions):
        membership[indices] = k
    def contact_mean(mask):
        return formed[:,mask].mean(axis=1) if np.any(mask) else np.full(t,np.nan)
    regional_q = np.stack([contact_mean((membership[pairs[:,0]] == k) &
                                        (membership[pairs[:,1]] == k)) for k in range(3)], axis=1)
    cross_q = np.stack([contact_mean((membership[pairs[:,0]] == a) &
                                     (membership[pairs[:,1]] == b)) for a,b in ((0,1),(0,2),(1,2))], axis=1)
    local = []
    for indices in regions:
        local.append(np.linalg.norm(x[:,indices[3:]]-x[:,indices[:-3]], axis=-1).mean(axis=1)
                     if len(indices) > 3 else np.full(t,np.nan))
    return dict(q=contact_mean(np.ones(len(pairs),dtype=bool)),
                rg_nm=np.sqrt(np.mean(np.sum(centered**2, axis=-1), axis=1)),
                rmsd_nm=np.sqrt(np.mean(np.sum((aligned-target)**2,axis=-1),axis=1)),
                regional_q=regional_q, interregion_q=cross_q,
                regional_i_i3_distance_nm=np.stack(local,axis=1))


def basin_labels(q, rmsd_nm, valid, spec):
    """Apply registered fixed basin predicates; missing observations stay invalid."""
    q,r,valid=np.asarray(q),np.asarray(rmsd_nm),np.asarray(valid,dtype=bool)
    if q.ndim!=1 or q.shape!=r.shape or q.shape!=valid.shape:
        raise ValueError('Basin inputs require matching one-dimensional arrays')
    b=spec['basins']; labels=np.full(q.shape,-2,dtype=int)
    usable=valid & np.isfinite(q) & np.isfinite(r)
    labels[usable]=-1
    labels[usable & (q>=b['folded']['q_min']) & (r<=b['folded']['rmsd_nm_max'])]=1
    labels[usable & (q<=b['unfolded']['q_max']) & (r>=b['unfolded']['rmsd_nm_min'])]=0
    return labels


def physical_dwell_frames(step_ps, spec):
    if step_ps is None or not np.isfinite(step_ps) or step_ps<=0:
        raise ValueError('Verified positive physical clock required')
    return int(np.ceil(spec['dwell_ps']/step_ps))
