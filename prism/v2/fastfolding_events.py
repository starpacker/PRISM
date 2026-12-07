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
    episodes, gaps, observations = [], [], []
    origin_confirmed = None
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
                observations.append(dict(source=origin,origin_confirmed=origin_confirmed,end=i,censoring='gap'))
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
                origin_confirmed = i
            elif label != origin:
                episodes.append(dict(source=origin, target=label, departure=departure,
                                     arrival=run_start, confirmed=i, path_frames=run_start-departure))
                observations.append(dict(source=origin,origin_confirmed=origin_confirmed,end=i+1,censoring=None))
                origin, departure = label, None
                origin_confirmed = i
    unresolved += pending_left
    right = None
    if origin is not None:
        right = dict(source=origin, departure=len(x) if departure is None else departure, end=len(x))
        observations.append(dict(source=origin,origin_confirmed=origin_confirmed,end=len(x),censoring='right'))
    return dict(episodes=episodes, right_censored=right, gap_censored=gaps,
                left_unresolved_frames=unresolved, observations=observations)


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
    return 1 + int(np.ceil(spec['dwell_ps']/step_ps))


def _first_dwell(mask, dwell):
    count=0
    for i,value in enumerate(mask):
        count=count+1 if value else 0
        if count==dwell:
            return i-dwell+1
    return None


def regional_pathway(regional_q, intermediate, dwell_frames, q_min):
    """Score ONE registered nonoverlapping episode, with frame-relative times.

    The caller must supply only the episode from its qualified unfolded origin
    to its qualified folded destination (or censoring boundary). Missing Q
    interrupts dwell. Intermediate entry requires the supplied basin mask at
    every dwell frame; simultaneous regional formation is retained as tied.
    """
    q=np.asarray(regional_q,float); intermediate=np.asarray(intermediate,bool)
    if (q.ndim!=2 or q.shape[1]!=3 or intermediate.shape!=(len(q),)
            or not isinstance(dwell_frames,(int,np.integer)) or isinstance(dwell_frames,bool)
            or dwell_frames<1 or not np.isfinite(q_min) or not 0<=q_min<=1):
        raise ValueError('Require frame-by-three Q, frame mask and positive integer dwell')
    valid=np.isfinite(q[:,0]) & np.isfinite(q[:,2])
    a=valid & (q[:,0]>=q_min); b=valid & (q[:,2]>=q_min)
    times=[_first_dwell(a,dwell_frames),_first_dwell(b,dwell_frames)]
    if any(t is None for t in times): order='UNRESOLVED'
    elif times[0]==times[1]: order='TIED'
    else: order='REGION_0_FIRST' if times[0]<times[1] else 'REGION_2_FIRST'
    entries=[_first_dwell(intermediate & a & ~b,dwell_frames),
             _first_dwell(intermediate & b & ~a,dwell_frames)]
    available=[(t,k) for k,t in enumerate(entries) if t is not None]
    entry,frame='UNRESOLVED',None
    if available:
        frame,k=min(available);entry=('REGION_0_ONLY','REGION_2_ONLY')[k]
    states={'REGION_0_ONLY':a & ~b,'REGION_2_ONLY':b & ~a,'BOTH':a & b,'NEITHER':valid & ~a & ~b}
    intermediate_entries={k:_first_dwell(intermediate & mask,dwell_frames) for k,mask in states.items()}
    exclusive_entry,exclusive_frame=entry,frame
    first_entries=[(t,k) for k,t in intermediate_entries.items() if t is not None]
    if first_entries: frame,entry=min(first_entries)
    return dict(exclusive_entry=exclusive_entry,exclusive_entry_frame=exclusive_frame,intermediate_entry_frames=intermediate_entries,formation_frames=times,order=order,competing_entry=entry,
                competing_entry_frame=frame,right_censored=any(t is None for t in times),
                missing_target_frames=int((~valid).sum()))


def target_bin(q, rmsd_nm, q_width, rmsd_width):
    """Zero-origin bins; never estimated from evaluation outcomes."""
    if not np.isfinite([q,rmsd_nm,q_width,rmsd_width]).all() or q_width<=0 or rmsd_width<=0:
        raise ValueError('Require finite targets and positive bin widths')
    return int(np.floor(q/q_width)),int(np.floor(rmsd_nm/rmsd_width))
