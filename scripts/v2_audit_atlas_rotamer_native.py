"""Independently audit ATLAS χ1 first-passage eligibility, geometry and scores."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import tomllib

import mdtraj as md
import numpy as np
from Bio.SeqUtils import seq1

from scripts.v2_benchmark_task_coverage import _write


ARMS = ("persistence","climatology","var21","angular_markov","angular_duration","direct_hgb")
DRAWS = {"var21":3, "angular_markov":3, "angular_duration":3}
WIDTH, FUTURE = 21, 50
TOL_RAD = 1e-9


def basins(raw):
    """Explicit disjoint degree intervals in [-180,180), including both pieces of trans."""
    raw = np.asarray(raw)
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite raw angle")
    angles = (np.rad2deg(raw)+180.)%360. - 180.
    pad = np.rad2deg(1e-12)
    states = np.full(angles.shape, -1, dtype=np.int8)
    states[(-105.-pad<=angles)&(angles<=-15.+pad)] = 0
    states[(15.-pad<=angles)&(angles<=105.+pad)] = 1
    states[np.abs(angles)>=135.-pad] = 2
    return states


def projected_dihedral(xyz):
    """Signed torsion from the two outer bonds projected perpendicular to the directed central bond."""
    a,b,c,d = np.moveaxis(np.asarray(xyz,dtype=np.float64),1,0)
    axis = c-b
    length = np.linalg.norm(axis,axis=1)
    if np.any(length == 0):
        raise ValueError("degenerate central bond")
    axis = axis/length[:,None]
    left, right = a-b, d-c
    left -= np.sum(axis*left,axis=1)[:,None]*axis
    right -= np.sum(axis*right,axis=1)[:,None]*axis
    if np.any(np.linalg.norm(left,axis=1)==0) or np.any(np.linalg.norm(right,axis=1)==0):
        raise ValueError("collinear quartet cannot define chi1")
    return np.arctan2(np.sum(np.cross(axis,left)*right,axis=1),np.sum(left*right,axis=1))


def first_entry(states, initial):
    previous = -1
    for j, state in enumerate(states):
        if state != -1 and state != initial and previous == state:
            return j  # entry index j-1 in zero-origin array equals j in 1-based future leads
        previous = state
    return None


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def key(row):
    return tuple(row[k] for k in ("track","cluster","system","replica","query","origin"))


def circular_delta(a,b):
    difference = np.asarray(a)-b
    return float(np.max(np.abs(np.arctan2(np.sin(difference),np.cos(difference)))))


def check_recorded_sites(config_case, topology):
    # MDTraj independently supplies candidate quartets. Check the registry's static quantile rule.
    quartets, _ = md.compute_chi1(topology, periodic=False)
    eligible = []
    for quartet in quartets:
        atoms = [topology.top.atom(int(i)) for i in quartet]
        if len({a.residue.index for a in atoms}) != 1:
            continue
        counts = Counter(a.name for a in atoms[0].residue.atoms)
        if all(counts[a.name]==1 for a in atoms):
            eligible.append(tuple(int(i) for i in quartet))
    expected = [eligible[j] for j in sorted({len(eligible)//3,2*len(eligible)//3})] if eligible else []
    if [tuple(q["atom_indices"]) for q in config_case["queries"]] != expected:
        raise ValueError("static MDTraj χ1 quartets differ from the frozen target quantiles")
    for q in config_case["queries"]:
        atoms = [topology.top.atom(i) for i in q["atom_indices"]]
        if ([a.name for a in atoms] != q["atom_names"] or any(
                a.residue.index!=q["residue"] or a.residue.name!=q["residue_name"] for a in atoms)):
            raise ValueError("static χ1 atom metadata changed")


def reference_case(arguments):
    root, case = arguments
    pdb, trajectory = root/case["pdb"], root/case["xtc"]
    stat = trajectory.stat()
    if digest(pdb)!=case["pdb_sha256"] or dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)!=case["xtc_stat"]:
        raise ValueError("native source fingerprint changed")
    topology = md.load_pdb(str(pdb))
    sequence = "".join(seq1(r.name) for r in topology.top.residues)
    if sha256(sequence.encode()).hexdigest()!=case["seq_hash"]:
        raise ValueError("source sequence no longer matches the registration")
    check_recorded_sites(case,topology)
    atom_ids = sorted({i for q in case["queries"] for i in q["atom_indices"]})
    pos = {j:i for i,j in enumerate(atom_ids)}
    with md.open(str(trajectory)) as reader:
        n = len(reader)
        _, t, step0, _ = reader.read(n_frames=2, atom_indices=np.array(atom_ids,dtype=int))
        dt = float(t[1]-t[0])
        stride = round(100./dt)
        if dt<=0 or stride<1 or abs(dt*stride-100.)>1e-6:
            raise ValueError("native source cannot realize the 0.1 ns spacing")
        reader.seek(0)
        xyz, times, steps, _ = reader.read(n_frames=(n-1)//stride+1,stride=stride,atom_indices=np.array(atom_ids,dtype=int))
        if (len(xyz)!=(n-1)//stride+1 or not np.allclose(times,t[0]+100.*np.arange(len(xyz)),rtol=0,atol=.01)
                or not np.array_equal(steps,step0[0]+int(step0[1]-step0[0])*stride*np.arange(len(xyz)))):
            raise ValueError("sampled step number or physical timestamps leave the frozen grid")
    last = trajectory.stat()
    if (last.st_size,last.st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):
        raise ValueError("source changed while reading selected atoms")
    result = []
    drift = 0.
    wraps = 0
    for q in case["queries"]:
        ids = [pos[j] for j in q["atom_indices"]]
        theta = projected_dihedral(xyz[:,ids])
        official = md.compute_dihedrals(md.Trajectory(xyz[:,ids],topology=None), [[0,1,2,3]],periodic=False)[:,0]
        drift = max(drift,circular_delta(theta,official))
        state = basins(theta)
        wraps += np.count_nonzero((np.abs(np.diff(theta))>np.pi)&(state[:-1]==2)&(state[1:]==2))
        for left in range(0,len(theta)-WIDTH-FUTURE+1,WIDTH+FUTURE):
            origin = left+WIDTH-1
            a,b = state[origin-1:origin+1]
            initial = int(a) if a==b and a>=0 else None
            future = theta[origin+1:origin+1+FUTURE]
            event = None if initial is None else first_entry(state[origin+1:origin+1+FUTURE],initial)
            identity = dict(track=case["track"],cluster=case["cluster"],system=case["system"],replica=case["replica"],
                            query=q["id"],origin=origin)
            result.append((key(identity),initial,theta[left:origin+1],future,event))
    if drift>1e-5:
        raise ValueError(f"raw χ1 disagreement against MDTraj {drift}")
    remainder = len(xyz)%(WIDTH+FUTURE)
    sites = len(case["queries"])
    evidence = dict(track=case["track"],system=case["system"],cluster=case["cluster"],replica=case["replica"],
        raw_frames=n,step_ns=dt/1000,sampled_frames=len(xyz),sites=sites,native_angles=sites*len(xyz),
        candidate_windows=len(result),tail_frames_per_site=remainder,complete_prefix_incomplete_future=sites if remainder>=WIDTH else 0,
        incomplete_prefix=sites if 0<remainder<WIDTH else 0,trans_wrap_boundaries=int(wraps),max_vs_mdtraj_rad=drift)
    return result,evidence


def audit_controls(probabilities, onset):
    if set(probabilities)!=set(ARMS):
        raise ValueError("missing or unexpected CDF arm")
    truth = np.array([float(onset is not None and onset<=lead) for lead in range(1,FUTURE)])
    scores = {}
    total = 0
    for arm in ARMS:
        q = np.asarray(probabilities[arm],dtype=float)
        if (q.shape!=(DRAWS.get(arm,1),len(truth)) or not np.isfinite(q).all()
                or np.any(q<0) or np.any(q>1) or np.any(q[:,1:]<q[:,:-1])):
            raise ValueError(f"incomplete or invalid CDF for {arm}")
        if arm in DRAWS and np.any(q*32 != np.round(q*32)):
            raise ValueError("generated CDF not supported by 32 empirical draws")
        errors = [(curve-truth)**2 for curve in q]
        scores[arm] = {"onset_brier":sum(np.mean(e) for e in errors)/len(errors),
                       "terminal_brier":sum(e[-1] for e in errors)/len(errors)}
        total += q.size
    return scores,total


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1,5), default=4)
    args = parser.parse_args()
    get = lambda n: json.loads((args.run/n).read_bytes())
    cfg, summary = get("config.json"),get("summary.json")
    if (summary["failures"] or any(digest(args.run/n)!=h for n,h in summary["source_hashes"].items())
            or any(digest(Path(n))!=h for n,h in cfg["parents"].items())
            or cfg["schema"]!="prism-atlas-T03-chi1-first-passage-v1" or cfg["steps"]!=FUTURE
            or cfg["width"]!=WIDTH or cfg["cores_deg"]!=[-60,60,180] or cfg["core_half_width_deg"]!=45
            or cfg["seeds"]!=[20261128,20261129,20261130] or cfg["draws"]!=32):
        raise ValueError("T03 registration or numeric archive fingerprint differs")
    with gzip.open(args.run/"forecast.json.gz","rt") as h:
        forecast = json.load(h)
    with gzip.open(args.run/"raw.json.gz","rt") as h:
        raw = json.load(h)
    if forecast["failures"] or forecast["fit_sha256"]!=digest(args.run/"fit.json") or raw["forecast_sha256"]!=digest(args.run/"forecast.json.gz"):
        raise ValueError("prediction/truth archive lineage differs")
    predicted = {key(r):r for r in forecast["rows"]}
    scored = {key(r):r for r in raw["rows"]}
    if len(predicted)!=len(forecast["rows"]) or len(scored)!=len(raw["rows"]):
        raise ValueError("duplicate site-window in archived forecasts or outcomes")
    canonical_path = Path("data/splits/global_canonical.json")
    canonical = {r["system"]:r for r in json.loads(canonical_path.read_bytes())["systems"] if r["dataset"]=="ATLAS"}
    dev_cases = [c for c in cfg["cases"] if c["track"]!="train"]
    for c in dev_cases:
        r = canonical[c["system"]]
        role, rep = c["track"], c["replica"]
        if (r["split"]!=("validation" if role=="validation_protein" else "train") or r["cluster"]!=c["cluster"]
                or c["seq_hash"]!=r["seq_hash"] or rep!={"validation_protein":1,"validation_replica":2,"validation_replica_3":3}[role]):
            raise ValueError("development source is outside its canonical split or replica role")
    root = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    started, counts = perf_counter(), defaultdict(Counter)
    original, sources, grouped = Counter(), [], defaultdict(lambda: defaultdict(list))
    maxima = defaultdict(float)
    positive = defaultdict(set)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for computed,evidence in pool.map(reference_case, ((root,c) for c in dev_cases)):
            sources.append(evidence)
            role = evidence["track"]
            for k in ("native_angles","complete_prefix_incomplete_future","incomplete_prefix","trans_wrap_boundaries"):
                counts[role][k]+=evidence[k]
            maxima["independent_geometry_vs_mdtraj_rad"] = max(maxima["independent_geometry_vs_mdtraj_rad"],evidence["max_vs_mdtraj_rad"])
            for identity, basin, prefix, future, onset in computed:
                row = predicted.pop(identity)
                counts[role]["candidate_windows"]+=1
                if row["initial_basin"]!=basin or len(row["prefix"])!=WIDTH:
                    raise ValueError(f"native initial state or prefix length differs for {identity}")
                maxima["independent_geometry_vs_archived_prefix_rad"] = max(
                    maxima["independent_geometry_vs_archived_prefix_rad"],circular_delta(prefix,row["prefix"]))
                if basin is None:
                    counts[role]["ineligible_origin"]+=1
                    if "cdf" in row or identity in scored:
                        raise ValueError(f"ineligible forecast or score for {identity}")
                    continue
                ref = scored.pop(identity)
                if ref["initial_basin"]!=basin or ref["event_lead"]!=onset or len(ref["future_rad"])!=FUTURE:
                    raise ValueError(f"state, first qualifying entry or target length differs for {identity}")
                maxima["independent_geometry_vs_archived_future_rad"] = max(
                    maxima["independent_geometry_vs_archived_future_rad"],circular_delta(future,ref["future_rad"]))
                counts[role]["eligible"]+=1
                counts[role]["positive"]+=onset is not None
                if onset is not None:
                    positive[role].add(identity[1])
                    counts[role]["entry_at_lead_1"]+=onset==1
                    counts[role]["entry_at_lead_49"]+=onset==49
                metrics,cdf_values = audit_controls(row["cdf"],onset)
                counts[role]["cdf_values"]+=cdf_values
                counts[role]["score_values"]+=2*len(metrics)
                for arm,vals in metrics.items():
                    for stat,value in vals.items():
                        maxima["window_brier"]=max(maxima["window_brier"],abs(value-ref["scores"][arm][stat]))
                    grouped[role][identity[1]].append((arm,vals))
    if predicted or scored or max(maxima["independent_geometry_vs_archived_"+part+"_rad"] for part in ("prefix","future"))>TOL_RAD:
        raise ValueError("missing native windows or disagreeing archived dihedral values")
    rng = np.random.default_rng(20261202)
    pairs = (("angular_duration","angular_markov"),("angular_duration","var21"),("angular_duration","direct_hgb"),
             ("angular_markov","var21"),("var21","climatology"))
    for role,group in sorted(grouped.items()):
        result = summary["coverage"][role]
        counts[role]["clusters"] = len(group)
        counts[role]["positive_clusters"] = len(positive[role])
        counts[role]["coverage_gate_met"] = counts[role]["positive"]>=50 and len(positive[role])>=10
        if any(counts[role][a]!=result[b] for a,b in (("candidate_windows","registered"),("positive","events"),
                ("eligible","eligible"),("clusters","clusters"),("positive_clusters","positive_clusters"),("coverage_gate_met","gate"))):
            raise ValueError("coverage gates or denominators disagree with source records")
        for stat in ("onset_brier","terminal_brier"):
            means = {arm:np.array([np.mean([v[stat] for a,v in group[c] if a==arm]) for c in sorted(group)]) for arm in ARMS}
            draws = rng.integers(len(group),size=(5000,len(group)))
            archived_stats = result["scores"][stat]
            for arm,a in means.items():
                maxima["macro_brier"]=max(maxima["macro_brier"],abs(a.mean()-archived_stats["macro"][arm]))
                original["macro_brier"]+=1
            for left,right in pairs:
                delta = means[left]-means[right]
                ref = archived_stats["paired"][left+"-"+right]
                error = np.max(np.abs(np.asarray([delta.mean(),*np.percentile(delta[draws].mean(axis=1),[2.5,97.5])])
                                      -np.array([ref["mean"],*ref["ci95"]])))
                maxima["paired_mean_and_interval"]=max(maxima["paired_mean_and_interval"],error)
                original["paired_contrasts"]+=1
    if max(maxima[k] for k in ("window_brier","macro_brier","paired_mean_and_interval")) > 1e-13:
        raise ValueError(f"Brier or cluster interval disagrees: {maxima}")
    report = dict(schema="prism-independent-T03-native-audit-v1", elapsed_s=perf_counter()-started,
        audit_source_sha256=digest(Path(__file__)), summary_sha256=digest(args.run/"summary.json"),
        source_hashes=summary["source_hashes"], canonical_sha256=digest(canonical_path), workers=args.workers,
        angular_geometry="XTC sample clock and step directly checked with md.open; static MDTraj quartet inventory; signed dihedral via projected outer bonds",
        labels="piecewise intervals on [-180,180), trans core split at wrap; scan adjacent future states from lead 1; last possible onset lead 49",
        incomplete="candidate block is 21 prefix + 50 future frames; tails stratified by absent complete prefix or future, excluded from all scores",
        probabilities="finite monotone CDFs in all 49 columns, all registered seed counts; empirical CDFs on 1/32 lattice",
        full_raw_generated_paths_archived=False, max_abs_discrepancies=dict(maxima), compared=dict(original),
        by_track={k:dict(v) for k,v in counts.items()}, native_sources=sources)
    _write(args.out,report)
    print(len(sources),"native trajectories",report["by_track"],dict(maxima))


if __name__ == "__main__":
    main()
