"""Independent physical and statistical audit of frozen ATLAS side-chain context routes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import tomllib

import joblib
import mdtraj as md
import numpy as np

from prism.v2.benchmark import benchmark_case
from prism.v2.benchmark_scores import circular_passage_cdf, score_passage_cdf
from prism.v2.labels import circular_initial_core
from prism.v2.taskspec import parse_task
from scripts import v2_audit_atlas_rotamer_native as native
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_replay_t03_taskspec import digest, dsl, json_file, rows_file

BASE = Path("results/benchmark/atlas_t03_context_v1")
OLD = Path("results/benchmark/atlas_t03_taskspec_v1")
SETTINGS = {"target_ema":(2,(1.,)),"time":(2,(.25,1.)),"space":(3,(1.,))}
ROLES = ("validation_protein","validation_replica","validation_replica_3")
ORIGINS = np.arange(20,1001-50,71)
SEEDS = (20261128,20261129,20261130)


def channels(angles, distance):
    return np.stack([np.sin(angles),np.cos(angles),distance],axis=-1)


def read_geometry(args):
    root, c, train = args
    if train != (c["track"]=="train" and c["replica"]==1):
        raise ValueError("source role not admitted")
    if not train and c["track"] not in ROLES:
        raise ValueError("development role required")
    pdb, xtc = root/c["pdb"], root/c["xtc"]
    info = xtc.stat()
    assert digest(pdb)==c["pdb_sha256"] and (info.st_size, info.st_mtime_ns)==(c["xtc_stat"]["size"],c["xtc_stat"]["mtime_ns"])
    ref = md.load_pdb(str(pdb))
    native.check_recorded_sites(c,ref)
    ids, assignments = set(), []
    for q in c["queries"]:
        quartet = q["atom_indices"]
        res = ref.top.atom(quartet[-1]).residue
        oxygen, = [a.index for a in res.atoms if a.name=="O"]
        assert q["packing_atoms"]==[quartet[-1],oxygen]
        v = ref.xyz[0,[quartet[-1],oxygen]].astype(float)
        length = np.sqrt(np.sum((v[1]-v[0])**2))
        assert abs(length-q["reference_nm"])<1e-14
        assignments.append((quartet,oxygen,length))
        ids.update(quartet+[oxygen])
    assert len(ids)==10
    for j,(quartet,oxygen,_) in enumerate(assignments):
        other,other_oxygen,_ = assignments[1-j]
        assert len(set(quartet+[oxygen]))==5 and len(set(quartet+[other[-1],other_oxygen]))==6
    ids = sorted(ids)
    with md.open(str(xtc)) as reader:
        _,time,steps,_ = reader.read(n_frames=2,atom_indices=np.array(ids))
        dt = float(np.diff(time)[0])
        stride = int(round(100/dt))
        assert dt*stride == 100. and (len(reader)-1)//stride+1==1001
        def segment(first, count):
            reader.seek(first*stride)
            xyz,t,s,_ = reader.read(n_frames=count,stride=stride,atom_indices=np.array(ids))
            frames = first + np.arange(count)
            assert np.allclose(t,time[0]+frames*100,rtol=0,atol=.01)
            assert np.array_equal(s,steps[0]+frames*stride*(steps[1]-steps[0]))
            return xyz.astype(float)
        if train:
            xyz = segment(0,1001)
        else:
            xyz = np.concatenate([segment(int(origin)-20,21) for origin in ORIGINS])
    assert xtc.stat().st_mtime_ns==info.st_mtime_ns
    theta, logs = [], []
    for quartet,oxygen,length in assignments:
        p = [ids.index(i) for i in quartet]
        theta.append(native.projected_dihedral(xyz[:,p]))
        distance = np.sqrt(np.sum((xyz[:,p[-1]]-xyz[:,ids.index(oxygen)])**2,axis=-1))
        logs.append(np.log(distance/length))
    return c, np.asarray(theta), np.asarray(logs), len(ids), ref.n_atoms


def compressed(batch, decay):
    moments = []
    for a in decay:
        value = batch[:,0].copy()
        for i in range(1,batch.shape[1]):
            value = a*value + (1-a)*batch[:,i-1]
        moments.append(value)
    return np.stack([*moments,batch[:,-1]],axis=1)


def check_fits(training, clusters, archived):
    max_error = 0.
    n_fit = 0
    for name,(d,halves) in SETTINGS.items():
        model = archived[name]
        decays = tuple(2**(-.1/h) for h in halves)
        assert decays==tuple(model.decays) and model.observed_frames==21
        assert model.cached_scalars==(len(halves)+1)*d and model.transition.mean.size==d
        designs, next_frames = [], []
        for c,angles,logs,_,_ in training:
            if c["cluster"] not in clusters:
                continue
            for theta,log in zip(angles,logs,strict=True):
                x = channels(theta,log)[:,:d]
                starts = np.arange(0,len(x)-21,5)
                designs.append(compressed(x[starts[:,None]+np.arange(21)],decays))
                next_frames.append(x[starts+21])
        h,y = np.concatenate(designs),np.concatenate(next_frames)
        n_fit = len(y)
        flat = h.reshape(-1,d)
        m,s = flat.mean(axis=0),flat.std(axis=0)
        x = np.column_stack((((h-m)/s).reshape(n_fit,-1),np.ones(n_fit)))
        y = (y-m)/s
        coef = np.linalg.solve(x.T@x/n_fit+np.eye(x.shape[1])*1e-4,x.T@y/n_fit)
        resid = y-x@coef
        tr = model.transition
        for a,b in ((m,tr.mean),(s,tr.scale),(coef,tr.coef),(resid.T@resid/n_fit,tr.noise@tr.noise.T)):
            max_error = max(max_error,float(np.max(np.abs(a-b))))
    if max_error>1e-10:
        raise ValueError(f"R1-only dynamics refit differs {max_error}")
    return n_fit,max_error


def run_model(model, history, noise):
    tr = model.transition
    d = len(tr.mean)
    current = compressed(history[...,:d],model.decays)
    states = np.repeat(current[:,None],noise.shape[1],axis=1)
    a = np.asarray(model.decays)[None,None,:,None]
    path = np.empty(noise.shape[:3])
    for t in range(noise.shape[2]):
        standardized = (states-tr.mean)/tr.scale
        x = standardized.reshape(*states.shape[:2],-1)
        y = (x@tr.coef[:-1]+tr.coef[-1]+noise[:,:,t,:d]@tr.noise.T)*tr.scale+tr.mean
        states[:,:,:-1] = a*states[:,:,:-1]+(1-a)*states[:,:,-1:]
        states[:,:,-1] = y
        path[:,:,t] = np.arctan2(y[...,0],y[...,1])
    return path


def independent_features(task, angles, log):
    x = channels(angles,log)
    cores = task.prediction.circular_cores.classify(angles)
    age = np.ones(len(x))
    for t in range(1,angles.shape[1]):
        age = np.where(cores[:,t]==cores[:,t-1],np.minimum(age+1,8),1)
    centered = x-x.mean(axis=1,keepdims=True)
    return np.column_stack((x[:,-1,:2],x[:,:,:2].mean(axis=1),x[:,-5:,:2].mean(axis=1),
        np.abs(2*np.sin(np.diff(angles)/2)).mean(axis=1),age,*[(cores==v).mean(axis=1) for v in (-1,0,1,2)],
        log[:,-1],log.mean(axis=1),log.std(axis=1),log[:,-1]-log[:,0],(centered[:,:,:2]*centered[:,:,2:]).mean(axis=1)))


def innovations(keys, seed):
    batch = []
    for key in keys:
        name = int.from_bytes(sha256(json.dumps(key).encode()).digest()[:4],"little")
        uv = np.random.default_rng([seed,name]).standard_normal((32,50,2))
        distance = np.random.default_rng([seed,name,8241]).standard_normal((32,50,1))
        batch.append(np.concatenate([uv,distance],axis=-1))
    return np.stack(batch)


def gate_fit(oof, state):
    by_cluster = Counter(r["cluster"] for r in oof)
    weight = np.array([1/by_cluster[r["cluster"]] for r in oof])
    weight /= weight.sum()
    x = np.array([r["features"] for r in oof])
    gain = np.array([r["gain"] for r in oof])
    mean = weight@x
    scale = np.sqrt(weight@(x-mean)**2)
    scale[scale==0] = 1
    x = (x-mean)/scale
    y = weight@gain
    coef = np.linalg.solve(x.T@(x*weight[:,None])+np.eye(x.shape[1])*.1, x.T@(weight*(gain-y)))
    scaler,ranker = state["gate"]
    err = max(float(np.max(np.abs(a-b))) for a,b in ((mean,scaler.mean_),(scale,scaler.scale_),(coef,ranker.coef_),(y,ranker.intercept_)))
    assert err<1e-10 and state["fixed"]==("space" if y>0 else "time")
    return mean,scale,coef,float(y),err


def check_case(record, models, source, *, training, gate=None, orig_digests=False):
    c,theta,logs,atom_count,full_atoms = record
    max_delta = Counter()
    counts = Counter()
    if not training:
        counts.update(physical_prefix_frames=len(ORIGINS)*21,
                      sum_source_topology_atom_counts=full_atoms,sum_audited_atom_counts=atom_count)
    for j, q in enumerate(c["queries"]):
        task = parse_task(dsl(q))
        pos = ORIGINS[:,None]-20+np.arange(21)
        angle = theta[j,pos] if training else theta[j].reshape(-1,21)
        own = logs[j,pos] if training else logs[j].reshape(-1,21)
        other = logs[1-j,pos] if training else logs[1-j].reshape(-1,21)
        keys = [(c["system"],c["replica"],int(o),q["id"]) for o in ORIGINS]
        which = np.array([circular_initial_core(task,p) is not None for p in angle])
        assert np.array_equal(which,[k in source for k in keys])
        keys = [k for k,v in zip(keys,which,strict=True) if v]
        counts["registered"] += len(which)
        counts["eligible"] += len(keys)
        if not len(keys): continue
        rows = [source[k] for k in keys]
        angle,own,other = angle[which],own[which],other[which]
        h,swap = channels(angle,own),channels(angle,other)
        assert np.array_equal(h[...,:2],swap[...,:2])
        counts["swap_changed_distance_prefix"] += int(np.any(own!=other,axis=1).sum())
        features = independent_features(task,angle,own)
        if training:
            assert all(r["cluster"]==c["cluster"] for r in rows)
            max_delta["oof_features"] = max(max_delta["oof_features"],float(np.max(abs(features-np.array([r["features"] for r in rows])))))
            truths = [benchmark_case(task,theta[j],k[2]).label for k in keys]
            assert [t.event for t in truths]==[r["event"] for r in rows]
        else:
            registered_angle = np.array([r["prefix"] for r in rows])
            max_delta["native_prefix_rad"] = max(max_delta["native_prefix_rad"],native.circular_delta(angle,registered_angle))
            choice = ((features-gate[0])/gate[1])@gate[2]+gate[3] > 0
            assert choice.tolist()==[r["use_space"] for r in rows]
            counts["gate_space"] += int(choice.sum())
        arms = ("time","space") if training else ("target_ema","time","space","swapped")
        scores = defaultdict(list)
        for n,seed in enumerate(SEEDS):
            eps = innovations(keys,seed)
            for arm in arms:
                mdl = models["space" if arm=="swapped" else arm]
                path = run_model(mdl,swap if arm=="swapped" else h,eps)
                probs = np.array([circular_passage_cdf(task,v,p) for v,p in zip(angle,path,strict=True)])
                if training:
                    scores[arm].append([score_passage_cdf(task,p,t) for p,t in zip(probs,truths,strict=True)])
                    continue
                expected = np.array([r["cdf"][arm][n] for r in rows])
                if not np.array_equal(probs,expected):
                    raise ValueError(f"native-independent generated probabilities differ {c['system']} {arm}")
                counts["branch_seed_cdfs"] += len(rows)
                if orig_digests:
                    length = other if arm=="swapped" else own
                    nominal = channels(registered_angle,length)[...,:mdl.transition.mean.size]
                    generated = mdl.generate_batch(nominal,eps[...,:mdl.transition.mean.size])
                    standard = np.arctan2(generated[...,0],generated[...,1])
                    assert all(sha256(v.tobytes()).hexdigest()==r["digests"][arm][n] for v,r in zip(standard,rows,strict=True))
                    max_delta["wrapped_generated_rad_vs_hash_verified_path"] = max(
                        max_delta["wrapped_generated_rad_vs_hash_verified_path"],native.circular_delta(path,standard))
                    counts["hash_verified_ensemble"] += len(rows)
            if not training:
                for k,(selected,r) in enumerate(zip(choice,rows,strict=True)):
                    branch = "space" if selected else "time"
                    assert r["cdf"][branch][n]==r["cdf"]["prefix_gate"][n]
                    assert r["digests"][branch][n]==r["digests"]["prefix_gate"][n]
                    counts["routed_seed_cdfs"] += 1
        if training:
            gain = np.mean(scores["time"],axis=0)-np.mean(scores["space"],axis=0)
            for arm,v in scores.items():
                max_delta["oof_scores"] = max(max_delta["oof_scores"],
                    float(np.max(np.abs(np.mean(v,axis=0)-[r["scores"][arm] for r in rows]))))
            max_delta["oof_gain"] = max(max_delta["oof_gain"],float(np.max(np.abs(gain-[r["gain"] for r in rows]))))
    return counts,max_delta


def summarize_reference(rows, reference, pairs, fixed):
    maximum = {"window":0.,"group_macro":0.,"paired":0.}
    counts = Counter()
    for role in ROLES:
        subset = [r for r in rows if r["track"]==role]
        groups = sorted({r["cluster"] for r in subset})
        published = reference["scores"][role]
        assert len(subset)==published["windows"] and len(groups)==published["clusters"]
        assert sum(r["event"] for r in subset)==published["positives"]
        assert sum(r["use_space"] for r in subset)==published["gate_space"]
        resamples = np.random.default_rng(20261202).integers(len(groups), size=(5000,len(groups)))
        arms = list(subset[0]["new_scores"])
        for metric in ("onset_brier","terminal_brier"):
            group_means = {}
            for arm in arms:
                grouped = defaultdict(list)
                for r in subset:
                    v = r["new_scores"][arm][metric]
                    maximum["window"] = max(maximum["window"],abs(v-r["scores"][arm][metric]))
                    counts["window_arm_metrics"] += 1
                    grouped[r["cluster"]].append(v)
                group_means[arm] = np.array([sum(grouped[g])/len(grouped[g]) for g in groups])
            group_means["r1_fixed"] = group_means[fixed]
            summary = published["metrics"][metric]
            for arm, vector in group_means.items():
                maximum["group_macro"] = max(maximum["group_macro"],abs(vector.mean()-summary["macro"][arm]))
                counts["macros"] += 1
            for a,b in pairs:
                dif = group_means[a]-group_means[b]
                target = summary["paired"][a+"-"+b]
                ci = np.quantile(np.mean(dif[resamples],axis=1), [.025,.975])
                maximum["paired"] = max(maximum["paired"],abs(dif.mean()-target["mean"]),float(np.max(np.abs(ci-target["ci95"]))))
                counts["ci95"] += 1
    assert max(maximum.values())<1e-12
    return maximum,dict(counts)


def main():
    if not __debug__:
        raise RuntimeError("run this independent audit with Python assertions enabled")
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,choices=range(1,5),default=4)
    args = ap.parse_args()
    wall = perf_counter()
    root = Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])
    cfg = json_file(BASE/"config.json")
    summary = json_file(BASE/"summary.json")
    files = summary["source_hashes"]
    assert not summary["failures"] and all(digest(BASE/k)==v for k,v in files.items())
    assert all(digest(Path(k))==v for k,v in cfg["files"].items())
    assert cfg["budgets"]=={"target_ema":4,"space":6,"time":6,"swapped":6,"var21":42}
    assert (cfg["width"],cfg["steps"],cfg["samples"],tuple(cfg["seeds"]))==(21,50,32,SEEDS)
    state = joblib.load(BASE/"fit.joblib")
    assert state["oof_sha256"]==digest(BASE/"oof.json.gz") and state["config_sha256"]==digest(BASE/"config.json")
    oof = rows_file(BASE/"oof.json.gz")["rows"]
    fit_source = {tuple(r["key"]):r for r in oof}
    gate = gate_fit(oof,state)
    ctrain = [c for c in cfg["cases"] if c["track"]=="train"]
    cdev = [c for c in cfg["cases"] if c["track"] in ROLES]
    assert len(cfg["cases"])==141 and len(ctrain)==30 and len(cdev)==111
    declared = cfg["folds"]
    assert declared==json_file(Path("results/benchmark/atlas_multitask_physical_torsion_v2.config.json"))["training_cluster_folds"]
    canonical = {c["system"]:c for c in json_file(Path("data/splits/global_canonical.json"))["systems"] if c["dataset"]=="ATLAS"}
    for c in cfg["cases"]:
        system = canonical[c["system"]]
        assert system["seq_hash"]==c["seq_hash"] and system["cluster"]==c["cluster"]
        assert system["split"]==("validation" if c["track"]=="validation_protein" else "train")
        assert c["replica"]=={"train":1,"validation_protein":1,"validation_replica":2,"validation_replica_3":3}[c["track"]]
    max_err = Counter()
    def accumulate(updates):
        for k,v in updates.items():
            max_err[k] = max(max_err[k],v)
    archive = rows_file(BASE/"forecast.json.gz")
    source = {tuple(r["key"]):r for r in archive["rows"]}
    registered = {tuple(r["key"]):r["eligible"] for r in archive["registered"]}
    assert archive["fit_sha256"]==digest(BASE/"fit.joblib") and len(registered)==len(archive["registered"])==3108
    assert len(source)==len(archive["rows"])==2961 and {k for k,v in registered.items() if v}==set(source)
    assert len(fit_source)==len(oof)==state["n_oof"]==815
    clusters = {c["cluster"] for c in ctrain}
    assert clusters==declared.keys()
    fold_evidence = []
    roles = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        training = list(pool.map(read_geometry,((root,c,True) for c in ctrain)))
        for f,record in state["folds"].items():
            held = {k for k,v in declared.items() if v==f}
            learned = clusters-held
            assert len(learned)==24 and len(held)==6 and learned==set(record["fitted"]) and held==set(record["held"])
            n,delta = check_fits(training,learned,record["models"])
            assert n==record["n_fit"]
            accumulate({"fit_moments_coefficients_covariance":delta})
            seen = Counter()
            fold_source = {k:r for k,r in fit_source.items() if r["fold"]==f}
            assert {r["cluster"] for r in fold_source.values()}==held
            for data in training:
                if data[0]["cluster"] in held:
                    count,errs = check_case(data,record["models"],fold_source,training=True)
                    seen.update(count)
                    accumulate(errs)
            assert seen["eligible"]==len(fold_source)
            fold_evidence.append(dict(fold=f,fit_groups=len(learned),held_groups=len(held),fit_windows=n,
                                      held_eligible=seen["eligible"],held_registrations=seen["registered"]))
        n,delta = check_fits(training,clusters,state["models"])
        assert n==state["n_fit"]
        accumulate({"fit_moments_coefficients_covariance":delta,"weighted_gate_parameters":gate[-1]})
        # No development reference coordinates have been read. Each XTC read below seeks to 21 permitted frames.
        for physical in pool.map(read_geometry,((root,c,False) for c in cdev)):
            c = physical[0]
            role = c["track"]
            count,errs = check_case(physical,state["models"],source,training=False,gate=gate,
                                    orig_digests=not roles[role]["eligible"])
            roles[role].update(count)
            roles[role]["native_sources"] += 1
            accumulate(errs)
        forecast_s = perf_counter()-wall
        if any(v>1e-5 for v in max_err.values()):
            raise ValueError(f"OOF parameters, decisions or native generated paths fail tolerance {max_err}")
        # All development forecasts above have completed. Only this second stage opens reference futures.
        results = rows_file(BASE/"raw.json.gz")["rows"]
        originals = {tuple(r["key"]):r for r in results}
        old_rows = rows_file(OLD/"forecasts.json.gz")["rows"]
        controls = {(r["system"],r["replica"],r["origin"],r["query"]):r["cdf"] for r in old_rows if r["initial_core"] is not None}
        assert originals.keys()==source.keys()==controls.keys()
        tasks = {(c["system"],c["replica"],q["id"]):parse_task(dsl(q)) for c in cdev for q in c["queries"]}
        checked = set()
        for windows,evidence in pool.map(native.reference_case,((root,c) for c in cdev)):
            for ident,initial,prefix,future,independent_lead in windows:
                role,cluster,system,replica,query,origin = ident
                key = (system,replica,origin,query)
                assert key not in checked
                checked.add(key)
                task = tasks[system,replica,query]
                case = benchmark_case(task,np.r_[prefix,future],20)
                assert registered[key]==(case is not None)
                if case is None:
                    assert initial is None
                    continue
                r = originals[key]
                onset = None if case.label.censored else case.label.event_frame-20
                assert onset==independent_lead and r["event"]==case.label.event
                assert (role,cluster)==(r["track"],r["cluster"]) and initial==source[key]["initial"]
                cdfs = controls[key] | source[key]["cdf"]
                assert set(cdfs)==set(r["scores"])
                r["new_scores"] = {a:{m:float(np.mean([score_passage_cdf(task,p,case.label,survival=s) for p in forecasts]))
                                        for m,s in (("onset_brier",True),("terminal_brier",False))}
                                     for a,forecasts in cdfs.items()}
        assert checked==registered.keys()
    stats,counts = summarize_reference(results,summary,cfg["pairs"],state["fixed"])
    assert all(r["branch_seed_cdfs"]==r["eligible"]*12 and r["routed_seed_cdfs"]==r["eligible"]*3 for r in roles.values())
    _write(args.out, dict(schema="prism-T03-context-independent-audit-v1",reference_summary_sha256=digest(BASE/"summary.json"),
        physical_implementation="Outer-bond projected dihedral, static N/CA/CB/sidechain-tip quartet and independently located O; "
            "21 legal native frames per development prefix; no future read until after all independent forecasts.",
        fitted_model_check="All five 24-cluster dynamics complements and all 30 training R1 refit from native geometry; "
            "separate ridge equations, whitening and innovation covariances; held-cluster OOF scores and balanced ridge gate replay.",
        target_fixed="Own/swapped use same query's sine/cosine, only the log distance and its static reference change. "
            "Own requires 5 atoms, swapped requires 6; native loader supplies both sites when measuring, independently of chosen arm.",
        budgets=cfg["budgets"],gate_inputs="The gate inspects the own-site distance and angular history. Persistent scalar budgets exclude "
            "the 21-frame initialization, static description, route computation and RNG; one gate choice is fixed per rollout.",
        finite_comparison="Full angular path tolerance is 1e-5 rad. For the first source in each development track, "
            "nominal generated angles are checked by on-disk per-seed SHA and compared in radians. CDFs checked for every development row.",
        folds=fold_evidence,full_r1_fit_windows=n,by_track={k:dict(v) for k,v in roles.items()},
        registered=len(registered),eligible=len(source),events=sum(r["event"] for r in results),max_abs=dict(max_err),
        scores_max_abs=stats,stats_counts=counts,input_hashes=files|{"migrated_forecasts":digest(OLD/"forecasts.json.gz"),
            "auditor":digest(Path(__file__)),"physical_reference":digest(Path(native.__file__))},
        costs=dict(workers=args.workers,training_refits_plus_development_prefixes_s=forecast_s,
                   reference_scoring_s=perf_counter()-wall-forecast_s),failures=[]))


if __name__=="__main__":
    main()
