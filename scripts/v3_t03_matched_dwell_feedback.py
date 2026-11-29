"""Cross the frozen T03 layouts with a signed-dwell physical feedback kernel."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mdtraj as md
import numpy as np

from prism.v2 import atlas
from prism.v2.operators import execute
from prism.v3 import t03_dwell_feedback as feedback
from prism.v3.angular_multistep import physics_brier
from scripts import v3_atlas_t03_layout_matrix as matrix
from scripts import v3_calibrate_t03_physical_paths as physical

DEST = matrix.DEST.with_name("atlas_v3_t03_matched_dwell_feedback_v1")
CONFIG, BLOCKS, FIT, CAL, PRED, RAW, SUMMARY, AUDIT = (DEST / n for n in (
    "config.json", "r1_blocks.json.gz", "fit.json.gz", "calibration.json.gz", "forecasts.json.gz",
    "scores.json.gz", "summary.json", "audit.json"))
digest, read, write = matrix.digest, matrix.read, matrix.write
readz, seal, committed = physical.readz, physical.artifact.seal, physical.artifact.committed
parent, pointer = matrix.parent, matrix.pointer
old_dwell = physical.old.previous
PHYSICAL_ROLES = ("base", "feedback")
BASE = HEADS = None


def freeze():
    existing, _, cohort = matrix.registered()
    original = physical.registered()
    fit, cal = original["fit_groups"], original["calibration_groups"]
    if (set(fit) & set(cal) or set(fit) | set(cal) != {r["cluster"] for r in cohort["train"]}
            or original["rollout"]["draws"] != existing["draws"]):
        raise ValueError("physical calibration and layout matrices use different groups or sample counts")
    inputs = (Path(__file__).resolve().relative_to(Path.cwd()), Path(feedback.__file__),
        Path(matrix.__file__), Path(physical.__file__), matrix.CONFIG, matrix.PREFIX, physical.CONFIG,
        physical.MODEL, physical.FIT, physical.PRED, old_dwell.PREFIX)
    write(CONFIG, dict(commit=physical.artifact.support.git("rev-parse", "HEAD"),
        source_sha256={str(p): digest(p) for p in inputs}, fit_clusters=fit, calibration_clusters=cal,
        source_overlap="Canonical R1 sequences and source clusters, 96 fit and 24 held physical calibration. "
                       "Fold membership is identical to the base dwell model's original membership. "
                       "The archived layout selector was trained on the full R1 set; its selection is held fixed. "
                       "The independent development windows have previously been exposed. Final confirmation excluded.",
        rollout=original["rollout"], leads=original["equilibrium_leads"],
        thresholds=original["jump_thresholds"], calibration_seeds=original["calibration_seeds"],
        layouts=existing["arms"], comparisons=existing["primary_comparisons"],
        minimum_effect=existing["minimum_brier"], max_reversal=.1, bootstrap_seed=existing["bootstrap_seed"],
        bootstrap_draws=existing["bootstrap_draws"], outcome_sha256=existing["outcomes_sha256"],
        fit_hop=2, scale_grid=[0.,.5,1.], state_bytes=32, time_half_life_ns=.2,
        tolerance_nm=existing["tolerance_nm"], historical_matrix_seeds=existing["seeds"],
        novelty="Three inherited causal scalars: current angle, signed observed/lower-bound age and slow .6 ns mobility. "
                "One extra float64 is either .2 ns mobility or a named current auxiliary measurement. "
                "Changes to angular departure odds use the current extra value. Auxiliary increments condition "
                "on the retained state and generated next angle, with independent innovation. "
                "Destination and angular emission stay frozen. Zero feedback is an exact base ablation.",
        calibration="Use the 24 held R1 groups' free angular path occupancy and jump-count Brier averaged "
                    "equally over clusters and the five frozen layout policies. Use raw physical windows, no task labels. "
                    "Select one shared strength for all operator types and layouts, breaking ties toward zero.",
        evaluation="Original ATLAS T03 49 onset Brier leads, 21 allowed frames, 0.1 ns grid and 5 ns horizon. "
                   "All three development tracks separately. Report common matched support and exact time fallback. "
                   "Use original task and 0.01 minimum effect. Use the inherited dwell innovations for exact "
                   "path parity. Historical matrix references retain their archived innovations."))


def registered():
    cfg = read(CONFIG)
    if any(digest(Path(k)) != h for k,h in cfg["source_sha256"].items()):
        raise ValueError("frozen dwell feedback data or code changed")
    return cfg


def r1_group(argument):
    cfg, case, sites = argument
    tick = perf_counter()
    if (case["track"], case["replica"]) != ("train", 1):
        raise ValueError("only native R1 may contribute fit or calibration paths")
    root = parent.deploy.source_root()
    replica, stride = parent.base.kernel.geometry(root, case)
    observed, horizon = cfg["rollout"]["history"], cfg["rollout"]["horizon"]
    coordinates = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    reference = replace(coordinates, xyz_nm=md.load_pdb(str(root / case["pdb"])).xyz.astype(float))
    tasks = [("T03", parent.parse_task(parent.base.rotamer_dsl(site))) for site in sites]
    bank, kinds, traces, anchors, targets = parent.physical_tables(reference, coordinates, tasks)
    contexts = parent.static_context(reference, tasks, bank, kinds)
    manual = [matrix.manual_support(reference, coordinates, site, cfg["tolerance_nm"]) for site in sites]
    groups = []
    for i, ((_, task),(target, ref), context) in enumerate(zip(tasks, targets, contexts, strict=True)):
        _, family, static = old_dwell.earlier.node_context(task.observable, reference, ref)
        finite = parent.rule_choices(kinds, context[1], context[2], parent.CFG["near_nm"])[1][parent.FINITE["T03"]]
        windows = []
        for origin in parent.coverage.window_origins(coordinates.n_frames, observed, horizon):
            indices = np.arange(origin-observed+1, origin+horizon+1)
            prefix = indices[:observed]
            data, mask = parent.features(task, target[prefix], traces[:, prefix], kinds, anchors, context)
            proposals = pointer.factor.propose_regions(data["attention"], kinds, mask, pointer.REGION["attention"])
            _, candidate, _ = pointer.factor.select_operator(data["attention"], proposals, pointer.TYPE["attention"])
            selected = dict(time=None, **manual[i], finite=(bank[finite].node, anchors[finite], traces[finite]),
                learned=(bank[candidate.candidate].node, anchors[candidate.candidate], traces[candidate.candidate]))
            peers = {}
            for role, value in selected.items():
                if value is not None:
                    node, anchor, trace = value
                    peers[role] = dict(kind=node.op, anchor=float(anchor), trace=trace[indices[observed-1:]].tolist(),
                        atoms=parent.atom_snapshot(node, reference), program=repr(node))
            windows.append(dict(origin=origin,target=target[indices].tolist(),peers=peers))
        groups.append(dict(query=task.id, static=static.tolist(), family=family, windows=windows))
    if parent.coverage._tag(replica.path) != case["xtc_stat"]:
        raise ValueError("R1 trajectory changed")
    return dict(cluster=case["cluster"], queries=groups), perf_counter()-tick


def extract(workers):
    cfg = registered()
    committed(CONFIG)
    _, original, cohort = matrix.registered()
    root = parent.deploy.source_root()
    jobs = ((cfg,c,parent.base.rotamer.native_queries(root,c)) for c in cohort["train"])
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=pointer.install, initargs=(original,)) as pool:
        parts = list(pool.map(r1_group,jobs))
    rows = [r for r,_ in parts]
    if len(rows)!=120 or sum(len(q["windows"]) for r in rows for q in r["queries"])!=3360:
        raise ValueError("unexpected physical path coverage on R1")
    seal(BLOCKS,dict(config_sha256=digest(CONFIG),rows=rows,wall_s=perf_counter()-start,
                     worker_s=sum(s for _,s in parts)))
    print("R1 projected blocks",len(rows),"groups and 3360 windows",flush=True)


def blocks(cfg):
    data = readz(BLOCKS)
    if data["config_sha256"] != digest(CONFIG):
        raise ValueError("physical block provenance changed")
    by_cluster = {r["cluster"]: r for r in data["rows"]}
    if set(by_cluster) != set(cfg["fit_clusters"]) | set(cfg["calibration_clusters"]):
        raise ValueError("physical block memberships changed")
    return by_cluster


def training_rows(block):
    """Deduplicate operator programs within an origin before fitting physical models."""
    for query in block["queries"]:
        for window in query["windows"]:
            yield query, window, None
            programs = {p["program"]: p for p in window["peers"].values()}
            for peer in programs.values():
                yield query, window, peer


def fit():
    cfg = registered()
    committed(CONFIG,BLOCKS)
    archive = blocks(cfg)
    base = old_dwell.joblib.load(physical.MODEL)
    groups = defaultdict(list)
    history = cfg["rollout"]["history"]
    start = perf_counter()
    for cluster in cfg["fit_clusters"]:
        for query, row, peer in training_rows(archive[cluster]):
            kind = None if peer is None else peer["kind"]
            groups[kind].append((query,row,peer))
    results, counts = {}, {}
    for kind, batch in groups.items():
        paths = np.asarray([r["target"] for _,r,_ in batch])
        peers = None if kind is None else np.asarray([p["trace"] for _,_,p in batch])
        static = np.asarray([q["static"] for q,_,_ in batch])
        family = np.asarray([q["family"] for q,_,_ in batch])
        anchors = None if kind is None else np.asarray([p["anchor"] for _,_,p in batch])
        state = feedback.initialize(paths[:,:history],base,None if peers is None else peers[:,0])
        records = []
        for lead, theta in enumerate(paths[:,history:].T):
            following = None if peers is None else peers[:,lead+1]
            if lead % cfg["fit_hop"] == 0:
                records.append((state,theta,following))
            state = feedback.advance(state,theta,following,base)
        states, theta = (np.concatenate(x) for x in zip(*[(s,t) for s,t,_ in records],strict=True))
        following = None if peers is None else np.concatenate([p for _,_,p in records])
        anchor = None if anchors is None else np.tile(anchors,len(records))
        results[kind or "time"] = feedback.fit(kind,states,np.tile(static,(len(records),1)),
            np.tile(family,len(records)),anchor,theta,following,base)
        counts[kind or "time"] = len(theta)
    seal(FIT,dict(config_sha256=digest(CONFIG),data_sha256=digest(BLOCKS),models=results,
                  transitions=counts,fit_clusters=len(cfg["fit_clusters"]),wall_s=perf_counter()-start))
    print("T03 physical feedback fits",counts,flush=True)


def init_generation():
    global BASE,HEADS
    BASE = old_dwell.joblib.load(physical.MODEL)
    HEADS = readz(FIT)["models"]


def uniform(identity, seed, cfg):
    rc = cfg["rollout"]
    angles = old_dwell.earlier.phase_draws(identity,seed,rc["draws"],rc["horizon"])[0]
    peer = np.random.default_rng(parent.seed_for(*identity,seed,"dwell-peer")).standard_normal(angles.shape[:-1])
    return angles,peer


def path_stats(cfg, paths, initial):
    return physical.occupancy_and_jumps(paths,initial,leads=cfg["leads"],thresholds=cfg["thresholds"])


def calibration_group(job):
    cfg, row = job
    tick = perf_counter()
    cells = defaultdict(list)
    history = cfg["rollout"]["history"]
    for query in row["queries"]:
        for window in query["windows"]:
            for role in cfg["layouts"]:
                peer = window["peers"].get(role)
                kind = None if peer is None else peer["kind"]
                cells[role,kind].append((query,window,peer))
    choices = defaultdict(lambda: defaultdict(list))
    for (role,kind), cases in cells.items():
        q, w, p = zip(*cases,strict=True)
        blocks = np.asarray([a["target"] for a in w])
        static, family = np.asarray([a["static"] for a in q]), np.asarray([a["family"] for a in q])
        observed = blocks[:,:history]
        sample = None if kind is None else np.asarray([a["trace"][0] for a in p])
        anchors = None if kind is None else np.asarray([a["anchor"] for a in p])
        state = feedback.initialize(observed,BASE,sample)
        truth = path_stats(cfg,blocks[:,None,history:],state[:,0])
        for seed in cfg["calibration_seeds"]:
            draws,noise = (np.stack(a) for a in zip(*[uniform((row["cluster"],a["query"],b["origin"]),
                                            seed,cfg) for a,b in zip(q,w,strict=True)],strict=True))
            for strength in cfg["scale_grid"]:
                paths = feedback.generate(BASE,HEADS[kind or "time"],kind,state,static,family,draws,noise,
                                          anchors=anchors,strength=strength)
                occup, jump = physics_brier(path_stats(cfg,paths[...,0],state[:,0]),truth)
                choices[str(strength)][role].extend(np.column_stack((occup,jump)).tolist())
    result = {scale:{role:dict(n=len(values),score=np.mean(values,axis=0).tolist())
                     for role,values in by_role.items()} for scale,by_role in choices.items()}
    return dict(cluster=row["cluster"],metrics=result),perf_counter()-tick


def calibrate(workers):
    cfg = registered()
    committed(CONFIG,BLOCKS,FIT)
    archive = blocks(cfg)
    tick = perf_counter()
    with ProcessPoolExecutor(max_workers=workers,initializer=init_generation) as pool:
        jobs = list(pool.map(calibration_group,((cfg,archive[c]) for c in cfg["calibration_clusters"])))
    rows = [r for r,_ in jobs]
    averaged = {str(s):float(np.mean([[r["metrics"][str(s)][role]["score"] for role in cfg["layouts"]]
                                    for r in rows])) for s in cfg["scale_grid"]}
    strength = min(cfg["scale_grid"],key=lambda s:(averaged[str(s)],s))
    seal(CAL,dict(strength=strength,physical_brier=averaged,groups=rows,fit_sha256=digest(FIT),
                  wall_s=perf_counter()-tick,worker_s=sum(s for _,s in jobs)))
    print("held R1 physical feedback calibration",averaged,"selected",strength,flush=True)


def dev_inputs(cfg):
    raw = readz(matrix.PREFIX)["rows"]
    old = {parent.key(r):r for r in readz(old_dwell.PREFIX)["rows"]}
    if set(old) != {parent.key(r) for r in raw}:
        raise ValueError("dwell prefixes and matrix prefixes differ in eligibility")
    groups = defaultdict(list)
    for r in raw:
        source = old[parent.key(r)]
        target = source["layouts"]["direct_chi1"]
        if (r["initial_basin"] != source["initial_basin"] or r["arms"]["time"]["retained"]!=target["history"][-4:]
                or len(target["history"]) != cfg["rollout"]["history"]):
            raise ValueError("old dwell angle prefix and exact matrix history differ")
        groups[r["system"],r["replica"]].append((r,target))
    return list(groups.values())


def forecast_group(job):
    cfg, chosen, rows = job
    tick = perf_counter()
    cells = defaultdict(list)
    output = []
    for r,target in rows:
        holder = {k:r[k] for k in (*matrix.KEYS,"origin","query","initial_basin")} | {
            "current":target["history"][-1],"arms":{}}
        output.append(holder)
        for arm,a in r["arms"].items():
            entry = dict(mapping_sha256=a["mapping_sha256"], fallback=a["fallback"], base=[], feedback=[])
            holder["arms"][arm] = entry
            cells[arm,a["kind"]].append((r,target,a,entry))
    for (_,kind), cases in cells.items():
        inputs, target, maps, entries = zip(*cases,strict=True)
        histories = np.asarray([r["history"] for r in target])
        static,family = (np.asarray([r[k] for r in target]) for k in ("static","family"))
        supplied = None if kind is None else np.asarray([r["retained"][0] for r in maps])
        anchors = None if kind is None else np.asarray([r["anchors"][1] for r in maps])
        state = feedback.initialize(histories,BASE,supplied)
        if state.nbytes != len(histories)*cfg["state_bytes"]:
            raise ValueError("state exceeded the four-scalar contract")
        for seed in cfg["rollout"]["seeds"]:
            draws,noise = (np.stack(a) for a in zip(*[uniform((r["system"],r["replica"],r["origin"]),
                                         seed,cfg) for r in inputs],strict=True))
            for arm,strength in zip(PHYSICAL_ROLES,(0.,chosen),strict=True):
                paths = feedback.generate(BASE,HEADS[kind or "time"],kind,state,static,family,draws,noise,
                                          anchors=anchors,strength=strength)
                occup,jump = path_stats(cfg,paths[...,0],state[:,0])
                for p, a, r, occ, jumps in zip(paths,entries,inputs,occup,jump,strict=True):
                    angles = np.ascontiguousarray(p[...,0])
                    a[arm].append(dict(path=sha256(p.tobytes()).hexdigest(),angle_path=sha256(angles.tobytes()).hexdigest(),
                        cdf=matrix.metrics.forecast_cdf(angles,r["initial_basin"]).tolist(),
                        occupancy=occ.tolist(),jump=jumps.tolist(),stats=matrix.metrics.path_summary(angles)))
    return output,perf_counter()-tick


def replay(cfg, strength, workers):
    with ProcessPoolExecutor(max_workers=workers,initializer=init_generation) as pool:
        batches = list(pool.map(forecast_group,((cfg,strength,g) for g in dev_inputs(cfg))))
    return [r for group,_ in batches for r in group], sum(s for _,s in batches)


def forecast(workers):
    cfg = registered()
    committed(CONFIG,FIT,CAL)
    cal = readz(CAL)
    if cal["fit_sha256"] != digest(FIT):
        raise ValueError("feedback calibration did not use this fitted checkpoint")
    tick = perf_counter()
    rows, workers_s = replay(cfg,cal["strength"],workers)
    archived = {parent.key(r):r for r in readz(physical.PRED)["rows"]}
    if len(rows)!=len(archived) or len(rows)!=2961:
        raise ValueError("development window coverage changed")
    for r in rows:
        expected = [x["physical_sha"] for x in archived[parent.key(r)]["layouts"]["direct_chi1"]["base"]]
        for role in cfg["layouts"]:
            if [s["angle_path"] for s in r["arms"][role]["base"]]!=expected:
                raise ValueError("zero feedback failed to reproduce the inherited angular path")
    seal(PRED,dict(rows=rows,config_sha256=digest(CONFIG),calibration_sha256=digest(CAL),
                   strength=cal["strength"],wall_s=perf_counter()-tick,worker_s=workers_s))
    print("sealed T03 forecasts and exact baseline trajectory parity",len(rows),flush=True)


def scores(cfg, rows):
    if digest(parent.LABELS)!=cfg["outcome_sha256"]:
        raise ValueError("changed original T03 labels")
    outcomes = {parent.key(r):r for r in readz(parent.LABELS)["rows"]}
    references = {parent.key(r):r for r in readz(matrix.RAW)}
    result = []
    for r in rows:
        identity = parent.key(r)
        truth, ref = outcomes.pop(identity), references.pop(identity)
        if (r["initial_basin"],truth["event_lead"]) != (truth["initial_basin"],ref["onset"]):
            raise ValueError("incompatible risk set or task label")
        onset = truth["event_lead"]
        observed = path_stats(cfg,np.asarray(truth["future_rad"])[None,None], [r["current"]])
        cells = dict()
        for arm,predictions in r["arms"].items():
            for mode in PHYSICAL_ROLES:
                collection = predictions[mode]
                score = matrix.metrics.scored_cdf([s["cdf"] for s in collection],onset)
                phy = np.mean([physics_brier((np.asarray(s["occupancy"])[None],np.asarray(s["jump"])[None]),observed)
                               for s in collection],axis=0).ravel()
                cells[f"{arm}/{mode}"] = dict(brier=score.tolist(),physics=phy.tolist(),
                    switch=float(np.mean([s["stats"]["core_transition_fraction"] for s in collection])),
                    angle_changed=sum(a["angle_path"]!=b["angle_path"]
                                      for a,b in zip(predictions["base"],collection,strict=True)))
        result.append(dict(**{k:r[k] for k in (*matrix.KEYS,"origin","query")},onset=onset,
             matched=not r["arms"]["matched_region"]["fallback"],cells=cells,references=ref["brier"],
             native_switch=matrix.metrics.path_summary(np.asarray(truth["future_rad"])[None])["core_transition_fraction"]))
    if outcomes or references:
        raise ValueError("not all original evaluation windows were represented")
    return result


def summarize(cfg, rows):
    tracks = defaultdict(list)
    for row in rows:
        tracks[row["track"]].append(row)
    out = {}
    for name, records in tracks.items():
        groups = matrix.group_by_cluster(records)
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        boot = rng.integers(len(groups),size=(cfg["bootstrap_draws"],len(groups)))
        arn = tuple(records[0]["cells"])
        means = {arm:np.array([np.mean([r["cells"][arm]["brier"] for r in g]) for g in groups]) for arm in arn}
        result = dict(n=len(records),clusters=len(groups),events=sum(r["onset"] is not None for r in records),
            matched=sum(r["matched"] for r in records),native_switch=float(np.mean([
                np.mean([r["native_switch"] for r in g]) for g in groups])),
            score={arm:dict(brier=float(means[arm].mean()),physics=np.mean([
                np.mean([r["cells"][arm]["physics"] for r in g],axis=0) for g in groups],axis=0).tolist(),
                switch=float(np.mean([np.mean([r["cells"][arm]["switch"] for r in g]) for g in groups])),
                angle_changed=sum(r["cells"][arm]["angle_changed"] for r in records)) for arm in arn})
        differences = {role:matrix.paired(means[f"{role}/feedback"]-means[f"{role}/base"],boot)
                       for role in cfg["layouts"]}
        comparisons = cfg["comparisons"]
        for a,b in comparisons:
            differences[f"{a}-{b}"] = matrix.paired(means[f"{a}/feedback"]-means[f"{b}/feedback"],boot)
        support = matrix.group_by_cluster([r for r in records if r["matched"]])
        if support:
            matched = np.asarray([np.mean([np.mean(r["cells"]["manual/feedback"]["brier"])
                   -np.mean(r["cells"]["matched_region/feedback"]["brier"]) for r in g]) for g in support])
            paired_boot = rng.integers(len(support),size=(cfg["bootstrap_draws"],len(support)))
            differences["manual-matched_region/common_support"] = matrix.paired(matched,paired_boot)
        result["differences"] = differences
        new = np.stack([means[f"{a}/feedback"]-means[f"{b}/feedback"] for a,b in comparisons])
        ranking = {}
        margin = cfg["minimum_effect"]
        for engine in ("representation","var","core","shared"):
            ref = np.asarray([[np.mean([np.mean(r["references"][engine][a])
                -np.mean(r["references"][engine][b]) for r in g]) for g in groups] for a,b in comparisons])
            decided = np.abs(ref)>=margin
            both = decided & (np.abs(new)>=margin)
            ranking[engine] = dict(reference_decisions=int(decided.sum()),both=int(both.sum()),
                                   reversed=int((both & (ref*new<0.)).sum()))
        result["ranking"] = ranking
        out[name] = result
    return out


def checked():
    cfg = registered()
    committed(CONFIG,BLOCKS,FIT,CAL,PRED)
    prediction = readz(PRED)
    if (prediction["config_sha256"],prediction["calibration_sha256"]) != (digest(CONFIG),digest(CAL)):
        raise ValueError("T03 feedback prediction seal changed")
    return cfg,prediction


def score():
    cfg,prediction = checked()
    tick = perf_counter()
    data = scores(cfg,prediction["rows"])
    seal(RAW,data)
    summary = summarize(cfg,data)
    write(SUMMARY,dict(tracks=summary,forecast_sha256=digest(PRED),scores_sha256=digest(RAW),
                       strength=prediction["strength"],wall_s=perf_counter()-tick))
    for track,r in summary.items():
        print(track,{arm:round(v["brier"],5) for arm,v in r["score"].items()},flush=True)


def verify(workers):
    cfg,prediction = checked()
    rows,_ = replay(cfg,prediction["strength"],workers)
    if rows != prediction["rows"]:
        raise ValueError("exact coupled dwell path replay failed")
    data = scores(cfg,rows)
    if data != readz(RAW) or summarize(cfg,data) != read(SUMMARY)["tracks"]:
        raise ValueError("independent T03 task or physical score replay failed")
    write(AUDIT,dict(windows=len(rows),prediction_sha256=digest(PRED),scores_sha256=digest(RAW),
                     hashes=len(rows)*len(cfg["layouts"])*len(PHYSICAL_ROLES)*len(cfg["rollout"]["seeds"])))
    print("exact dwell feedback path, task and physical score replay",len(rows),flush=True)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","extract","fit","calibrate","forecast","score","verify"))
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    if args.stage in ("freeze","fit","score"):
        {"freeze":freeze,"fit":fit,"score":score}[args.stage]()
    else:
        {"extract":extract,"calibrate":calibrate,"forecast":forecast,"verify":verify}[args.stage](args.workers)
