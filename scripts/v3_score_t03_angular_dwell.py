"""Test a physical dwell/activity state on the frozen ATLAS T03 layout contrasts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import mdtraj as md
import numpy as np
from threadpoolctl import threadpool_limits

from prism.v2 import atlas
from prism.v2.operators import execute
from prism.v2.proposed_t03_rollout import bridge_angles
from prism.v2.sidechain_proposer import expanded_bank
from prism.v3 import angular_dwell as dwell
from scripts import v3_score_t03_angular_phase as earlier
from scripts import v3_audit_atlas_q3_contact as artifact


matrix,parent,base = earlier.matrix,earlier.parent,earlier.base
phase,physical = earlier.phase,earlier.score
DEST = earlier.DEST.with_name("atlas_v3_t03_angular_dwell_v1")
CONFIG, TRAIN, FIT, MODEL, PREFIX, PRED, RAW, SUMMARY, AUDIT = (DEST / f for f in (
    "config.json","train_blocks.json.gz","fit.json","model.joblib","prefixes.json.gz","forecasts.json.gz",
    "scores.json.gz","summary.json","audit.json"))
LAYOUTS=("direct_chi1","component_swapped")
METHODS=("dwell","dwell_short_init","dwell_frozen_activity")
ARCHIVED=("shared","ar_var","phase_single","phase_mixture")
DIGEST,WRITE,READZ=matrix.digest,artifact.WRITE,artifact.READZ


def freeze():
    old,roster,_=earlier.registered()
    sources=(matrix.CONFIG,matrix.SCORES,earlier.CONFIG,earlier.FIT,earlier.MODEL,earlier.SCORES,
             parent.DEST/"forecasts.json.gz",parent.DEST/"fit.json",matrix.REFERENCE/"config.json",
             Path(__file__),Path(dwell.__file__),Path(phase.__file__),Path(physical.__file__))
    WRITE(CONFIG,dict(commit=artifact.support.git("rev-parse","HEAD"),sources={
        str(p.resolve().relative_to(Path.cwd())):DIGEST(p) for p in sources},
        reference_sha256=old["reference_sha256"],r1_clusters=old["r1_clusters"],
        tracks=dict(Counter(c["track"] for c in roster["development"])),layouts=LAYOUTS,methods=METHODS,
        seeds=old["seeds"],draws=old["draws"],horizon=50,history=21,stride_ns=.1,
        age_cap=21,activity_half_life_ns=.6,decay=float(np.exp2(-.1/.6)),criteria=old["criteria"],
        protocol="Same two torsion programs in 2,961 native risk windows. Release history is 21 observed frames. "
                 "Keep three float64 state values: angle, capped physical core/gap age, and causal mean absolute circular step. "
                 "Time scales are frozen before fitting and held identical across layouts.",
        comparison="Separate leave/stay hazard from destination given departure, then reuse archived physical angle emission. "
                   "Train on original 720 angle supports in native R1 and use no task labels. Short-initialization control "
                   "reads three observed angles with identical fitted parameters. Frozen-activity control holds the "
                   "initial activity throughout the rollout. Task readout and wrong-site bridge stay unchanged.",
        acceptance="Keep the original 49-lead Brier, material difference 0.01, maximum material reversal 0.10, "
                   "and core-change error maximum 0.015. Report reversal and resolution for AR/VAR and representation, "
                   "with the two sides defined before scoring. Mixed-layout and overall GO remain separate."))


def registered():
    cfg=base.read(CONFIG)
    if any(DIGEST(Path(p))!=h for p,h in cfg["sources"].items()):
        raise ValueError("T03 dwell registration changed after freezing")
    return cfg,*earlier.registered()[1:]


def describe(case,sites,limit):
    ref=matrix.static_structure(case)
    tasks={q.id:q for q in matrix.tasks(sites)}
    nodes={matrix.program_id(c.node):(c.node,c.reference_value)
           for c in expanded_bank(ref,limit=limit) if c.node.op=="torsion"}
    nodes.update({matrix.program_id(q.observable):(q.observable,float(execute(q.observable,ref)[0]))
                  for q in tasks.values()})
    info={key:earlier.node_context(node,ref,value) for key,(node,value) in nodes.items()}
    return ref,tasks,nodes,info


def training_case(job):
    cfg,case,native_sites,registered_atoms,limit=job
    started=perf_counter()
    root=earlier.deploy.source_root()
    _,_,nodes,info=describe(case,native_sites,limit)
    hashes={tuple(atoms):key for key,(atoms,_,_) in info.items()}
    replica,stride=base.kernel.geometry(root,case)
    full=atlas.build_structure(replica,np.arange(0,replica.n_frames,stride))
    origins=np.asarray(list(earlier.coverage.window_origins(full.n_frames,cfg["history"],cfg["horizon"])))
    windows=origins[:,None]+np.arange(1-cfg["history"],cfg["horizon"]+1)
    found=[]
    for prior in registered_atoms:
        key=hashes[tuple(prior["atoms"])]
        atoms,family,descriptors=info[key]
        angles=execute(nodes[key][0],full)[windows]
        if len(angles)!=prior["blocks"] or phase.FAMILIES[family]!=prior["operator_family"]:
            raise ValueError("this training site differs from original phase R1 support")
        found.append(dict(atoms=atoms,family=family,static=descriptors.tolist(),blocks=angles.tolist()))
    return dict(cluster=case["cluster"],mapped=found,seconds=perf_counter()-started)


def collect_train(workers):
    cfg,roster,_=registered()
    artifact.committed(CONFIG)
    old=base.read(earlier.FIT)["clustered_sites"]
    limit=16
    root=earlier.deploy.source_root()
    jobs=((cfg,c,earlier.angular.native_queries(root,c),old[c["cluster"]],limit) for c in roster["train"])
    started=perf_counter()
    results=artifact.support.parallel(training_case,jobs,workers)
    artifact.seal(TRAIN,dict(config=DIGEST(CONFIG),rows=results,wall_s=perf_counter()-started,
                             worker_s=sum(r["seconds"] for r in results),workers=workers))


def train():
    cfg,_,_=registered()
    artifact.committed(TRAIN)
    archive=READZ(TRAIN)
    if archive["config"]!=DIGEST(CONFIG) or {r["cluster"] for r in archive["rows"]}!=set(cfg["r1_clusters"]):
        raise ValueError("dwell fit did not receive only registered R1 sequences")
    items=[x for r in archive["rows"] for x in r["mapped"]]
    block=np.concatenate([np.asarray(a["blocks"]) for a in items])
    family=np.concatenate([np.repeat(a["family"],len(a["blocks"])) for a in items])
    static=np.concatenate([np.repeat(np.asarray(a["static"])[None],len(a["blocks"]),axis=0) for a in items])
    state_params=dict(age_cap=cfg["age_cap"],decay=cfg["decay"])
    state=dwell.initialize(block[:,:cfg["history"]],**state_params)
    design,current,following=[],[],[]
    started=perf_counter()
    for index in range(cfg["history"],block.shape[-1]):
        design.append(dwell.features(state,static,family))
        current.append(phase.physical_states(state[:,0]))
        physical_next=block[:,index]
        following.append(phase.physical_states(physical_next))
        state=dwell.update(state,physical_next,**state_params)
    current,following=np.concatenate(current),np.concatenate(following)
    with threadpool_limits(limits=6):
        hazard,destination=dwell.fit_transition(np.concatenate(design),current,following)
    with MODEL.open("xb") as f:
        joblib.dump(dict(**state_params,hazard=hazard,destination=destination,
                         emission=joblib.load(earlier.MODEL)["emission"]),f,compress=3)
    WRITE(FIT,dict(config=DIGEST(CONFIG),train=DIGEST(TRAIN),model=DIGEST(MODEL),
        sites=len(items),physical_blocks=len(block),transitions=len(current),departures=int((current!=following).sum()),
        wall_s=perf_counter()-started))


def prefix_case(job):
    cfg,case,sites,archived,limit=job
    started=perf_counter()
    ref,tasks,nodes,info=describe(case,sites,limit)
    root=earlier.deploy.source_root()
    rep,stride=base.kernel.geometry(root,case)
    rows=[]
    by_origin=defaultdict(list)
    for row in archived:
        by_origin[row["origin"]].append(row)
    with md.open(str(rep.path)) as reader:
        for origin,bundle in sorted(by_origin.items()):
            start=origin-cfg["history"]+1
            reader.seek(start*stride)
            xyz,times,_,_=reader.read(n_frames=cfg["history"],stride=stride)
            expected=rep.time_origin_ns+(start+np.arange(cfg["history"]))*stride*rep.dt_ns
            if len(xyz)!=cfg["history"] or not np.allclose(times.astype(float)/1000,expected,atol=1e-5,rtol=0):
                raise ValueError("raw data took the wrong causal observation window")
            observed=replace(ref,xyz_nm=xyz.astype(float))
            values={}
            for row in bundle:
                q=tasks[row["query"]]
                target_ref=nodes[matrix.program_id(q.observable)][1]
                arms={}
                for layout in LAYOUTS:
                    origin_arm=row["arms"][layout]
                    physical_key=origin_arm["program_sha256"]
                    program,source_ref=nodes[physical_key]
                    if physical_key not in values:
                        values[physical_key]=execute(program,observed)
                    history=values[physical_key]
                    if (origin_arm["operator"]!="torsion" or not np.array_equal(history[-3:],origin_arm["retained"])):
                        raise ValueError("physical dwell initialization changed the sealed three-angle prefix")
                    support,family,statics=info[physical_key]
                    arms[layout]=dict(program=physical_key,support=support,family=family,static=statics.tolist(),
                                      history=history.tolist(),reference=source_ref,direct=origin_arm["direct"])
                if earlier.angular.initial_basin(np.asarray(arms[LAYOUTS[0]]["history"]))!=row["initial_basin"]:
                    raise ValueError("original task eligibility changed")
                bridge={}
                for seed in cfg["seeds"]:
                    _,u=parent.seeded_uniforms(case,q,origin,seed,(cfg["draws"],cfg["horizon"]))
                    bridge[str(seed)]=u.tolist()
                rows.append(dict(**{k:row[k] for k in matrix.IDENTITY},initial_basin=row["initial_basin"],
                                 target_reference=target_ref,bridge_u=bridge,layouts=arms))
    return rows,perf_counter()-started


def collect_prefix(workers):
    cfg,roster,sites=registered()
    artifact.committed(CONFIG)
    archive=defaultdict(list)
    for row in READZ(parent.DEST/"forecasts.json.gz")["rows"]:
        archive[row["system"],row["replica"]].append(row)
    started=perf_counter()
    limit=parent.policies()[0][0].anchor_limit
    jobs=((cfg,c,sites[c["system"],c["replica"]],archive[c["system"],c["replica"]],limit)
          for c in roster["development"])
    results=artifact.support.parallel(prefix_case,jobs,workers)
    rows=[r for part,_ in results for r in part]
    if len(rows)!=2961 or len({parent.key(x) for x in rows})!=2961:
        raise ValueError("dwell cohort does not match original T03 risk windows")
    artifact.seal(PREFIX,dict(config=DIGEST(CONFIG),rows=rows,wall_s=perf_counter()-started,
                              worker_s=sum(t for _,t in results),workers=workers))


def forecast_group(job):
    cfg,rows,model,bridge=job
    started=perf_counter()
    pending=[(r,layout,arm) for r in rows for layout,arm in r["layouts"].items()]
    history=np.asarray([a["history"] for _,_,a in pending])
    static=np.asarray([a["static"] for _,_,a in pending])
    family=np.asarray([a["family"] for _,_,a in pending])
    output={parent.key(r):dict(**{k:r[k] for k in matrix.IDENTITY},initial_basin=r["initial_basin"],
                 layouts={layout:{method:[] for method in METHODS} for layout in LAYOUTS}) for r in rows}
    matched=0
    for seed in cfg["seeds"]:
        draws=np.asarray([earlier.phase_draws((r["system"],r["replica"],r["origin"]),seed,
                                                cfg["draws"],cfg["horizon"])[0] for r,_,_ in pending])
        for method in METHODS:
            past=history[:,-3:] if method=="dwell_short_init" else history
            paths=dwell.sample_paths(model,past,static,family,draws,frozen_activity=method=="dwell_frozen_activity")
            physical_hashes={}
            for coordinate,(r,layout,arm) in zip(paths,pending,strict=True):
                signature=sha256(coordinate.tobytes()).hexdigest()
                symbol=(r["origin"],arm["program"])
                if symbol in physical_hashes:
                    if physical_hashes[symbol]!=signature:
                        raise ValueError("same physical support and innovations depend on task identity")
                    matched+=1
                physical_hashes[symbol]=signature
                angles=coordinate
                if not arm["direct"]:
                    indices=(np.asarray(r["bridge_u"][str(seed)])*len(bridge["residual"])).astype(int)
                    angles=bridge_angles("torsion",coordinate,arm["reference"],r["target_reference"],bridge,indices)
                output[parent.key(r)]["layouts"][layout][method].append(dict(
                    cdf=physical.forecast_cdf(angles,r["initial_basin"]).tolist(),physical=physical.path_summary(angles),
                    physical_sha=signature,readout_sha=sha256(angles.tobytes()).hexdigest()))
    return list(output.values()),matched,perf_counter()-started


def forecast_groups(cfg,model,workers):
    prefix=READZ(PREFIX)
    if prefix["config"]!=DIGEST(CONFIG):
        raise ValueError("dwell prefix changed lineage")
    groups=defaultdict(list)
    for row in prefix["rows"]:
        groups[row["system"],row["replica"]].append(row)
    bridge=base.read(parent.DEST/"fit.json")["readouts"]["torsion"]
    jobs=((cfg,rows,model,bridge) for rows in groups.values())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(forecast_group,jobs))


def forecast(workers):
    cfg,_,_=registered()
    artifact.committed(CONFIG,FIT,MODEL,PREFIX)
    fit=base.read(FIT)
    if (fit["config"],fit["model"],fit["train"])!=tuple(DIGEST(p) for p in (CONFIG,MODEL,TRAIN)):
        raise ValueError("dwell model failed its frozen fit linkage")
    started=perf_counter()
    results=forecast_groups(cfg,joblib.load(MODEL),workers)
    rows=[r for bundle,_,_ in results for r in bundle]
    artifact.seal(PRED,dict(config=DIGEST(CONFIG),model=DIGEST(MODEL),prefix=DIGEST(PREFIX),rows=rows,
                           task_identity_replays=sum(x[1] for x in results),wall_s=perf_counter()-started,
                           worker_s=sum(x[2] for x in results),workers=workers))


def summarize(cfg,raw):
    tracks={}
    methods=(*ARCHIVED,*METHODS)
    for track in sorted(cfg["tracks"]):
        rows=[r for r in raw if r["track"]==track]
        grouped=defaultdict(list)
        for row in rows: grouped[row["cluster"]].append(row)
        groups=list(grouped.values())

        def aggregate(field):
            return np.array([np.mean([field(q) for q in entries],axis=0) for entries in groups])

        bands=("all","early","late","prob05","prob49","core","step")
        v={name:{m:{b:aggregate(lambda r:np.mean(r["scores"][name][m][b])) for b in bands} for m in methods}
           for name in LAYOUTS}
        ref={name:aggregate(lambda r:r["truth"][name]) for name in ("prob05","prob49","core","step","var21")}
        draws=np.random.default_rng(cfg["criteria"]["bootstrap_seed"]).integers(len(groups),
                                    size=(cfg["criteria"]["bootstrap_draws"],len(groups)))

        def interval(x):
            return dict(delta=float(x.mean()),ci95=np.quantile(x[draws].mean(1),[.025,.975]).tolist())

        direct,swap=(v[a] for a in LAYOUTS)
        effect={m:direct[m]["all"]-swap[m]["all"] for m in methods}
        representation=aggregate(lambda r:r["representation_delta"])
        ranking={}
        cut=cfg["criteria"]["material_brier"]
        for m,ranks in effect.items():
            ranking[m]={}
            for ref_name,old in (("ar_var",effect["ar_var"]),("representation",representation)):
                material=np.abs(old)>=cut
                resolved=material&(np.abs(ranks)>=cut)
                ranking[m][ref_name]=dict(material=int(material.sum()),resolved=int(resolved.sum()),
                    reversed=int(np.count_nonzero(resolved&(ranks*old<0))),unresolved=int(np.count_nonzero(material&~resolved)))
        tags=[(m,ref_name) for m in METHODS for ref_name in ("shared","ar_var","phase_mixture")]
        tags.append(("dwell","dwell_short_init"))
        tags.append(("dwell","dwell_frozen_activity"))
        tracks[track]=dict(windows=len(rows),clusters=len(groups),events=sum(r["onset"] is not None for r in rows),
            direct={m:{b:float(x.mean()) for b,x in bstats.items()} for m,bstats in direct.items()},
            swapped={m:float(swap[m]["all"].mean()) for m in methods}, observed={b:float(x.mean()) for b,x in ref.items()},
            direct_minus_swapped={m:interval(delta) for m,delta in effect.items()},
            direct_comparisons={f"{m}-{r}":{b:interval(direct[m][b]-direct[r][b]) for b in ("all","early","late")}
                                for m,r in tags},
            direct_minus_VAR21={m:interval(direct[m]["all"]-ref["var21"]) for m in METHODS},rank=ranking)
    return tracks


def score():
    cfg,_,_=registered()
    artifact.committed(PRED)
    model=READZ(PRED)
    if (model["config"],model["model"],model["prefix"])!=tuple(DIGEST(p) for p in (CONFIG,MODEL,PREFIX)):
        raise ValueError("forecast lineage differs before score")
    truth_path=parent.REFERENCE/"raw.json.gz"
    if DIGEST(truth_path)!=cfg["reference_sha256"]:
        raise ValueError("native T03 outcomes changed")
    truth={parent.key(r):r for r in READZ(truth_path)["rows"]}
    original={parent.key(r):r for r in READZ(earlier.SCORES)}
    baseline={parent.key(r):r for r in READZ(matrix.SCORES)}
    if set(truth)!=set(original) or set(truth)!=set(baseline) or set(truth)!={parent.key(r) for r in model["rows"]}:
        raise ValueError("T03 score cohort changed")
    started=perf_counter()
    rows=[]
    for row in model["rows"]:
        key=parent.key(row)
        native,frozen,prior=truth[key],original[key],baseline[key]
        onset=native["event_lead"]
        if (native["initial_basin"],onset)!=(row["initial_basin"],frozen["onset"]):
            raise ValueError("T03 task or risk eligibility changed")
        scores_={}
        for a,cells in row["layouts"].items():
            scores_[a]={m:frozen["layouts"][a][m] for m in ARCHIVED}
            scores_[a].update({m:earlier.score_band_cdf(p,onset) for m,p in cells.items()})
        representation=[float(np.mean(prior["scores"][a]["representation"])) for a in LAYOUTS]
        rows.append(dict(**{k:row[k] for k in matrix.IDENTITY},onset=onset,scores=scores_,
                         representation_delta=representation[0]-representation[1],truth=frozen["truth"]))
    artifact.seal(RAW,rows)
    WRITE(SUMMARY,dict(raw=DIGEST(RAW),prediction=DIGEST(PRED),tracks=summarize(cfg,rows),
                       failures=0,wall_s=perf_counter()-started))


def verify(workers):
    cfg,_,_=registered()
    actual=replay_forecasts(cfg,workers)
    old=READZ(PRED)
    if actual!=old["rows"] or base.read(SUMMARY)["tracks"]!=summarize(cfg,READZ(RAW)):
        raise ValueError("frozen dwell paths or scores did not reproduce")
    WRITE(AUDIT,dict(rows=len(actual),path_hashes=len(actual)*len(METHODS)*len(LAYOUTS)*len(cfg["seeds"]),
                     exact=True,task_identity_replays=old["task_identity_replays"]))


def replay_forecasts(cfg,workers):
    return [r for bundle,_,_ in forecast_groups(cfg,joblib.load(MODEL),workers) for r in bundle]


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","train_data","fit","prefix","forecast","score","verify"))
    p.add_argument("--workers",type=int,default=16)
    a=p.parse_args()
    if a.stage in ("train_data","prefix","forecast","verify"):
        {"train_data":collect_train,"prefix":collect_prefix,"forecast":forecast,"verify":verify}[a.stage](a.workers)
    else:
        {"freeze":freeze,"fit":train,"score":score}[a.stage]()
