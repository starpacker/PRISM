"""Register and evaluate a second spatial ADD with disjoint atoms at an exact state cost."""
from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import gzip
from itertools import combinations
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tomllib

import numpy as np
from scipy.linalg import solve

from prism.v2 import atlas, dynamics
from prism.v2.context_projector import GainRanker, encode_context
from prism.v2.labels import label_future
from prism.v2.operators import MappingSpec, Variable, execute
from prism.v2.query_projector import project_query
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_context as trial
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v2_benchmark_atlas_space_time as spacetime
from scripts import v2_benchmark_task_coverage as coverage

DEST=base.BASE/"atlas_second_add_v1"
SINGLE=tuple(base.ACTIONS[i] for i in base.FULL_CAP)
PAIRS=tuple("+".join(p) for p in combinations(base.CHANNELS,2))
FIELDS=("x_mean","x_scale","y_mean","y_scale","coef","noise")
PARENTS=("config.json","fit.json","oof.json.gz","raw.json.gz","summary.json")


@dataclass(frozen=True)
class RaggedVAR:
    d: int
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray
    coef: np.ndarray
    noise: np.ndarray

    @classmethod
    def fit(cls,x,y):
        mx,my=x.mean(axis=0),y.mean(axis=0)
        sx,sy=x.std(axis=0),y.std(axis=0)
        sx[sx<1e-9]=1.
        sy[sy<1e-9]=1.
        design=np.column_stack(((x-mx)/sx,np.ones(len(x))))
        truth=(y-my)/sy
        gram=design.T@design/len(x)
        coef=solve(gram+controls.RIDGE*np.eye(len(gram)),design.T@truth/len(x),assume_a="pos")
        resid=truth-design@coef
        noise=dynamics._chol(resid.T@resid/len(x))
        return cls(y.shape[1]-2,mx,sx,my,sy,coef,noise)

    def generate(self,state,innovation):
        count,samples,steps,width=innovation.shape
        d=self.d
        if state.shape!=(count,2*d+2) or width!=d+2 or not np.isfinite(state).all():
            raise ValueError("initial state or innovations have the wrong ragged dimensions")
        queue=np.broadcast_to(state[:,None],(count,samples,2*d+2)).copy().reshape(count*samples,2*d+2)
        outputs=np.empty_like(innovation)
        for t in range(steps):
            drift=((queue-self.x_mean)/self.x_scale)@self.coef[:-1]+self.coef[-1]
            new=(drift+innovation[:,:,t].reshape(-1,width)@self.noise.T)*self.y_scale+self.y_mean
            queue[:,:d]=queue[:,d:2*d]
            queue[:,d:]=new
            outputs[:,:,t]=new.reshape(count,samples,width)
        return outputs


def pair_programs(q,shared):
    ix=base.indices(shared)
    feasible,reason={},{}
    for name in PAIRS:
        a,b=[shared.bank[ix[c]] for c in name.split("+")]
        if set(a.atoms)&set(b.atoms):
            reason[name]="overlapping_auxiliary_atoms"
            continue
        mapping=MappingSpec((*q.bound.mapping.variables,Variable("aux1",a.node),Variable("aux2",b.node)),schema=q.task.schema)
        if not q.task.budget.allows(mapping,q.task.protocol.stride_ns):
            reason[name]="TaskSpec_program_or_dimension_budget"
            continue
        feasible[name]=(a,b,mapping)
    return feasible,reason


def decide(singles,pairs):
    first=max(singles,key=singles.get)
    upgrades={first:singles[first]}
    if first!="target_long":
        name=first.split("_")[0]
        upgrades.update({p:g for p,g in pairs.items() if name in p.split("+")})
    union=dict(singles,**pairs)
    return max(upgrades,key=upgrades.get),max(union,key=union.get)


def restore(saved):
    return {tuple(k.split("/")):RaggedVAR(v["d"],*(np.asarray(v[f]) for f in FIELDS)) for k,v in saved.items()}


def qstreams(q,shared,name):
    Z=controls.encode(q.family,q.target/q.encoding_scale)
    ix=base.indices(shared)
    ids=[ix[c] for c in name.split("+")]
    candidates=tuple(shared.bank[i] for i in ids)
    aux=encode_context(q.context[...,ids],candidates)
    return Z,aux


def pack(training):
    out={}
    for shared in training:
        blocks=defaultdict(list)
        for q in shared.projected.queries:
            if q.kind=="break":
                continue
            feasible,_=pair_programs(q,shared)
            for name in feasible:
                z,u=qstreams(q,shared,name)
                # Identical predicted times and fit hop to all frozen one-variable actions.
                t=np.arange(4,len(z),controls.FIT_HOP)
                x=np.column_stack((z[t-2],z[t-1],u[t-1]))
                y=np.column_stack((z[t],u[t]))
                blocks[q.model_group,name].append((x,y))
        out[shared.projected.metadata["cluster"]]={k:tuple(np.concatenate(a) for a in zip(*v,strict=True)) for k,v in blocks.items()}
    return out


def fit(packed,allowed):
    keys=sorted({k for c in allowed for k in packed[c]})
    models,saved={},{}
    for k in keys:
        contributing=sorted(c for c in allowed if k in packed[c])
        x,y=(np.concatenate(v) for v in zip(*(packed[c][k] for c in contributing),strict=True))
        model=models[k]=RaggedVAR.fit(x,y)
        saved["/".join(k)]=dict(d=model.d,training_rows=len(x),clusters=contributing,**{f:getattr(model,f).tolist() for f in FIELDS})
    return models,saved


def pair_states(q,shared,name,program,origins,native):
    a,b,mapping=program
    h,d=base.action_shape(q.family,"target_2")
    if native is None:
        z,u=qstreams(q,shared,name)
        output=np.column_stack((z[origins-1],z[origins],u[origins]))
    else:
        cached=[]
        for at in origins:
            prefix=replace(native,xyz_nm=native.xyz_nm[at-20:at+1])
            if prefix.n_frames!=21:
                raise ValueError("incomplete legal observation")
            bound=project_query(q.task,prefix,retained_frames=h)
            current=mapping.project(replace(prefix,xyz_nm=prefix.xyz_nm[-1:]))
            if not np.isclose(bound.values[-1,0],current[0,0],rtol=0,atol=1e-10):
                raise ValueError("pair target and public projection disagree")
            z=controls.encode(q.family,bound.values[:,0]/q.encoding_scale)
            aux=encode_context(current[:,1:],(a,b))
            cached.append(np.r_[z.ravel(),aux.ravel()])
        output=np.stack(cached)
    if output.shape!=(len(origins),2*d+2) or output.shape[1]!=base.CAP[q.family]:
        raise ValueError("ragged initialization exceeds or underspends the common budget")
    return output


def paths_for(q,state,normal,model):
    return [controls.decode(q.family,model.generate(state,z)[...,:model.d])*q.encoding_scale for z in normal]


def innovations(q,ids,protocol,training):
    seeds,blocks=joint.seeds_and_blocks(q.family,protocol,training=training)
    keys=trial.forecast_seed_keys([controls._window_key(r) for r in ids])
    d=2 if q.family=="T02" else 1
    normals=[]
    for seed in seeds:
        same=trial.forecast_innovations(keys,seed,q.task.horizon_frames,d+1,blocks)
        # Freeze a distinct deterministic stream for the second auxiliary while reusing every original coordinate.
        extra=trial.forecast_innovations(keys,seed^0x53504132,q.task.horizon_frames,1,blocks)
        normals.append(np.concatenate((same,extra),axis=-1))
    return normals


def evaluate(shared,native,models,protocol,training):
    rows=[]
    for q in joint.batches(shared):
        starts=np.asarray(q.starts)
        ids=spacetime.batch_ids(shared.projected,q)
        normal=innovations(q,ids,protocol,training)
        programs,reasons=pair_programs(q,shared)
        batch=[dict(r,scores={},probes={},costs={},unavailable=dict(reasons)) for r in ids]
        for name,(a,b,mapping) in programs.items():
            key=(q.model_group,name)
            if key not in models:
                for r in batch:
                    r["unavailable"][name]="no_legal_R1_fit_in_training_fold"
                continue
            tick=perf_counter()
            state=pair_states(q,shared,name,(a,b,mapping),starts,native)
            proj=(perf_counter()-tick)/len(batch)
            tick=perf_counter()
            paths=paths_for(q,state,normal,models[key])
            seconds=(perf_counter()-tick)/len(batch)
            labels=joint.labels_for(q)
            scores=np.stack([trial.score_ensembles(q.task,q.family,p[:,None],labels)[:,0] for p in paths],axis=-1)
            for i,r in enumerate(batch):
                r["scores"][name]=scores[i].tolist()
                r["probes"][name]=[p[i,0,[0,24,49]].tolist() for p in paths]
                r["costs"][name]=dict(scalars=state.shape[1],state_bytes=state[i].nbytes,physics_histories=[2,1,1],
                    mapping_hash=mapping.hash,program_nodes=mapping.n_nodes,auxiliary_atoms=[list(a.atoms),list(b.atoms)],
                    target_atoms=len(q.bound.atom_indices),projection_origin_s=proj,generation_origin_s=seconds)
        rows.extend(batch)
    return rows


def job(args):
    source,saved,protocol=args
    shared,native=base.projected_case(source)
    return evaluate(shared,native,restore(saved),protocol,False)


def pair_rankers(rows,prior,scales):
    result={}
    for name in PAIRS:
        subset=[r for r in rows if name in r["scores"]]
        if not subset:
            continue
        cs=Counter((r["family"],r["cluster"]) for r in subset)
        counts=Counter(f for f,c in cs)
        weights=[1/(cs[r["family"],r["cluster"]]*counts[r["family"]]) for r in subset]
        originals=[prior[controls._window_key(r)] for r in subset]
        features=np.asarray([r["features"] for r in originals])
        gains=[(np.mean(old["action_scores"]["target_1"])-np.mean(r["scores"][name]))/scales[r["family"]]
               for r,old in zip(subset,originals,strict=True)]
        model=GainRanker.fit(features,gains,weights,ridge=trial.GAIN_RIDGE)
        result[name]=dict(training_windows=len(subset),training_clusters=sorted({r["cluster"] for r in subset}),
                          mean=model.mean.tolist(),scale=model.scale.tolist(),coef=model.coef.tolist(),intercept=model.intercept)
    return result


def load_rankers(saved):
    return {n:GainRanker(np.asarray(r["mean"]),np.asarray(r["scale"]),np.asarray(r["coef"]),r["intercept"]) for n,r in saved.items()}


def read_gzip(path):
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


def write_gzip(name,value):
    with gzip.GzipFile(str(DEST/name),"wb",mtime=0) as stream:
        stream.write(json.dumps(value,separators=(",",":"),allow_nan=False).encode())


def sources():
    return {str(base.DEST/n):coverage._digest(base.DEST/n) for n in PARENTS}


def freeze():
    DEST.mkdir(exist_ok=True)
    path=DEST/"config.json"
    if path.exists():
        raise FileExistsError(path)
    parent=base.read(base.DEST/"config.json")
    coverage._write(path,dict(schema="prism-atlas-second-add-v1",commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        code_sha256=coverage._digest(Path(__file__)),parents=sources(),folds=parent["folds"],same_origins=parent["common_origins"],
        replay_origins=parent["replay_origins"],W=21,stride_ns=.1,forecast_ns=5,cap=base.CAP,first_step=SINGLE,
        pairs=PAIRS,eligibility="two auxiliary supports must be disjoint and original task budget must compile the three-variable MappingSpec; "
                 "a model is estimated only using geometrically available pairs in R1 nonbreak target traces; unsupported slots fall back to STOP",
        dynamic_state="previous and current target (sin/cos for T02), two current auxiliaries, exact 6/4/4 scalar runtime states; "
              "one-step ridge using same predicted times; append one independent seeded innovation to existing common array",
        selection="reuse frozen singleton gains; learn paired gains versus same target_1 baseline using five fold-excluded R1 utilities and identical frozen W descriptors, ridge and family scale",
        greedy="first choose target-long STOP or best singleton, then compare STOP against every feasible pair containing that accepted singleton",
        joint="maximum over same full-state singletons and all available disjoint pairs, and emit zero, one or two ADDs",
        swapped="apply other task's joint program to recipient; if infeasible after checking actual atom support and training availability use recipient target_long STOP and record",
        fixed="R1 equal clusters by family choose most beneficial pair relative to the fixed pure long target on all common origins; unavailable actions route to target_long",
        training_oracle="outcome-aware fixed-target, best single, best pair, best legal greedy successor, joint best-of-library on each OOF training outcome; separate from deployable policies",
        primary="same cohort, metrics, seeds and bootstrap as parent; full denominators, per-family eligible subsets and ADD/STOP, no confirmation or retuning"))


def scored_actions(r,old):
    return {a:float(np.mean(old["action_scores"][a])) for a in SINGLE}|{a:float(np.mean(v)) for a,v in r["scores"].items()}


def family_fixed(rows,prior):
    fixed={}
    for f in base.FAMILIES:
        subset=[r for r in rows if r["family"]==f]
        counts=Counter(r["cluster"] for r in subset)
        w=[1/counts[r["cluster"]] for r in subset]
        values=[scored_actions(r,prior[controls._window_key(r)]) for r in subset]
        fixed[f]=min((*SINGLE,*PAIRS),key=lambda a:np.average([v.get(a,v["target_long"]) for v in values],weights=w))
    return fixed


def add_fields(r,old,single_models,pair_models):
    feat=np.asarray(old["features"])[None]
    singles={a:float(single_models[base.ACTIONS.index(a)].predict(feat)[0]) for a in SINGLE}
    pairs={a:float(pair_models[a].predict(feat)[0]) for a in r["scores"] if a in pair_models}
    r["predicted_gain"]={**singles,**pairs}
    r["greedy_first"]=max(singles,key=singles.get)
    r["greedy"],r["joint"]=decide(singles,pairs)
    r["all_action_losses"]=scored_actions(r,old)


def add_policies(rows,prior,single_models,pair_models,fixed,training):
    by_origin=defaultdict(dict)
    for r in rows:
        add_fields(r,prior[controls._window_key(r)],single_models,pair_models)
        by_origin[r["track"],r["system"],r["origin"]][r["family"]]=r["joint"]
    for r in rows:
        old=prior[controls._window_key(r)]
        if training:
            losses=r["all_action_losses"]
            actual_single={a:-losses[a] for a in SINGLE}
            actual_pair={a:-losses[a] for a in r["scores"]}
            greedy,joint_best=decide(actual_single,actual_pair)
            best_single=max(actual_single,key=actual_single.get)
            r["oracle_actions"]=dict(best_single=best_single,greedy=greedy,joint=joint_best,
                                     best_pair=min(actual_pair,key=losses.get) if actual_pair else None)
            r["scored"]=dict(target_long=losses["target_long"],oracle_single=losses[best_single],
                oracle_pair_or_target=min((losses[a] for a in actual_pair),default=losses["target_long"]),
                oracle_greedy=losses[greedy],oracle_joint=losses[joint_best])
        else:
            f=r["family"];fi=base.FAMILIES.index(f)
            others=by_origin[r["track"],r["system"],r["origin"]]
            actions=dict(greedy=r["greedy"],joint=r["joint"],target_long="target_long",fixed_R1=fixed[f],
                    strongest_single_prefix=old["choices"]["joint_full_cap"],swapped_next=others[base.FAMILIES[(fi+1)%3]],
                    swapped_previous=others[base.FAMILIES[(fi-1)%3]])
            r["choices"]={a:(v if v in r["all_action_losses"] else "target_long") for a,v in actions.items()}
            r["unavailable_choice_fallback"]={a:v for a,v in actions.items() if v!=r["choices"][a]}
            r["scored"]={a:r["all_action_losses"][v] for a,v in r["choices"].items()}
            for a in ("sequential_full_cap","joint","fixed_family","target_history_var","persistence","train_climatology"):
                if a in old["scores"]:
                    r["scored"]["previous_"+a]=old["scores"][a]


def summarize(rows,training):
    groups=defaultdict(list)
    for r in rows:
        groups[r["track"],r["family"]].append(r)
    summary={}
    for (track,f),subset in sorted(groups.items()):
        stats={}
        for scope,eligible in (("all",subset),("has_pair",[r for r in subset if r["scores"]])):
            if not eligible:
                stats[scope]=dict(windows=0,clusters=0)
                continue
            clusters=defaultdict(set)
            for r in eligible:
                clusters[r["cluster"]].add(r["system"])
            draws=np.random.default_rng(controls.BOOTSTRAP_SEED).integers(len(clusters),size=(5000,len(clusters)))
            means={}
            for a in eligible[0]["scored"]:
                by_protein=defaultdict(list)
                for r in eligible:
                    by_protein[r["system"]].append(r["scored"][a])
                means[a]=np.asarray([np.mean([np.mean(by_protein[p]) for p in sorted(clusters[c])]) for c in sorted(clusters)])
            target="oracle_joint" if training else "joint"
            diff={}
            for a,v in means.items():
                if a!=target:
                    d=means[target]-v
                    diff[target+"_minus_"+a]=dict(mean=float(d.mean()),ci95=np.quantile(d[draws].mean(axis=1),[.025,.975]).tolist())
            counts={}
            for a in (("best_single","best_pair","greedy","joint") if training else eligible[0]["choices"]):
                counts[a]=dict(Counter(str(r["oracle_actions" if training else "choices"][a]) for r in eligible))
            stats[scope]=dict(windows=len(eligible),clusters=len(clusters),mean={a:float(v.mean()) for a,v in means.items()},
                   paired=diff,actions=counts,unavailable=dict(Counter(v for r in eligible for v in r["unavailable"].values())),
                   path_change_joint_greedy=sum(r["oracle_actions"]["joint"]!=r["oracle_actions"]["greedy"] if training
                                               else r["choices"]["joint"]!=r["choices"]["greedy"] for r in eligible))
        summary.setdefault(track,{})[f]=stats
    return summary


def verify_native(root,protocol,cases,layouts,rows,models,selectors,single,registry):
    positions={(c["track"],c["system"]):(c,r) for c,a,r in cases}
    lookup={(r["track"],r["system"],r["origin"],r["family"]):r for r in rows}
    evidence=[]
    for site in registry:
        where=site["record"]["track"],site["record"]["system"]
        origin=site["origin"]
        case,reg=positions[where]
        w=next(x for x in reg["risk"] if x["origin"]==origin)
        shared,replica,observed,stride=joint.rebuild_prefix(root,case,reg,w,protocol,layouts[where])
        pending=[]
        for q in shared.projected.queries:
            if q.task.id not in w["tasks"].values():
                continue
            row=lookup[*where,origin,q.family]
            programs,reasons=pair_programs(q,shared)
            if set(programs)-set(row["scores"])!={a for a in programs if (q.model_group,a) not in models}:
                raise ValueError("native legal programs differ from evaluation")
            ix=base.indices(shared)
            features=base.descriptors(q,q.target[None],q.context[None],shared.bank,ix)
            g={a:float(single[base.ACTIONS.index(a)].predict(features)[0]) for a in SINGLE}
            p={a:float(selectors[a].predict(features)[0]) for a in programs if a in selectors and (q.model_group,a) in models}
            if decide(g,p)!=(row["greedy"],row["joint"]):
                raise ValueError("independent legal prefix chose different ADD/STOP")
            normal=innovations(q,[row],protocol,False)
            for a,program in programs.items():
                if (q.model_group,a) not in models:
                    continue
                state=pair_states(q,shared,a,program,[20],observed)
                paths=paths_for(q,state,normal,models[q.model_group,a])
                pending.append((q,a,row,state,paths))
        future=atlas.build_structure(replica,np.arange(origin+1,origin+protocol["horizon_frames"]+1)*stride)
        if coverage._tag(replica.path)!=case["xtc_stat"]:
            raise ValueError("native source changed during replay")
        checks=[]
        for q,a,row,state,paths in pending:
            truth=label_future(q.task,np.r_[q.target,execute(q.task.observable,future)],20)
            scored=[trial.score_ensembles(q.task,q.family,p[:,None],[truth])[0,0] for p in paths]
            probes=[p[0,0,[0,24,49]].tolist() for p in paths]
            discrepancy=max(float(np.max(np.abs(np.asarray(scored)-row["scores"][a]))),
                            float(np.max(np.abs(np.asarray(probes)-row["probes"][a]))))
            if discrepancy>1e-10:
                raise ValueError("independent second-ADD generation changed")
            checks.append(dict(family=q.family,pair=a,state_scalars=state.size,seeds=len(scored),max_delta=discrepancy))
        evidence.append(dict(record=site["record"],origin=origin,checks=checks))
    return evidence


def run():
    cfg=base.read(DEST/"config.json")
    if cfg["parents"]!=sources() or cfg["code_sha256"]!=coverage._digest(Path(__file__)) or (DEST/"summary.json").exists():
        raise ValueError("protocol or frozen dependencies differ, or results already exist")
    tick=perf_counter()
    cases,protocol,folds,registry,_,_=joint.load_inputs(Namespace(**{k:base.BASE/n for k,n in base.STEMS.items()}))
    if cfg["folds"]!=folds or cfg["same_origins"]!={k:v["common_origins"] for k,v in registry.items()}:
        raise ValueError("inconsistent source folds or denominators")
    root=Path(tomllib.loads((coverage.ROOT/"configs/local.toml").read_text())["paths"]["atlas"])
    prior_train={controls._window_key(r):r for r in read_gzip(base.DEST/"oof.json.gz")}
    selector=base.read(base.DEST/"fit.json")["selector"]
    single=base.rankers_from(selector)
    args=[(root,c,a,protocol,r) for c,a,r in cases if c["track"]=="train"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        training=[c for c,_ in pool.map(joint.project_case,args)]
    packed=pack(training)
    states,train_rows={},[]
    for fold in sorted(set(folds.values())):
        models,saved=fit(packed,[c for c,v in folds.items() if v!=fold])
        states[str(fold)]=saved
        for shared in training:
            if folds[shared.projected.metadata["cluster"]]==fold:
                train_rows.extend(dict(x,held_fold=fold) for x in evaluate(shared,None,models,protocol,True))
        print("Completed second-ADD fold",fold,"cumulative task windows",len(train_rows),flush=True)
    if len(prior_train)!=len(train_rows) or set(prior_train)!={controls._window_key(r) for r in train_rows}:
        raise ValueError("R1 denominator differs")
    model,saved=fit(packed,folds)
    rs=pair_rankers(train_rows,prior_train,selector["scales"])
    fixed=family_fixed(train_rows,prior_train)
    fit_record=dict(config_sha256=coverage._digest(DEST/"config.json"),models=saved,folds=states,rankers=rs,fixed=fixed)
    coverage._write(DEST/"fit.json",fit_record)
    pr=load_rankers(rs)
    add_policies(train_rows,prior_train,single,pr,fixed,True)
    write_gzip("oof.json.gz",train_rows)
    train_time=perf_counter()-tick
    tick=perf_counter()
    fit_record=base.read(DEST/"fit.json")
    args=[((root,c,a,protocol,r),fit_record["models"],protocol) for c,a,r in cases if c["track"]!="train"]
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rs in pool.map(job,args):
            rows.extend(rs)
    archive=read_gzip(base.DEST/"raw.json.gz")
    prior={controls._window_key(r):r for r in archive["rows"]}
    if set(prior)!={controls._window_key(r) for r in rows} or len(rows)!=len(prior):
        raise ValueError("development risk denominator differed")
    pr=load_rankers(fit_record["rankers"])
    add_policies(rows,prior,single,pr,fit_record["fixed"],False)
    write_gzip("raw.json.gz",rows)
    layouts={(l["record"]["track"],l["record"]["system"]):l for l in archive["layouts"]}
    evidence=verify_native(root,protocol,cases,layouts,rows,restore(fit_record["models"]),pr,single,cfg["replay_origins"])
    coverage._write(DEST/"replay.json",dict(sites=evidence))
    dev_time=perf_counter()-tick
    coverage._write(DEST/"summary.json",dict(training= summarize(train_rows,True),development=summarize(rows,False),
        train_seconds=train_time,development_and_replay_seconds=dev_time,training_windows=len(train_rows),development_windows=len(rows),
        hashes={k:coverage._digest(DEST/k) for k in ("config.json","fit.json","oof.json.gz","raw.json.gz","replay.json")},failures=[]))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    args=parser.parse_args()
    (freeze if args.stage=="freeze" else run)()
