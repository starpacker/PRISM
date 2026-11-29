"""Co-evolve T07 counts and strictly matched soft distance on native held cohorts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from scipy.special import ndtr

from prism.v3 import t07_count_history as history, t07_distance_feedback as feedback
from scripts import v3_rollout_t07_count_history as pure
from scripts import v3_screen_t07_matched_distance as matched

read,readz,write,seal,digest,committed = pure.read,pure.readz,pure.write,pure.seal,pure.digest,pure.committed
base,oriented,geo = matched.base,matched.prior,matched.geo
DEST=pure.DEST.with_name("mdcath_v3_t07_distance_feedback_v1")
CONFIG,PREFIX,PRED,RAW,SUMMARY,AUDIT=(DEST/n for n in (
    "config.json","prefixes.json.gz","forecasts.json.gz","scores.json.gz","summary.json","audit.json"))
ROLES=("time","main","swap")
ARMS=("base",*ROLES,*(name+"_cal" for name in ROLES))


def data_file(fold):
    return DEST/f"r1_geometry_{fold}.json.gz"


def freeze():
    cfg=pure.registered()
    original=pure.checked()
    compare,cases=matched.config()
    _,protocol,_=oriented.registered()
    if (compare["sequence_folds"]!=cfg["sequence_folds"] or len(cases)!=96
            or any(c["replicas"]!=[0,1] or c["track"]!="train" for c in cases)):
        raise ValueError("physical and geometric source cohorts differ")
    sources=(Path(__file__).resolve().relative_to(Path.cwd()),Path(feedback.__file__),Path(history.__file__),
             Path(pure.__file__),pure.CONFIG,pure.PRED,matched.CONFIG,matched.PREFIX,oriented.PREFIX,pure.origin.PREFIX,
             *(Path(r["model"]) for r in original["folds"]),*(pure.origin.training_file(i) for i in range(5)))
    write(CONFIG,dict(**{k:cfg[k] for k in ("sequence_folds","temperatures","seed","seeds","draws","width","dt",
                 "horizon","dwell","threshold","primary_interval","brier_minimum","bootstrap_draws","leads",
                 "recursions","calibration_origins","calibration_seeds","half_ns","stay_pool","destination_pool")},
        commit=base.prior.git("rev-parse","HEAD"),sources={str(p):digest(p) for p in sources},arms=ARMS,
        fit_penalty=.002,time_half_ns=3.,strengths=[0.,.5,1.],storage=dict(base=14,feedback=22),
        frame_cap=protocol["max_frames"],
        physics="Freeze the existing count/history law and its physical depth policy. Multiply masses for negative, "
                "zero and positive increments by fitted odds without changing destination conditional on sign. "
                "A single additional f64 stores either a bounded soft O–N measurement or a causal absolute-count-step "
                "EMA. The soft distance is generated after each count draw with a bounded logistic conditional kernel. "
                "Only generated values return to the next step. Zero feedback must reproduce the original paths.",
        selection="For each outer fold fit on the original three fitting groups, then select feedback strengths "
                  "for each temperature and arm using unconditional held physical count CRPS at five leads. "
                  "Use only matching-complete trajectories for all three increments, including the equal-byte time arm. "
                  "Refit on the four complement groups, preserving the base count kernel and depth choice.",
        comparison="The original 21,596 risks and both R1 replicas remain intact. Compare re-fitted strict swaps "
                   "to the original binding on common support, and preserve an exact base trajectory fallback "
                   "for all arms at any unmatched query. Report unscaled and physical-calibrated strengths. "
                   "No development or confirmation enters this diagnostic."))


def cfg():
    doc=read(CONFIG)
    if any(digest(Path(p))!=v for p,v in doc["sources"].items()):
        raise ValueError("T07 distance-feedback provenance changed")
    return doc


def identity(r):
    return r["temp"],r["replica"],r["query"]


def measure(job):
    doc,case,training,permitted,physical,strict=job
    start=perf_counter()
    path=base.root()/case["file"]
    if base.t07._tag(path)!=case["file_stat"]:
        raise ValueError("T07 native file changed")
    authority={identity(r):r for r in physical["traces"]}
    swaps={identity(r):r for r in strict["rows"]}
    expected={identity(q):q for q in permitted["traces"]}
    series,prefix=[],[]
    with h5py.File(path,"r") as source:
        native=base.md_group(source)
        ref,_,_,addresses,names=oriented.atom_addresses(native,case)
        supports={}
        for query,b in strict["bindings"].items():
            if b is None:
                continue
            a=physical["programs"][query]["physical"]["main"]
            bindings=(matched.transfer.rebind(a,addresses,names),matched.transfer.rebind(b["pairs"],addresses,names))
            supports[query]=dict(zip(("main","swap"),bindings,strict=True))
        for temp in doc["temperatures"]:
            for replica in case["replicas"]:
                entries=[r for r in training["traces"] if (r["temp"],r["replica"])==(temp,replica) and r["query"] in supports]
                if not entries:
                    continue
                trajectory=native[str(temp)][str(replica)]
                raw=trajectory["coords"]
                if len(raw)!=len(trajectory["dssp"]) or len(raw)!=trajectory.attrs["numFrames"]:
                    raise ValueError("native coordinates and DSSP use different physical indices")
                coords=np.asarray(raw[:doc["frame_cap"]],dtype=float)/10.
                for q in entries:
                    key=identity(q)
                    allowed=expected[key]
                    if len(coords)!=len(q["total"]):
                        raise ValueError("physical distance and bounded count clocks differ")
                    reference,values={},{}
                    for role,atoms in supports[q["query"]].items():
                        reference[role]=float(geo.measure(ref[None],atoms)[0][0])
                        values[role]=geo.measure(coords,atoms)[0]
                    positions=np.asarray(allowed["origins"],dtype=int)
                    grid=positions[:,None]+np.arange(1-doc["width"],1)
                    projected={r:z[grid] for r,z in values.items()}
                    if len(positions):
                        previous=authority[key]
                        checks={"main":np.asarray(previous["features"])[:,0,:],"swap":np.asarray(swaps[key]["value"])}
                        for r,z in projected.items():
                            output=np.column_stack((z[:,-1],z[:,-1]-z[:,-2]))
                            if not np.array_equal(output,checks[r]):
                                raise ValueError("original soft-distance prefix does not replay")
                        if (allowed["origins"]!=previous["origins"] or allowed["origins"]!=swaps[key]["origins"]
                                or not np.array_equal(np.asarray(q["total"])[grid],allowed["total"])):
                            raise ValueError("matched T07 window grid changed")
                        prefix.append(dict(key=list(key),origins=allowed["origins"],values={r:z.tolist() for r,z in projected.items()},
                                           reference=reference))
                    series.append(dict(temp=temp,replica=replica,query=q["query"],size=q["size"],code=q["code"],
                                       total=q["total"],values={r:z.tolist() for r,z in values.items()},reference=reference))
    if base.t07._tag(path)!=case["file_stat"]:
        raise ValueError("T07 native file changed during geometry projection")
    return dict(cluster=case["cluster"],traces=series),dict(cluster=case["cluster"],prefix=prefix),perf_counter()-start


def sources_for_projection(doc):
    _,cases=matched.config()
    train={r["cluster"]:r for i in range(5) for r in readz(pure.origin.training_file(i))["rows"]}
    index=[{r["cluster"]:r for r in readz(f)[key]} for f,key in (
        (pure.origin.PREFIX,"rows"),(oriented.PREFIX,"records"),(matched.PREFIX,"records"))]
    return ((doc,c,train[c["cluster"]],*(r[c["cluster"]] for r in index)) for c in cases)


def measured(doc,workers):
    return base.prior.parallel(measure,sources_for_projection(doc),workers)


def project(workers):
    doc=cfg()
    committed(CONFIG)
    tick=perf_counter()
    parts=measured(doc,workers)
    for i in range(5):
        seal(data_file(i),dict(config=digest(CONFIG),rows=[r for r,_,_ in parts if doc["sequence_folds"][r["cluster"]]==i]))
    rows=[r for _,r,_ in parts]
    n=sum(len(q["origins"]) for r in rows for q in r["prefix"])
    if len(rows)!=96 or n!=20219:
        raise ValueError("incomplete strict T07 physical match")
    seal(PREFIX,dict(config=digest(CONFIG),rows=rows,wall_s=perf_counter()-tick,worker_s=sum(s for *_,s in parts)))
    print("strict geometry measured",n,"matched native risk windows",flush=True)


def rng(doc,key,count,seed):
    digest_seed=int.from_bytes(sha256(repr((*key,seed)).encode()).digest()[:8],"big")
    draws=np.random.default_rng(digest_seed).standard_normal((count,doc["draws"],doc["horizon"],2))
    return np.minimum(ndtr(draws[...,0]),np.nextafter(1.,0.)),draws[...,1]


def decay(doc):
    return float(-np.expm1(-np.log(2.)*doc["dt"]/doc["time_half_ns"]))


def group_models(doc,models,rows,depths):
    grouped=defaultdict(list)
    for row in rows:
        for q in row["traces"]:
            grouped[f'{q["temp"]}:{q["code"]}'].append(q)
    if grouped.keys()!=models.keys():
        raise ValueError("matched physical records do not cover all frozen temperature and structure cells")
    result={}
    for key,b in models.items():
        choices={}
        for role in ROLES:
            use=role!="time"
            data=[(q["total"],q["size"],q["values"][role] if use else None,
                   q["reference"][role] if use else 0.) for q in grouped[key]]
            choices[role]=feedback.fit(b,"geometry" if use else "time",data,depth=depths[key.split(":")[0]],
                                        recursions=doc["recursions"],time_decay=decay(doc),penalty=doc["fit_penalty"])
        result[key]=choices
    return result


def simulate(doc,base_kernel,head,role,values,geometry,reference,size,innovations,depth,strength):
    use=role!="time"
    return feedback.generate(base_kernel,head,"geometry" if use else "time",size,values,*innovations,
                             depth=depth,strength=strength,auxiliary=geometry,reference=reference,time_decay=decay(doc))


def calibrate(doc,samplers,heads,rows,depth):
    measurements=defaultdict(list)
    windows=Counter()
    for r in rows:
        for q in r["traces"]:
            t=str(q["temp"])
            key=f'{t}:{q["code"]}'
            total=np.asarray(q["total"])
            starts=np.arange(doc["width"]-1,len(total)-doc["horizon"],doc["width"]+doc["horizon"])
            if len(starts)>doc["calibration_origins"]:
                starts=starts[np.linspace(0,len(starts)-1,doc["calibration_origins"],dtype=int)]
            if not len(starts):
                continue
            index=starts[:,None]+np.arange(1-doc["width"],1)
            observed=total[index]
            truth=total[starts[:,None]+np.arange(1,doc["horizon"]+1)]
            seed_key=(r["cluster"],*identity(q),"T07-feedback-physical-calibration")
            sampler=samplers[key]
            for seed in doc["calibration_seeds"]:
                innovations=rng(doc,seed_key,len(starts),seed)
                zero=sampler.generate(observed,q["size"],innovations[0],depth=depth[t])
                ref_score=history.count_crps(zero,truth,q["size"],doc["leads"]).mean(axis=0)
                risk=[]
                for role in ROLES:
                    scan=[ref_score]
                    for strength in doc["strengths"][1:]:
                        physical=simulate(doc,sampler,heads[key][role],role,observed,
                            np.asarray(q["values"][role])[index] if role!="time" else None,
                            q["reference"].get(role,0.),q["size"],innovations,depth[t],strength)[0]
                        scan.append(history.count_crps(physical,truth,q["size"],doc["leads"]).mean(axis=0))
                    risk.append(scan)
                measurements[t].append((r["cluster"],risk))
            windows[t]+=len(starts)
    output={}
    equal=pure.origin.origin.prior.equal_clusters
    for t,r in measurements.items():
        physical=equal(r).mean(axis=0)
        output[t]=dict(windows=windows[t],scores=dict(zip(ROLES,physical.tolist(),strict=True)),
                       chosen={role:doc["strengths"][int(v.mean(axis=-1).argmin())]
                               for role,v in zip(ROLES,physical,strict=True)})
    return output


def single_forecast(doc,base_kernel,head,row,q,peer,legacy,depth,scales):
    key=(row["cluster"],*identity(q))
    obs=np.asarray(q["total"],dtype=np.uint16)
    size=q["size"]
    blocks={a:dict(hash=[],event=[],entry=[],count_cdf=[],aux=[],aux_hash=[]) for a in ARMS}
    if peer and peer["origins"]!=q["origins"]:
        raise ValueError("geometric initial-state lookup displaced original risk windows")
    for seed,expected in zip(doc["seeds"],legacy["path"],strict=True):
        innovations=rng(doc,key,len(obs),seed)
        original=base_kernel.generate(obs,size,innovations[0],depth=depth)
        if sha256(original.tobytes()).hexdigest()!=expected:
            raise ValueError("14-byte base count path differs from the original paired kernel")
        forecasts={"base":(original,None)}
        if peer:
            def from_role(role,strength):
                return simulate(doc,base_kernel,head[role],role,obs,peer["values"].get(role),
                    peer["reference"].get(role,0.),size,innovations,depth,strength)
            exact,_=from_role("main",0.)
            if not np.array_equal(exact,original):
                raise ValueError("zero feedback changed bounded count path")
            for role in ROLES:
                forecasts[role]=from_role(role,1.)
                choice=scales[role]
                forecasts[role+"_cal"]=forecasts[role] if choice==1. else from_role(role,choice)
        else:
            forecasts.update({a:(original,None) for a in ARMS[1:]})
        for a,(count,z) in forecasts.items():
            b=blocks[a]
            b["hash"].append(sha256(count.tobytes()).hexdigest())
            b["event"].append(pure.prior.event_curve(count,size).mean(axis=1).tolist())
            b["entry"].append(np.any(4*count[:,:,:doc["horizon"]-doc["dwell"]+1]>=size,axis=2).mean(axis=1).tolist())
            b["count_cdf"].append(pure.physical_cdf(count,size,doc["leads"]))
            if z is not None:
                b["aux"].append(z[:,:,np.asarray(doc["leads"])-1].mean(axis=1))
                b["aux_hash"].append(sha256(z.tobytes()).hexdigest())
    for b in blocks.values():
        cdf=np.asarray(b.pop("count_cdf"))
        b["cdf"]=cdf.mean(axis=0).tolist()
        b["cdf2"]=np.square(cdf).mean(axis=0).tolist()
        b["aux"]=np.mean(b["aux"],axis=0).tolist() if b["aux"] else []
    return dict(key=list(key),origins=q["origins"],matched=bool(peer),physical=blocks)


def fold(job):
    doc,previous,prefix,geometry,save=job
    held=previous["index"]
    tune=(held+1)%5
    tick=perf_counter()
    training={i:readz(pure.origin.training_file(i))["rows"] for i in range(5) if i!=held}
    exterior={i:readz(data_file(i))["rows"] for i in training}
    seen={r["cluster"] for rows in exterior.values() for r in rows}
    if seen!=set(previous["fit_groups"]) or any(doc["sequence_folds"][r["cluster"]]!=i
                for i,rows in exterior.items() for r in rows):
        raise ValueError("distance feedback touched the held sequence or source group")
    depth={t:pure.ARMS.index(z["selected"]) for t,z in previous["calibration"].items()}
    provisional={k:history.CountHistory(v) for k,v in pure.cube(doc,[r for i,rows in training.items()
                                                                    if i!=tune for r in rows]).items()}
    estimates=group_models(doc,provisional,[r for i,rows in exterior.items() if i!=tune for r in rows],depth)
    physical=calibrate(doc,provisional,estimates,exterior[tune],depth)
    archived=readz(Path(previous["model"]))["models"]
    base_models={k:history.CountHistory(v) for k,v in archived.items()}
    heads=group_models(doc,base_models,[r for rows in exterior.values() for r in rows],depth)
    fit_s=perf_counter()-tick
    expected={tuple(q["key"]):q for q in previous["rows"]}
    out=[]
    for row in prefix:
        for q in row["traces"]:
            if not q["origins"]:
                continue
            key=(row["cluster"],*identity(q))
            t,structure=str(q["temp"]),q["code"]
            k=f"{t}:{structure}"
            old=expected.pop(key)
            selected=pure.ARMS[depth[t]]
            if old["origins"]!=q["origins"]:
                raise ValueError("frozen count baseline and rollout risk set disagree")
            out.append(single_forecast(doc,base_models[k],heads[k],row,q,geometry.get(key),old["physical"][selected],
                                       depth[t],physical[t]["chosen"]))
    if expected:
        raise ValueError("distance feedback lost frozen baseline groups")
    metadata=dict(index=held,depth=depth,calibration=physical,fit_groups=sorted(seen))
    if not save:
        return metadata,heads,out
    file=DEST/f"fit_{held}.json.gz"
    seal(file,dict(config=digest(CONFIG),models=heads))
    return metadata|dict(path=str(file),sha=digest(file),rows=out,fit_s=fit_s,wall_s=perf_counter()-tick)


def folds(doc,workers,save):
    prev=pure.checked()
    committed(CONFIG,PREFIX,*(data_file(i) for i in range(5)))
    geometry={r["cluster"]:r["prefix"] for r in readz(PREFIX)["rows"]}
    groups=pure.prior.split_prefix(doc)
    def arguments(i):
        rows=groups[i]
        authorized={(r["cluster"],*q["key"]):q for r in rows for q in geometry[r["cluster"]]}
        return doc,prev["folds"][i],rows,authorized,save
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fold,(arguments(i) for i in range(5))))


def forecast(workers):
    doc=cfg()
    tick=perf_counter()
    predictions=folds(doc,workers,True)
    seal(PRED,dict(config=digest(CONFIG),prefix=digest(PREFIX),folds=predictions,wall_s=perf_counter()-tick))
    print("sealed T07 coupled count and geometric forecasts",flush=True)


def checked():
    doc=cfg()
    p=readz(PRED)
    committed(CONFIG,PRED,*(Path(r["path"]) for r in p["folds"]))
    if ((p["config"],p["prefix"])!=(digest(CONFIG),digest(PREFIX)) or
            any(digest(Path(r["path"]))!=r["sha"] for r in p["folds"])):
        raise ValueError("T07 feedback predictions changed after sealing")
    return doc,p


def assess(doc,p):
    past={tuple(r["key"]):r for r in readz(pure.RAW)}
    out=[]
    for f in p["folds"]:
        i=f["index"]
        count={(r["cluster"],*identity(q)):q for r in readz(pure.origin.training_file(i))["rows"] for q in r["traces"]}
        distances={(r["cluster"],*identity(q)):q for r in readz(data_file(i))["rows"] for q in r["traces"]}
        for row in f["rows"]:
            key=tuple(row["key"])
            q=count[key]
            n=q["size"]
            pos=np.asarray(row["origins"])
            grid=pos[:,None]+np.arange(1,doc["horizon"]+1)
            physical=np.asarray(q["total"])[grid]
            truth=pure.prior.event_curve(physical,n)
            limit=doc["horizon"]-doc["dwell"]+1
            entry=np.any(4*physical[:,:limit]>=n,axis=1)
            observed=physical[:,np.asarray(doc["leads"])-1,None]<=np.arange(n)
            results={}
            for a,block in row["physical"].items():
                ev=np.asarray(block["event"])
                score=np.square(ev[:,:,-1]-truth[:,-1]).mean(axis=0)
                crps=np.maximum(0.,(np.asarray(block["cdf2"])-2*np.asarray(block["cdf"])*observed+observed).mean(axis=-1))
                aux=[]
                if block["aux"]:
                    role=a.split("_")[0]
                    ref=np.asarray(distances[key]["values"][role])[pos[:,None]+doc["leads"]]
                    aux=np.abs(np.asarray(block["aux"])-ref).tolist()
                results[a]=dict(brier=score.tolist(),curve=ev.mean(axis=0).tolist(),crps=crps.tolist(),
                    entry=np.asarray(block["entry"]).mean(axis=0).tolist(),aux_mae=aux)
            for j,o in enumerate(row["origins"]):
                old=past.pop((*key,o))
                if (truth[j].tolist()!=old["event"] or bool(entry[j])!=bool(old["entry"])
                        or float(results["base"]["brier"][j])!=old["arms"]["selected"]["loss"]):
                    raise ValueError("new dynamic score changed base event or denominator")
                out.append(dict(key=list((*key,o)),event=truth[j].tolist(),entry=bool(entry[j]),matched=row["matched"],
                    prior_h3=old["prior"]["historical_direct_h3"],
                    arms={a:{k:v[j] for k,v in block.items() if len(v)} for a,block in results.items()}))
    if past or len(out)!=21596:
        raise ValueError("entire registered risk denominator failed to replay")
    return out


def summary(doc,rows):
    equal=pure.origin.origin.prior.equal_clusters
    result={}
    for temp in doc["temperatures"]:
        payload={}
        for replica in ("all",0,1):
            roster=[r for r in rows if r["key"][1]==temp and (replica=="all" or r["key"][2]==replica)]
            views={"all":roster,"matched":[r for r in roster if r["matched"]]}
            by_support={}
            for view,data in views.items():
                risk=equal((r["key"][0],[r["arms"][a]["brier"] for a in ARMS]+[r["prior_h3"]]) for r in data)
                boot=np.random.default_rng(doc["seed"]).integers(len(risk),size=(doc["bootstrap_draws"],len(risk)))
                lower=(1-doc["primary_interval"])/2
                contrast={}
                keys=(*ARMS,"direct_h3")
                for a,b in (("main","base"),("main","time"),("main","swap"),("main_cal","base"),
                            ("main_cal","time_cal"),("main_cal","swap_cal"),("time_cal","base")):
                    d=risk[:,keys.index(a)]-risk[:,keys.index(b)]
                    contrast[f"{a}-{b}"]=dict(delta=float(d.mean()),ci=np.quantile(d[boot].mean(axis=1),[lower,1-lower]).tolist())
                curve={a:equal((r["key"][0],r["arms"][a]["curve"]) for r in data).mean(axis=0).tolist() for a in ARMS}
                curve["native"]=equal((r["key"][0],r["event"]) for r in data).mean(axis=0).tolist()
                entry={a:float(equal((r["key"][0],r["arms"][a]["entry"]) for r in data).mean()) for a in ARMS}
                entry["native"]=float(equal((r["key"][0],r["entry"]) for r in data).mean())
                crps={a:equal((r["key"][0],r["arms"][a]["crps"]) for r in data).mean(axis=0).tolist() for a in ARMS}
                measure={a:equal((r["key"][0],r["arms"][a]["aux_mae"]) for r in data if "aux_mae" in r["arms"][a]
                                 ).mean(axis=0).tolist() for a in ("main","swap","main_cal","swap_cal")}
                by_support[view]=dict(windows=len(data),clusters=len(risk),brier=dict(zip(keys,risk.mean(axis=0).tolist(),strict=True)),
                    paired=contrast,curve=curve,entry=entry,conditional={a:curve[a][-1]/p for a,p in entry.items()},
                    crps=crps,distance_mae=measure)
            payload[str(replica)]=by_support
        result[str(temp)]=payload
    return result


def score():
    doc,p=checked()
    tick=perf_counter()
    rows=assess(doc,p)
    seal(RAW,rows)
    tracks=summary(doc,rows)
    write(SUMMARY,dict(predictions=digest(PRED),raw=digest(RAW),tracks=tracks,wall_s=perf_counter()-tick))
    for t,d in tracks.items():
        print(t,d["all"]["matched"]["brier"],flush=True)


def verify(workers):
    doc,p=checked()
    refreshed=measured(doc,workers)
    for i in range(5):
        rebuilt=[r for r,_,_ in refreshed if doc["sequence_folds"][r["cluster"]]==i]
        if rebuilt!=readz(data_file(i))["rows"]:
            raise ValueError("native geometric traces differ")
    if [r for _,r,_ in refreshed]!=readz(PREFIX)["rows"]:
        raise ValueError("authorized soft-distance observations differ")
    hashes=0
    for f,(m,heads,rows) in zip(p["folds"],folds(doc,workers,False),strict=True):
        if any(f[k]!=v for k,v in m.items()) or heads!=readz(Path(f["path"]))["models"] or rows!=f["rows"]:
            raise ValueError("paired T07 free geometry feedback did not replay")
        hashes+=sum(len(b["hash"])+len(b["aux_hash"]) for r in rows for b in r["physical"].values())
    scored=assess(doc,p)
    if scored!=readz(RAW) or summary(doc,scored)!=read(SUMMARY)["tracks"]:
        raise ValueError("original T07 task risk or physical score did not replay")
    write(AUDIT,dict(windows=len(scored),matched=sum(r["matched"] for r in scored),path_groups=hashes))
    print("exact native T07 projection, paths and score replay",len(scored),hashes,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","project","forecast","score","verify"))
    cli.add_argument("--workers",type=int,default=5)
    args=cli.parse_args()
    if args.stage in ("freeze","score"):
        {"freeze":freeze,"score":score}[args.stage]()
    else:
        {"project":project,"forecast":forecast,"verify":verify}[args.stage](args.workers)
