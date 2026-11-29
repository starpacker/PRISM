"""Evaluate multilead T15 conditional prediction with broad permitted geometry."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import h5py
import joblib
import numpy as np

from prism import data
from prism.v3 import t15_broad_closure as probe, t15_soft_feedback as temporal
from prism.v3.q3_closure import disjoint_donors
from scripts import v3_mdcath_t15_context_dynamics as parent


old, direct, io = parent.old, parent.direct, parent.io
DEST = old.DEST.with_name("mdcath_v3_t15_broad_closure_v1")
CONFIG, TRAIN, PREFIX, FIT, POS, PRED, RAW, SUMMARY, AUDIT = (DEST/n for n in (
    "config.json","train.npz","prefix.npz","fit.joblib","positive.json","forecast.json.gz","scores.json.gz","summary.json","audit.json"))
CAPACITY = {13: ("base","history","geometry","full","sham"), 27: ("history","full","sham")}
TESTS = ((13,"geometry","history"),(13,"full","history"),(13,"full","sham"),(27,"full","history"),(27,"full","sham"))


def freeze():
    c = parent.config()
    attrs = ("temperatures","fit_clusters","calibration_clusters","origins","observed","horizon","primary_origin",
             "draws","bootstrap_draws","bootstrap_seed","minimum_relative_gain")
    deps = (Path(__file__),Path(probe.__file__),Path(temporal.__file__),old.CONFIG,old.TRAIN,old.PREFIX,
            direct.STATIC,parent.RAW,parent.CONFIG,Path("prism/v3/q3_closure.py"))
    io.WRITE(CONFIG,dict(**{k:c[k] for k in attrs},commit=io.support.git("rev-parse","HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())):io.DIGEST(p) for p in deps},leads=[1,4,16],
        training_step=6,capacities=CAPACITY,paired_tests=TESTS,alpha=.05/(len(TESTS)*3*2),
        minimum_nll_gain=.05,positive_gain=.10,sham_tolerance=.10,control_seed=3011057,
        positive_history_columns=68,positive_side_columns=135,positive_sizes=[5600,1400,1400],
        contract="Fit original T15 coordinate at 1, 4 and 16 ns on the same legal initial prefixes. All arms "
                 "share a 36-byte temporal state, declared physical clock, the old contact-graph geometry and "
                 "new frame-zero reference summaries. Restore the full target history. Then add either "
                 "native and nearby nonnative C-alpha distances plus backbone summaries, or those summaries "
                 "plus observed DSSP. The sham replaces only dynamic side histories with a donor from a "
                 "different sequence group at the same source partition, temperature and origin. No future "
                 "atom coordinates enter either probe; independent native future only supplies target labels.",
        score="Shared clipped-rounded Gaussian on the original native contact count lattice. Fit means "
              "on 128 training clusters, variance on 32 separate clusters. Score NLL at each lead and original "
              "endpoint CRPS. Primary adjusted intervals cover registered comparisons, leads and development "
              "tracks. Separate broad feature probe evidence from a true full-atom information bound. "
              "Historical test and final confirmation remain sealed."))


def config():
    c = json.loads(CONFIG.read_bytes())
    if any(io.DIGEST(Path(p))!=h for p,h in c["sources"].items()):
        raise ValueError("T15 broad closure source provenance changed")
    return c


def project_one(job):
    c,(_,stage,track,info,replicas,path,size,stamp) = job
    indices = np.asarray(info["backbone"])
    records, geometry, secondary, reference = [], [], [], []
    start = perf_counter()
    with h5py.File(path,"r") as f:
        source = data.md_group(f)
        for t in c["temperatures"]:
            for rep in replicas:
                trajectory = source[str(t)][str(rep)]
                coords, dssp = trajectory["coords"], trajectory["dssp"]
                if coords.attrs["unit"]!="Angstrom" or len(coords)!=len(dssp):
                    raise ValueError("native backbone and DSSP grid has changed")
                if stage=="train":
                    last = min(101,len(coords))-c["horizon"]
                    ages = np.union1d(np.arange(2,last,c["training_step"]),[a for a in c["origins"] if a<last])
                else:
                    ages = np.asarray(c["origins"])
                indices_ = ages[:,None] + np.arange(1-c["observed"],1)
                take = np.unique(np.r_[0,indices_.ravel()])
                xyz = coords[take].astype(np.float32)[:,indices,:]*.1
                sec = dssp[take]
                target, shape, loss, pairs = probe.describe(xyz,sec)
                ref = np.r_[shape[0],loss[0]]
                k = np.searchsorted(take,indices_)
                g = sha256(pairs.tobytes()).hexdigest()
                records.extend(dict(key=[track,info["system"],t,rep,int(a)],cluster=info["cluster"],n=len(pairs),
                                    graph=g,size=size,mtime=stamp,target=q.tolist()) for a,q in zip(ages,target[k],strict=True))
                geometry.append((shape[k]-shape[0]).reshape(len(k),-1).astype(np.float32))
                secondary.append((loss[k]-loss[0]).reshape(len(k),-1).astype(np.float32))
                reference.append(np.broadcast_to(ref,(len(k),len(ref))).astype(np.float32))
    stat = path.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(size,stamp):
        raise ValueError("T15 backbone source changed during projection")
    return records,np.concatenate(geometry),np.concatenate(secondary),np.concatenate(reference),perf_counter()-start


def projected(c, stage, workers):
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        native = list(pool.map(project_one,((c,q) for q in old.jobs(old.config(),stage))))
    rows = [r for s,*_ in native for r in s]
    geo, ss, ref = (np.concatenate([b[i] for b in native]) for i in range(1,4))
    expected = {old.identity(r):r for r in io.READZ(old.TRAIN if stage=="train" else old.PREFIX)["rows"]}
    for r in rows:
        key = tuple(r["key"])
        p = expected[key[:-1]]
        if stage=="train":
            q = p["total"][key[-1]+1-c["observed"]:key[-1]+1]
        else:
            q = p["total"][c["origins"].index(key[-1])]
        if (r["graph"],r["n"],r["size"],r["mtime"],r["target"])!=(
            p["target_sha256"],p["capacity"],p["source_size"],p["source_mtime_ns"],q):
            raise ValueError("T15 broad geometry changed a registered hard target or static graph")
    return dict(rows=rows,geometry=geo,secondary=ss,reference=ref),perf_counter()-start,sum(v[-1] for v in native)


def project(workers):
    c = config()
    io.committed(CONFIG)
    for stage,path in (("train",TRAIN),("prefix",PREFIX)):
        fields,wall,worker=projected(c,stage,workers)
        meta = json.dumps(dict(config=io.DIGEST(CONFIG),rows=fields.pop("rows"),wall_s=wall,worker_s=worker))
        with path.open("xb") as f:
            np.savez_compressed(f,metadata=meta,**fields)
        print(stage,path,flush=True)


def archive(path):
    with np.load(path) as f:
        meta = json.loads(str(f["metadata"]))
        if meta["config"] != io.DIGEST(CONFIG):
            raise ValueError("T15 broad considered prefix or training contract changed")
        return meta["rows"],{a:f[a] for a in ("geometry","secondary","reference")}


def block(rows, fields, indices, static, c):
    r = [rows[k] for k in indices]
    q = np.asarray([w["target"] for w in r])
    n = np.asarray([w["n"] for w in r])
    origin = np.asarray([w["key"][-1] for w in r])
    shared = np.column_stack(([static[tuple(w["key"][:-1])] for w in r], fields["reference"][indices], np.log1p(origin)))
    rate = -np.expm1(-np.log(2.)/3.)
    half = [7.,3.]
    # The four target/EMA coordinates plus the two time-feedback coordinates in the 36-byte layout.
    amounts = [np.r_[direct.rep.features(i[None,:],None,int(cap),half,s[None,:],"compact")[0],
                    temporal.side_state(i[None,:],None,int(cap),rate,"time")[0]]
               for i,cap,s in zip(q,n,shared,strict=True)]
    base = np.asarray(amounts)
    full_target = np.column_stack((base,q/n[:,None]))
    extra = fields["geometry"][indices]
    dssp = fields["secondary"][indices]
    both = np.column_stack((extra,dssp))
    if (full_target.shape[-1],both.shape[-1]) != (c["positive_history_columns"],c["positive_side_columns"]):
        raise ValueError("T15 positive-control and native probe widths differ")
    donor = np.empty(len(indices),dtype=int)
    groups = np.asarray([w["cluster"] for w in r])
    for a in np.unique(origin):
        ix = np.flatnonzero(origin==a)
        donor[ix] = ix[disjoint_donors(groups[ix],c["control_seed"]+int(a))]
    return dict(base=base,history=full_target,geometry=np.column_stack((full_target,extra)),
                full=np.column_stack((full_target,both)),sham=np.column_stack((full_target,both[donor]))),n,r


def labels(archive_rows, selected, leads):
    return np.array([[archive_rows[tuple(r["key"][:-1])][r["key"][-1]+j] for j in leads] for r in selected])


def fit_temp(job):
    c,t,rows,fields,statics,history = job
    start=perf_counter()
    def select(groups):
        ids = np.asarray([i for i,r in enumerate(rows) if r["key"][2]==t and r["cluster"] in groups])
        x,n,r = block(rows,fields,ids,statics,c)
        return x,labels(history,r,c["leads"])/n[:,None],len(ids)
    x,y,nfit = select(c["fit_clusters"])
    a,b,ncal = select(c["calibration_clusters"])
    models = {f"{leaves}/{role}/{lead}":probe.fit_probe(x[role],y[:,i],a[role],b[:,i],leaves=leaves,seed=c["control_seed"])
              for leaves,arms in CAPACITY.items() for role in arms for i,lead in enumerate(c["leads"])}
    return models,dict(temperature=t,fit_windows=nfit,calibration_windows=ncal,wall_s=perf_counter()-start)


def positive(c):
    rng=np.random.default_rng(c["control_seed"])
    q = rng.uniform(.6,.8,sum(c["positive_sizes"]))
    driver = rng.normal(0.,.04,len(q))
    n = 300
    outcome = np.rint((q+driver+rng.normal(0.,.025,len(q)))*n).clip(0,n)
    fit,cal,test = np.split(np.arange(len(q)),np.cumsum(c["positive_sizes"])[:2])
    x = np.column_stack((q,rng.normal(size=(len(q),c["positive_history_columns"]-1))))
    signal = np.column_stack((driver,rng.normal(size=(len(q),c["positive_side_columns"]-1))))
    sham = np.empty_like(signal)
    for i in (fit,cal,test):
        sham[i] = signal[rng.permutation(i)]
    variants = dict(history=x,full=np.column_stack((x,signal)),sham=np.column_stack((x,sham)))
    report = {}
    for leaves in CAPACITY:
        r = {}
        for a,v in variants.items():
            model = probe.fit_probe(v[fit],outcome[fit]/n,v[cal],outcome[cal]/n,leaves=leaves,seed=c["control_seed"])
            loc,sd = probe.apply(model,v[test])
            r[a] = float(probe.log_mass(outcome[test],n,loc,sd).mean()*-1.)
        report[str(leaves)] = dict(**r,passed=(r["history"]-r["full"]>=c["positive_gain"] and
                                               abs(r["history"]-r["sham"])<=c["sham_tolerance"]))
    return report


def build(c):
    rows,fields=archive(TRAIN)
    statics=direct.archive_static()
    history={old.identity(r):r["total"] for r in io.READZ(old.TRAIN)["rows"]}
    with ProcessPoolExecutor(max_workers=3) as pool:
        parts=list(pool.map(fit_temp,((c,t,rows,fields,statics,history) for t in c["temperatures"])))
    return {str(r["temperature"]):m for m,r in parts},[r for _,r in parts],positive(c)


def fit():
    c=config()
    io.committed(CONFIG,TRAIN,PREFIX)
    start=perf_counter()
    m,stats,p=build(c)
    with FIT.open("xb") as f:
        joblib.dump(m,f,compress=3)
    io.WRITE(POS,dict(config=io.DIGEST(CONFIG),fit=io.DIGEST(FIT),controls=p,training=stats,wall_s=perf_counter()-start))


def forecast_rows(c, models):
    data_,features=archive(PREFIX)
    statics=direct.archive_static()
    predictions=[]
    for track in old.TRACKS:
        for temperature in c["temperatures"]:
            idx=np.asarray([i for i,row in enumerate(data_) if row["key"][0]==track and row["key"][2]==temperature])
            x,n,rows=block(data_,features,idx,statics,c)
            fitted=models[str(temperature)]
            forecasts={}
            for leaves,roles in CAPACITY.items():
                for a in roles:
                    name=f"{leaves}/{a}"
                    projected=[probe.apply(fitted[f"{name}/{j}"],x[a]) for j in c["leads"]]
                    forecasts[name]=np.asarray(projected).transpose(2,0,1)
            predictions.extend(r | {"prediction":{a:d[i].tolist() for a,d in forecasts.items()}} for i,r in enumerate(rows))
    if len(predictions)!=432 or len({tuple(r["key"]) for r in predictions})!=432:
        raise ValueError("T15 broad probe forecast changed the original denominator")
    return sorted(predictions,key=lambda r:r["key"])


def forecast():
    c=config()
    io.committed(CONFIG,TRAIN,PREFIX,FIT,POS)
    controls=json.loads(POS.read_bytes())
    if (controls["config"],controls["fit"])!=(io.DIGEST(CONFIG),io.DIGEST(FIT)):
        raise ValueError("T15 broad probe model changed after sealing")
    start=perf_counter()
    rows=forecast_rows(c,joblib.load(FIT))
    io.seal(PRED,dict(config=io.DIGEST(CONFIG),fit=io.DIGEST(FIT),prefix=io.DIGEST(PREFIX),rows=rows,
                     wall_s=perf_counter()-start))


def checked():
    io.committed(CONFIG,FIT,POS,PREFIX,PRED)
    p=io.READZ(PRED)
    if any(p[k]!=io.DIGEST(v) for k,v in (("config",CONFIG),("fit",FIT),("prefix",PREFIX))):
        raise ValueError("T15 broad future prediction provenance changed")
    return p


def raw_scores(c,p,workers):
    reference=parent.read_truth(c,workers)
    old_truth={tuple(r["key"]):r for r in io.READZ(parent.RAW)}
    lead_index=[parent.LEADS.index(j) for j in c["leads"]]
    out=[]
    for r in p["rows"]:
        k=tuple(r["key"])
        future=reference.pop(k)
        history=old_truth.pop(k)
        y=np.asarray(future["count"])
        n=r["n"]
        if (future["n"],future["source_sha"],future["size"],future["mtime"],y.tolist()) != (
              n,r["graph"],r["size"],r["mtime"],[history["counts"][i] for i in lead_index]):
            raise ValueError("T15 broad probe labels changed the original identity or contact count")
        z=(y[-1]/n).astype(np.float32)
        losses={}
        for a,d in r["prediction"].items():
            mean,sd=np.asarray(d).T
            sample=probe.endpoint_counts(mean,sd,np.full(len(mean),n),c["draws"])/n
            low,high=np.quantile(sample,[.05,.95],axis=1)
            losses[a]=dict(nll=(-probe.log_mass(y,n,mean,sd)).tolist(),
                          rmse_proxy=np.square(y/n-mean).tolist(),
                          coverage90=((y/n>=low)&(y/n<=high)).tolist(),crps=float(old.crps(sample[-1],z)))
        out.append(dict(key=list(k),cluster=r["cluster"],truth=y.tolist(),loss=losses))
    if reference or old_truth or len(out)!=432:
        raise ValueError("T15 broad probe score changed native window count")
    return out


def summarize(c,rows):
    out={}
    roles=tuple(f"{leaves}/{a}" for leaves,arms in CAPACITY.items() for a in arms)
    for track in old.TRACKS:
        for temp in (*c["temperatures"],"pooled"):
            for window in ("primary","all"):
                active=[r for r in rows if r["key"][0]==track and (temp=="pooled" or r["key"][2]==temp)
                      and (window=="all" or r["key"][-1]==c["primary_origin"])]
                clustered=defaultdict(list)
                for r in active:
                    clustered[r["cluster"]].append([[*r["loss"][a]["nll"],r["loss"][a]["crps"],
                         *r["loss"][a]["coverage90"],*r["loss"][a]["rmse_proxy"]] for a in roles])
                values=np.asarray([np.mean(clustered[key],axis=0) for key in sorted(clustered)])
                sample=np.random.default_rng(c["bootstrap_seed"]).integers(len(values),size=(c["bootstrap_draws"],len(values)))
                contrasts={}
                comparisons=(*TESTS,(13,"history","base"),(13,"sham","history"),(27,"sham","history"))
                for leaves,given,baseline in comparisons:
                    a,b=(roles.index(f"{leaves}/{role}") for role in (given,baseline))
                    delta=values[:,b,:4]-values[:,a,:4]
                    q=np.quantile(delta[sample].mean(1),[c["alpha"]/2,1.-c["alpha"]/2],axis=0).T
                    ci95=np.quantile(delta[sample].mean(1),[.025,.975],axis=0).T
                    contrasts[f"{leaves}/{baseline}-{given}"]=dict(nll_gain=delta[:,:3].mean(0).tolist(),
                        adjusted_nll=q[:3].tolist(),crps_gain=float(delta[:,3].mean()),
                        crps_ci95=ci95[3].tolist(),crps_relative=float(delta[:,3].mean()/values[:,b,3].mean()))
                mean=values.mean(0)
                d={a:dict(nll=v[:3].tolist(),crps=float(v[3]),coverage90=v[4:7].tolist(),rmse=np.sqrt(v[7:]).tolist())
                   for a,v in zip(roles,mean,strict=True)}
                out[f"{track}/{temp}/{window}"]=dict(windows=len(active),clusters=len(values),mean=d,contrasts=contrasts)
    return out


def score(workers):
    c,p=config(),checked()
    start=perf_counter()
    rows=raw_scores(c,p,workers)
    io.seal(RAW,rows)
    result=summarize(c,rows)
    io.WRITE(SUMMARY,dict(forecast=io.DIGEST(PRED),raw=io.DIGEST(RAW),results=result,wall_s=perf_counter()-start))
    for s,d in result.items():
        if s.endswith("pooled/primary"):
            print(s,d["contrasts"]["13/history-full"],flush=True)


def verify(workers):
    c,p=config(),checked()
    start=perf_counter()
    for stage,path in (("train",TRAIN),("prefix",PREFIX)):
        rows,fields=archive(path)
        fresh,_,_=projected(c,stage,workers)
        if rows!=fresh["rows"] or any(not np.array_equal(v,fresh[k]) for k,v in fields.items()):
            raise ValueError("T15 broad legal dynamics or topology did not replay")
    refit,train,pcontrol=build(c)
    original=json.loads(POS.read_bytes())
    if pcontrol!=original["controls"] or any(a[k]!=b[k] for a,b in zip(train,original["training"],strict=True)
                                             for k in a if k!="wall_s"):
        raise ValueError("T15 broad positive control or model fit provenance changed")
    for model in (refit,joblib.load(FIT)):
        if forecast_rows(c,model)!=p["rows"]:
            raise ValueError("T15 broad sealed probability predictions failed refit replay")
    rows=raw_scores(c,p,workers)
    if rows!=io.READZ(RAW) or summarize(c,rows)!=json.loads(SUMMARY.read_bytes())["results"]:
        raise ValueError("T15 broad native labels or scores failed replay")
    nprobe=sum(map(len,CAPACITY.values()))*len(c["leads"])
    io.WRITE(AUDIT,dict(exact=True,windows=len(rows),predictions=len(rows)*nprobe,all_models=nprobe*len(c["temperatures"]),
                        wall_s=perf_counter()-start))
    print("exact T15 broad source, fits, labels and scores",len(rows),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","project","fit","forecast","score","verify"))
    parser.add_argument("--workers",type=int,default=18)
    args=parser.parse_args()
    if args.stage in ("project","score","verify"):
        {"project":project,"score":score,"verify":verify}[args.stage](args.workers)
    else:
        {"freeze":freeze,"fit":fit,"forecast":forecast}[args.stage]()
