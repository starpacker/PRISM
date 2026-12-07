"""Small prefix feature adapter and nested joint competing-risk CPU models."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
from pathlib import Path
import gzip
import json
import time

import h5py
import joblib
import mdtraj as md
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from prism.v3.t15_native_contacts import native_edges
from scripts import v5_final_feasibility as g
from scripts.v5_atlas_nonlocal_gap import group_folds
from scripts.v5_atlas_nonlocal_gap_models import equal_cluster_mean


def static_geometry(domain,case):
    """Same embedded-PDB reconstruction and chain-break policy as native T07."""
    records=g.mdcath_pdb_records(domain);keys=g.md_residue_keys(records)
    residue=np.r_[0,np.cumsum([a!=b for a,b in zip(keys[1:],keys[:-1],strict=True)])]
    names=[line[12:16].strip() for line in records]
    xyz=np.array([[float(line[p:p+8]) for p in (30,38,46)] for line in records])* .1
    ca=np.flatnonzero(np.array(names)=='CA');top=md.Topology();coords=[]
    if len(ca)!=case['n_residues']:raise ValueError('Static CA correspondence changed')
    for i,name in enumerate(names):
        if i==0 or residue[i]!=residue[i-1]:
            if i==0 or keys[i][:2]!=keys[i-1][:2] or np.linalg.norm(xyz[ca[residue[i]]]-xyz[ca[residue[i]-1]])>.55:chain=top.add_chain()
            res=top.add_residue(records[i][17:20].strip(),chain)
        if name in ('N','CA','C','O','OT1','O1'):
            normal='O' if name in ('OT1','O1') else name
            top.add_atom(normal,md.element.get_by_symbol(normal[0]),res);coords.append(xyz[i])
    codes=md.compute_dssp(md.Trajectory(np.array(coords)[None],top),simplified=True)[0]
    a,b=case['selected_pair']
    return dict(reference_ca=xyz[ca],ca_indices=ca,A=a['residues'],B=b['residues'],typeA=a['code'],typeB=b['code'],codes=codes)


def radius(x):return np.sqrt(np.mean(np.sum((x-x.mean(axis=-2,keepdims=True))**2,axis=-1),axis=-1))


def prefix_features(ca,dssp,static):
    ca=np.asarray(ca,float);dssp=np.asarray(dssp)
    ref=np.asarray(static['reference_ca'],float);a=np.asarray(static['A']);b=np.asarray(static['B']);n=len(ref)
    if ca.shape!=(3,n,3) or dssp.shape!=(3,n) or not np.isfinite(ca).all() or not np.isin(dssp,g.t07.DSSP_SYMBOLS).all():raise ValueError('Only3 finite legal prefix frames allowed')
    la=g.t07.regional_loss(dssp,dict(code=static['typeA'],residues=a.tolist())).astype(float)
    lb=g.t07.regional_loss(dssp,dict(code=static['typeB'],residues=b.tolist())).astype(float)
    ra=float(radius(ref[a]));rb=float(radius(ref[b]));rg=float(radius(ref));sep=float(np.linalg.norm(ref[a].mean(0)-ref[b].mean(0)))
    meta=[len(a),len(b),int(static['typeA']=='H'),int(static['typeB']=='H'),(b[0]-a[-1])/n,n,sep,ra,rb]
    A=np.r_[la,lb,np.diff(la),np.diff(lb),la*lb,la+lb,la-lb,meta]
    edges,lengths=native_edges(ref);left,right=edges.T
    formed=np.linalg.norm(ca[:,left]-ca[:,right],axis=-1)<.8
    def fraction(mask):return formed[:,mask].mean(1) if mask.any() else np.full(3,np.nan)
    def ratio(v,denom):return v/denom if denom>1e-12 else np.full(3,np.nan)
    def append(previous,channels):
        values=[];masks=[]
        for channel in channels:
            channel=np.asarray(channel,float);ok=bool(np.isfinite(channel).all());values.extend(np.r_[channel,np.diff(channel)] if ok else np.zeros(5));masks.append(int(ok))
        return np.r_[previous,values,masks]
    code=static['codes'];regular=np.isin(code,['H','E'])
    same=(np.isin(dssp,[b'H',b'G',b'I'])&(code=='H'))|(np.isin(dssp,[b'E',b'B'])&(code=='E'))
    ss=same[:,regular].mean(1) if regular.any() else np.full(3,np.nan)
    B=append(A,[fraction(np.ones(len(edges),bool)),ratio(radius(ca),rg),ss])
    ina=np.isin(edges,a);inb=np.isin(edges,b)
    inter=(ina[:,0]&inb[:,1])|(ina[:,1]&inb[:,0]);bounda=ina[:,0]^ina[:,1];boundb=inb[:,0]^inb[:,1]
    C=append(B,[fraction(inter),fraction(bounda),fraction(boundb),ratio(radius(ca[:,a]),ra),ratio(radius(ca[:,b]),rb),ratio(np.linalg.norm(ca[:,a].mean(1)-ca[:,b].mean(1),axis=1),sep)])
    extras=[]
    for block in np.array_split(np.arange(n),4):
        inside=np.isin(edges,block);extras.append(fraction(inside[:,0]^inside[:,1]))
    extras.append(ratio(np.linalg.norm(ca[:,-1]-ca[:,0],axis=1),float(np.linalg.norm(ref[-1]-ref[0]))))
    separations=right-left;count=formed.sum(1)
    order=np.divide(formed@separations,count,out=np.full(3,np.nan),where=count>0)
    extras.append(ratio(order,float(separations.mean()) if len(separations) else 0))
    extras.append(ratio(np.linalg.norm(ca[:,3:]-ca[:,:-3],axis=-1).mean(1),float(np.linalg.norm(ref[3:]-ref[:-3],axis=-1).mean())))
    centered=ca-ca.mean(1,keepdims=True);eig=np.linalg.eigvalsh(np.einsum('tni,tnj->tij',centered,centered)/n)
    extras.append(1.5*(eig*eig).sum(1)/np.maximum(eig.sum(1)**2,1e-24)-.5)
    E=append(C,extras)
    if [len(x) for x in (A,B,C,E)]!=[28,46,82,130]:raise ValueError('Frozen feature layout changed')
    return dict(A=A,B=B,C=C,E=E)


def features():
    g.check_budget();coverage=g.read(g.BASE/'coverage_v1.json')
    if not coverage['gate_A']['passed']:raise ValueError('GateA failed: no geometry/model development authorized')
    start=time.perf_counter();cpu=time.process_time();cases=g.read(g.BASE/'static_v1.json')['cases'];groups=defaultdict(list)
    for r in coverage['outcomes']:
        if r['predictive_eligible']:groups[r['system'],r['replica']].append(r)
    rows=[];costs=[];supports=[]
    for case in cases:
        if not any((case['system'],rep) in groups for rep in (0,1)):continue
        g.check_budget();p=g.root()/case['file'];t0=time.perf_counter();c0=time.process_time()
        if g.t07._tag(p)!=case['file_stat']:raise ValueError('Frozen geometry source changed')
        with h5py.File(p,'r') as file:
            domain=g.md_group(file)
            if g.sha256(domain['pdbProteinAtoms'][()]).hexdigest()!=case['reference_pdb_sha256']:raise ValueError('Static reference identity changed')
            static=static_geometry(domain,case);edges,lengths=native_edges(static['reference_ca'])
            mapping=dict(ca_indices=static['ca_indices'].tolist(),regionA=static['A'],regionB=static['B'],native_edges=edges.tolist())
            supports.append(dict(system=case['system'],cluster=case['cluster'],mapping=mapping,mapping_json_bytes=len(json.dumps(mapping,sort_keys=True,separators=(',',':')).encode()),native_contact_count=len(edges),reference_sha256=case['reference_pdb_sha256']))
            for replica in (0,1):
                g.assert_replica(replica);group=groups.get((case['system'],replica),[])
                if not group:continue
                indices=np.unique([i for r in group for i in range(r['origin']-2,r['origin']+1)])
                trace=domain['413'][str(replica)]
                if trace['coords'].attrs.get('unit')!='Angstrom':raise ValueError('Unexpected coordinate unit')
                raw=trace['coords'][indices];coords=raw[:,static['ca_indices']].astype(float)*.1;codes=trace['dssp'][indices]
                for r in group:
                    ix=np.searchsorted(indices,np.arange(r['origin']-2,r['origin']+1));values=prefix_features(coords[ix],codes[ix],static)
                    if not np.array_equal(values['A'][:3],r['historyA']) or not np.array_equal(values['A'][3:6],r['historyB']):raise ValueError('Native prefix loss and coverage labels disagree')
                    identity={k:r[k] for k in ('system','cluster','replica','temperature_K','origin','category','outcome_bin','onset')}
                    rows.append(dict(**identity,features={k:v.tolist() for k,v in values.items()}))
        costs.append(dict(system=case['system'],wall_seconds=time.perf_counter()-t0,cpu_seconds=time.process_time()-c0))
    expected={(r['system'],r['replica'],r['origin']) for r in coverage['outcomes'] if r['predictive_eligible']}
    if {(r['system'],r['replica'],r['origin']) for r in rows}!=expected:raise ValueError('Missing prefix features')
    payload=dict(spec_sha256=g.digest(g.SPEC),coverage_sha256=g.digest(g.BASE/'coverage_v1.json'),rows=rows,supports=supports,costs=costs,
                 wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,feature_dimensions=dict(A=28,B=46,C=82,E=130),
                 read_scope='Only selected origin-2..origin HDF5 coordinate/DSSP samples; native coordinates converted Angstrom to nm; static reference always embedded PDB, never earlier dynamic frame0 outside prefix')
    with gzip.open(g.BASE/'features_v1.json.gz','xt') as out:json.dump(payload,out,separators=(',',':'),allow_nan=False)
    print('Features',len(rows),'wall',payload['wall_seconds'],flush=True)


def risk_rows(x,target,clusters):
    target=np.asarray(target,int);lead=np.where(target<42,target%14+1,14);idx,t=np.nonzero(np.arange(1,15)[None,:]<=lead[:,None])
    labels=np.where((target[idx]<42)&(t+1==lead[idx]),target[idx]//14+1,0)
    counts=Counter(clusters);w=np.array([1/counts[c] for c in clusters])[idx];w/=w.mean();u=(t+1)/14
    return np.column_stack((np.asarray(x)[idx],u,u*u)),labels,w,idx


def fit_model(x,target,clusters,cfg):
    design,y,w,_=risk_rows(x,target,clusters);scaler=None
    if len(np.unique(y))<2:return dict(constant=int(y[0]))
    if cfg['kind']=='logistic':
        scaler=StandardScaler().fit(design,sample_weight=w);design=scaler.transform(design)
        model=LogisticRegression(C=cfg['C'],max_iter=cfg['max_iter'],solver='lbfgs',random_state=g.spec()['seed'])
    else:model=HistGradientBoostingClassifier(max_iter=cfg['max_iter'],max_leaf_nodes=cfg['leaves'],min_samples_leaf=cfg['min_samples_leaf'],l2_regularization=cfg['l2'],early_stopping=False,random_state=g.spec()['seed'])
    model.fit(design,y,sample_weight=w);return dict(model=model,scaler=scaler)


def predict(model,x):
    x=np.asarray(x,float);u=np.tile(np.arange(1,15)/14,len(x));design=np.column_stack((np.repeat(x,14,axis=0),u,u*u));p=np.zeros((len(design),4))
    if 'constant' in model:p[:,model['constant']]=1
    else:
        if model['scaler'] is not None:design=model['scaler'].transform(design)
        p[:,model['model'].classes_.astype(int)]=model['model'].predict_proba(design)
    eps=g.spec()['predictive']['probability_uniform_mixture'];p=(1-eps)*p+eps/4
    return g.competing_pmf(p.reshape(-1,14,4))


def fitting_budget(start=False):
    g.check_budget();p=g.BASE/'fit_budget_v1.json'
    if not p.exists():
        if not start:raise ValueError('Fitting budget not registered')
        now=datetime.now(timezone.utc);g.write(p,dict(started_utc=now.isoformat(),deadline_utc=(now+timedelta(seconds=2700)).isoformat(),maximum_seconds=2700))
    if datetime.now(timezone.utc)>=datetime.fromisoformat(g.read(p)['deadline_utc']):raise TimeoutError('Cumulative45-minute predictive cap reached')


def fit(arms):
    coverage=g.read(g.BASE/'coverage_v1.json')
    if not coverage['gate_A']['passed']:raise ValueError('GateA failed, fitting prohibited')
    if arms==['B','C'] and not g.read(g.BASE/'summary_v1.json')['gap_total']['passed']:raise ValueError('GateB failed, B/C fitting prohibited')
    if arms not in (['A','E'],['B','C']):raise ValueError('Only frozen arm stages allowed')
    fitting_budget(start=True);start=time.perf_counter();cpu=time.process_time()
    with gzip.open(g.BASE/'features_v1.json.gz','rt') as inp:data=json.load(inp)
    if data['spec_sha256']!=g.digest(g.SPEC):raise ValueError('Frozen specification changed after feature extraction')
    if data['coverage_sha256']!=g.digest(g.BASE/'coverage_v1.json'):raise ValueError('Coverage changed after feature freeze')
    rows=data['rows'];clusters=np.array([r['cluster'] for r in rows]);target=np.array([r['outcome_bin'] for r in rows]);seed=g.spec()['seed'];outer=group_folds(clusters,5,seed)
    X={a:np.array([r['features'][a] for r in rows]) for a in arms};cfgs=g.spec()['predictive']['learners'];pred={a:np.full((len(rows),43),np.nan) for a in arms};logs=[];costs=[]
    directory=g.BASE/'models';directory.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        for fold in range(5):
            fitting_budget();train=np.flatnonzero(outer!=fold);test=np.flatnonzero(outer==fold);inner=group_folds(clusters[train],3,seed+fold+1)
            for arm in arms:
                scores=np.full((4,len(train)),np.nan)
                for k,cfg in enumerate(cfgs):
                    for infold in range(3):
                        fitting_budget();tr=train[inner!=infold];va=train[inner==infold];loc=np.flatnonzero(inner==infold)
                        t0=time.perf_counter();c0=time.process_time();model=fit_model(X[arm][tr],target[tr],clusters[tr],cfg)
                        fw=time.perf_counter()-t0;fc=time.process_time()-c0;t0=time.perf_counter();c0=time.process_time();p=predict(model,X[arm][va]);scores[k,loc]=g.risks(p,target[va])[0]
                        costs.append(dict(arm=arm,outer=fold,inner=infold,candidate=k,fit_wall=fw,fit_cpu=fc,inference_wall=time.perf_counter()-t0,inference_cpu=time.process_time()-c0))
                if not np.isfinite(scores).all():raise ValueError('Missing inner predictions')
                means=[equal_cluster_mean(v,clusters[train]) for v in scores];chosen=int(np.argmin(means));fitting_budget();t0=time.perf_counter();c0=time.process_time()
                model=fit_model(X[arm][train],target[train],clusters[train],cfgs[chosen]);fw=time.perf_counter()-t0;fc=time.process_time()-c0;t0=time.perf_counter();c0=time.process_time()
                pred[arm][test]=predict(model,X[arm][test]);g.risks(pred[arm][test],target[test])
                costs.append(dict(arm=arm,outer=fold,inner=None,candidate=chosen,fit_wall=fw,fit_cpu=fc,inference_wall=time.perf_counter()-t0,inference_cpu=time.process_time()-c0))
                path=directory/f'{arm}_fold{fold}.joblib';joblib.dump(model,path,compress=3)
                log=dict(arm=arm,fold=fold,train_indices=train.tolist(),heldout_indices=test.tolist(),train_clusters=sorted(set(clusters[train])),heldout_clusters=sorted(set(clusters[test])),inner_assignment=inner.tolist(),inner_candidate_nll=scores.tolist(),candidate_mean_nll=means,chosen=chosen,model_file=str(path),model_sha256=g.digest(path))
                logs.append(log);g.write(g.BASE/f'{arm}_fold{fold}_selection_v1.json',log)
                with gzip.open(g.BASE/f'{arm}_fold{fold}_predictions_v1.json.gz','xt') as out:json.dump(dict(indices=test.tolist(),pmf=pred[arm][test].tolist()),out,separators=(',',':'),allow_nan=False)
                print('fit',arm,fold,'chosen',chosen,'innerNLL',means[chosen],flush=True)
    fitting_budget();output=[]
    for i,r in enumerate(rows):output.append({**{k:v for k,v in r.items() if k!='features'},'outer_fold':int(outer[i]),'predictions':{a:pred[a][i].tolist() for a in arms}})
    obj=dict(spec_sha256=g.digest(g.SPEC),features_sha256=g.digest(g.BASE/'features_v1.json.gz'),source_sha256=g.digest(__file__),source_commit=g.subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             rows=output,folds=logs,costs=costs,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu)
    name='oof_predictions_v1.json.gz' if arms==['A','E'] else 'oof_BC_v1.json.gz'
    fitting_budget()
    with gzip.open(g.BASE/name,'xt') as out:json.dump(obj,out,separators=(',',':'),allow_nan=False)
    print('OOF complete',arms,obj['wall_seconds'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('stage',choices=['features','fit']);parser.add_argument('--arms',nargs='+',default=['A','E']);args=parser.parse_args()
    features() if args.stage=='features' else fit(args.arms)
