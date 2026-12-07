"""CPU nested grouped cross-fitting; predictors receive legal prefix features only."""
from collections import Counter
from pathlib import Path
import gzip
import json
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from prism.v2 import dynamics
from scripts import v2_benchmark_atlas_controls as controls
from scripts import v5_atlas_nonlocal_gap as g


_FIT_STARTED=None


def check_fit_budget(start=None,now=None):
    """Boundary guard independent of the absolute whole-goal deadline."""
    g.check_budget()
    started=_FIT_STARTED if start is None else start
    current=time.perf_counter() if now is None else now
    if started is not None and current-started>=g.spec()['predictive']['max_fit_seconds']:
        raise TimeoutError('Registered3600-second predictive fitting cap reached')


def equal_cluster_mean(values,clusters):
    groups=np.unique(clusters)
    return float(np.mean([np.mean(np.asarray(values)[np.asarray(clusters)==c]) for c in groups]))


def fit_hazard(x,onsets,clusters,config):
    design,y,weights,_=g.hazard_rows(x,onsets,clusters)
    scaler=None
    if len(np.unique(y))<2:
        return dict(kind='constant',hazard=float((np.dot(weights,y)+.5)/(weights.sum()+1)))
    if config['kind']=='logistic':
        scaler=StandardScaler().fit(design,sample_weight=weights)
        design=scaler.transform(design)
        estimator=LogisticRegression(C=config['C'],max_iter=config['max_iter'],solver='lbfgs',random_state=g.spec()['seed'])
    else:
        estimator=HistGradientBoostingClassifier(max_iter=config['max_iter'],max_leaf_nodes=config['leaves'],
              min_samples_leaf=config['min_samples_leaf'],l2_regularization=config['l2'],early_stopping=False,random_state=g.spec()['seed'])
    estimator.fit(design,y,sample_weight=weights)
    return dict(kind='hazard',model=estimator,scaler=scaler,config=config)


def predict_hazard(model,x):
    x=np.asarray(x,float);u=np.tile(np.arange(1,50)/49,len(x))
    design=np.column_stack((np.repeat(x,49,axis=0),u,u*u))
    if model['kind']=='constant':hazard=np.full((len(x),49),model['hazard'])
    else:
        if model['scaler'] is not None:design=model['scaler'].transform(design)
        hazard=model['model'].predict_proba(design)[:,1].reshape(len(x),49)
    return g.hazard_pmf(hazard)


def fit_legacy(series,clusters,site_keys):
    groups=set(clusters);pairs=[];counts=np.zeros((4,72,72));used=[]
    for row in series:
        if row['cluster'] not in groups or (row['system'],row['query']) not in site_keys:continue
        theta=np.asarray(row['theta']);bins=g.rot.angle_bins(theta);ages=g.rot.bucket(g.rot.dwell_ages(g.rot.core(theta)))
        np.add.at(counts,(ages[:-1],bins[:-1],bins[1:]),1)
        x,y=dynamics.make_windows(controls.encode('T02',theta),21)
        pairs.append((x[::controls.FIT_HOP],y[::controls.FIT_HOP]));used.append((row['cluster'],row['system'],row['query']))
    if not pairs:raise ValueError('No legal inner-training legacy series')
    x,y=[np.concatenate(v) for v in zip(*pairs,strict=True)]
    var=dynamics.TokenDynamics.fit(x,y,ridge=1e-4)
    marginal=counts.sum(axis=0)+np.eye(72);marginal/=marginal.sum(axis=-1,keepdims=True)
    duration=counts+16*marginal[None];duration/=duration.sum(axis=-1,keepdims=True)
    return dict(var=var,duration=duration,series_used=used)


def legacy_pmf(model,rows,kind):
    """Original circular dynamics controls with96 prefix-only paths and PMF smoothing."""
    result=[]
    for start in range(0,len(rows),24):
        check_fit_budget()
        chunk=rows[start:start+24];h=np.array([r['prefix'] for r in chunk]);n=len(h)
        keys=[int.from_bytes(g.sha256(json.dumps([r['system'],r['query'],r['origin']]).encode()).digest()[:4],'little') for r in chunk]
        if kind=='var21':
            noise=np.stack([np.random.default_rng(np.random.SeedSequence([g.spec()['seed'],key])).normal(size=(96,50,2)) for key in keys])
            encoded=controls.encode('T02',h)
            paths=controls.decode('T02',dynamics.generate_batch(model['var'],encoded,noise))
        else:
            hstates=g.rot.core(h);angle=np.repeat(h[:,-1],96);previous=np.repeat(hstates[:,-1],96)
            age=np.repeat(g.rot.dwell_ages(hstates)[:,-1],96)
            draws=np.stack([np.random.default_rng(np.random.SeedSequence([g.spec()['seed'],key])).uniform(size=(96,50,2)) for key in keys]).reshape(n*96,50,2)
            paths=np.empty((n*96,50))
            transition=np.cumsum(model['duration'],axis=-1);transition[...,-1]=1
            for t in range(50):
                index=g.rot.angle_bins(angle);probs=transition[g.rot.bucket(age),index]
                chosen=(draws[:,t,0,None]>probs).sum(axis=1)
                angle=-np.pi+2*np.pi*(chosen+draws[:,t,1])/72
                state=g.rot.core(angle);age=np.where(state==previous,np.minimum(8,age+1),1);previous=state;paths[:,t]=angle
            paths=paths.reshape(n,96,50)
        basins=np.array([r['initial_basin'] for r in chunk])
        truth=g.rot.onsets(paths,basins[:,None,None])
        cdf=truth.mean(axis=1);pmf=np.diff(np.column_stack((np.zeros(n),cdf,np.ones(n))),axis=1)
        result.append((96*pmf+1/50)/97)
    return np.concatenate(result)


def model_id(config):
    return 'logistic_C'+str(config['C']) if config['kind']=='logistic' else 'hgb_leaves'+str(config['leaves'])


def nested_population(name,rows,series,arms,modeldir):
    s=g.spec();seed=s['seed'];clusters=np.array([r['cluster'] for r in rows]);onsets=np.array([r['onset'] for r in rows])
    if len(set(clusters))<5:
        return dict(status='NOT_RUN',reason='fewer than registered5 outer clusters',rows=[],folds=[])
    outer=g.group_folds(clusters,5,seed);features={a:np.array([r['features'][a] for r in rows]) for a in arms}
    configs=s['predictive']['learners'];grid=[model_id(c) for c in configs]
    predictions={a:np.full((len(rows),50),np.nan) for a in arms};logs=[];costs=[];selected_models={}
    modeldir.mkdir(parents=True,exist_ok=True)
    for fold in range(5):
        check_fit_budget();train=np.flatnonzero(outer!=fold);test=np.flatnonzero(outer==fold)
        if set(clusters[train])&set(clusters[test]):raise ValueError('Outer group leakage')
        inner=g.group_folds(clusters[train],3,seed+fold+1)
        records={a:{key:np.full(len(train),np.nan) for key in grid+(['var21','angular_duration'] if a=='A' else [])} for a in arms}
        foldlog=dict(population=name,outer_fold=fold,train_clusters=sorted(set(clusters[train])),heldout_clusters=sorted(set(clusters[test])),
                     train_origins=len(train),heldout_origins=len(test),inner_folds=[],selection={})
        for infold in range(3):
            itrain=train[inner!=infold];ival=train[inner==infold];loc=np.flatnonzero(inner==infold)
            foldlog['inner_folds'].append(dict(fold=infold,train_clusters=sorted(set(clusters[itrain])),validation_clusters=sorted(set(clusters[ival]))))
            for arm in arms:
                for config,key in zip(configs,grid,strict=True):
                    check_fit_budget();t0=time.perf_counter();cpu=time.process_time()
                    fitted=fit_hazard(features[arm][itrain],onsets[itrain],clusters[itrain],config)
                    fitwall=time.perf_counter()-t0;fitcpu=time.process_time()-cpu;t0=time.perf_counter();cpu=time.process_time()
                    pmf=predict_hazard(fitted,features[arm][ival]);nll,_=g.risks(pmf,onsets[ival]);records[arm][key][loc]=nll
                    costs.append(dict(population=name,outer=fold,inner=infold,arm=arm,learner=key,fit_wall_seconds=fitwall,fit_cpu_seconds=fitcpu,
                                      inference_wall_seconds=time.perf_counter()-t0,inference_cpu_seconds=time.process_time()-cpu,train_windows=len(itrain),prediction_windows=len(ival),stage='tuning'))
            if 'A' in arms:
                sitekeys={(rows[i]['system'],rows[i]['query']) for i in itrain}
                t0=time.perf_counter();cpu=time.process_time();legacy=fit_legacy(series,clusters[itrain],sitekeys)
                fitwall=time.perf_counter()-t0;fitcpu=time.process_time()-cpu
                for kind in ('var21','angular_duration'):
                    t0=time.perf_counter();cpu=time.process_time();pmf=legacy_pmf(legacy,[rows[i] for i in ival],kind)
                    records['A'][kind][loc]=g.risks(pmf,onsets[ival])[0]
                    costs.append(dict(population=name,outer=fold,inner=infold,arm='A',learner=kind,fit_wall_seconds=fitwall/2,fit_cpu_seconds=fitcpu/2,
                                      inference_wall_seconds=time.perf_counter()-t0,inference_cpu_seconds=time.process_time()-cpu,train_windows=len(itrain),prediction_windows=len(ival),stage='tuning',shared_fit_cost='half allocation per legacy kind'))
                del legacy
        for arm in arms:
            check_fit_budget()
            scores={key:equal_cluster_mean(values,clusters[train]) for key,values in records[arm].items()}
            if not all(np.isfinite(v) for v in scores.values()):raise ValueError('Missing inner predictions')
            chosen=min(scores,key=lambda key:(scores[key],list(records[arm]).index(key)))
            foldlog['selection'][arm]=dict(inner_equal_cluster_nll=scores,chosen=chosen)
            t0=time.perf_counter();cpu=time.process_time()
            if chosen in ('var21','angular_duration'):
                fitted=fit_legacy(series,clusters[train],{(rows[i]['system'],rows[i]['query']) for i in train})
            else:fitted=fit_hazard(features[arm][train],onsets[train],clusters[train],configs[grid.index(chosen)])
            fitwall=time.perf_counter()-t0;fitcpu=time.process_time()-cpu;check_fit_budget();t0=time.perf_counter();cpu=time.process_time()
            pmf=legacy_pmf(fitted,[rows[i] for i in test],chosen) if chosen in ('var21','angular_duration') else predict_hazard(fitted,features[arm][test])
            predictions[arm][test]=pmf
            costs.append(dict(population=name,outer=fold,inner=None,arm=arm,learner=chosen,fit_wall_seconds=fitwall,fit_cpu_seconds=fitcpu,
                              inference_wall_seconds=time.perf_counter()-t0,inference_cpu_seconds=time.process_time()-cpu,train_windows=len(train),prediction_windows=len(test),stage='outer_refit'))
            path=modeldir/f'{name}_fold{fold}_{arm}.joblib'
            joblib.dump(dict(kind=chosen,model=fitted,train_clusters=sorted(set(clusters[train])),spec_sha256=g.digest(g.SPEC)),path,compress=3)
            selected_models[str(path)]=g.digest(path)
            print('fit',name,'fold',fold,arm,chosen,'nll',scores[chosen],flush=True)
        logs.append(foldlog)
        # Preserve completed folds if the next one hits the cap.
        g.write(g.BASE/f'{name}_fold{fold}_selection_v1.json',foldlog)
        with gzip.open(g.BASE/f'{name}_fold{fold}_predictions_v1.json.gz','xt') as out:
            json.dump(dict(indices=test.tolist(),pmf={a:predictions[a][test].tolist() for a in arms}),out,separators=(',',':'),allow_nan=False)
    output=[]
    for i,r in enumerate(rows):
        row={k:r[k] for k in ('system','cluster','query','origin','replica','track','initial_basin','onset','matched')}
        row.update(outer_fold=int(outer[i]),predictions={a:predictions[a][i].tolist() for a in arms})
        output.append(row)
    return dict(status='COMPLETE',rows=output,folds=logs,costs=costs,model_hashes=selected_models)


def run():
    global _FIT_STARTED
    g.check_budget();t0=time.perf_counter();_FIT_STARTED=t0;cpu=time.process_time()
    cohort=g.read(g.BASE/'cohort_v1.json')
    if cohort['feature_sha256']!=g.digest(g.BASE/'features_v1.json.gz'):raise ValueError('Feature archive changed')
    with gzip.open(g.BASE/'features_v1.json.gz','rt') as f:data=json.load(f)
    if data['spec_sha256']!=g.digest(g.SPEC):raise ValueError('Changed registered specification')
    rows=data['rows'];series=data['series'];directory=g.BASE/'models'
    with threadpool_limits(limits=g.spec()['predictive']['threads']):
        full=nested_population('full',rows,series,('A','E'),directory)
        matched=nested_population('matched',[r for r in rows if r['matched']],series,g.ARMS,directory)
    check_fit_budget()
    out=dict(spec_sha256=g.digest(g.SPEC),cohort_sha256=g.digest(g.BASE/'cohort_v1.json'),
             source_sha256={str(Path(__file__)):g.digest(__file__),str(Path(g.__file__)):g.digest(g.__file__)},
             full=full,matched=matched,wall_seconds=time.perf_counter()-t0,cpu_seconds=time.process_time()-cpu,
             nature='empirical predictive-information feasibility with existing prefix-only target-angle path controls; no auxiliary propagator/retention experiment or ADMIT')
    check_fit_budget()
    with gzip.open(g.BASE/'oof_predictions_v1.json.gz','xt') as f:json.dump(out,f,separators=(',',':'),allow_nan=False)
    print('OOF complete',out['wall_seconds'],flush=True)


if __name__=='__main__':run()
