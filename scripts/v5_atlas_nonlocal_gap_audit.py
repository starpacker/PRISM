"""Delivery audit against the frozen Goal4.1-R2 contract and measured artifacts."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import subprocess

import joblib
import numpy as np

from scripts import v5_atlas_nonlocal_gap as g
from scripts.v5_atlas_nonlocal_gap_evaluate import prediction_coverage
from scripts.v5_atlas_nonlocal_gap_models import predict_hazard,legacy_pmf
from threadpoolctl import threadpool_limits


def run():
    g.check_budget();s=g.spec();base=g.BASE;summary=g.read(base/'summary_v1.json');decision=g.read(base/'decision_v1.json')
    cohort=g.read(base/'cohort_v1.json');static=g.read(base/'region_matches_v1.json');cost=g.read(base/'budget_ledger_v1.json')
    with gzip.open(base/'features_v1.json.gz','rt') as f:features=json.load(f)
    with gzip.open(base/'oof_predictions_v1.json.gz','rt') as f:pred=json.load(f)
    checks={}
    def require(name,ok,details):
        if not bool(ok):raise AssertionError(f'{name}: {details}')
        checks[name]=dict(status='PASS',details=details)
    require('preregistered_sources_unchanged',all(g.digest(p)==h for p,h in s['sources'].items()),'All prior registration/operator/contract/canonical/confirmation hashes match.')
    expected=g.digest(g.SPEC)
    require('spec_identity',all(d['spec_sha256']==expected for d in (static,cohort,features,pred,cost,summary)),expected)
    require('decision_summary_identity',decision['summary_sha256']==g.digest(base/'summary_v1.json'),'Decision points to exact evaluated summary.')
    for source,h in pred['source_sha256'].items():
        relative=str(Path(source).resolve().relative_to(Path.cwd()))
        snapshot=subprocess.check_output(['git','show','e6d122fb5538e7addff28b552f0f88ff52d85561:'+relative])
        require('fitting_source_lineage_'+Path(source).name,g.sha256(snapshot).hexdigest()==h,'Actual loaded fitting source matches pre-fit checkpoint e6d122f; any later runtime guard changes separately documented.')
    oldhead='78344350a2d395e2d946b97f6d424d575a61a885'
    changed=subprocess.check_output(['git','diff','--name-only',oldhead],text=True).splitlines()
    require('old_scientific_evidence_preserved',all(not p.startswith(('results/benchmark/','results/v3/','results/v5/multisource_opportunities/','reports/ATLAS_','prism/')) for p in changed),'No historical evidence/core code changed; new goal artifacts only.')
    for pop,arms in [('full',('A','E')),('matched',g.ARMS)]:
        rows=pred[pop]['rows'];registered=features['rows'] if pop=='full' else [r for r in features['rows'] if r['matched']]
        qc=prediction_coverage(rows,registered,arms);require(pop+'_complete_pmf_identity',qc['complete'],qc)
        wanted={r['cluster'] for r in rows}
        require(pop+'_outer_cluster_union',set(c for f in pred[pop]['folds'] for c in f['heldout_clusters'])==wanted,'All comparison clusters held out exactly once.')
        for fold in pred[pop]['folds']:
            train=set(fold['train_clusters']);test=set(fold['heldout_clusters'])
            require(f'{pop}_outer{fold["outer_fold"]}_disjoint',not train&test,'All sites/trajectory windows grouped by canonical sequence cluster.')
            for inner in fold['inner_folds']:
                a=set(inner['train_clusters']);b=set(inner['validation_clusters'])
                require(f'{pop}_outer{fold["outer_fold"]}_inner{inner["fold"]}_disjoint',not a&b and a|b==train and not(a|b)&test,'Inner selection and normalization use outer training clusters only.')
        for path,h in pred[pop]['model_hashes'].items():
            require('model_hash_'+Path(path).stem,g.digest(path)==h,'Serialized selected outer model unchanged.')
            model=joblib.load(path)
            stem=Path(path).stem;arm=stem.rsplit('_',1)[1];fold_index=int(stem.split('_fold')[1].split('_')[0])
            selected=next(r for r in rows if r['outer_fold']==fold_index)
            key=lambda r:(r['system'],r['replica'],r['query'],r['origin'])
            feature=next(r for r in registered if key(r)==key(selected))
            with threadpool_limits(limits=2):
                replay=legacy_pmf(model['model'],[feature],model['kind'])[0] if model['kind'] in ('var21','angular_duration') else predict_hazard(model['model'],np.array([feature['features'][arm]]))[0]
            require('replay_'+stem,np.allclose(replay,selected['predictions'][arm],rtol=0,atol=1e-12),'Selected model replay on one real heldout prefix per outer fold/arm; no future supplied.')
            if model['kind'] not in ('var21','angular_duration'):
                scaler=model['model'].get('scaler')
                require('finite_scaler_'+Path(path).stem,scaler is None or all(np.isfinite(getattr(scaler,k)).all() for k in ('mean_','scale_','var_')),'Weighted constant-column warnings produce finite fitted scaling; all scored PMFs separately verified.')
    seals,accessions,_=g.sealed_sources();canon={r['system']:r for r in g.read('data/splits/global_canonical.json')['systems'] if r['dataset']=='ATLAS'}
    for case in static['cases']:
        g.assert_train(dict(canon[case['system']],track=case['track'],replica=case['replica']),seals,accessions)
        require('canonical_role_'+case['system'],canon[case['system']]['cluster']==case['cluster'],'Unsealed canonical-training R1 only.')
    require('static_source_identity_and_CA_uniqueness',all(r['source_XTC_stat_unchanged'] and r['all_operator_CA_selectors_unique'] for r in g.read(base/'static_source_budget_v1.json')['sources']),'All120 registered sources checked; static geometric and executable selector supports agree.')
    require('coverage_ledger_exact',g.cohort_counts(features['rows'])==cohort['full'] and g.cohort_counts([r for r in features['rows'] if r['matched']])==cohort['matched'],'Exposure counts derived from actual risk-eligible origins, not static sources.')
    require('original_T03_training_coverage_reproduced',sum(r['initial_basin'] is not None for r in cohort['all_registered_origins'] if any(c['system']==r['system'] and c['initial_cohort'] for c in static['cases']))==815,'Original30 R1/60sites recover815 eligible T03 windows; static candidate filter applied separately.')
    require('frozen_coverage_not_relaxed',s['statistics']['minimum_clusters']==30 and s['statistics']['minimum_event_clusters']==10 and s['statistics']['minimum_positive_windows']==50,'Inherited coverage and effect margins preserved.')
    require('no_false_positive_from_small_matched_cohort',not decision['proceed_Goal4_2'] and not decision['formal_ADMIT'] and not summary['effects']['region']['passed'],'Current matched6 / strict4 clusters cannot satisfy30-cluster criterion.')
    require('strict_mapping_cost_failures_visible',sum(r['geometry_matched'] and not r['mapping_serializer_parity'] for r in cost['mappings'])==2 and summary['matching']['strict_mapping_parity_sites']==4,'Two variable-length mapping failures preserved; no post-score rematching.')
    require('per_layout_mapping_billed',all(all(r['per_layout_mapping'][a] is not None for a in ('A','B','C','E')) and r['full_PDB_static_bytes']>0 for r in cost['mappings']),'Complete per-layout operator/history/mask serialization, shared PDB bytes and minimal leaves separately recorded.')
    bench=g.read(base/'feature_costs_matched_v1.json')
    require('matched_projection_equality',all(v['calls']==77 and v['max_abs_feature_error']==0 for v in bench['per_arm'].values()),'Each layout independently recomputed on identical77 legal prefixes;14target frames C/D; zero deviation from fitted features.')
    require('cost_limits_measured',pred['wall_seconds']<3600 and g.read(base/'fitting_watchdog_v1.json')['action']=='PROCESS_FINISHED_BEFORE_CAP','Actual fitting elapsed below3600s; supplemental external watchdog confirms normal pre-cap exit.')
    require('no_unapproved_replication',summary['replication']['status']=='NOT_RUN','Training gates fail; previously examined development cohorts not relabelled confirmation.')
    require('figures_have_measured_sources',all((base/name).is_file() for name in ('figure_effects_source_v1.csv','figure_budget_source_v1.csv')),'No unmeasured risk-curve points.')
    for name in ('paired_effects_v1','risk_state_budget_v1'):
        directory=Path('figures/v5_atlas_nonlocal_gap')
        require('figure_exports_'+name,all((directory/(name+'.'+ext)).is_file() for ext in ('pdf','svg','png','alignment.json','collision-audit.json')),'Editable PDF/SVG, preview, alignment and collision QA present; visual inspection recorded separately.')
    tests=g.read(base/'tests_v1.json')
    require('full_regression',tests['exit_code']==0 and tests['passed']>=676,tests)
    now=datetime.now(timezone.utc);start=datetime.strptime(s['start_utc'],'%Y-%m-%d %H:%M:%S UTC').replace(tzinfo=timezone.utc)
    require('elapsed_execution_budget',(now-start).total_seconds()<5400,'Entire goal wall clock within90minutes including design, code, tests, fits and review.')
    out=dict(schema='prism-goal4.1-R2-acceptance-audit-v1',timestamp_utc=now.isoformat(),elapsed_seconds=(now-start).total_seconds(),
             scientific_outcome=decision['primary_outcome'],checks=checks,
             scientific_limitations=decision['limiting_requirements'],scientific_goal='targeted predictive feasibility only; no ADMIT, causal gate, free-rollout retention or exact full-state sufficiency claim',
             artifacts={str(p):g.digest(p) for p in sorted(base.glob('*')) if p.is_file() and p.name!='acceptance_audit_v1.json'},
             raw_resources_read_only=True,downloads_bytes=0,GPU_training=0,new_MD_runs=0,sealed_confirmation_native_access=0)
    path=base/'acceptance_audit_v1.json'
    if path.exists():path.unlink()
    g.write(path,out)
    print('delivery audit',len(checks),'checks; elapsed',out['elapsed_seconds'],'outcome',out['scientific_outcome'])


if __name__=='__main__':run()
