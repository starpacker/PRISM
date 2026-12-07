"""Audit delivered evidence, source-version lineage and frozen contracts."""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
import csv
import json
from pathlib import Path
import re
import subprocess
import tomllib
from scripts.v5_multisource_opportunity_screen import BASE,digest
from scripts.v5_multisource_registry import validate_registry

ROOT=Path(__file__).resolve().parents[1]


def witness(path,expected):
    if path=='git:relational_confirmation':
        obj='98629f0b0cbcfc091b55a94e60ff0479b8df16dd:data/splits/relational_confirmation.json'
        assert sha256(subprocess.check_output(['git','show',obj])).hexdigest()==expected
        return 'git:'+obj
    p=Path(path)
    if p.is_file() and digest(p)==expected:return 'current:'+str(p)
    relative=str(p.resolve().relative_to(ROOT))
    commits=subprocess.check_output(['git','log','--all','--format=%H','--',relative],text=True).splitlines()
    for commit in commits:
        result=subprocess.run(['git','show',commit+':'+relative],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        if result.returncode==0 and sha256(result.stdout).hexdigest()==expected:return 'git:'+commit+':'+relative
    raise AssertionError('No matching source-version witness: '+path)


def main():
    spec=json.loads((BASE/'spec_v1.json').read_text());decision=json.loads((BASE/'decision_v1.json').read_text())
    atlas=json.loads((BASE/'atlas_coverage_v1.json').read_text());md=json.loads((BASE/'mdcath_coverage_v1.json').read_text());ff=json.loads((BASE/'fastfolding_recovery_v1.json').read_text());expr=json.loads((BASE/'atlas_expressiveness_v1.json').read_text())
    with (BASE/'candidate_registry_v1.csv').open() as stream:rows=list(csv.DictReader(stream))
    scalar={'eligible_protein_clusters','independent_sources','registered_source_records','eligible_risk_origins','positive_events','negative_events','censoring_rate','effective_sample_size','observation_prefix_ns','prediction_horizon_ns'}
    for r in rows:
        for k in list(r):
            if k in scalar or r[k].startswith(('[','{')) or r[k]=='null':
                try:r[k]=json.loads(r[k])
                except json.JSONDecodeError:pass
    validate_registry(rows)
    assert len(rows)==73 and len({r['id'] for r in rows})==73
    assert dict(Counter(r['status'] for r in rows))==decision['status_counts']
    assert decision['primary_scientific_outcome']=='PARTIAL_OPPORTUNITY' and not decision['GO_to_goal4_2']
    assert not decision['selected_representation_candidates'] and not decision['goal4_2_task_selection_executed']
    assert 'PROVISIONAL' in decision['ranking_status']
    for r in rows:
        assert r['priority_evidence']['physical_interpretability']==r['target_expressiveness']
        assert r['priority_evidence']['target_history_control']==r['target_history_control']
    assert len(md['source_guards'])==128 and all(r['allowed'] for r in md['source_guards'])
    expected={'320':(187,15,9,0,80),'413':(108,17,14,1,63),'450':(68,19,12,0,49)}
    for t,(n,a,b,s,c) in expected.items():
        actual=md['by_temperature'][t]
        assert actual['measured_sources']==107 and actual['eligible_origins']==n and actual['eligible_cluster_count']==c
        assert [actual['branch_counts'].get(k,0) for k in ('REGION_A_FIRST','REGION_B_FIRST','SIMULTANEOUS')]==[a,b,s]
        assert set(actual['non_event_bearing_clusters']).isdisjoint(actual['zero_eligible_origin_clusters'])
    series=json.loads((BASE/'mdcath_region_series_v1.json').read_text())
    by={(r['system'],r['temperature_K'],r['replica']):r for r in series}
    for record in md['records']:
        for o in record.get('outcomes',[]):
            if o['eligible']:
                raw=by[record['system'],record['temperature_K'],record['replica']]
                assert all(v is not None for a in raw['region_loss'] for v in a[o['origin_ns']-2:o['origin_ns']+1])
    assert len(expr['rows'])==282 and sum(r['auxiliary_executable'] for r in expr['rows'])==176
    assert all(not r['future_frame_access'] and r['sampled_prefix_frames']==21 for r in expr['rows'])
    assert ff['primary_recovery_status']=='RECOVERY_PARTIAL' and not ff['full_source_clock_certified']
    assert ff['new_continuous_primary_segments_certified']==[] and not ff['CLN025_used_for_development']
    assert len(ff['long_evaluation_windows'])==8 and sum(len(w['frame_records']) for w in ff['long_evaluation_windows'])==4088
    for w in ff['long_evaluation_windows']:
        assert not w['failures'] and w['role']=='coverage_evaluation'
    assert sum(len(w['whole_window_observational_episodes']['episodes']) for w in ff['long_evaluation_windows'])==2
    for h in ('20','100'):
        risks=[w['registered_origin_tasks'][h] for w in ff['long_evaluation_windows'] if w['registered_origin_tasks'][h]['eligible']]
        assert len(risks)==4 and all(r['direction']=='unfolding' and not r['positive'] for r in risks)
    original=json.loads(subprocess.check_output(['git','show','9880e11:results/v5/multisource_opportunities/spec_v1.json']))
    assert original['new_competing_protocol']==spec['new_competing_protocol']
    assert original['prioritization']==spec['prioritization']
    assert digest('results/v5/fastfolding_events/spec_v1.json')==spec['input_sha256']['results/v5/fastfolding_events/spec_v1.json']
    root=Path(tomllib.loads(Path('configs/local.toml').read_text())['paths']['atlas'])
    config=json.loads(Path('results/benchmark/atlas_t03_rotamer_v1/config.json').read_text())
    for case in config['cases']:
        stat=(root/case['xtc']).stat()
        assert dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)==case['xtc_stat']
        assert digest(root/case['pdb'])==case['pdb_sha256']
    phases=['atlas_coverage_v1','atlas_expressiveness_v1','mdcath_coverage_v1','fastfolding_recovery_v1','decision_v1']
    lineage={}
    for name in phases:
        data=json.loads((BASE/(name+'.json')).read_text())
        lineage[name]={p:witness(p,h) for p,h in data['inputs'].items()}
    rawlabel=Path('results/benchmark/atlas_t03_rotamer_v1/raw.json.gz')
    assert digest(rawlabel)==sha256(subprocess.check_output(['git','show','648bcd9:'+str(rawlabel)])).hexdigest()
    start=datetime.strptime(spec['budget']['started_utc'],'%Y-%m-%d %H:%M:%S UTC').replace(tzinfo=timezone.utc)
    end=datetime.now(timezone.utc);elapsed=(end-start).total_seconds();assert elapsed<7200
    budget=dict(started_utc=spec['budget']['started_utc'],audit_utc=end.strftime('%Y-%m-%d %H:%M:%S UTC'),deadline_utc=spec['budget']['deadline_utc'],
                measured_elapsed_wall_seconds=elapsed,wall_cap_seconds=7200,budget_exceeded=False,
                measured_stage_costs={name:{k:v for k,v in json.loads((BASE/(name+'.json')).read_text()).items() if k in ('wall_seconds','cpu_seconds','integration_wall_seconds','integration_cpu_seconds')} for name in phases},
                note='Total wall includes reading/implementation/review/waits. Per-stage parent CPU is measured; no exhaustive aggregate CPU meter. Historical stages reused; no new dataset/model download or GPU experiment.')
    (BASE/'execution_budget_v1.json').write_text(json.dumps(budget,indent=2)+'\n')
    log=Path('/tmp/prism_multisource_acceptance_tests.log').read_text();assert '665 passed in 12.45s' in log
    (BASE/'tests_v1.log').write_text(log)
    scripts=[*Path('scripts').glob('v5_multisource*.py'),Path('tests/test_v5_multisource_opportunity_screen.py')]
    (BASE/'tests_v1.json').write_text(json.dumps(dict(command='python -m pytest -q',result='665 passed',exit_code=0,wall_seconds=12.45,
                tested_implementation_sha256={str(p):digest(p) for p in scripts if p.name!='v5_multisource_delivery_audit.py'},
                audit_implementation_sha256=digest(Path(__file__)),log_sha256=digest(BASE/'tests_v1.log')),indent=2)+'\n')
    out=dict(primary_scientific_outcome='PARTIAL_OPPORTUNITY',engineering_gates={f'R-{x}':'PASS' for x in 'ABCDE'},
         gate_D_scope='PASS for complete outcome accounting, preserved negatives and zero selection/advance. R6 exact numerical ranking uncertified; stress ordering descriptive only.',
         requirements={k:v for k,v in {'R1':'Capability/provenance matrix and canonical/source-role indices','R2':'Audited ATLAS labels, static nonlocal eligibility and licensed-prefix programs; contact/loop/pocket limitations','R3':'128domain denominator,107static pairs, separate320/413/450K competing/recovery outcomes with source guards and variable-landmark followup','R4':'Bounded1FME-1 identity/provenance diagnosis, no original clock certificate; eight CLN025 evaluation windows reverified under revision1.2','R5':'73unique complete candidate/track/scope records with every attempted/deferred/rejected outcome','R6':'Seven qualitative priorities frozen before new labels; comparison ledger complete; exact numeric display uncertified/provisional and zero Goal4.2 selections','R7':'Conditional future simulation plan only; existing-local control validation first, no OpenMM installation/system preparation/MD'}.items()},
         lineage_witnesses=lineage,actual_dataset_reads=dict(mdcath_native_dssp_sources=321,atlas_permitted_prefixes=141,CLN025_raw_sidecar_frames=4088),
         source_stat_scope='141ATLAS XTC size/mtime and static PDB hashes rechecked, not a full XTC rehash/integrity scan',
         no_previous_goal41_changes=not subprocess.check_output(['git','diff','648bcd9','--name-only','--','results/v5/fastfolding_events','prism','reports/V5_FASTFOLDING_EVENT_AUDIT_V1.md'],text=True).strip(),
         event_labels_refit_or_predictive_models_scored=False,current_sealed_dynamic_sources_accessed=False,
         artifacts_sha256={str(p):digest(p) for p in BASE.iterdir() if p.is_file() and p.name!='acceptance_audit_v1.json'})
    assert out['no_previous_goal41_changes']
    (BASE/'acceptance_audit_v1.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Delivery assertions passed:',len(rows),'entries;665tests;',round(elapsed,2),'elapsed wall seconds')


if __name__=='__main__':main()
