"""Paired equal-cluster evaluation and explicit measured resource accounting."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import gzip
import json
from pathlib import Path
import struct
import joblib
import pickle
import subprocess
import time
import tomllib

import numpy as np
from scripts import v5_atlas_nonlocal_gap as g


def canonical_mapping(node):
    return json.dumps(node,sort_keys=True,separators=(',',':')).encode()


def prediction_coverage(rows,expected,arms):
    identity=lambda r:(r['system'],r['replica'],r['query'],r['origin'])
    registered={identity(r) for r in expected};present=[identity(r) for r in rows]
    if len(set(present))!=len(present):raise ValueError('Duplicate OOF identities')
    missing=sorted(registered-set(present));extra=sorted(set(present)-registered)
    invalid=[]
    for r in rows:
        for arm in arms:
            if arm not in r['predictions']:
                invalid.append((identity(r),arm,'missing_arm'));continue
            p=np.asarray(r['predictions'][arm],float)
            if p.shape!=(50,) or not np.isfinite(p).all() or (p<=0).any() or not np.isclose(p.sum(),1):
                invalid.append((identity(r),arm,'invalid_pmf'))
    return dict(expected_origins=len(registered),present_origins=len(present),missing_origins=len(missing),
                unexpected_origins=len(extra),invalid_predictions=len(invalid),missing_identities=missing,
                unexpected_identities=extra,invalid=invalid,complete=not(missing or extra or invalid))


def effect(rows,left,right,metric,margin=None,valid=None):
    keep=rows if valid is None else [r for r in rows if valid(r)]
    if not keep:return dict(status='NOT_RUN',reason='no paired predictions',passed=False)
    a=[];b=[];clusters=[]
    for r in keep:
        a.append(g.risks(np.array([r['predictions'][left]]),[r['onset']])[0 if metric=='nll' else 1][0])
        b.append(g.risks(np.array([r['predictions'][right]]),[r['onset']])[0 if metric=='nll' else 1][0]);clusters.append(r['cluster'])
    delta=np.array(a)-b;contract=g.Contract(**g.spec()['statistics']['contract'])
    mean,low,high,n=g.cluster_interval(delta,clusters,contract)
    coverage=g.cohort_counts(keep);coverage_ok=g.adequate(coverage)
    values={c:float(np.mean(delta[np.array(clusters)==c])) for c in sorted(set(clusters))}
    return dict(status='MEASURED',metric=metric,contrast=f'{left}-{right}',mean=mean,low=low,high=high,
                margin=margin,coverage=coverage,coverage_passed=coverage_ok,
                numerical_lcb_clears_margin=bool(margin is not None and low>=margin),
                passed=bool(coverage_ok and margin is not None and low>=margin),cluster_values=values,
                uncertainty='paired equal-cluster percentile95% interval,2000 bootstrap resamples; descriptive when floors fail')


def arm_risks(rows):
    if not rows:return {}
    result={};contract=g.Contract(**g.spec()['statistics']['contract'])
    for arm in rows[0]['predictions']:
        pmf=np.array([r['predictions'][arm] for r in rows]);onsets=np.array([r['onset'] for r in rows]);clusters=[r['cluster'] for r in rows]
        scores=g.risks(pmf,onsets);entry={}
        for metric,values in zip(('nll','brier'),scores,strict=True):
            mean,low,high,n=g.cluster_interval(values,clusters,contract)
            entry[metric]=dict(mean=mean,low=low,high=high,clusters=n)
        entry['dynamic_state_bytes']=g.state_bytes(arm);entry['feature_vector_bytes']=int((210 if arm=='E' else 58)*8)
        result[arm]=entry
    return result


def mapping_audit(static):
    rows=[]
    for case in static['cases']:
        for site in case['sites']:
            q,m=site['query'],site['match'];candidate=m['candidate'];wrong=m['wrong']
            if candidate is None:continue
            row=dict(system=case['system'],cluster=case['cluster'],query=q['id'],geometry_matched=wrong is not None,
                     candidate_residues=candidate['residues'],candidate_static_contacts=candidate['contact_count'],
                     target_mapping_min_int32_bytes=len(q['atom_indices'])*4,
                     candidate_atomic_leaves=5+len(candidate['atom_indices']),candidate_unique_atoms=4+len(candidate['atom_indices']),
                     candidate_mapping_json_bytes=len(canonical_mapping(candidate['node'])),
                     full_PDB_static_bytes=(Path(tomllib.loads(Path('configs/local.toml').read_text())['paths']['atlas'])/case['pdb']).stat().st_size,matching_failure=m['reason'])
            if wrong:
                cbytes=canonical_mapping(candidate['node']);dbytes=canonical_mapping(wrong['node'])
                row.update(wrong_residues=wrong['residues'],wrong_mapping_json_bytes=len(dbytes),
                           mapping_serializer_parity=len(cbytes)==len(dbytes),
                           candidate_mapping_json=cbytes.decode(),wrong_mapping_json=dbytes.decode(),
                           wrong_atomic_leaves=5+len(wrong['atom_indices']),wrong_unique_atoms=4+len(wrong['atom_indices']),
                           dynamic_state_parity=True,derived_feature_storage_parity=True,
                           same_model_capacity=True,same_target_history=True,
                           cost_failure=None if len(cbytes)==len(dbytes) else 'different_mapping_serializer_length_under_strict_frozen_rule')
            else:row['mapping_serializer_parity']=False
            layouts={}
            for arm in g.ARMS:
                nodes=[q['observable']]
                if arm in ('C','D'):
                    region=candidate if arm=='C' else wrong
                    if region is None:
                        layouts[arm]=None;continue
                    nodes.append(region['node'])
                if arm=='E':nodes.extend(m['probe_nodes'])
                mapping=dict(nodes=nodes,history_frames=21 if arm in ('A','E') else 14,static_availability=[int(n is not None) for n in nodes])
                payload=canonical_mapping(mapping)
                layouts[arm]=dict(canonical_json_bytes=len(payload),sha256=g.sha256(payload).hexdigest(),canonical_json=payload.decode(),accounting='complete operator AST/history/mask payload only; source PDB/topology/model metadata shared and separately charged')
            row['per_layout_mapping']=layouts
            rows.append(row)
    return rows


def summarize():
    g.check_budget();start=time.perf_counter()
    with gzip.open(g.BASE/'oof_predictions_v1.json.gz','rt') as f:prediction=json.load(f)
    if prediction['spec_sha256']!=g.digest(g.SPEC):raise ValueError('Prediction/spec mismatch')
    cohort=g.read(g.BASE/'cohort_v1.json');static=g.read(g.BASE/'region_matches_v1.json');maps=mapping_audit(static)
    valid={(r['system'],r['query']) for r in maps if r['geometry_matched'] and r['mapping_serializer_parity']}
    is_valid=lambda r:(r['system'],r['query']) in valid
    full=prediction['full']['rows'];matched=prediction['matched']['rows']
    with gzip.open(g.BASE/'features_v1.json.gz','rt') as f:features=json.load(f)['rows']
    prediction_checks=dict(full=prediction_coverage(full,features,('A','E')),matched=prediction_coverage(matched,[r for r in features if r['matched']],g.ARMS))
    if not all(c['complete'] for c in prediction_checks.values()):raise ValueError('Incomplete prediction identity/PMF audit; inspect archive before scientific decision')
    effects=dict(full_gap=effect(full,'A','E','nll',.02),matched_gap=effect(matched,'A','E','nll',.02),
                 gain=effect(matched,'A','C','brier',.01),region_geometry_only=effect(matched,'D','C','brier',.01),
                 region=effect(matched,'D','C','brier',.01,is_valid),memory_loss=effect(matched,'B','A','brier'),
                 auxiliary_compensation=effect(matched,'B','C','brier'),
                 gain_strict_cost_subset=effect(matched,'A','C','brier',.01,is_valid))
    all_costs=[r for p in ('full','matched') for r in prediction[p].get('costs',[])]
    fitted_models=[m for p in ('full','matched') for m in prediction[p].get('model_hashes',{})]
    serialized_model_costs={}
    for path in fitted_models:
        model=joblib.load(path)
        serialized_model_costs[path]=dict(compressed_joblib_bytes=Path(path).stat().st_size,uncompressed_pickle_bytes=len(pickle.dumps(model,protocol=5)),note='Serialized fitted estimator, scaling and role metadata; serialization size is not an exact Python resident-memory measurement')
    models_valid=all(g.digest(path)==prediction[p]['model_hashes'][path] for p in ('full','matched') for path in prediction[p].get('model_hashes',{}))
    if not models_valid:raise ValueError('Selected model hash mismatch')
    totals={k:float(sum(r[k] for r in all_costs)) for k in ('fit_wall_seconds','fit_cpu_seconds','inference_wall_seconds','inference_cpu_seconds')}
    selected={p:{a:dict(Counter(f['selection'][a]['chosen'] for f in prediction[p].get('folds',[]))) for a in (('A','E') if p=='full' else g.ARMS) if prediction[p].get('folds')} for p in ('full','matched')}
    coverage_ok=effects['full_gap'].get('coverage_passed',False)
    controls_ok=effects['region'].get('coverage_passed',False)
    outcome=g.scientific_decision(coverage_ok,controls_ok,effects['full_gap'],effects['gain'],effects['region'])
    recommendation=dict(NO_DEMONSTRATED_INFORMATION_GAP='Close the current nonlocal rotamer candidate family under this frozen protocol; no further auxiliary-model development or Goal4.2.',
        INSUFFICIENT_COVERAGE_OR_CONTROLS='Do not start Goal4.2. If a separate goal is authorized, preregister a physically distinct region/mapping contract with adequate training coverage; do not loosen this experiment retrospectively.',
        GAP_PRESENT_BUT_COORDINATES_INSUFFICIENT='One separately authorized targeted physical-dictionary improvement; no Goal4.2.',
        GAIN_NOT_REGION_SPECIFIC='No physical-region discovery claim; no Goal4.2.',
        REPRESENTATION_CANDIDATE_FOUND='Recommend Goal4.2 and free-rollout retention only after separately authorized; not ADMIT.')[outcome]
    cost=dict(schema='prism-atlas-nonlocal-gap-budget-ledger-v1',spec_sha256=g.digest(g.SPEC),mappings=maps,
              static_region_registration_wall_seconds=static['wall_seconds'],
              actual_native_extraction=dict(sources=cohort['training_clusters_read'],wall_seconds=cohort['wall_seconds'],
                  summed_source_wall_seconds=sum(r['wall_seconds'] for r in cohort['sources']),
                  summed_source_cpu_seconds=sum(r['cpu_seconds'] for r in cohort['sources']),
                  feature_operator_seconds=sum(r['feature_operator_seconds'] for r in cohort['sources']),
                  label_readout_seconds=sum(r['label_readout_seconds'] for r in cohort['sources']),
                  native_read_scope='complete all-atom R1 sources at registered0.1ns stride; source/clock-validated, training only',
                  allocation='shared loader cost, not per-layout standalone; whole all-atom prefixes copied; minimal leaf counts are computational requirements, not measured native I/O savings'),
              shared_static_source_budget=g.read(g.BASE/'static_source_budget_v1.json'),
              physical_exposure=g.read(g.BASE/'physical_exposure_v1.json'),
              environment=g.read(g.BASE/'environment_v1.json'),
              per_layout_projection_benchmark=g.read(g.BASE/'feature_costs_v1.json'),
              matched_projection_benchmark=g.read(g.BASE/'feature_costs_matched_v1.json'),
              state={a:dict(retained_dynamic_float64_bytes=g.state_bytes(a),raw_feature_vector_bytes=(210 if a=='E' else 58)*8,
                            persistent_retained_plus_materialized_feature_bytes=g.state_bytes(a)+(210 if a=='E' else 58)*8,
                            target_angle_observations=21 if a in ('A','E') else 14,
                            auxiliary_distance_observations=126 if a=='E' else 14 if a in ('C','D') else 0,
                            initial_core_access='same last2 target samples included in retained state; no extra future access') for a in g.ARMS},
              model_total=totals,selected_model_serialized_storage=serialized_model_costs,models=all_costs,whole_nested_process_wall_seconds=prediction['wall_seconds'],whole_nested_process_cpu_seconds=prediction['cpu_seconds'],
              fitting_cap_seconds=g.spec()['predictive']['max_fit_seconds'],fitting_elapsed_below_cap=prediction['wall_seconds']<g.spec()['predictive']['max_fit_seconds'],
              computational_guard_limitation='Original model loop checks absolute deadline between work units; independent external live-process watchdog installed during this run for3600s cap. Actual elapsed/normal pre-cap exit verified. Original loop does not preempt individual model calls.',
              geometry_matches=sum(r['geometry_matched'] for r in maps),strict_serializer_parity_matches=len(valid),
              complete_total_cost_equality='NOT_CERTIFIED; measured overheads reported, no scalar-count/runtime equality claim',
              downloads_bytes=0,gpu_training_runs=0,new_MD_runs=0)
    summary=dict(schema='prism-atlas-nonlocal-gap-summary-v1',spec_sha256=g.digest(g.SPEC),prediction_sha256=g.digest(g.BASE/'oof_predictions_v1.json.gz'),
                 cohort=dict(initial=cohort['initial_counts'],full=cohort['full'],matched=cohort['matched'],strict_cost_region=g.cohort_counts([r for r in matched if is_valid(r)]),
                             all_registered_origins=len(cohort['all_registered_origins']),exclusions=cohort['exclusions'],source_clusters=cohort['training_clusters_read']),
                 full_arm_risks=arm_risks(full),matched_five_arm_risks=arm_risks(matched),effects=effects,selected_models=selected,
                 missing_predictions={p:c['missing_origins'] for p,c in prediction_checks.items()},prediction_completeness_audit=prediction_checks,
                 matching=dict(total_static_sites=sum(len(c['sites']) for c in static['cases']),candidate_sites=len(maps),geometry_valid_sites=sum(r['geometry_matched'] for r in maps),
                               strict_mapping_parity_sites=len(valid),random_valid_sites=sum(s['match']['random'] is not None for c in static['cases'] for s in c['sites']),
                               comparison_policy='All6 geometry-matched sites retained in descriptive five-arm results; exact-serializer failures excluded from formal region comparison only; no refitting/region rematching after outcomes'),
                 bootstrap_note='No bootstrap refitting: uncertainty of paired OOF cluster losses conditional on frozen procedure; no independent mother-source count asserted',
                 source_and_replica_scope='ATLAS native R1 only, one registered source per sequence cluster; not independent-replica replication',
                 replication=dict(status='NOT_RUN',reason='Training continuation gates fail; prior development cohorts remain development, sealed confirmation never accessed'),
                 summary_wall_seconds=time.perf_counter()-start)
    decision=dict(schema='prism-atlas-nonlocal-gap-decision-v1',primary_outcome=outcome,formal_ADMIT=False,proceed_Goal4_2=False,
                  gap=effects['full_gap'],gain=effects['gain'],region=effects['region'],
                  limiting_requirements=['Geometry-matched6 clusters/25 events fail30clusters/50positivewindows/10eventclusters',
                      'Two geometry matches fail exact mapping serializer parity; strict region comparison only4clusters',
                      'Full total-cost equality and free-rollout retention not certified'],
                  interpretation='Failure to clear a finite-sample margin is not mathematical proof that target history is sufficient.',
                  recommended_next_goal=recommendation,additional_auxiliary_model_development='STOP' if outcome=='NO_DEMONSTRATED_INFORMATION_GAP' else 'NOT_AUTHORIZED_IN_THIS_GOAL',
                  development_replication='NOT_RUN',sealed_confirmation_access=0,summary_sha256=None)
    g.write(g.BASE/'budget_ledger_v1.json',cost);g.write(g.BASE/'summary_v1.json',summary)
    decision['summary_sha256']=g.digest(g.BASE/'summary_v1.json');g.write(g.BASE/'decision_v1.json',decision)
    source=[]
    for name,e in effects.items():
        if e['status']!='MEASURED':continue
        source.extend(dict(effect=name,cluster=c,value=v,metric=e['metric'],mean=e['mean'],low=e['low'],high=e['high'],coverage_passed=e['coverage_passed']) for c,v in e['cluster_values'].items())
    with (g.BASE/'figure_effects_source_v1.csv').open('x') as out:
        writer=csv.DictWriter(out,fieldnames=list(source[0]));writer.writeheader();writer.writerows(source)
    with (g.BASE/'figure_budget_source_v1.csv').open('x') as out:
        writer=csv.DictWriter(out,fieldnames=['arm','dynamic_bytes','feature_bytes','brier','low','high','clusters']);writer.writeheader()
        for arm,r in summary['matched_five_arm_risks'].items():writer.writerow(dict(arm=arm,dynamic_bytes=r['dynamic_state_bytes'],feature_bytes=r['feature_vector_bytes'],brier=r['brier']['mean'],low=r['brier']['low'],high=r['brier']['high'],clusters=r['brier']['clusters']))
    print(outcome,json.dumps({k:(v.get('mean'),v.get('low'),v.get('high'),v.get('passed')) for k,v in effects.items()}),flush=True)


if __name__=='__main__':summarize()
