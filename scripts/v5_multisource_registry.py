"""Integrate coverage-only scientific opportunity records under frozen priorities."""
from collections import Counter
from datetime import datetime,timezone
import csv
import json
from pathlib import Path
import subprocess
import time
from scripts.v5_multisource_opportunity_screen import BASE,STATUSES,check_budget,digest,prioritize,exposure_groups


def candidate(task_id,dataset,cohort,question,target,definition,stats,status,reason,role='representation_discovery',horizon=5,temp=None,clock_grade=2):
    eligible=stats.get('eligible_origins');positive=stats.get('positive_events')
    negative=stats.get('negative_events',eligible-positive-stats.get('unresolved_origins',0) if eligible is not None and positive is not None else None)
    clusters=stats.get('clusters',len(stats['event_bearing_clusters']) if 'event_bearing_clusters' in stats else None)
    censor=stats.get('censoring_rate')
    return dict(id=task_id,version='1',dataset=dataset,protein_cohort=cohort,physical_question=question,
        target_observable=target,event_definition=definition,candidate_auxiliary_families=['nonlocal contacts','remote named distances','regional relative orientation','contact network connectivity'],
        observation_prefix_ns=2,prediction_horizon_ns=horizon,temperature_K=temp,
        physical_clock_certificate='Native XTC timestamp + prior independent audit' if dataset=='ATLAS' else 'Inherited native T07 1ns protocol, not an explicit per-frame HDF5 timestamp' if dataset=='mdCATH' else 'See scoped FastFolding recovery; no full-source clock certification',
        source_reference_provenance='Frozen canonical/source-role cohort and static references; native residue correspondence checked or inherited verified certificate',
        eligible_protein_clusters=clusters,independent_sources=stats.get('independent_mother_sources'),registered_source_records=stats.get('source_records',stats.get('measured_sources')),
        eligible_risk_origins=eligible,positive_events=positive,negative_events=negative,competing_branch_counts=stats.get('branch_counts'),
        censoring_rate=censor,censored_or_unresolved_origins=stats.get('censored_or_unresolved_origins',stats.get('unresolved_origins')),effective_sample_size=None,independence_status='Cluster/source grouped; mother/replica independence not inferred from numeric IDs or overlapping windows',
        target_expressiveness='Named physical observable is directly executable within its registered atomic support',
        auxiliary_expressiveness='Named coordinate programs available; exact support depends on topology. CA-only geometry is not atomistic H-bond or DSSP.',
        target_history_control='Strong direct target-history control is prefix-only executable; no new model fitted/scored',
        equal_budget_control='Dynamic scalar-storage prototype available; full static/compute cost parity not certified',
        wrong_region_control='Not certified for representation discovery; same-operator alternatives may share a physical region',
        previous_negative_evidence=['docs/superpowers/plans/2026-11-30-hard-task-admission.md','reports/V4_T03_LOCAL_HELIX_V1.md'],
        estimated_future_scoring_cost=dict(primitive_leaf_time_evaluations=(eligible*round(horizon/(.1 if dataset=='ATLAS' else 1))*96 if eligible is not None and horizon is not None else None),
             assumption='96 generated paths/origin; observable/readout work proxy only, no predictive runtime measured',predictive_runtime_seconds=None),
        status=status,reason=reason,task_role=role,representation_eligibility_certificate=None,
        rank_features=[clock_grade,clusters or 0,len(stats.get('event_bearing_clusters',[])),positive or 0,-censor if censor is not None else -1,1,1,0,1])


def validate_registry(rows):
    required={'id','version','dataset','protein_cohort','physical_question','target_observable','event_definition',
              'candidate_auxiliary_families','observation_prefix_ns','prediction_horizon_ns','physical_clock_certificate',
              'source_reference_provenance','eligible_protein_clusters','independent_sources','eligible_risk_origins',
              'positive_events','negative_events','competing_branch_counts','censoring_rate','effective_sample_size',
              'target_expressiveness','auxiliary_expressiveness','previous_negative_evidence','estimated_future_scoring_cost','status','reason'}
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Task IDs must be unique')
    for r in rows:
        if not required<=r.keys() or r['status'] not in STATUSES:raise ValueError('Incomplete or unsupported task certification')
        if r['status']=='ELIGIBLE_FOR_GAP_TEST':
            certificate=r.get('representation_eligibility_certificate') or {}
            required_proof=('clock','independence','coverage','target_expressiveness','auxiliary_expressiveness','target_history_control','equal_budget_control','wrong_region_control')
            if r.get('task_role')!='representation_discovery' or not all(certificate.get(k) is True for k in required_proof) or not certificate.get('evidence_reference'):
                raise ValueError('Gap-test eligibility requires explicit prerequisite certificates; status is not admission')
        if r['eligible_risk_origins'] is not None and r['positive_events'] is not None and not 0<=r['positive_events']<=r['eligible_risk_origins']:
            raise ValueError('Invalid event denominator')
    prioritize(rows)


def write_registry(rows,path):
    validate_registry(rows)
    columns=list(dict.fromkeys(k for row in rows for k in row))
    temporary=Path(str(path)+'.tmp')
    with temporary.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        writer.writerows({k:json.dumps(r.get(k),separators=(',',':')) if isinstance(r.get(k),(dict,list)) or r.get(k) is None else r[k] for k in columns} for r in rows)
    temporary.replace(path)


def scientific_decision(rows):
    validate_registry(rows)
    representation=prioritize([r for r in rows if r['status']=='ELIGIBLE_FOR_GAP_TEST' and r['task_role']=='representation_discovery'])
    stress=prioritize([r for r in rows if r['status']=='ELIGIBLE_AS_PROPAGATOR_STRESS_TEST'])
    outcome='GO_TO_GOAL_4_2' if representation else 'PARTIAL_OPPORTUNITY' if any(r['status']=='COVERAGE_ONLY' for r in rows) else 'NO_ELIGIBLE_TASK'
    return outcome,representation,stress


def recovery_landmark(origin,onsets,dwell,horizon):
    observed=[v for v in onsets if v is not None]
    if not observed:raise ValueError('No regional event to establish recovery landmark')
    landmark=origin+min(observed)+dwell-1
    stop=origin+horizon
    if landmark>stop:raise ValueError('Landmark beyond administrative horizon')
    return dict(landmark_ns=landmark,administrative_end_ns=stop,followup_ns=stop-landmark,
                permitted_history_indices=list(range(landmark-2,landmark+1)))


def integrate():
    check_budget();start,cpu=time.perf_counter(),time.process_time()
    paths={name:BASE/(name+suffix) for name,suffix in [('spec_v1','.json'),('dataset_capabilities_v1','.json'),('atlas_coverage_v1','.json'),('atlas_expressiveness_v1','.json'),('mdcath_coverage_v1','.json'),('fastfolding_recovery_v1','.json')]}
    data={k:json.loads(p.read_text()) for k,p in paths.items()};atlas=data['atlas_coverage_v1'];md=data['mdcath_coverage_v1'];ff=data['fastfolding_recovery_v1'];rows=[]
    for track,stats in atlas['original_rotamer_by_track'].items():
        rows.append(candidate('ATLAS_rotamer_baseline_'+track+'_v1','ATLAS',track,'Side-chain rotamer first passage','chi1 core state','Original three cores, two-sample destination dwell, horizon5ns',stats,'PREVIOUSLY_REJECTED','Prior extra-coordinate task-admission claims failed registered effect/region tests; coverage is retained, no new predictive rerun'))
        scoped=atlas['nonlocal_rotamer_by_track'][track]
        rows.append(candidate('ATLAS_nonlocal_rotamer_'+track+'_v1','ATLAS',track,'Does a nonlocal contact partner carry information about rotamer switching beyond target history?','chi1 first passage with static same-chain nonlocal CA partner','Frozen sequence separation>=12, CA distance<=0.8nm; original event labels unchanged',scoped,'COVERAGE_ONLY','Coverage floor met and prefix-only target/auxiliary programs execute. Physically distinct geometry-matched region controls and full static/compute budget contract are not certified. No auxiliary superiority or functional gating inferred'))
    for track,stats in atlas['local_contact_by_track'].items():
        rows.append(candidate('ATLAS_contact_'+track+'_v1','ATLAS',track,'Local contact formation/rupture','Original T04 contact state','Reuse original T04 risk set, threshold, dwell and timing',stats,'PREVIOUSLY_REJECTED','Original T04 additional-coordinate admission did not pass; no new model or protocol substitution'))
    for track,stats in atlas['paired_by_track'].items():
        for family,summary in [('AND',stats['AND']),('OR',stats['OR']),('competing',stats['OR']),('delay',stats['AND'])]:
            if summary is None:continue
            met=summary['coverage_floor_met']
            row=candidate('ATLAS_paired_'+family+'_'+track+'_v1','ATLAS',track,'Coupled conformational '+family+' events','Two registered chi1 core switches','Frozen marginal event definitions composed without new fitting; retain simultaneous events and censored delays',summary,
                 'ELIGIBLE_AS_PROPAGATOR_STRESS_TEST' if met else 'INSUFFICIENT_EVENTS',
                 'Original per-track50-event/10-positive-cluster coverage floor met; stress test only, no representation necessity established' if met else 'Original per-track50-event/10-positive-cluster coverage floor not met; no pooling tracks',role='propagator_stress_test')
            row['competing_branch_counts']=stats['competing_counts'];rows.append(row)
    for family,reason in [('cryptic_pocket','No independent validated cavity evaluator or adequate labels; no distance proxy substituted'),('aligned_loop','Existing loop target expressiveness/gap evidence is inconclusive or rejected; no new outcomes extracted')]:
        rows.append(candidate('ATLAS_'+family+'_v1','ATLAS','Registered development inventory',family,family,'Preserve historical definition and limitation',{},'LABEL_UNRESOLVED' if family=='cryptic_pocket' else 'EXPRESSIVENESS_LIMITED',reason))
    normalization_needed=any('eligible_cluster_count' not in v for v in md['by_temperature'].values())
    prior_mdcath_digest=digest(paths['mdcath_coverage_v1'])
    for temperature,stats in md['by_temperature'].items():
        stats.update(exposure_groups(md['records'],int(temperature)))
        counts=stats['branch_counts'];floor=data['spec_v1']['new_competing_protocol']['new_competing_floors']
        reasons=[]
        for branch in ('REGION_A_FIRST','REGION_B_FIRST'):
            if counts.get(branch,0)<floor['each_exclusive_branch_events']:reasons.append(branch+' events<50')
            if len(stats['branch_positive_clusters'][branch])<floor['each_exclusive_branch_positive_clusters']:reasons.append(branch+' positive clusters<10')
        if stats['eligible_origins']<floor['minimum_total_eligible_origins']:reasons.append('eligible origins<100')
        if stats['censoring_rate']>floor['maximum_censoring_rate']:reasons.append('censoring>0.8')
        positive=sum(counts.get(k,0) for k in ('REGION_A_FIRST','REGION_B_FIRST','SIMULTANEOUS'))
        summary={**stats,'positive_events':positive,'clusters':stats['eligible_cluster_count']}
        row=candidate('MDCATH_competing_'+temperature+'K_v1','mdCATH','Frozen128 validation clusters,107 static pairs',
                      'Which static structural region first sustains reference-DSSP loss?','Two reference-class loss fractions',
                      'Both initially intact; loss>=0.25 for3 native1ns observations,2ns dwell,16ns horizon; temperatures separate',summary,
                      'INSUFFICIENT_EVENTS' if reasons else 'COVERAGE_ONLY','; '.join(reasons) if reasons else 'Coverage only; controls/independence require separate qualification',horizon=16,temp=int(temperature),clock_grade=1)
        rows.append(row)
        recovery=stats['recovery_counts'];eligible=sum(recovery.values());positive=recovery.get('RECOVERED',0)
        landmarks=[{**recovery_landmark(o['origin_ns'],o['onsets'],3,16),'system':r['system'],'cluster':r['cluster'],'temperature_K':r['temperature_K'],'replica':r['replica'],'parent_origin_ns':o['origin_ns']} for r in md['records'] if r.get('temperature_K')==int(temperature) for o in r.get('outcomes',[]) if o['category'] in ('REGION_A_FIRST','REGION_B_FIRST')]
        rows.append(candidate('MDCATH_recovery_'+temperature+'K_v1','mdCATH','Same frozen static pairs',
                      'Does first regional destabilization recover before the observed horizon?','First-exclusive-branch region loss recovery',
                      'Recovery below0.25 for3 observations after confirmed loss; simultaneous and insufficient-followup retained separately',
                      dict(eligible_origins=eligible,positive_events=positive,negative_events=recovery.get('NO_RECOVERY_BY_HORIZON',0),censored_or_unresolved_origins=recovery.get('INSUFFICIENT_FOLLOWUP',0),clusters=len({v['cluster'] for v in landmarks}),branch_counts=recovery,censoring_rate=(eligible-positive)/eligible if eligible else None,measured_sources=stats['measured_sources']),
                      'INSUFFICIENT_EVENTS','Few first-branch/recovery events; variable administrative followup after confirmation, not a full16ns landmark forecast; no completed-unfolding conditioning',horizon=None,temp=int(temperature),clock_grade=1))
        rows[-1]['recovery_landmark_records']=landmarks
        rows[-1]['horizon_rule']='Landmark at first regional destabilization confirmation; stop at original decision+16ns, preserving variable followup and insufficient support'
    if normalization_needed:
        md['summary_scope_correction']=dict(prior_artifact_sha256=prior_mdcath_digest,method='Derived only from archived origin eligibility: separate static/registered clusters from risk-eligible and zero-exposure groups; no native re-read or event-label changes',implementation_sha256=digest(Path(__file__)))
        paths['mdcath_coverage_v1'].write_text(json.dumps(md,indent=2)+'\n')
    oldpath=Path('results/v5/fastfolding_events/candidate_tasks_v1.csv')
    with oldpath.open() as stream:old=list(csv.DictReader(stream))
    for oldrow in old:
        rows.append(candidate('FF_full_'+oldrow['protein']+'_'+oldrow['task_class']+'_v1','FastFolding',oldrow['protein'],oldrow['task_class'],
                      'Goal4.1 registered CA observable/event','Goal4.1 spec revision1.2, unchanged coverage floors',{},'INVALID_PHYSICAL_CLOCK',
                      'Reuse prior full-source audit. No full physical clock recovered; 1FME-1 recovery is partial, not a whole-source certificate',horizon=None,clock_grade=0))
    verified=[w for w in ff['long_evaluation_windows'] if w['status']=='VERIFIED_ORIGINAL_LONG_WINDOW']
    for horizon in ('20','100'):
        for direction in ('folding','unfolding'):
            tasks=[w['registered_origin_tasks'][horizon] for w in verified]
            risk=[r for r in tasks if r['eligible'] and r['direction']==direction];positive=sum(r['positive'] for r in risk)
            rows.append(candidate('FF_CLN025_registered_'+direction+'_'+horizon+'ns_v1','FastFolding','Eight frozen CLN025 long windows, coverage-evaluation role only',
                direction+' first passage from registered decision origin','Native Q/RMSD basin first passage',
                'Original2ns prefix,20ns primary/100ns additional horizon; six-observation1ns dwell; do not mix whole-window observational episodes',
                dict(eligible_origins=len(risk),positive_events=positive,clusters=1 if risk else 0,independent_mother_sources=1 if risk else 0,source_records=1,censoring_rate=(1-positive/len(risk)) if risk else None),
                'INSUFFICIENT_INDEPENDENCE','Only one known mother source; directional20-event floor also not met. Ineligible origins retained outside negative counts',horizon=int(horizon),clock_grade=1))
    for row in rows:
        count=row['eligible_risk_origins'];positive=row['positive_events'];negative=row['negative_events']
        branches=row['competing_branch_counts'] or {}
        if '_competing_' in row['id']:
            a,b=branches.get('REGION_A_FIRST',0),branches.get('REGION_B_FIRST',0)
            balance=min(a,b)/(a+b) if a+b else None
        else: balance=min(positive,negative)/(positive+negative) if positive is not None and negative is not None and positive+negative else None
        row['priority_evidence']=dict(physical_clock_grade=row['rank_features'][0],independent_protein_cluster_coverage=row['eligible_protein_clusters'],
            independently_certified_mother_sources=row['independent_sources'],positive_events=positive,class_or_branch_balance=balance,censoring_rate=row['censoring_rate'],
            physical_interpretability=row['target_expressiveness'],target_history_control=row['target_history_control'],
            full_equal_budget_and_wrong_region_controls='NOT_CERTIFIED',gap_test_feasibility='PREREQUISITES_UNRESOLVED' if row['status']=='COVERAGE_ONLY' else 'STRESS_TEST_ONLY' if row['status']=='ELIGIBLE_AS_PROPAGATOR_STRESS_TEST' else 'NOT_ELIGIBLE')
        # Descriptive ordering only: the seven prose priorities were frozen,
        # this exact numeric key was NOT preregistered before coverage.
        row['rank_features']=[row['rank_features'][0],row['eligible_protein_clusters'] or 0,row['independent_sources'] if row['independent_sources'] is not None else -1,positive or 0,balance if balance is not None else -1,-row['censoring_rate'] if row['censoring_rate'] is not None else -1]
        row['evidence_artifacts']=([str(paths['atlas_coverage_v1']),str(paths['atlas_expressiveness_v1'])] if row['dataset']=='ATLAS' else [str(paths['mdcath_coverage_v1'])] if row['dataset']=='mdCATH' else [str(paths['fastfolding_recovery_v1']),str(oldpath)])
        if row['status'] in ('LABEL_UNRESOLVED','EXPRESSIVENESS_LIMITED'):
            row['target_expressiveness']='Not certified for this task; no geometric proxy substituted for missing target labels'
            row['target_history_control']='Unresolved until target evaluator/support requirements are met'
        if row['dataset']=='FastFolding':
            row['candidate_auxiliary_families']=['CA interregion distances','CA native-contact fractions','CA regional geometry']
            if row['status']=='INVALID_PHYSICAL_CLOCK':
                row['target_history_control']='Geometric programs exist; physical history/horizon unresolved without source clock'
                row['observation_prefix_ns']=None
        if row['id']=='ATLAS_cryptic_pocket_v1':
            row['observation_prefix_ns']=None
            row['prediction_horizon_ns']=None
        row['priority_evidence']['physical_interpretability']=row['target_expressiveness']
        row['priority_evidence']['target_history_control']=row['target_history_control']
    outcome,representation,ranked=scientific_decision(rows)
    capabilities=data['dataset_capabilities_v1'];capabilities['stage']='COMPLETED_BOUNDED_SCREEN_WITH_EXPLICIT_SCOPE'
    capabilities['inventory_stage_only_dynamic_reads']=capabilities.pop('dynamic_trajectories_opened_in_this_stage',False)
    capabilities['completed_screen_dynamic_reads']=dict(mdcath_native_dssp_sources=321,atlas_permitted_xtc_prefixes=141,CLN025_raw_clock_linked_frames=4088,full_integrity_rescans=0)
    for d in capabilities['datasets']:
        subset=[r for r in rows if r['dataset']==d['dataset']]
        d['task_registry_entries']=len(subset);d['screening_status_counts']=dict(Counter(r['status'] for r in subset));d['scientifically_eligible_systems']=None
        d['eligibility_status']='No representation-discovery task certified; system-level eligibility is task-specific, not inferred from directories'
    capabilities['completed_screen_evidence']={str(p):digest(p) for p in paths.values() if p.name!='dataset_capabilities_v1.json'}
    (BASE/'dataset_capabilities_v1.json').write_text(json.dumps(capabilities,indent=2)+'\n')
    write_registry(rows,BASE/'candidate_registry_v1.csv')
    decision=dict(primary_scientific_outcome=outcome,GO_to_goal4_2=bool(representation),selected_representation_candidates=[r['id'] for r in representation],
       ranked_eligible_stress_tests=[dict(id=r['id'],role=r['task_role'],status=r['status'],rank_features=r['rank_features']) for r in ranked],
       ranking_status='PROVISIONAL_DESCRIPTIVE_STRESS_ORDER_NOT_EXACTLY_PREREGISTERED',
       ranking_limitation='Seven qualitative priority criteria were frozen before new labels; exact numerical ordering was implemented after coverage, so displayed stress ordering is descriptive only and is not used to select Goal4.2 candidates. Unknown independent-source/control criteria remain explicit. No numerical ranking is certified as prospectively frozen.',
       priority_comparison_ledger={r['id']:r['priority_evidence'] for r in rows},
       goal4_2_task_selection_executed=False,
       task_registry_entries=len(rows),status_counts=dict(Counter(r['status'] for r in rows)),failure_denominator='All registered task/track/scope entries; not unique proteins, windows or independent experiments',
       selection_rules=data['spec_v1']['prioritization'],model_performance_used_for_selection=False,confirmation_outcomes_opened=False,
       fastfolding_recovery_status=ff['primary_recovery_status'],
       missing_evidence=['ATLAS nonlocal tasks: physically distinct geometry-matched region replacements and full static/compute cost contract not certified; earlier negative tasks unchanged',
          'mdCATH: branch event floors fail in all temperatures; one numeric replica per domain is not independent-replica evidence',
          'FastFolding: original MD/export clock provenance absent, unresolved whole-source clocks; one CLN025 mother source cannot establish independence'],
       openmm_fallback=dict(needed_now=False,reason='Existing ATLAS data can support further registered control/region validation; no evidence that simulation is already necessary for every candidate',
          conditional_future_plan=dict(task='Folding/unfolding pathway branching',candidate_system='1FME/BBA miniature protein',missing='Clock-certified independent atom-level paths and sufficient bidirectional/branch episodes',
              protocol='First assess original MD/export metadata. If unavailable, propose at least four independently sourced basin starting structures with separately randomized velocities, retain parent-state/source groups, explicit raw time/unit/conditions and all negative/censored paths. Require at least two independently justified mother groups and retain Goal4.1 directional20/branch10 floors. Pilot feasibility first; no promised transition rate or walltime.',simulation_prepared_or_run=False)),
       code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
       inputs={str(p):digest(p) for p in [*paths.values(),oldpath,Path(__file__)]},
       completed_utc=datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC'),
       integration_wall_seconds=time.perf_counter()-start,integration_cpu_seconds=time.process_time()-cpu,
       total_wall_cap_seconds=7200,predictive_model_fits_or_scores=0,new_gpu_experiments=0,downloads=0)
    (BASE/'decision_v1.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(outcome,len(rows),'entries',decision['status_counts'])


if __name__=='__main__':integrate()
