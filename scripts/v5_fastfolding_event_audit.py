"""Assemble unresolved-clock coverage evidence; never fabricate event counts.

Resolved physical sources must be scored by the registered observable/event
pipeline before this assembler can include them. This implementation refuses
such inputs rather than silently substituting an unresolved record.
"""
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import time

from scripts.v5_fastfolding_event_inventory import digest

TASKS=('folding_first_passage','unfolding_first_passage','competing_intermediate_entry',
       'ordered_regional_contact_formation','comparable_target_pathway_branching')
METRICS=('valid_physical_duration_ps','folded_to_unfolded','unfolded_to_folded',
         'independent_transition_episodes','intermediate_occupancy','competing_pathway_counts',
         'event_order_distribution','dwell_time_distribution_ps','transition_path_time_distribution_ps',
         'right_censoring_rate','unresolved_transition_count','effective_sample_size')


def assemble_coverage(sources, integrity, clocks):
    ir={r['trajectory']:r for r in integrity['trajectories']}
    cr={r['trajectory']:r for r in clocks['trajectories']}
    if len(ir)!=len(integrity['trajectories']) or len(cr)!=len(clocks['trajectories']) or set(ir)!=set(sources) or set(cr)!=set(sources):
        raise ValueError('Require complete unique integrity and clock records for every source')
    rows=[];proteins={};candidates=[]
    for name,source in sorted(sources.items()):
        i,c=ir[name],cr[name];protein=name.split('-')[0]
        if c['verified_full_duration_ps'] is not None:
            raise ValueError('Resolved physical clock requires real event scoring, not unresolved assembly')
        failure=(i['integrity_status']=='DATA_INTEGRITY_FAILURE' or not i['recorded_hash_matches']
                 or not i['reference_matches_provenance'])
        status='DATA_INTEGRITY_FAILURE' if failure else 'INVALID_PHYSICAL_CLOCK'
        row=dict(trajectory=name,protein=protein,cache_frames=source['n_frames'],
                 n_residues=source['n_residues'],integrity_status=i['integrity_status'],
                 physical_clock_status=c['physical_clock_status'],coverage_status=status,
                 native_reference_status='UNRESOLVED_REFERENCE_PROVENANCE',
                 reason='No verified continuous full-source physical clock. No physical event scoring; MDAnalysis frame-0 reference is not certified native.',
                 independent_replica_protocol='UNVERIFIED_MOTHER_LINEAGE',
                 unseen_protein_protocol='GROUPED_ROLES_FROZEN_NO_EVENT_EVALUATION',
                 **dict.fromkeys(METRICS))
        rows.append(row)
        proteins.setdefault(protein,[]).append(row)
    aggregates=[]
    for protein,members in sorted(proteins.items()):
        status='DATA_INTEGRITY_FAILURE' if any(r['coverage_status']=='DATA_INTEGRITY_FAILURE' for r in members) else 'INVALID_PHYSICAL_CLOCK'
        aggregates.append(dict(protein=protein,trajectories=[r['trajectory'] for r in members],
                               cache_frames=sum(r['cache_frames'] for r in members),coverage_status=status,
                               metric_interpretation='null denotes unmeasured, not zero or no transitions',**dict.fromkeys(METRICS)))
        for task in TASKS:
            candidates.append(dict(protein=protein,task_class=task,status=status,
                                   reason='Full-source physical time unresolved; native-reference and mother-lineage verification also pending',
                                   admission_status='NOT_A_FORMAL_ADMISSION_DECISION'))
    return rows,aggregates,candidates


def main():
    start,cpu=time.perf_counter(),time.process_time();base=Path('results/v5/fastfolding_events')
    paths={'provenance':Path('results/v5/fastfolding_audit_v1.json'),
           **{k:base/(v+'.json') for k,v in dict(integrity='integrity_v1',clocks='clock_inventory_v1',
              screen='static_screen_v1',roles='source_roles_v1',spec='spec_v1',subsets='subset_events_v1',native='native_inventory_v1').items()}}
    inputs={k:json.loads(p.read_text()) for k,p in paths.items()}
    if not inputs['screen']['complete'] or any(r['sealed_members'] for r in inputs['screen']['trajectories']):
        raise ValueError('Static screen incomplete or sealed')
    if inputs['roles']['screen_sha256']!=digest(paths['screen']):raise ValueError('Changed source-role screen')
    rows,proteins,candidates=assemble_coverage(inputs['provenance'],inputs['integrity'],inputs['clocks'])
    # Supplement the unknown full-source metrics with separately scoped measurements.
    native={r['trajectory']:r['status'] for r in inputs['native']['trajectories']}
    for row in [*rows,*proteins]:
        names=[row['trajectory']] if 'trajectory' in row else row['trajectories']
        windows=[w for w in inputs['subsets']['windows'] if w['trajectory'] in names and w['status']=='VERIFIED_CLOCK_SUBSET']
        row['native_reference_correspondence']={name:native[name] for name in names}
        if not windows:
            row['verified_subset']=None
            continue
        if 'trajectory' in row: row['physical_clock_status']='PARTIAL_VERIFIED_CLOCK_FULL_SOURCE_UNRESOLVED'
        pathway_records=[v for w in windows for v in w['pathways']]
        branches={}
        for path in pathway_records:
            key=','.join(map(str,path['initial_target_bin']))
            group=branches.setdefault(key,dict(origin_observations=0,entry_counts={},censoring_counts={}))
            group['origin_observations']+=1
            label=path['competing_entry'];group['entry_counts'][label]=group['entry_counts'].get(label,0)+1
            label=path['censoring'] or 'completed';group['censoring_counts'][label]=group['censoring_counts'].get(label,0)+1
        total_frames=sum(len(w['labels']) for w in windows)
        right=sum(w['episodes']['right_censored'] is not None for w in windows)
        completed=sum(len(w['episodes']['episodes']) for w in windows)
        regional_missing=any(any(q[k] is None for q in w['observables']['regional_q'] for k in (0,2)) for w in windows)
        row['verified_subset']=dict(scope='FROZEN_SHORT_WINDOWS_ONLY',windows=len(windows),
            valid_physical_duration_ps=sum(w['duration_ps'] for w in windows),
            folded_to_unfolded=sum(w['folded_to_unfolded'] for w in windows),
            unfolded_to_folded=sum(w['unfolded_to_folded'] for w in windows),
            nonoverlapping_completed_episodes=completed, independent_transition_episodes=None,
            intermediate_occupancy=sum(sum(v==-1 for v in w['labels']) for w in windows)/total_frames,
            right_censored_observations=right,right_censoring_rate=right/(right+completed) if right+completed else None,
            dwell_time_distribution_ps=[r for w in windows for r in w['dwell_runs']],
            transition_path_time_distribution_ps=[v for w in windows for v in w['transition_path_times_ps']],
            competing_pathway_counts=None if regional_missing else dict(Counter(v['competing_entry'] for v in pathway_records)),event_order_distribution=None if regional_missing else dict(Counter(v['order'] for v in pathway_records)),effective_sample_size=None,
            regional_reason='Empty required native contact sets' if regional_missing else 'No completed folding episodes in verified short windows',
            comparable_target_branch_records=None if regional_missing else branches,
            first_passage_status='INSUFFICIENT_EVENTS',regional_pathway_status='LABEL_UNRESOLVED' if regional_missing else 'INSUFFICIENT_EVENTS',
            caveat='Subset metrics cannot be extrapolated to full sources; no independent-source or gap-test admission')
    result=dict(schema='goal4.1-event-coverage-v1',scope='UNRESOLVED_PHYSICAL_CLOCK_COVERAGE',
                code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=Path(__file__).resolve().parents[1]).strip(),
                input_sha256={str(p):digest(p) for p in (*paths.values(),Path(__file__))},
                trajectories=rows,proteins=proteins,confirmation_outcomes_opened=False,
                predictive_performance_opened=False,physical_event_scoring_executed=False,
                wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                training_cost=0,gpu_hours=0,downloaded_bytes=0)
    (base/'coverage_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    with (base/'candidate_tasks_v1.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(candidates[0]));writer.writeheader();writer.writerows(candidates)
    print(len(rows),'trajectory records;',len(proteins),'proteins;',len(candidates),'candidate records')


if __name__=='__main__':main()
