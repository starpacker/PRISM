"""Coverage-only multi-source opportunity screening; no model fitting/scoring."""
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np

BASE=Path('results/v5/multisource_opportunities')
STATUSES={'ELIGIBLE_FOR_GAP_TEST','ELIGIBLE_AS_PROPAGATOR_STRESS_TEST','COVERAGE_ONLY','INSUFFICIENT_EVENTS',
          'INSUFFICIENT_INDEPENDENCE','INVALID_PHYSICAL_CLOCK','LABEL_UNRESOLVED','EXPRESSIVENESS_LIMITED',
          'PREVIOUSLY_REJECTED','RESOURCE_LIMIT_REACHED','NOT_RUN'}


def check_budget():
    spec=json.loads((BASE/'spec_v1.json').read_text())
    end=datetime.strptime(spec['budget']['deadline_utc'],'%Y-%m-%d %H:%M:%S UTC').replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc)>=end:raise TimeoutError('Registered resource cap reached; checkpoint before further dynamic reads')


def step_ns(value,unit):
    factors={'fs':1e-6,'ps':1e-3,'ns':1.,'us':1000.}
    if unit not in factors or not np.isfinite(value) or value<=0:raise ValueError('Require positive finite physical interval with registered unit')
    return float(value)*factors[unit]


def dwell_samples(duration_ns,sampling_ns):
    if not np.isfinite([duration_ns,sampling_ns]).all() or sampling_ns<=0 or duration_ns<sampling_ns:
        raise ValueError('Event duration must be resolved by the sampling interval')
    return 1+int(np.ceil(duration_ns/sampling_ns))


def _first_run(mask,n):
    count=0
    for i,x in enumerate(mask):
        count=count+1 if x else 0
        if count>=n:return i-n+1
    return None


def competing_event(a,b,origin,horizon,dwell,threshold):
    """Registered two-region first destabilization; leads relative to origin.

    Recovery is measured only for the first exclusive branch; simultaneous
    observations remain a separate category. Complete future observation is
    required for risk eligibility; missing outcomes are unresolved, not zero.
    """
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=1 or b.shape!=a.shape or origin<1 or horizon<dwell or dwell<2:
        raise ValueError('Require matching 1D series and resolved protocol')
    out=dict(eligible=False,category='UNRESOLVED',onsets=[None,None],recovery=None,recovery_onset=None)
    if origin+horizon>=len(a):return {**out,'reason':'incomplete_future'}
    prefix=np.array([a[origin-1:origin+1],b[origin-1:origin+1]])
    if not np.isfinite(prefix).all() or (prefix>=threshold).any():return {**out,'reason':'origin_not_both_intact'}
    future=np.stack([a[origin+1:origin+horizon+1],b[origin+1:origin+horizon+1]])
    if not np.isfinite(future).all():return {**out,'eligible':True,'reason':'nonfinite_future'}
    onsets=[_first_run(x>=threshold,dwell) for x in future]
    leads=[v+1 if v is not None else None for v in onsets]
    if onsets==[None,None]:category='CENSORED'
    elif onsets[0] is not None and onsets[0]==onsets[1]:category='SIMULTANEOUS'
    elif onsets[1] is None or (onsets[0] is not None and onsets[0]<onsets[1]):category='REGION_A_FIRST'
    else:category='REGION_B_FIRST'
    out.update(eligible=True,category=category,onsets=leads)
    if category in ('REGION_A_FIRST','REGION_B_FIRST'):
        k=0 if category=='REGION_A_FIRST' else 1
        start=onsets[k]+dwell
        remaining=future[k,start:]
        hit=_first_run(remaining<threshold,dwell)
        out.update(recovery='RECOVERED' if hit is not None else ('INSUFFICIENT_FOLLOWUP' if len(remaining)<dwell else 'NO_RECOVERY_BY_HORIZON'),
                   recovery_onset=start+hit+1 if hit is not None else None)
    return out


def clock_segments(records,step):
    """No nominal-grid tie breaking: ambiguity or absent identity splits exposure."""
    if not np.isfinite(step) or step<=0:raise ValueError('Positive clock step required')
    segments=[];current=[];previous=None
    for r in sorted(records,key=lambda x:x['index']):
        times=r['times']
        good=r.get('identity_verified') is True and len(times)==1 and np.isfinite(times[0])
        if not good:
            if current:segments.append(current)
            current=[];previous=None;continue
        if previous is not None and (r['index']!=previous['index']+1 or not np.isclose(times[0]-previous['times'][0],step,rtol=0,atol=1e-9)):
            if current:segments.append(current)
            current=[]
        current.append(r['index']);previous=r
    if current:segments.append(current)
    return segments


def source_allowed(row,sealed_clusters,sealed_accessions):
    return row['split'] in ('train','validation') and row['cluster'] not in sealed_clusters and row['system'][:4].lower() not in sealed_accessions


def prioritize(entries):
    """Rank frozen non-predictive coverage features only, with stable ID tie break."""
    forbidden={'scores','model_performance','brier','crps','accuracy','model_gain','confirmation_outcome'}
    for r in entries:
        if r['status'] not in STATUSES or forbidden.intersection(r):raise ValueError('Unsupported admission status or predictive-ranking input')
    eligible=[r for r in entries if r['status'] in ('ELIGIBLE_FOR_GAP_TEST','ELIGIBLE_AS_PROPAGATOR_STRESS_TEST')]
    return sorted(eligible,key=lambda r:(tuple(-float(x) for x in r['rank_features']),r['id']))[:3]
