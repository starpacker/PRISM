"""Direct clock anchors plus bounded anomaly samples; no full-clock extrapolation."""
import json
import os
from pathlib import Path
import re
import subprocess
import time
from prism.v2.fastfolding_clock_link import read_linked_frame
from scripts.v5_fastfolding_event_inventory import digest

ALIASES={'1FME-0-protein':['BBA_325K_223ms'],'1FME-1-protein':['BBA_325K_102ms'],
         '2WAV-0-protein':['BBL_298K_272ms','BBL_298K_157ms'],
         '2WAV-1-protein':['BBL_298K_157ms','BBL_298K_272ms'],
         'CLN025-0-protein':['chignolin','chignolin_340K_106ms'],
         'NTL9-0-protein':['NTL9_355K_376ms']}


def main():
    start=time.perf_counter();base=Path('/liuyutian/folddata/preprocessed/preprocessedfold')
    sourcepath=Path('results/v5/fastfolding_audit_v1.json')
    rows=[]
    for name,old in sorted(json.loads(sourcepath.read_text()).items()):
        source=Path(old['source']);ref=source/(name+'_ref.pdb');reference=ref.read_bytes();checks=[]
        for alias in ALIASES.get(name,[]):
            for i in sorted(set([0,100,1000,old['n_frames']//2,old['n_frames']-1])):
                side=base/alias/f'protein_frame{i+10000}_{200+200*i}ps.pkl'
                raw=source/'complex'/f'{name}_frame{i}.pdb'
                check=dict(alias=alias,raw_index=i,sidecar=str(side))
                try:
                    rawbytes=raw.read_bytes();sidebytes=side.read_bytes()
                    _,error=read_linked_frame(rawbytes,reference,sidebytes,side.name,
                         raw_index=i,index_offset=10000,step_ps=200,first_time_ps=200,tolerance_angstrom=.005)
                    check.update(status='VERIFIED_ANCHOR',time_ps=200+200*i,
                                 raw_sha256=digest(raw),sidecar_sha256=digest(side),max_pair_distance_error_angstrom=error)
                except (ValueError,OSError,KeyError,TypeError,IndexError) as exc:
                    check.update(status='REJECTED_OR_MISSING',reason=str(exc))
                checks.append(check)
        rows.append(dict(trajectory=name,checks=checks,full_clock_verified=False,
                         limitation='Aliases are candidate physical-system labels. Only successful exact-time geometry/topology anchors establish correspondence; no extrapolation or interpolation.'))
        print(name,sum(c['status']=='VERIFIED_ANCHOR' for c in checks),flush=True)
    anomalies=[];pattern=re.compile(r'protein_frame(\d+)_(\d+)ps\.pkl')
    inventory=Path('results/v5/fastfolding_events/clock_inventory_v1.json')
    for alias in json.loads(inventory.read_text())['aliases']:
        samples=[];scanned=0
        with os.scandir(base/alias['alias']) as it:
            for e in it:
                scanned+=1;m=pattern.fullmatch(e.name)
                if m and int(m[2])!=200+200*(int(m[1])-10000):
                    index,stamp=int(m[1]),int(m[2]);expected=200+200*(index-10000)
                    normal=base/alias['alias']/f'protein_frame{index}_{expected}ps.pkl'
                    samples.append(dict(filename=e.name,export_index=index,time_ps=stamp,
                                        expected_by_prior_mapping_ps=expected,normal_timestamp_sibling_exists=normal.exists()))
                if len(samples)>=5:break
        anomalies.append(dict(alias=alias['alias'],scanned_until_sample=scanned,samples=samples,
                              sampling_rule='First five off-grid filenames in filesystem iteration order; diagnostic, not statistical sample'))
    result=dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                inputs={str(p):digest(p) for p in (sourcepath,inventory,Path(__file__))},
                trajectories=rows,anomaly_samples=anomalies,wall_seconds=time.perf_counter()-start,
                full_clock_verified=False,training_cost=0,gpu_hours=0,downloaded_bytes=0)
    Path('results/v5/fastfolding_events/clock_anchors_v1.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
