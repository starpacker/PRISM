"""Inventory local time-stamped exports and test source links, without extrapolation."""
import json
import os
from pathlib import Path
import re
import subprocess
import time

from prism.v2.fastfolding_clock_link import read_linked_frame
from scripts.v5_fastfolding_event_inventory import digest


def main():
    start,cpu=time.perf_counter(),time.process_time()
    base=Path('/liuyutian/folddata/preprocessed/preprocessedfold')
    provenance=Path('results/v5/fastfolding_audit_v1.json')
    sources=json.loads(provenance.read_text())
    pattern=re.compile(r'protein_frame(\d+)_(\d+)ps\.pkl')
    aliases=[]
    for directory in sorted(p for p in base.iterdir() if p.is_dir()):
        records=[];unparsed=0
        with os.scandir(directory) as it:
            for entry in it:
                m=pattern.fullmatch(entry.name)
                if m: records.append((int(m[1]),int(m[2]),entry.name))
                else: unparsed+=1
        records.sort()
        aliases.append(dict(alias=directory.name,count=len(records),unparsed=unparsed,
                            observed_raw_index_range=[records[0][0]-10000,records[-1][0]-10000] if records else None,
                            nominal_grid_violations=sum(t != 200+200*(i-10000) for i,t,_ in records),
                            records=records))
    rows=[]
    for name,old in sorted(sources.items()):
        source=Path(old['source']);ref=source/(name+'_ref.pdb');reference=ref.read_bytes()
        links=[];rejected=[]
        for alias in aliases:
            if alias['nominal_grid_violations']: continue
            usable=[r for r in alias['records'] if 0<=r[0]-10000<old['n_frames']]
            if not usable: continue
            picks=sorted(set([0,len(usable)//4,len(usable)//2,3*len(usable)//4,len(usable)-1]))
            checks=[]
            try:
                for j in picks:
                    index,time_ps,filename=usable[j];raw_index=index-10000
                    raw=source/'complex'/f'{name}_frame{raw_index}.pdb'
                    sidecar=base/alias['alias']/filename
                    rawbytes=raw.read_bytes();sidebytes=sidecar.read_bytes()
                    _,error=read_linked_frame(rawbytes,reference,sidebytes,filename,
                        raw_index=raw_index,index_offset=10000,step_ps=200,first_time_ps=200,tolerance_angstrom=.005)
                    checks.append(dict(raw_index=raw_index,time_ps=time_ps,raw_sha256=digest(raw),
                                       sidecar=str(sidecar),sidecar_sha256=digest(sidecar),pair_distance_error_angstrom=error))
            except (ValueError,OSError,KeyError,IndexError,TypeError) as exc:
                rejected.append(dict(alias=alias['alias'],reason=str(exc),passed_before_failure=len(checks)))
                continue
            links.append(dict(alias=alias['alias'],checks=checks,
                              available_timestamp_count=len(usable),
                              status='SAMPLED_SOURCE_TIME_LINK_ONLY',
                              full_source_clock_verified=False))
        rows.append(dict(trajectory=name,reference_sha256=digest(ref),matched_aliases=links,rejected_aliases=rejected,
                         physical_clock_status='PARTIAL_TIMESTAMP_LINK_FULL_CLOCK_UNVERIFIED' if links else 'NO_VERIFIED_LOCAL_TIMESTAMP_LINK',
                         verified_full_duration_ps=None,
                         limitation='Only sampled raw geometry/topology correspondence is established; do not extend timing across unverified source intervals or infer dwell times from counts.'))
        print(name,[r['alias'] for r in links],flush=True)
    for a in aliases:
        a.pop('records')
    result=dict(stage='CLOCK_PROVENANCE_AUDIT',code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                inputs={str(p):digest(p) for p in (provenance,Path(__file__))},
                tested_mapping=dict(index_offset=10000,first_time_ps=200,step_ps=200),
                mapping_origin='Previously registered local clock-link protocol; each alias filename tested, not inferred from frame counts',
                aliases=aliases,trajectories=rows,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                gpu_hours=0,downloaded_bytes=0,training_cost=0)
    Path('results/v5/fastfolding_events/clock_inventory_v1.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
