"""Fixed-index adjacent-frame motion diagnostics; alignment is analysis only."""
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from prism.v2.fastfolding_events import geometry_observables
from scripts.v5_fastfolding_event_inventory import digest


def main():
    start=time.perf_counter();manifest=Path('results/v5/fastfolding_audit_v1.json');rows=[]
    for name,old in sorted(json.loads(manifest.read_text()).items()):
        path=Path('data/derived/fastfolding_ca')/(name+'.npy');x=np.load(path,mmap_mode='r');samples=[]
        for i in np.unique(np.linspace(1,len(x)-1,100,dtype=int)):
            a,b=np.asarray(x[i-1],float),np.asarray(x[i],float)
            if not np.isfinite([a,b]).all():continue
            com_a,com_b=a.mean(0),b.mean(0)
            samples.append(dict(index=int(i),raw_rms_displacement_nm=float(np.sqrt(np.mean(np.sum((b-a)**2,axis=-1)))),
                                com_displacement_nm=float(np.linalg.norm(com_b-com_a)),
                                centered_rms_displacement_nm=float(np.sqrt(np.mean(np.sum(((b-com_b)-(a-com_a))**2,axis=-1)))),
                                aligned_rmsd_nm=float(geometry_observables(b[None],a)['rmsd_nm'][0])))
        rows.append(dict(trajectory=name,cache_sha256_from_manifest=old['npy_sha256'],samples=samples,
                         interpretation='Raw/centered/aligned differences quantify removable translation/rotation on these fixed samples. Residual motion alone does not establish discontinuity or a physical transition.'))
    result=dict(code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),inputs={str(p):digest(p) for p in (manifest,Path(__file__))},
                sampling='100 uniformly spaced adjacent-frame pairs per source; no outcome selection',trajectories=rows,
                transformations='Temporary centroid removal and proper-rotation alignment for diagnostics only; no cache/source modification',
                wall_seconds=time.perf_counter()-start,gpu_hours=0,downloaded_bytes=0,training_cost=0)
    Path('results/v5/fastfolding_events/rigid_motion_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Motion diagnostics:',len(rows),'trajectories;',result['wall_seconds'],'seconds')


if __name__=='__main__':main()
