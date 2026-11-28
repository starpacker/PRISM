"""Compare a chunked independent 4x4 eigensolver with vanilla MDGen before trying the long chain."""
import argparse
from collections import Counter
import contextlib
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
import types
from unittest.mock import patch

import numpy as np

from scripts import v2_run_mdgen_external_expansion as ext
from scripts import v2_run_mdgen_native as native
from scripts.smoke_bioemu2 import checksum, deny_network
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_run_mdgen_training_length import save_npz

OUT=Path("results/benchmark/mdgen_eigh_compat_atlas_v1")
LIMIT=8192


def freeze():
    parent=ext.read(ext.OUT/"config.json")
    rows=[j for j in parent["jobs"] if j["index"]==j["draw"]==0 and j["system"] in ("6ro6_A","6oz1_A")]
    if len(rows)!=2:
        raise ValueError("expected two registered native first draws")
    control=next(r for r in rows if r["system"]=="6ro6_A")
    _write(OUT/"config.json",dict(schema="prism-mdgen-local-eigh-chunks-v1",parent_sha256=checksum(ext.OUT/"config.json"),
        reference_prefix=control["path"],reference_sha256=checksum(Path(control["path"])),jobs=rows,
        code_sha256=checksum(Path(__file__)),code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        limit=LIMIT,device=0,model_frames=250,score_frames=list(range(1,13)),scope="A separately labeled local compatibility experiment",
        gate="Only attempt the complete 643-residue chain if unmodified native and chunked full 250-frame tensors on "
             "the signed 58-residue seed are elementwise identical and match the previously stored native full checksum.",
        implementation="Limit only float32 independent 4x4 torch.linalg.eigh calls inside upstream rot_to_quat. "
                       "Other operations, coordinates, precision, time steps, parameter values and chain length are identical."))


class Override:
    def __init__(self,original,**fields):
        self.original=original
        self.__dict__.update(fields)

    def __getattr__(self,name):
        return getattr(self.original,name)


@contextlib.contextmanager
def chunked(torch):
    from mdgen import rigid_utils
    original=rigid_utils.rot_to_quat
    counts=Counter()
    def eigh(k):
        if k.shape[-2:]!=(4,4) or k.dtype!=torch.float32:
            raise ValueError("unexpected matrix shape or precision in the quaternion eigensolver")
        flat=k.reshape(-1,4,4)
        counts[len(flat)] += 1
        if len(flat)<=LIMIT:
            return torch.linalg.eigh(k)
        pieces=[torch.linalg.eigh(s) for s in flat.split(LIMIT)]
        eigenvalues=torch.cat([p.eigenvalues for p in pieces]).reshape(*k.shape[:-2],4)
        eigenvectors=torch.cat([p.eigenvectors for p in pieces]).reshape_as(k)
        return eigenvalues,eigenvectors
    # Upstream rot_to_quat itself is unchanged. Only this function sees the local
    # torch.linalg.eigh override. torch and other modules retain their native bindings.
    scoped=Override(torch,linalg=Override(torch.linalg,eigh=eigh))
    fn=types.FunctionType(original.__code__,dict(original.__globals__,torch=scoped),original.__name__,
                          original.__defaults__,original.__closure__)
    with patch.object(rigid_utils,"rot_to_quat",fn):
        yield counts


def generate(torch,entry,model,anchor,sequence,seed,scratch):
    np.save(scratch/"anchor.npy",anchor,allow_pickle=False)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    tick=time.perf_counter()
    item=entry["get_batch"]("anchor",sequence,250)
    batch=entry["tensor_tree_map"](lambda x:x.cuda(),next(iter(torch.utils.data.DataLoader([item]))))
    result,_=entry["rollout"](model,batch)
    xyz=result[0].cpu().numpy()/np.float32(10)
    torch.cuda.synchronize()
    if xyz.shape!=(250,len(sequence),14,3) or xyz.dtype!=np.float32 or not np.isfinite(xyz).all():
        raise ValueError("invalid full-length coordinates")
    return xyz,dict(elapsed_seconds=time.perf_counter()-tick,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),full_coordinates_sha256=sha256(xyz.tobytes()).hexdigest())


def run(stage):
    cfg=ext.read(OUT/"config.json")
    source=ext.read(ext.OUT/"config.json")
    old=ext.read(native.DEFAULT_DIR/"config.json")
    if (cfg["parent_sha256"]!=checksum(ext.OUT/"config.json") or cfg["code_sha256"]!=checksum(Path(__file__))
            or cfg["reference_sha256"]!=checksum(Path(cfg["reference_prefix"]))
            or source["parents"][str(ext.PARENT/"anchors.npz")]!=checksum(ext.PARENT/"anchors.npz")
            or source["checkpoint"]!=checksum(native.WEIGHTS)
            or any(checksum(native.SOURCE/p)!=h for p,h in old["deployment_files"].items())):
        raise ValueError("changed source or local deployment")
    diagnostic=ext.read(ext.OUT/"native_linalg_shape_audit.json")
    if diagnostic["config_sha256"]!=cfg["parent_sha256"]:
        raise ValueError("the actual native shape failure has not been independently isolated")
    if stage=="long":
        control=ext.read(OUT/"control.json")
        if (not control["exact_full"] or not control["exact_prefix"] or
                control["max_abs_nm"]!=0 or control["config_sha256"]!=checksum(OUT/"config.json")):
            raise ValueError("short chain failed exact full path equivalence")
    os.environ.update(CUDA_VISIBLE_DEVICES="0",TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",WANDB_MODE="disabled")
    sys.addaudithook(deny_network)
    sys.path.insert(0,str(native.SOURCE))
    import torch

    system="6ro6_A" if stage=="control" else "6oz1_A"
    job=next(j for j in cfg["jobs"] if j["system"]==system)
    start=time.perf_counter()
    receipt=dict(config_sha256=checksum(OUT/"config.json"),diagnostic_sha256=checksum(ext.OUT/"native_linalg_shape_audit.json"),
                 job=job,device=0,implementation="chunked_eigh_only")
    counts={}
    try:
        with tempfile.TemporaryDirectory(prefix="prism-mdgen-eigh-") as work, torch.no_grad(), np.load(
                ext.PARENT/"anchors.npz",allow_pickle=False) as anchors:
            scratch=Path(work)
            a=anchors[system][job["index"]:job["index"]+1]
            seq=source["systems"][system]["sequence"]
            entry=native.native_functions(dict(old,num_frames=250),scratch)
            model=entry["NewMDGenWrapper"].load_from_checkpoint(str(native.WEIGHTS)).eval().to("cuda")
            if model.args.num_frames!=250 or not model.args.sim_condition:
                raise ValueError("incorrect model segment or observation protocol")
            torch.cuda.synchronize()
            receipt.update(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda_version=torch.version.cuda,
                           init_seconds=time.perf_counter()-start,available_cuda_bytes=torch.cuda.mem_get_info()[0])
            if stage=="control":
                vanilla,base=generate(torch,entry,model,a,seq,job["seed"],scratch)
            with chunked(torch) as counts:
                corrected,metrics=generate(torch,entry,model,a,seq,job["seed"],scratch)
            if not any(n>LIMIT for n in counts):
                raise ValueError("completed path did not exercise multiple solver chunks")
            receipt.update(corrected=metrics,chunk_invocations={str(n):v for n,v in counts.items()},
                           full_shape=list(corrected.shape),segment_time_ns=99.6)
            if stage=="control":
                with np.load(Path(cfg["reference_prefix"]),allow_pickle=False) as archived:
                    receipt.update(vanilla=base,exact_full=bool(np.array_equal(corrected,vanilla)),
                          max_abs_nm=float(np.abs(corrected-vanilla).max()),
                          exact_prefix=bool(np.array_equal(corrected[:13],archived["atom14_nm"])),
                          archived_full_sha256=archived["full_coordinates_sha256"].item())
                if (not receipt["exact_full"] or not receipt["exact_prefix"] or
                        base["full_coordinates_sha256"]!=receipt["archived_full_sha256"]):
                    raise ValueError("full or short elementwise comparison against native failed")
            else:
                prefix=OUT/f"{system}_{job['origin']:04d}_s{job['draw']}.npz"
                save_npz(prefix,atom14_nm=corrected[:13],time_ns=np.arange(13)*4/10,seed=job["seed"],
                         full_coordinates_sha256=metrics["full_coordinates_sha256"],config_sha256=receipt["config_sha256"])
                receipt.update(path=str(prefix),sha256=checksum(prefix),control_sha256=checksum(OUT/"control.json"))
            _write(OUT/f"{stage}.json",receipt)
    except Exception:
        receipt.update(error=traceback.format_exc(),total_elapsed_seconds=time.perf_counter()-start,
                       chunk_invocations={str(n):v for n,v in counts.items()})
        if torch.cuda.is_initialized():
            receipt.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        _write(OUT/f"{stage}.failure.json",receipt)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","control","long"))
    args=p.parse_args()
    if args.action=="freeze":
        freeze()
    else:
        run(args.action)
