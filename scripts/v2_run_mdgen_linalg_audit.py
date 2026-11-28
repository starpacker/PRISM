"""Isolate the observed full-chain native eigensolver failure without changing any scored model."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from scripts import v2_run_mdgen_native as native
from scripts.smoke_bioemu2 import checksum, deny_network
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_run_mdgen_external_expansion import OUT


def main():
    config = json.loads((OUT/"config.json").read_bytes())
    system = "6oz1_A"
    length = config["systems"][system]["residues"]
    receipts = [(p,json.loads(p.read_bytes())) for p in OUT.glob("failure_*.json")]
    actual = [(p,r) for p,r in receipts if r["system"]==system]
    if len(actual)!=1:
        raise ValueError("expected one actual failed native call for the long chain")
    path, record = actual[0]
    if not all(key in record["traceback"] for key in ("rot_to_quat", "torch.linalg.eigh(k)",
                "CUSOLVER_STATUS_INTERNAL_ERROR", "cusolverDnXsyevBatched")):
        raise ValueError("cannot attribute this failure to the frozen native eigensolver operation")
    fingerprint = checksum(native.SOURCE / "mdgen/rigid_utils.py")
    if fingerprint != json.loads((native.DEFAULT_DIR/"config.json").read_bytes())["deployment_files"]["mdgen/rigid_utils.py"]:
        raise ValueError("native rotation implementation changed")
    os.environ["CUDA_VISIBLE_DEVICES"]="0"
    sys.addaudithook(deny_network)
    sys.path.insert(0,str(native.SOURCE))
    import torch
    from mdgen.rigid_utils import rot_to_quat

    checks=[]
    def probe(device, shape, residues=None):
        start=time.perf_counter()
        if device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        matrices=torch.eye(3,dtype=torch.float32,device=device).expand(*shape,3,3).contiguous()
        # Identity rotations have a unique largest eigenspace.
        item=dict(device=device,residues=residues,batch_rotations=int(np.prod(shape)),batch_shape=list(shape),torch=str(torch.__version__))
        try:
            output=rot_to_quat(matrices)
            if device=="cuda":
                torch.cuda.synchronize()
            values=output.cpu().numpy()
            if not np.allclose(np.abs(values[...,0]),1) or not np.allclose(values[...,1:],0):
                raise ValueError("native identity quaternion does not reconstruct its known rotation")
            item.update(status="passed",max_abs_unit_error=float(np.max(np.abs(np.abs(values[...,0])-1))))
        except RuntimeError as e:
            if "CUSOLVER_STATUS_INTERNAL_ERROR" not in str(e) or "cusolverDnXsyevBatched" not in str(e):
                raise
            item.update(status="same_native_solver_error",message=str(e))
        if device=="cuda":
            item["peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
        checks.append(dict(item,elapsed_seconds=time.perf_counter()-start))
        return item["status"]=="passed"
    with torch.no_grad():
        for device,n in [("cuda",135),("cuda",256),("cuda",262),("cuda",263),("cuda",length),("cpu",length)]:
            probe(device,(1,250,n),n)
        low=max(c["batch_rotations"] for c in checks if c["device"]=="cuda" and c["status"]=="passed")
        high=min(c["batch_rotations"] for c in checks if c["device"]=="cuda" and c["status"]=="same_native_solver_error")
        if not low < high or not probe("cuda",(low,)) or probe("cuda",(high,)):
            raise ValueError("flattened batch is not a monotone bracket for this observed solver failure")
        while high-low>1:
            guess=(low+high)//2
            if probe("cuda",(guess,)):
                low=guess
            else:
                high=guess
    if not any(c["device"]=="cuda" and c["residues"]==length and c["status"]=="same_native_solver_error" for c in checks):
        raise ValueError("synthetic input of the same shape did not reproduce the actual failure")
    if not all(any(c["device"]==d and c["residues"]==n and c["status"]=="passed" for c in checks)
               for d,n in (("cuda",135),("cpu",length))):
        raise ValueError("missing geometry-independent positive controls")
    report=OUT/"native_linalg_shape_audit.json"
    _write(report,dict(config_sha256=checksum(OUT/"config.json"),native_failure=path.name,native_failure_sha256=checksum(path),
          native_module_sha256=fingerprint,code_sha256=checksum(Path(__file__)),gpu=torch.cuda.get_device_name(),device=0,
          operating_input="identity rotation matrix stack, native rot_to_quat implementation, no checkpoint evaluation",
          shape_diagnostic=checks, largest_passing_near_boundary=low, first_failing_near_boundary=high, interpretation="The same native CUDA batched eigensolver error reproduces on valid "
               "identity rotations of the registered full shape. The CPU control is a local operator diagnostic only."))
    _write(OUT/f"unsupported_{system}.json",dict(config_sha256=checksum(OUT/"config.json"),system=system,shape=[250,length,14,3],
           cause="native_cuda_batched_eigensolver_internal_error",job=record["job"],failure_file=path.name,
           diagnostic_sha256=checksum(report)))


if __name__=="__main__":
    main()
