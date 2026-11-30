"""Verify the reporting-only history cost migration against the archived fit-time source."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import types
import numpy as np

from prism.v2.conditional_history import ConditionalHistoryPolicy
from prism.v2.runtime_matched_history import RuntimeMatchedHistoryPolicy
from scripts import v2_benchmark_atlas_joint_retention as base
from scripts import v2_benchmark_atlas_multitask as joint
from scripts import v2_benchmark_atlas_second_add as second
from scripts import v2_benchmark_task_coverage as coverage
from scripts import v2_train_conditional_history as hist
from scripts import v2_train_runtime_matched_history as runtime


def old_module(directory,name):
    cfg=base.read(directory/"config.json")
    script=f"prism/v2/{name}.py"
    source=subprocess.check_output(["git","show",f"{cfg['code_commit']}:{script}"])
    original=sha256(source).hexdigest()
    if original!=cfg["parents"][script]:
        raise ValueError("registered cost-field source hash differs")
    module=types.ModuleType("_frozen_history_"+name)
    sys.modules[module.__name__]=module
    exec(compile(source,script,"exec"),module.__dict__)
    return module,dict(commit=cfg["code_commit"],original=original,current=coverage._digest(coverage.ROOT/script))


def main():
    old1,v1=old_module(hist.OUT,"conditional_history")
    old2,v2=old_module(runtime.OUT,"runtime_matched_history")
    modes=[]
    for root,original,now in ((hist.OUT,old1.ConditionalHistoryPolicy,ConditionalHistoryPolicy),
                              (runtime.OUT,old2.RuntimeMatchedHistoryPolicy,RuntimeMatchedHistoryPolicy)):
        state=base.read(root/"fit.json")["policy"]
        modes.append((root.name,original.from_state(state),now.from_state(state)))
    cfg=base.read(hist.OUT/"config.json")
    sources=sorted(hist.source_args(False,cfg),key=lambda s:(s[1]["track"],s[1]["system"]))
    source=next(s for s in sources if s[1]["track"]=="validation_protein" and any(w["tasks"] for w in s[-1]["risk"]))
    root,c,_,protocol,reg=source
    w=next(w for w in reg["risk"] if w["tasks"])
    archived=second.read_gzip(hist.OUT/"development_jobs"/(c["track"]+"_"+c["system"]+".json.gz"))
    shared,rep,obs,stride=joint.rebuild_prefix(root,c,reg,w,protocol,archived["layout"])
    result=[]
    for q in shared.projected.queries:
        if q.task.id not in w["tasks"].values():
            continue
        a,b=hist.static_maps(q,shared.projected.reference,obs)
        for name,old,new in modes:
            for group in ((),a,b):
                for mode in ("learned","mapping_fixed","legacy"):
                    original=old.project(q.task,shared.projected.reference,obs,group,state_budget=base.CAP[q.family],mode=mode)
                    present=new.project(q.task,shared.projected.reference,obs,group,state_budget=base.CAP[q.family],mode=mode)
                    trace=present.trace[0]
                    if (original.mapping!=present.mapping or original.retained_frames!=present.retained_frames
                        or original.auxiliaries!=present.auxiliaries or original.trace[0]["chosen"]!=trace["chosen"]
                        or trace["persistent_scalars"]!=sum(present.retained_frames) or trace["encoded_history_scalars"]!=present.state_scalars
                        or not all(np.array_equal(u,v) for u,v in zip((original.target_history,*original.auxiliary_histories),
                                                   (present.target_history,*present.auxiliary_histories),strict=True))):
                        raise ValueError("cost-field migration changed a deployed physical state or route")
                    result.append(dict(family=q.family,mode=mode,protocol=name,auxiliaries=len(group),chosen=trace["chosen"],
                        retained=present.retained_frames,encoded=present.state_scalars,runtime=sum(present.retained_frames)))
    coverage._write(hist.OUT/"cost_field_audit.json",dict(nominal_sources=v1,runtime_sources=v2,
        source_record=c["system"],origin=w["origin"],assay_sha256=coverage._digest(Path(__file__)),results=result,failures=[]))
    print("Exact deployed state/route and both cost fields verified for",len(result),"comparisons")


if __name__=="__main__":
    main()
