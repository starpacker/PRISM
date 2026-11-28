"""Verify component membership and trace open syscalls in a second static-only enrollment."""
from argparse import ArgumentParser
from collections import Counter,defaultdict,deque
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts import v2_benchmark_task_coverage as coverage


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--roster",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    original=json.loads(args.roster.read_bytes())
    catalogue=json.loads(Path("data/splits/global_canonical.json").read_bytes())["systems"]
    labels=defaultdict(list)
    for i,r in enumerate(catalogue):
        for category,value in (("cluster",r["cluster"]),("pdb",r["system"][:4].lower()),("seq",r["seq_hash"])):
            labels[(category,value)].append(i)
    index={(r["dataset"],r["system"]):i for i,r in enumerate(catalogue)}
    tested=set()
    for entry in original["cases"]:
        todo=deque([index["ATLAS",entry["system"]]])
        reached=set(todo)
        while todo:
            r=catalogue[todo.popleft()]
            for category,value in (("cluster",r["cluster"]),("pdb",r["system"][:4].lower()),("seq",r["seq_hash"])):
                for j in labels[(category,value)]:
                    if j not in reached:
                        reached.add(j)
                        todo.append(j)
        members=sorted([catalogue[i]["dataset"],catalogue[i]["system"]] for i in reached)
        if tested & reached or members!=entry["members"] or any(catalogue[i]["split"]!="test" for i in reached):
            raise ValueError("independent graph walk found a split, source or membership discrepancy")
        tested.update(reached)
    with TemporaryDirectory() as temp:
        folder=Path(temp)
        cmd=["strace","-f","-qq","-s","1024","-e","trace=open,openat,openat2","-o",str(folder/"calls"),
             sys.executable,"-m","scripts.v2_freeze_atlas_confirmation","--out",str(folder/"roster.json")]
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
        second=json.loads((folder/"roster.json").read_bytes())
        if {k:v for k,v in original.items() if k!="commit"}!={k:v for k,v in second.items() if k!="commit"}:
            raise ValueError("second static-only enrollment differs")
        log=(folder/"calls").read_bytes()
        paths=[p.decode(errors="replace") for p in re.findall(rb'"([^"]+)"',log)]
        dynamic=[p for p in paths if Path(p).suffix.lower() in (".xtc",".trr",".dcd",".h5",".hdf5",".nc")]
        if dynamic:
            raise ValueError(f"unexpected dynamic-file open intent: {dynamic[:3]}")
        system_trace=dict(command=cmd[:5], counted_open_syscall_lines=len(log.splitlines()),
                          trajectory_or_hdf5_open_attempts=len(dynamic),
                          static_pdb_paths=len({p for p in paths if p.lower().endswith(".pdb")}),
                          trace_sha256=sha256(log).hexdigest(), reproduced_all_fields_except_run_commit=True)
    cases=original["cases"]
    lengths=Counter("below_training" if c["n_residues"]<60 else "within_training" if c["n_residues"]<=149
                    else "above_training" for c in cases)
    summary=dict(registry_sha256=coverage._digest(args.roster),audit_code_sha256=coverage._digest(Path(__file__)),
                 independent_components=len(cases),component_members=len(tested),overlapping_components=0,
                 retained_reference_files=sum(s["stat"] is not None for c in cases for s in c["native_sources"]),
                 length_subgroups=dict(lengths), training_length_range=[60,149],case_length_range=[
                     min(c["n_residues"] for c in cases),max(c["n_residues"] for c in cases)],
                 static_local_tasks=sum(len(c["local_tasks"]) for c in cases),
                 static_chi1_tasks=sum(len(c["sidechain_tasks"]) for c in cases),
                 static_failures=sum(bool(c["static_failures"]) for c in cases),
                 outside_published_mdgen_train_val=sum(not c["mdgen_component_training_or_validation"] for c in cases),
                 opening_audit=system_trace, failures=[])
    coverage._write(args.out,summary)
    print(args.out,summary["independent_components"],system_trace,flush=True)


if __name__=="__main__":
    main()
