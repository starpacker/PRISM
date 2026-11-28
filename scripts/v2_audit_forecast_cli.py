"""Exercise the public CLI on two registered novel ATLAS sites with file-open tracing."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib

import mdtraj as md
import numpy as np

from prism.v2.deployment import structure_from_pdb
from prism.v2.operators import compile_mapping
from prism.v2.taskspec import parse_task
from scripts.v2_forecast import _hash, read_observed_xtc

DEST = Path("results/benchmark/forecast_cli_novel_atlas_v1")
COHORT = Path("results/benchmark/deployed_prism_atlas_v1")
POLICY = Path("results/benchmark/atlas_open_progressive_v1/fit.json")
MODEL = Path("results/benchmark/atlas_relational_dynamics_v1/seed_20261231.json")


def save(path, doc):
    with path.open("x") as stream:
        json.dump(doc, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def source_root():
    return Path(tomllib.loads(Path("configs/local.toml").read_text())["paths"]["atlas"])


def register():
    cfg = json.loads((COHORT/"config.json").read_bytes())
    with gzip.open(COHORT/"queries.json.gz","rt") as stream:
        queries = json.load(stream)
    if queries["config_sha256"] != _hash(COHORT/"config.json"):
        raise ValueError("changed pre-registered sources")
    case, = (c for c in cfg["systems"] if c["track"]=="extra_unseen_region")
    rows = sorted((r for r in queries["rows"] if r["system"]==case["system"]), key=lambda r: (r["origin"],r["query"]))
    first = rows[0]["origin"]
    sites = [r for r in rows if r["origin"]==first]
    if len(sites)!=2:
        raise ValueError("expected two pre-registered sites at the first eligible origin")
    pdb = source_root()/case["pdb"]
    if _hash(pdb)!=case["pdb_sha256"]:
        raise ValueError("static PDB changed")
    structure = structure_from_pdb(pdb)
    top = md.load_pdb(str(pdb)).top
    bound = {}
    for i,row in enumerate(sites, start=1):
        raw = dict(queries["programs"][row["task_sha256"]])
        atoms = {}
        for key in "abcd":
            old = raw["observable"][key]["select"]
            residue = top.residue(old["residues"][0])
            chain = residue.chain.chain_id or ""
            atom, = [a.index for a in residue.atoms if a.name==old["names"][0]]
            atoms[key] = int(atom)
            assert structure.residue_index[atom]==residue.resSeq
        for mode in ("name","position"):
            target = dict(op="torsion")
            for key,atom in atoms.items():
                residue = top.atom(atom).residue
                sel = dict(chains=[residue.chain.chain_id or ""], names=[top.atom(atom).name])
                if mode=="name":
                    sel["residues"]=[int(residue.resSeq)]
                else:
                    sel["positions"]=[list(residue.chain.residues).index(residue)]
                target[key]=dict(op="center",select=sel)
            doc = dict(raw, id=f"phi_{i}_{mode}",observable=target)
            task_path = DEST/f"site_{i}_{mode}.json"
            save(task_path,doc)
            bound[task_path.name]=dict(atoms=list(atoms.values()),task_sha256=parse_task(doc).hash)
    save(DEST/"config.json",dict(case=case,origin=first,frames=21,dt_ns=.1,steps=50,draws=32,seed=20270111,
         budget=6, bound=bound, model_sha256=_hash(MODEL), policy_sha256=_hash(POLICY),
         cohort_sha256=_hash(COHORT/"config.json"), code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         scope="First pre-registered novel protein/origin, both static target sites and equivalent DSL addresses. CLI interface audit.",
         isolation="Read only 21 allowed native frames to build the XTC clip. Child inference processes may open only the static PDB under the source root. Score future angles only after forecasts are committed."))


def fingerprint(value):
    return sha256(np.asarray(value,dtype="<f8").tobytes()).hexdigest()


def read_native_window(path, origin, count, dt_ns):
    with md.open(str(path)) as reader:
        reader.seek(0)
        _, stamp, _, _ = reader.read(n_frames=2)
        ratio = dt_ns / (float(stamp[1] - stamp[0])/1000.)
        stride = round(ratio)
        if stride < 1 or not np.isclose(stride, ratio):
            raise ValueError("native and registered physical clocks do not align")
        reader.seek(int(origin * stride))
        xyz, ps, _, _ = reader.read(n_frames=count, stride=stride)
    if len(ps)!=count or not np.allclose(ps/1000., dt_ns*(origin+np.arange(count)), rtol=0., atol=1e-6):
        raise ValueError("requested registered sample times differ from the native source")
    return xyz, ps


def forecast():
    cfg=json.loads((DEST/"config.json").read_bytes())
    case=cfg["case"]
    root=source_root()
    pdb, xtc=root/case["pdb"],root/case["xtc"]
    if any(_hash(p)!=h for p,h in ((pdb,case["pdb_sha256"]),(MODEL,cfg["model_sha256"]),(POLICY,cfg["policy_sha256"]))):
        raise ValueError("frozen inference inputs changed")
    st=xtc.stat()
    if dict(size=st.st_size,mtime_ns=st.st_mtime_ns)!=case["xtc_stat"]:
        raise ValueError("changed source trajectory")
    prefix=DEST/"observed.xtc"
    if prefix.exists():
        raise FileExistsError(prefix)
    xyz,ps=read_native_window(xtc,cfg["origin"]-cfg["frames"]+1,cfg["frames"],cfg["dt_ns"])
    top=md.load_pdb(str(pdb)).top
    md.Trajectory(xyz,top,time=ps).save_xtc(str(prefix))
    ref=structure_from_pdb(pdb)
    obs,_=read_observed_xtc(ref,prefix,cfg["frames"])
    records={}
    for filename, binding in cfg["bound"].items():
        task_path=DEST/filename
        out=task_path.with_suffix(".npz")
        args=[sys.executable,"-m","scripts.v2_forecast","--pdb",str(pdb),"--prefix",str(prefix),
              "--task",str(task_path),"--model",str(MODEL),"--policy",str(POLICY),
              "--state-budget",str(cfg["budget"]),"--draws",str(cfg["draws"]),"--seed",str(cfg["seed"]),"--out",str(out)]
        with TemporaryDirectory() as scratch:
            trace=Path(scratch)/"opens"
            subprocess.run(["strace","-f","-qq","-e","trace=open,openat","-o",str(trace),*args],check=True)
            names=[name for line in trace.read_text().splitlines() for name in re.findall(r'"([^"]+)"',line)]
        raw_opens=sorted({name for name in names if name.startswith(str(root)+"/")})
        if raw_opens!=[str(pdb)] or str(prefix) not in names:
            raise ValueError(f"unexpected input files in isolated prediction open trace: {raw_opens}")
        with np.load(out,allow_pickle=False) as artifact:
            meta=json.loads(artifact["metadata_json"].item())
            mapping=compile_mapping(meta["mapping"])
            operands=meta["variables"][0]["operand_indices"]
            if mapping.hash!=meta["mapping_sha256"] or [g[0] for g in operands]!=binding["atoms"] or any(len(g)!=1 for g in operands):
                raise ValueError("deployed mapping differs from the static task binding")
            angle=md.compute_dihedrals(md.Trajectory(obs.xyz_nm,top),[binding["atoms"]],periodic=False)[:,0]
            error=np.max(np.abs((angle-mapping.project(obs)[:,0]+np.pi)%(2*np.pi)-np.pi))
            if error>2e-5:
                raise ValueError("deployed angular prefix differs from independent MDTraj dihedrals")
            records[filename]=dict(file_sha256=_hash(out),path_sha256=fingerprint(artifact["paths"]),
                    captured_opens=len(names),raw_source_paths=raw_opens,raw_trajectory_opens=0,
                    atom_indices=binding["atoms"],static_bindings_match=True,mdtraj_prefix_max_rad=float(error),
                    retained_frames=[v["retained_frames"] for v in meta["variables"]],actions=meta["trace"],
                    preparation_s=meta["preparation_seconds"],generation_s=meta["generate_seconds"])
    for i in (1,2):
        if records[f"site_{i}_name.json"]["path_sha256"]!=records[f"site_{i}_position.json"]["path_sha256"]:
            raise ValueError("same-site DSL alias changed generated paths")
    save(DEST/"forecasts.json",dict(rows=records,config_sha256=_hash(DEST/"config.json"),prefix_sha256=_hash(prefix),
          clip_bytes=prefix.stat().st_size,clip_vs_native_max_nm=float(np.max(np.abs(obs.xyz_nm-xyz))),
          actual_paths=len(records)*cfg["draws"],same_site_alias_hashes_exact=True))


def score():
    from scripts.v2_benchmark_task_coverage import circular_energy

    cfg=json.loads((DEST/"config.json").read_bytes())
    manifest=json.loads((DEST/"forecasts.json").read_bytes())
    if manifest["config_sha256"]!=_hash(DEST/"config.json"):
        raise ValueError("forecast registration changed")
    case=cfg["case"]
    pdb,xtc=(source_root()/case[n] for n in ("pdb","xtc"))
    xyz,ps=read_native_window(xtc,cfg["origin"],cfg["steps"]+1,cfg["dt_ns"])
    traj=md.Trajectory(xyz,md.load_pdb(str(pdb)).top,time=ps)
    results={}
    for name, row in manifest["rows"].items():
        out=(DEST/name).with_suffix(".npz")
        if _hash(out)!=row["file_sha256"]:
            raise ValueError("sealed forecast changed")
        angle=md.compute_dihedrals(traj,[row["atom_indices"]],periodic=False)[:,0].astype(float)
        with np.load(out,allow_pickle=False) as f:
            p=f["paths"][...,0]
            if not np.allclose(ps[1:]/1000,f["time_ns"],rtol=0,atol=1e-6):
                raise ValueError("mismatched forecast and native future clock")
        # Empirical energy score in the physical unit-circle embedding.
        embed=lambda x:np.stack((np.cos(x),np.sin(x)),axis=-1)
        y=embed(angle[1:])
        def energy(paths):
            z=embed(paths)
            return float(np.linalg.norm(z-y,axis=-1).mean()-.5*np.linalg.norm(z[:,None]-z[None,:],axis=-1).mean())
        measured=energy(p)
        if abs(measured-circular_energy(p,angle[1:]))>1e-12:
            raise ValueError("independent energy score differs from the registered metric")
        results[name]=dict(angular_energy=measured,persistence=energy(np.full_like(p,angle[0])))
    save(DEST/"score.json",dict(forecast_sha256=_hash(DEST/"forecasts.json"),scores=results,
          unique_proteins=1,unique_origins=1,unique_sites=2, interpretation="interface replay; individual sites only"))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["register","forecast","score"])
    stage=parser.parse_args().stage
    DEST.mkdir(parents=True,exist_ok=True)
    {"register":register,"forecast":forecast,"score":score}[stage]()


if __name__=="__main__":
    main()
