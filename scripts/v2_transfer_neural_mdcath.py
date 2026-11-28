"""Preregister the two published mdCATH development protocols for ATLAS neural transfer."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import tomllib

from Bio.SeqUtils import seq1
import h5py
import numpy as np

from prism import data
from scripts import v2_train_atlas_neural_memory as trainer
from scripts.v2_mdcath_t07_unseen_expansion import coverage as source_admin, registered_groups
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_replay_t03_taskspec import digest,json_file

BASE=Path("results/benchmark")
DEST=BASE/"mdcath_neural_physical_transfer_v1"
MODEL=BASE/"atlas_neural_memory_v1"
PROTOCOL=BASE/"replay_v1.config.json"
OLD=BASE/"replay_v1.json"
LONG=BASE/"memory_mdcath_t11_development_v1.json"
ATLAS_PROTO=BASE/"atlas_multitask_protocol_v1.config.json"
SEEDS=(20261128,20261129,20261130)
TRAIN=tuple(trainer.TRAIN_SEEDS)
ARMS=tuple(trainer.ARMS)
ORIGINS=tuple(range(16,241,27))


def hold_three(x):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all() or np.any(x<=0):
        raise ValueError("expected exactly three real positive scalar frames")
    return np.repeat(x,10,axis=1)[:,:21]


def innovations(keys,seed):
    coarse,fine=[],[]
    # Reflect the first axis of an isotropic ten-dimensional normal onto the normalized all-ones vector.
    u=np.eye(10)[0]-np.ones(10)/np.sqrt(10.)
    for k in keys:
        key=int.from_bytes(sha256(json.dumps(list(k),separators=(",",":")).encode()).digest()[:4],"little")
        z=np.random.default_rng([seed,key]).normal(size=(32,10,1))
        b=np.random.default_rng([seed,key,8243]).normal(size=(32,10,9))
        x=np.concatenate([z,b],axis=-1)
        coarse.append(z)
        fine.append((x-2*(x@u)[...,None]*u/(u@u)).reshape(32,100,1))
    return np.stack(coarse),np.stack(fine)


def overlaps(atlas, groups):
    local=tomllib.loads(Path("configs/local.toml").read_text())
    a={}
    for c in atlas:
        path=Path(local["paths"]["atlas"])/c["pdb"]
        s="".join(seq1(r.name) for r in data.atlas_topology(path).residues)
        if sha256(s.encode()).hexdigest()!=c["seq_hash"] or digest(path)!=c["pdb_sha256"]:
            raise ValueError("ATLAS fitting source sequence changed")
        a[c["system"]]=s
    m={}
    systems={r["system"]:r for rows in groups.values() for r in rows}
    for sys,row in systems.items():
        with h5py.File(row["path"],"r") as f:
            s=data.md_sequence(data.md_group(f))
        if sha256(s.encode()).hexdigest()!=row["seq_hash"]:
            raise ValueError("changed mdCATH static sequence")
        m[sys]=s
    with TemporaryDirectory(prefix="prism-mdcath-neural-sequences-") as tmp:
        p=Path(tmp)
        for name,seqs in (("atlas",a),("md",m)):
            (p/f"{name}.fa").write_text("".join(f">{k}\n{v}\n" for k,v in seqs.items()))
        cmd=[local["groups"]["mmseqs"],"easy-search","atlas.fa","md.fa","hits.tsv","scratch","--cov-mode","0",
             "-c","0.75","--min-seq-id","0.3","-s","7","--max-seqs",str(len(m)),"--threads","1",
             "--format-output","query,target,pident,qcov,tcov,evalue"]
        subprocess.run(cmd,cwd=p,stdout=subprocess.DEVNULL,check=True)
        hits=[x.split("\t") for x in (p/"hits.tsv").read_text().splitlines()]
    result={}
    for role,rows in groups.items():
        cohort={r["system"] for r in rows}
        shared={r["cluster"] for r in rows}&{c["cluster"] for c in atlas}
        exact=[(i,j) for i,seq in a.items() for j in sorted(cohort) if m[j] in seq or seq in m[j] or i[:4].lower()==j[:4].lower()]
        alignments=[x for x in hits if x[1] in cohort]
        result[role]=dict(clusters=sorted(shared),pdb_or_exact_substring=exact,mmseqs=alignments)
        if role.endswith("validation") and (shared or exact or alignments):
            raise ValueError(f"unseen-source identity requires a new prespecified overlap stratum: {role} {result[role]}")
    return dict(criteria="30% identity / 75% bilateral coverage, exact substring/PDB and frozen canonical clusters",
                command=cmd,by_role=result)


def register():
    all_protocols=json_file(PROTOCOL)["protocols"]
    names={"T01":"mdcath-t01-p4","T11":"mdcath-t11-p3"}
    roles={}
    canonical={(x["dataset"],x["system"]):x for x in json_file(Path("data/splits/global_canonical.json"))["systems"]}
    confirmation=source_admin._reference_file("data/splits/relational_confirmation.json")
    sealed=set(registered_groups(json.loads(confirmation)))
    if len(sealed)!=120: raise ValueError("unexpected sealed inventory")
    origins=list(ORIGINS)
    slim={}
    for family,name in names.items():
        p=all_protocols[name]
        slim[family]={k:v for k,v in p.items() if k not in ("tracks","sources","raw_path")}
        if (p["stride_ns"],p["observed_history_ns"],p["prediction_ns"],p["window_grid"]["source_frames"])!=(1,16,10,251):
            raise ValueError("original grid changed")
        for role,status in (("train","training"),("validation","development")):
            track=p["tracks"][role]
            if track["status"]!=status: raise ValueError("unsupported track")
            for r in track["replicas"]:
                ref=canonical["mdCATH",r["system"]]
                if (r["cluster"] in sealed or r["cluster"]!=ref["cluster"] or ref["split"]!=role
                        or r["seq_hash"]!=ref["seq_hash"] or r["temperature_k"]!=320):
                    raise ValueError("source not admitted")
            roles[family+"_"+role]=track["replicas"]
    neural=json_file(MODEL/"config.json")
    overlap=overlaps(neural["training"],roles)
    scale=json_file(ATLAS_PROTO)["t11_protocol"]["event"]["training_scale_nm"]
    return dict(schema="prism-mdcath-ATLAS-neural-transfer-v1",commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),roles=roles,protocols=slim,origins=origins,
        parent_sha256={str(p):digest(p) for p in (PROTOCOL,OLD,LONG,MODEL/"config.json",ATLAS_PROTO,Path(__file__),
            Path("prism/v2/neural_memory.py"),Path(trainer.__file__),Path("data/splits/global_canonical.json"))},
        sealed_registry_sha256=sha256(confirmation).hexdigest(),overlap=overlap,
        role="320 K canonical validation proteins only, compared to ATLAS 300 K fitting; no mdCATH temperature-isolation comparison",
        normalizations=neural["normalizations"],atlas_rg_scale_per_nca_cuberoot=scale,models=list(ARMS)+["frozen_linear"],
        train_seeds=list(TRAIN),innovation_seeds=list(SEEDS),draws=32,primary="four_multi",
        clocks="10 native future observations at +1..+10 ns; 3 real 1 ns frames at -2,-1,0, "
            "forward-hold on 0.1ns grid, 100 internal forecast steps, read 10,20,...,100",
        physical="T01 native quantile C-alpha distance, transfer uses T04 residue-centroid log distance, physical scale=1 nm. "
            "T11 native and transferred all-atom mass-weighted Rg; transfer uses *ATLAS* threshold-scale times target n_ca**(1/3) and original "
            "ATLAS log normalizer; evaluation uses independent mdCATH training threshold and two consecutive original 1 ns measurements",
        control_plan="All archived validation-only target-history/persistence and previous T11 long EMA scores. "
            "On both native mdCATH training and independently resampled ATLAS R1, fit paired raw-nm VAR/EMA(half-life 2ns) "
            "from the same starts: 3 actual frames / 2 ns vs 17 actual frames / 16 ns. Common innovation stream for new controls. "
            "Comparison of short vs long treatment is a separate information-budget contrast.",
        bootstrap="5000 paired cluster bootstrap draws, seed 20261202; empirical CRPS nm or original 9-lead onset Brier; "
            "within each task equal member origins in a cluster, then equal clusters; no pooling across task metrics",
        innovation="ten-dimensional Householder reflection per scored interval: sum of fine innovations / sqrt(10) is the common coarse innovation; salt 8243",
        r1_atlas=[{k:v for k,v in r.items() if k!="queries"} for r in neural["training"]])


if __name__=="__main__":
    _write(DEST/"config.json",register())
