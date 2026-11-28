"""Pre-register, generate and score a two-protein single-frame mdCATH T01 comparison."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

DEST=Path("results/benchmark/mdcath_bioemu2_single_frame_v1")
PARENT=Path("results/benchmark/mdcath_neural_physical_transfer_v1/config.json")
REL=Path("results/benchmark/atlas_relational_dynamics_v1")
ASSETS=Path("/liuyutian/protein_jepa_frame/artifacts/ipa_gle_clean")
SOURCE=ASSETS/"bioemu2_upstream_6d1ca744_v1"
MODEL=Path("/octopus-runtime/cache/huggingface/hub/models--microsoft--bioemu2/snapshots/dd4b0c1b69984b68edcb6200a544213be4d75242/checkpoints/bioemu2-preview/checkpoint.ckpt")
WEIGHT="3b4ba9236b7b458f47b40b694847b6bb4110c744becd6d2c53de7b1d04c07a81"
TRAIN_SEEDS=(20261231,20270101,20270102)


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def json_read(path):
    return json.loads(Path(path).read_bytes())


def save(path,value):
    path=Path(path)
    with path.open("x") as f:
        json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


def save_npz(path, **data):
    tmp=path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**data)
    os.link(tmp,path)
    tmp.unlink()


def register():
    parent=json_read(PARENT)
    canonical={r["system"]:r for r in json_read("data/splits/global_canonical.json")["systems"] if r["dataset"]=="mdCATH"}
    candidates=sorted(parent["roles"]["T01_validation"],key=lambda r:(r["n_residues"],r["system"]))
    if any(canonical[r["system"]]["split"]!="validation" or canonical[r["system"]]["cluster"]!=r["cluster"] for r in candidates):
        raise ValueError("eligible systems must be originally registered canonical development domains")
    # Source selection depends only on static length and names, to bound external compute.
    cases=[]
    for r in candidates[:2]:
        name=r["system"]
        msa=ASSETS/"local_msa_swissprot_seqcanon5298_audit_v1"/"a3m"/(name+".a3m")
        if not msa.is_file(): raise ValueError("missing local MSA for preselected protein")
        cases.append(dict(r,msa=str(msa),msa_sha256=digest(msa)))
    if digest(MODEL)!=WEIGHT: raise ValueError("unexpected BioEmu2 weights")
    source_commit=subprocess.check_output(["git","-C",str(SOURCE),"rev-parse","HEAD"],text=True).strip()
    if source_commit!=json_read("results/M0_bioemu2.json")["upstream_commit"]: raise ValueError("unexpected author version")
    save(DEST/"config.json",dict(schema="prism-mdcath-bioemu2-ordered-cold-v1",scope="supplementary single observed frame, the first two registered origins at 320 K in R0 of the two shortest previously registered development proteins; no source-score selection",
        origins=parent["origins"][:2],cases=cases,eligible_sorted=[r["system"] for r in candidates],draws=2,steps=10,physical_leads_ns=list(range(1,11)),clock_ns=1,
        inputs="BioEmu2 receives the mapped single frame and a preexisting local MSA; PRISM uses the identical starting C-alpha positions, no older dynamics, and its frozen ATLAS kernel. Each predicts both registered C-alpha distance queries.",
        pairs=parent["protocols"]["T01"]["observable"]["target_pair_fractions"],native_sampler="edm equilibrium; bf16 mixed; feed previous sampled structure forward at 1 ns; four ordered paths per protein in fixed origin-major slots",
        model_condition="mdCATH 320 K reference; native equilibrium model has no temperature input; original pretraining overlap unknown",
        primary="mean empirical CRPS in nm over +1..+10 ns; two draws per origin/method, first take means within protein then equal protein weights; per-protein and per-query values; no population CI for two clusters",
        baselines="unchanged single-frame persistence, three frozen R1 relational kernels using one positive physical scalar, official BioEmu2",
        external_innovation_seed="20270120+1000*lexical_selected_index+lead",prism_innovation_seed="20270120+1000*lexical_selected_index+origin*10+query, paired across all three train seeds",
        source_commit=source_commit,external_checkpoint=str(MODEL),external_sha256=WEIGHT,external_config_sha256=digest(MODEL.with_name("config.yaml")),
        seq_lineage_check=parent["overlap"],parent_sha256=digest(PARENT),training_models={s:digest(REL/f"seed_{s}.json") for s in TRAIN_SEEDS},
        code_sha256=digest(__file__),prism_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))


def anchors(cfg):
    import h5py
    from Bio import SeqIO
    from prism import data
    for row in cfg["cases"]:
        p=Path(row["path"])
        st=p.stat()
        if row["source"]["size"]!=st.st_size or row["source"]["mtime_ns"]!=st.st_mtime_ns:
            raise ValueError("changed native trajectory")
        with h5py.File(p,"r") as f:
            g=data.md_group(f)
            records=data.mdcath_pdb_records(g)
            sequence=data.md_sequence(g)
            xyz=g["320"]["0"]["coords"][cfg["origins"]]
        native_ca=[i for i,line in enumerate(records) if line[12:16].strip()=="CA"]
        msa=next(SeqIO.parse(row["msa"],"fasta"))
        if str(msa.seq).replace("-","").upper()!=sequence or sha256(sequence.encode()).hexdigest()!=row["seq_hash"] or len(native_ca)!=row["n_residues"]:
            raise ValueError("native atom order, sequence, or MSA differs from registration")
        save_npz(DEST/(row["system"]+"_anchors.npz"),coords_angstrom=xyz,source_records=np.array(records),
                 sequence=sequence,native_ca=np.array(native_ca),origins=cfg["origins"],cfg_sha=digest(DEST/"config.json"))


def atom_map(top,records,positions,sequence):
    from ipa_gle_clean.ile_atom_alias import observed_ile_cd1_alias
    residues,source={},{}
    for i,line in enumerate(records):
        key=(line[72:76].strip(),line[21:22].strip(),line[22:27].strip())
        ordinal=residues.setdefault(key,len(residues))
        address=ordinal,line[12:16].strip()
        if address in source: raise ValueError(f"ambiguous source atom {address}")
        source[address]=i
    if len(residues)!=len(sequence) or top.n_residues!=len(sequence):
        raise ValueError("upstream and native residue layouts differ")
    idx=[];aliases=[]
    for a in top.atoms:
        key=a.residue.index,a.name
        if key in source: idx.append(source[key]); continue
        alias=observed_ile_cd1_alias(a.residue.index,a.residue.name,sequence[a.residue.index],a.name,source,positions[0])
        if alias is None: raise ValueError(f"missing native atom {key}")
        for x in positions[1:]:
            observed_ile_cd1_alias(a.residue.index,a.residue.name,sequence[a.residue.index],a.name,source,x)
        idx.append(alias["source_index"]);aliases.append(alias)
    if len(idx)!=len(set(idx)): raise ValueError("upstream mapping is not one-to-one")
    return np.asarray(idx),aliases


def external(cfg):
    from scripts.smoke_bioemu2 import deny_network
    sys.addaudithook(deny_network)
    from bioemu2 import System,get_msa,load_model,propagate_with_embeddings
    from bioemu2.sampling import sampler_from_preset
    from bioemu2.structure.preparation import prepare_sampling_inputs
    import bioemu2
    import mdtraj
    import torch
    code=Path(bioemu2.__file__).resolve()
    if SOURCE not in code.parents or subprocess.check_output(["git","-C",str(SOURCE),"rev-parse","HEAD"],text=True).strip()!=cfg["source_commit"]:
        raise ValueError("runtime must use registered upstream BioEmu2")
    if digest(MODEL)!=cfg["external_sha256"] or digest(MODEL.with_name("config.yaml"))!=cfg["external_config_sha256"]:
        raise ValueError("model weights or config changed")
    device=torch.device("cuda:0");tick=perf_counter()
    model=load_model(checkpoint_path=MODEL,device=device,precision="bf16-mixed")
    sampler=sampler_from_preset("edm",mode="equilibrium")
    torch.cuda.synchronize(device);load_s=perf_counter()-tick
    if not model.supports_propagation: raise ValueError("incompatible BioEmu2 checkpoint")
    for ci,row in enumerate(cfg["cases"]):
        sysname=row["system"]
        if (DEST/(sysname+"_native.json")).is_file():continue
        with np.load(DEST/(sysname+"_anchors.npz"),allow_pickle=False) as f:
            xyz=f["coords_angstrom"];seq=f["sequence"].item();lines=f["source_records"];native_ca=f["native_ca"]
            if f["cfg_sha"].item()!=digest(DEST/"config.json"): raise ValueError("anchor config mismatch")
        system=System.from_description(proteins=[seq])
        top,_=prepare_sampling_inputs(system,device=torch.device("cpu"))
        indices,aliases=atom_map(top,lines,xyz,seq)
        ca=np.array([a.index for a in top.atoms if a.name=="CA"])
        if not np.array_equal(indices[ca],native_ca): raise ValueError("mapped C-alpha differs from registered observable")
        msa=Path(row["msa"])
        if digest(msa)!=row["msa_sha256"]: raise ValueError("local MSA changed")
        t=perf_counter()
        emb=model.embed(system,msa=get_msa(system,source=msa),mode="equilibrium")
        torch.cuda.synchronize(device);embed_s=perf_counter()-t
        state=mdtraj.Trajectory(np.repeat(xyz[:,indices]/10.,cfg["draws"],axis=0),top)
        details=[]
        for lead in range(1,cfg["steps"]+1):
            seed=20270120+ci*1000+lead
            out=DEST/f"{sysname}_step_{lead:02d}.npz"
            initial_digest=sha256(np.ascontiguousarray(state.xyz).tobytes()).hexdigest()
            if out.is_file():
                with np.load(out,allow_pickle=False) as data:
                    if data["initial_sha256"].item()!=initial_digest or data["cfg_sha"].item()!=digest(DEST/"config.json") or data["seed"].item()!=seed:
                        raise ValueError("resume path differs from the original ordered chain")
                    state=mdtraj.Trajectory(data["xyz_nm"],top);seconds=float(data["seconds"])
            else:
                t=perf_counter()
                state=propagate_with_embeddings(system,emb,x0=state,lag_time_ns=1.,model=model,sampler=sampler,
                    batch_size=len(state),seed=seed,progress=False)
                torch.cuda.synchronize(device);seconds=perf_counter()-t
                if len(state)!=cfg["draws"]*len(cfg["origins"]) or not np.isfinite(state.xyz).all():
                    raise ValueError("invalid native output")
                save_npz(out,xyz_nm=state.xyz,seed=seed,seconds=seconds,cfg_sha=digest(DEST/"config.json"),
                         initial_sha256=initial_digest,ca=ca)
            details.append(dict(step=lead,seed=seed,seconds=seconds,artifact_sha256=digest(out)))
            print(sysname,lead,seconds,flush=True)
        save(DEST/(sysname+"_native.json"),dict(system=sysname,ca=ca.tolist(),indices=indices.tolist(),aliases=aliases,
                load_s=load_s,embed_s=embed_s,steps=details,device=torch.cuda.get_device_name(device),
                max_allocated_bytes=torch.cuda.max_memory_allocated(device),source=str(code),network="offline, denied",failures=[]))


def pair_indices(n,cfg):
    return [[(n-1)*a//b for a,b in p] for p in cfg["pairs"]]


def prism_forecast(cfg):
    from prism.v2.relational_dynamics import generate_paths,load_model
    results=[]
    for ci,row in enumerate(cfg["cases"]):
        name=row["system"]
        with np.load(DEST/(name+"_anchors.npz"),allow_pickle=False) as a:
            xyz=a["coords_angstrom"]/10.; ca=a["native_ca"]
        for oi,origin in enumerate(cfg["origins"]):
            for q,(i,j) in enumerate(pair_indices(len(ca),cfg)):
                x=float(np.linalg.norm(xyz[oi,ca[i]].astype(float)-xyz[oi,ca[j]].astype(float)))
                seed=20270120+1000*ci+origin*10+q
                arms={}
                for s in TRAIN_SEEDS:
                    f=REL/f"seed_{s}.json"
                    if digest(f)!=cfg["training_models"][str(s)]:raise ValueError("changed PRISM kernel")
                    model=load_model(f);tick=perf_counter()
                    paths=generate_paths(model,["distance"],[[x]],[x],seed=seed,draws=cfg["draws"],steps=100)[0,...,0]
                    arms[s]=dict(paths=paths[:,9::10].tolist(),seconds=perf_counter()-tick,steps=100)
                results.append(dict(system=name,origin=origin,query=q,ca_positions=[i,j],start_nm=x,arms=arms))
    save(DEST/"prism_forecast.json",dict(config_sha256=digest(DEST/"config.json"),rows=results))


def score(cfg):
    import h5py
    from prism import data
    predictions=json_read(DEST/"prism_forecast.json")
    if predictions["config_sha256"]!=digest(DEST/"config.json"): raise ValueError("changed registration")
    lookup={(r["system"],r["origin"],r["query"]):r for r in predictions["rows"]}
    raw=[];cost={}
    for r in cfg["cases"]:
        name=r["system"];native=json_read(DEST/(name+"_native.json"))
        ca=np.array(native["ca"]); poses=[]
        for d in native["steps"]:
            out=DEST/f"{name}_step_{d['step']:02d}.npz"
            if digest(out)!=d["artifact_sha256"]:raise ValueError("altered ordered baseline path")
            with np.load(out,allow_pickle=False) as f:poses.append(f["xyz_nm"][:,ca].astype(float))
        arr=np.stack(poses,axis=1)
        with h5py.File(r["path"],"r") as f:
            g=data.md_group(f);records=data.mdcath_pdb_records(g)
            native_ca=np.flatnonzero([line[12:16].strip()=="CA" for line in records])
            for n,origin in enumerate(cfg["origins"]):
                ref=(g["320"]["0"]["coords"][origin:origin+11]/10.).astype(float)[:,native_ca]
                for q,(i,j) in enumerate(pair_indices(len(ca),cfg)):
                    y=np.linalg.norm(ref[:,i]-ref[:,j],axis=1);p=lookup[name,origin,q]
                    if abs(y[0]-p["start_nm"])>1e-7:raise ValueError("observed state differs between methods")
                    pair=arr[2*n:2*n+2]
                    paths={"bioemu2":np.linalg.norm(pair[:,:,i]-pair[:,:,j],axis=-1),
                           "persistence":np.full((2,10),p["start_nm"])}
                    paths.update({str(s):np.asarray(a["paths"]) for s,a in p["arms"].items()})
                    scores={k:float(np.abs(v-y[1:]).mean()-.5*np.abs(v[:,None]-v[None,:]).mean()) for k,v in paths.items()}
                    scores["prism_mean"]=float(np.mean([scores[str(s)] for s in TRAIN_SEEDS]))
                    raw.append(dict(system=name,origin=origin,query=q,future_nm=y[1:].tolist(),scores=scores))
        cost[name]=sum(d["seconds"] for d in native["steps"])
    macro={s:{k:float(np.mean([r["scores"][k] for r in raw if r["system"]==s])) for k in raw[0]["scores"]} for s in cost}
    means={k:float(np.mean([r[k] for r in macro.values()])) for k in raw[0]["scores"]}
    save(DEST/"comparison.json",dict(per_query=raw,per_protein=macro,macro=means,gpu_propagation_s=cost,
        scope="two selected canonical validation domains, two real starts each, ordered single-frame supplemental T01; no population CI",
        cfg_sha256=digest(DEST/"config.json"),prism_sha256=digest(DEST/"prism_forecast.json")))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["register","anchors","prism","external","score"])
    args=parser.parse_args();DEST.mkdir(parents=True,exist_ok=True)
    if args.stage=="register":return register()
    cfg=json_read(DEST/"config.json")
    if cfg["code_sha256"]!=digest(__file__): raise ValueError("frozen comparison code changed")
    {"anchors":anchors,"prism":prism_forecast,"external":external,"score":score}[args.stage](cfg)


if __name__=="__main__":
    main()
