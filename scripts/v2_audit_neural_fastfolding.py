"""Check the FastFolding transfer with PyTorch, independently constructed clocks, and pairwise empirical CRPS."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prism.v2.neural_memory import generate_physical
from scripts import v2_train_atlas_neural_memory as train
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_replay_t03_taskspec import digest,json_file


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--run",type=Path,required=True)
    args=ap.parse_args()
    dest=args.run
    cfg=json_file(dest/"config.json")
    summary=json_file(dest/"summary.json")
    if not all(digest(dest/k)==v for k,v in summary["input_sha256"].items()):
        raise ValueError("published inputs or results changed")
    prefix=json_file(Path(cfg["prefix"]["path"]))
    table={r["case_id"]:np.asarray(r["observed_nm"]) for r in prefix["rows"]}
    order=[(c["case_id"],t) for c in sorted(cfg["registered"],key=lambda c:c["case_id"]) for t in (0,1)]
    # Select the greatest observed timestamp <= each requested initialization timestamp.
    observed=np.array(prefix["relative_times_ps"])
    grid=np.arange(-2000,1,100)
    owner=np.array([np.flatnonzero(observed<=t)[-1] for t in grid])
    h=np.array([table[case][owner,target] for case,target in order])
    modeldir=Path(cfg["training"])
    torch.set_num_threads(1)
    predictions={}
    max_path,max_increment=0.,0.
    timed=perf_counter()
    for s in cfg["training_seeds"]:
        arch=json_file(dest/f"forecast_{s}.json")
        models,norm=train.load_ensemble(modeldir,seed=s)
        if list(map(list,order))!=arch["keys"]: raise ValueError("case order changed")
        location=norm["T04"]["location"][0]
        scale=norm["T04"]["scale"][0]
        z=torch.from_numpy((np.log(h)-location)/scale)
        types=torch.ones(len(h),dtype=torch.long)
        for name in arch["full_160_step_path_hashes_by_innovation_seed"]:
            model=models[name,0 if name=="frozen_linear" else s]
            arm=name if name=="frozen_linear" else f"{name}_{s}"
            predictions[arm]=[]
            for j,seed in enumerate(cfg["innovation_seeds"]):
                noise=np.empty((len(order),32,160))
                for i,(case,t) in enumerate(order):
                    key=int.from_bytes(sha256(f"{case}:{t}".encode()).digest()[:4],"little")
                    coarse=np.random.default_rng([seed,key]).normal(size=(32,80))
                    b=np.random.default_rng([seed,key,8242]).normal(size=coarse.shape)
                    noise[i,:,::2]=(coarse+b)/np.sqrt(2.)
                    noise[i,:,1::2]=(coarse-b)/np.sqrt(2.)
                    max_increment=max(max_increment,float(np.max(abs((noise[i,:,::2]+noise[i,:,1::2])/np.sqrt(2.)-coarse))))
                original=generate_physical(model,"T04",h,noise[...,None],norm,scale=1.)
                fingerprints=[sha256(x.astype("<f8").tobytes()).hexdigest() for x in original]
                if fingerprints!=arch["full_160_step_path_hashes_by_innovation_seed"][name][j]:
                    raise ValueError("sealed deployment signature differs")
                with torch.inference_mode():
                    physical=(model.rollout(z,types,torch.from_numpy(noise))*scale+location).exp().numpy()
                max_path=max(max_path,float(np.max(abs(physical-original))))
                predictions[arm].append(physical[:,:,np.arange(1,160,2)])
    ref=json_file(Path(cfg["evaluator"]["path"]))
    if ref["relative_times_ps"]!=[t for t in range(100,16001,100) if t%200==0]:
        raise ValueError("reported clock does not match the native grid")
    labels={r["case_id"]:np.asarray(r["future_nm"]) for r in ref["rows"]}
    rows={(r["case_id"],r["target"]):r for r in json_file(dest/"scores.json")["rows"]}
    max_score=0.
    n=0
    for arm,draws in predictions.items():
        for j,ensemble in enumerate(draws):
            for i,key in enumerate(order):
                p=ensemble[i]
                y=labels[key[0]][:,key[1]]
                empirical=np.abs(p-y).mean()-.5*np.abs(p[:,None]-p[None]).mean()
                max_score=max(max_score,abs(empirical-rows[key]["scores_nm"][arm][j]))
                n+=1
    if n!=3276 or max_path>1e-10 or max_score>1e-12 or max_increment>1e-13:
        raise ValueError(f"independent tensor/clock/score mismatch: {n}, {max_path}, {max_score}, {max_increment}")
    _write(dest/"audit.json",dict(independent_model="native torch.rollout in normalized log distance, exp back to nm",
        empirical_crps="direct mean absolute error minus half mean all pairwise differences",ensembles=n,
        full_160_step_paths=n*32,generated_coordinate_comparisons=n*32*160,max_abs_generated_nm=max_path,
        max_abs_empirical_crps_nm=float(max_score),max_abs_0p2ns_innovation=max_increment,real_observations=11,
        fine_observed_owner=owner.tolist(),out_of_source_training_updates=0,summary_sha256=digest(dest/"summary.json"),
        auditor_sha256=digest(Path(__file__)),elapsed_s=perf_counter()-timed,failures=[]))


if __name__=="__main__":
    main()
