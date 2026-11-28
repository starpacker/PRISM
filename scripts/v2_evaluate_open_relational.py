"""Evaluate registered R1 open projector and one-step/multistep kernels on a locked native cohort."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import multiprocessing
import os
import pickle
import numpy as np
from scripts import v2_evaluate_deployed_prism as ev

BASE=ev.BASE
DEST=BASE/"deployed_prism_atlas_v2"
FIT=BASE/"atlas_open_relational_projector_v2"
KERNELS=dict(one=ev.MODELS,multi=BASE/"atlas_relational_multistep_v2")
CACHE=Path(os.getenv("PRISM_OPEN_DEPLOYMENT_CACHE","/tmp/prism_deployed_atlas_v2"))
POLICIES=dict(learned="policy",static="static_policy",raw="raw_policy")
SEEDS=ev.TRAIN_SEEDS


def freeze():
    cfg,q,_=ev.inputs()
    parents={str(p):ev.digest(p) for p in (ev.DEST/"config.json",ev.DEST/"queries.json.gz",ev.DEST/"prefix_audit.json.gz",
                          ev.DEST/"forecast_seal.json",FIT/"config.json")}
    ev._write(DEST/"config.json",dict(schema="prism-deployed-open-relational-factorial-v2",parents=parents,arms=POLICIES,
          r1_fit=str(FIT/"fit.json"),r1_models={n:str(p/"seed_{seed}.json") for n,p in KERNELS.items()},training_seeds=SEEDS,
          origin_rows=cfg["registered_by_track"],total=len(q["rows"]),observed_frames=21,generated_frames=50,dt_ns=.1,
          sample_seeds=cfg["sample_seeds"],draws=cfg["draws"],encoded_state_caps=cfg["caps"],
          primary="Freeze the final calibrated R1-only learned physical program once per prefix. Transfer both other task programs under the recipient budget, holding the true target fixed. Extra site uses the other static phi region. Compare with the same fixed target and the static R1 critic; zero-margin raw remains diagnostic.",
          factorial="Run each identical prepared state under its seed-paired R1 one-step and multistep dynamics. Report learned minus pure separately for each dynamics, multistep minus one separately for each representation, and within-window difference of those two differences.",
          scoring="Exact cohort, sampling order, frozen metrics and cluster bootstrap from native deployment v1. Compare historical equal-W/equal-H fixed VAR and full 21-frame VAR separately. Scores, intervals and costs per task, role and exact cost strata; one fresh protein descriptive only.",
          isolation="Freeze all decisions and all seeded paths before the new evaluator reads any future. Unseen and independent replicas retain earlier development roles. The old development results are already known. No adaptation or selection on these results. No sealed trajectory is read."))


if __name__=="__main__":
    ap=ArgumentParser();ap.add_argument("stage",choices=["freeze"]);args=ap.parse_args()
    freeze()
