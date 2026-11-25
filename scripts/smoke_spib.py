"""Author SPIB 1.1.0 with train-only states and a native-grid kinetic smoke."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import tomllib

import numpy as np
from sklearn.cluster import KMeans
import torch

from scripts.audit_data import dump
from scripts.run_nonlinear import integrate


def fit_native(training, va, seed, prefix, lag):
    from spib.spib import SPIB
    from spib.utils import TimeLaggedDataset

    n_features = training.shape[-1]
    count = 4
    clusters = KMeans(n_clusters=count, random_state=seed, n_init=4)
    cluster = clusters.fit(training.reshape(-1, n_features))

    def data(array):
        labels = cluster.predict(array.reshape(-1, n_features)).reshape(array.shape[:2])
        return TimeLaggedDataset(list(array), list(labels), lagtime=lag, output_dim=count)

    model = SPIB(count, (n_features,), z_dim=4, lagtime=lag, beta=.02, learning_rate=.002,
                 path=str(prefix), neuron_num1=32, neuron_num2=32, UpdateLabel=True)
    model.fit(data(training), data(va), batch_size=256, tolerance=.02, patience=3, refinements=2)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/M1_native_spib.json"))
    params = p.parse_args()
    from spib import __version__
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cfg = tomllib.loads(Path("configs/m1_nonlinear.toml").read_text())
    seed = 73307
    lag = 5
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    train = integrate(False, 12, 700, cfg, seed)
    val = integrate(False, 4, 400, cfg, seed + 1)
    test = integrate(False, 4, 300, cfg, seed + 2)
    model_dir = Path("runs/M1_native_spib")
    model_dir.mkdir(parents=True, exist_ok=True)
    model = fit_native(train, val, seed, model_dir / "model", lag)

    def transform(x):
        labels, probabilities, mean, _ = model.transform(x.reshape(-1, x.shape[-1]), to_numpy=True)
        return labels.reshape(x.shape[:-1]), probabilities.reshape(*x.shape[:-1], -1), mean

    labels, _, train_latent = transform(train)
    transitions = np.zeros((model.output_dim, model.output_dim), dtype=np.float64)
    for row in labels:
        np.add.at(transitions, (row[:-lag], row[lag:]), 1)
    active = np.flatnonzero(transitions.sum(axis=1))
    if len(active) < 2:
        raise ValueError("native state process has fewer than two trained states")
    prob = transitions[np.ix_(active, active)]
    prob = (prob + .5) / (prob.sum(axis=-1, keepdims=True) + .5 * len(active))
    emission = np.stack([np.mean(train[labels == i], axis=0) for i in active])
    initial, _, _ = transform(test[:, :1].copy())
    if any(i not in active for i in initial[:, 0]):
        raise ValueError("test anchor assigned to state absent from state model")
    rng = np.random.default_rng(seed + 3)
    states = np.repeat(np.searchsorted(active, initial[:, 0])[:, None], 4, axis=1)
    output = []
    for _ in range(20):
        rows = np.stack([rng.choice(len(active), p=prob[i]) for i in states.ravel()])
        states = rows.reshape(states.shape)
        output.append(emission[states])
    generated = np.stack(output, axis=2)
    ref = test[:, lag:21 * lag:lag]
    checkpoint = model_dir / "frozen_state_dict.pt"
    torch.save(model.state_dict(), checkpoint)
    dump(params.out, {
        "git_commit": commit, "spib_version": __version__, "seed": seed, "refinements": 2,
        "fit_splits": {"training": seed, "inner_validation": seed + 1, "final_evaluation": seed + 2},
        "native_grid": cfg["sample_dt"] * lag, "lag_frames": lag, "output_states": active.tolist(),
        "train_latent_std": train_latent.std(axis=0).tolist(), "transition_probability": prob.tolist(),
        "emission": "state-conditional train mean", "initial_state": initial.tolist(),
        "generated": generated.tolist(), "reference": ref.tolist(),
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
    })


if __name__ == "__main__":
    main()
