"""Audit conditional physical information on the native ATLAS T03 conjunction."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import subprocess
from time import perf_counter

import joblib
import mdtraj as md
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prism.v2 import atlas
from prism.v2.deployment import _atom_identity, _node_document
from prism.v2.labels import conjunction_initial_cores, label_future
from prism.v2.operators import MappingSpec, Variable, execute, parse_node
from prism.v2.query_projector import _operand_supports
from prism.v3.joint_geometry import ROLES, joint_geometry
from prism.v3.joint_representation import dependence_basis, fit_dependence, predict_dependence
from scripts import v2_train_region_proposer as base
from scripts import v3_atlas_joint_angular as prior
from scripts import v3_audit_atlas_joint_ast as audit


DEST = Path("results/benchmark/atlas_v3_joint_representation_v1")
MODELS = Path("workdir") / DEST.name
CONFIG = DEST / "config.json"
FOLDS, SEED = 5, 20261128
DIGEST, WRITE, WRITEZ, READZ = base.file_hash, base.coverage._write, base.writez, base.read_gzip
MARGINS = ("target_h3", "target_h4", "target_h21", "add", "add_swap", "wide", "wide_swap")
COUPLINGS = ("history_dependence", "add_dependence", "add_swap_dependence", "wide_dependence", "wide_swap_dependence")
PAIRS = (("add", "target_h4"), ("add", "target_h3"), ("add", "add_swap"), ("wide", "target_h3"),
         ("wide", "wide_swap"), ("history_dependence", "target_h3"), ("add_dependence", "history_dependence"),
         ("add_dependence", "add_swap_dependence"), ("wide_dependence", "history_dependence"),
         ("wide_dependence", "wide_swap_dependence"))


def freeze():
    train = base.frozen()["train"]
    groups = sorted({case["cluster"] for case in train}, key=lambda group: prior.seed_for(SEED, group))
    if len(groups) != len(train) or len(groups) != 120 or any(
            case["track"] != "train" or case["replica"] != 1 for case in train):
        raise ValueError("expected the original 120 R1 training sources")
    identities = [value for case in train for value in case["cluster_seq_hashes"]]
    sources = [value for case in train for value in case["cluster_pdb_sources"]]
    if len(identities) != len(set(identities)) or len(sources) != len(set(sources)):
        raise ValueError("clusters overlap by sequence or source")
    files = (base.CONFIG, audit.CONFIG, audit.LEGACY_CONFIG, audit.LEGACY, Path(__file__),
             Path("prism/v3/joint_geometry.py"), Path("prism/v3/joint_representation.py"),
             Path("prism/v3/region_library.py"), Path("prism/v2/labels.py"), Path("prism/v2/operators.py"),
             Path("scripts/v3_audit_atlas_joint_ast.py"))
    WRITE(CONFIG, dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        files={str(path.resolve().relative_to(Path.cwd())): DIGEST(path) for path in files},
        folds={group: i % FOLDS for i, group in enumerate(groups)},
        fit_stride=5, history=21, horizon=50, leads=49, frame_ns=.1, ridge_alpha=30.,
        dependence_penalty=.0005, seed=SEED, bootstrap_draws=5000, minimum_useful_brier_gain=.01,
        layouts=dict(target_h3=[3, 3], target_h4=[4, 4], target_h21=[21, 21], add=[3, 3, 2],
                     wide=[3, 3, *([2] * len(ROLES))]),
        diagnostic_limits=dict(compact_max_dim=3, compact_max_program_nodes=32, compact_max_storage_bytes=64,
                               wide_max_dim=2+len(ROLES), wide_max_program_nodes=64),
        roles=ROLES, marginal_arms=MARGINS, dependence_arms=COUPLINGS, comparisons=PAIRS,
        task="Existing T03 dual site AND. Primary joint Brier across all 49 native leads, separately report leaf Brier.",
        scope="Five source and sequence-held folds within the frozen ATLAS R1 training cohort. Score only exact original "
              "risk origins. No development or confirmation trajectory is read.",
        histories="Both target histories unchanged when adding context. H4 per site matches 64 bytes to a single H2 "
                  "context. Wide retains all available contexts at H2. All arms use identical static mapping metadata "
                  "and measured initial cores (4 bits); report wide actual bytes separately.",
        selection="Per held fold, select one bank role from inner sequence cross-fitted marginal product Brier. "
                  "The outer held fold contributes no selection, fitting or normalization outcome. Both signs of "
                  "dependence are supported using mixtures with the two probability bounds.",
        controls="All regional switches retain the fitted coefficients and measured time grid. Dependence comparisons "
                 "also hold both marginal CDFs fixed to the H3 probe. The fit uses only inner-fold predicted marginals.",
        decision="A compact opportunity needs >=0.01 point Brier gain with intervals below zero against target H4, "
                 "target H3 and the same-operator region swap. Use wide and fixed-margin results as separate diagnostics.",
    ))


def registered():
    cfg = base.read(CONFIG)
    if any(DIGEST(Path(p)) != h for p, h in cfg["files"].items()):
        raise ValueError("frozen joint audit sources changed")
    return cfg


def describe(case, cfg):
    root = base.deploy.source_root()
    native = [base.rotamer_dsl(q) for q in base.rotamer.native_queries(root, case)]
    joint = audit.compile_joint(native, base.read(audit.CONFIG)["layout_budget"])
    replica, stride = base.kernel.geometry(root, case)
    n_frames = (replica.n_frames - 1) // stride + 1
    native_origins = tuple(base.coverage.window_origins(n_frames, cfg["history"], cfg["horizon"]))
    dense = range(cfg["history"] - 1, n_frames - cfg["horizon"], cfg["fit_stride"])
    origins = np.array(sorted(set(dense) | set(native_origins)), dtype=int)
    if joint.lead_count != cfg["leads"] or joint.protocol.history_frames != cfg["history"]:
        raise ValueError("registered native task timing changed")
    return joint, replica, stride, origins, native_origins


def identity(case):
    return {key: case[key] for key in ("system", "cluster", "replica")}


def location(kind, fold):
    return DEST / f"{kind}_{fold}.json.gz"


def record_program(task, node, reference):
    mapping = MappingSpec(tuple(Variable(f"target_{i}", leaf.observable) for i, leaf in enumerate(task.leaves))
                          + (Variable("aux", node),))
    if mapping.n_nodes > task.budget.max_program_nodes:
        raise ValueError("augmented mapping violated registered program limit")
    return dict(program=_node_document(node), hash=mapping.hash, nodes=mapping.n_nodes, support_bits=mapping.support_bits,
                operands=[[_atom_identity(reference, index) for index in group] for group in
                          _operand_supports(node, reference)])


def prefix_case(job):
    cfg, case, frozen_programs = job
    started = perf_counter()
    task, replica, stride, origins, native = describe(case, cfg)
    indices = origins[:, None] - np.arange(cfg["history"] - 1, -1, -1)
    authorized, loc = np.unique(indices, return_inverse=True)
    before = atlas.build_structure(replica, authorized * stride)
    loc = loc.reshape(indices.shape)
    target = np.stack([execute(leaf.observable, before)[loc] for leaf in task.leaves], axis=1)
    core = [conjunction_initial_cores(task, prefix) for prefix in target]
    eligible = np.array([i for i, pair in enumerate(core) if pair is not None], dtype=int)
    ref = replace(before, xyz_nm=md.load_pdb(str(replica.topology)).xyz.astype(float))
    carried = loc[eligible, -2:]
    bank, measured = {}, {}
    if frozen_programs is None:
        for role, item in joint_geometry(ref, task.leaves).items():
            normal = record_program(task, item.node, ref)
            switch = record_program(task, item.alternate, ref)
            bank[role] = dict(actual=normal | {"reference": item.reference},
                              swap=switch | {"reference": item.alternate_reference})
    else:
        bank = frozen_programs
    for role, layout in bank.items():
        values = {}
        for arm, item in layout.items():
            node = parse_node(item["program"])
            checked = record_program(task, node, ref)
            if any(item[k] != checked[k] for k in checked) or float(execute(node, ref)[0]) != item["reference"]:
                raise ValueError("named program did not bind to the recorded topology")
            values[arm] = execute(node, before)[carried].tolist()
        measured[role] = values
    wide = {}
    for arm in ("actual", "swap"):
        variables = tuple(Variable(f"target_{i}", leaf.observable) for i, leaf in enumerate(task.leaves))
        mapping = MappingSpec(variables + tuple(Variable(role, parse_node(bank[role][arm]["program"]))
                                               for role in ROLES if role in bank))
        limits = cfg["diagnostic_limits"]
        if mapping.dim > limits["wide_max_dim"] or mapping.n_nodes > limits["wide_max_program_nodes"]:
            raise ValueError("wide layout exceeds its diagnostic program limit")
        wide[arm] = dict(hash=mapping.hash, support_bits=mapping.support_bits, nodes=mapping.n_nodes)
    return dict(**identity(case), task_sha256=task.hash, native_origins=native, origins=origins[eligible].tolist(),
                targets=target[eligible].tolist(), cores=[core[i] for i in eligible], programs=bank, context=measured, wide=wide,
                target_reference=[float(execute(leaf.observable, ref)[0]) for leaf in task.leaves],
                seconds=perf_counter() - started)


def truth_case(job):
    cfg, case = job
    started = perf_counter()
    task, replica, stride, origins, native = describe(case, cfg)
    trajectory = atlas.build_structure(replica, np.arange(0, replica.n_frames, stride))
    target = np.stack([execute(leaf.observable, trajectory) for leaf in task.leaves])
    observed = cfg["history"]
    censored = cfg["leads"] + 1
    rows = []
    for start in origins:
        if conjunction_initial_cores(task, target[:, start + 1 - observed:start + 1]) is None:
            continue
        leaves = [label_future(leaf, values, start) for leaf, values in zip(task.leaves, target, strict=True)]
        joint = label_future(task, target, start)
        if joint.event != all(leaf.event for leaf in leaves):
            raise ValueError("independent conjunction evaluator changed")
        outcomes = [int(leaf.event_frame-start) if leaf.event else censored for leaf in leaves]
        if (joint.event_frame-start if joint.event else censored) != max(outcomes):
            raise ValueError("independent conjunction onset changed")
        rows.append((int(start), *outcomes))
    return dict(**identity(case), task_sha256=task.hash, native_origins=native, rows=rows,
                seconds=perf_counter() - started)


def collect(kind, workers):
    cfg = registered()
    if any(location(kind, i).exists() for i in range(FOLDS)):
        raise FileExistsError(f"{kind} collection already exists")
    train = base.frozen()["train"]
    function = prefix_case if kind == "prefix" else truth_case
    jobs = ((cfg, case, None) if kind == "prefix" else (cfg, case) for case in train)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(function, jobs))
    for fold in range(FOLDS):
        selected = [row for row in rows if cfg["folds"][row["cluster"]] == fold]
        WRITEZ(location(kind, fold), dict(config=DIGEST(CONFIG), rows=selected))
    WRITE(DEST / f"{kind}_cost.json", dict(wall_seconds=perf_counter()-start,
          worker_seconds=sum(row["seconds"] for row in rows), workers=workers))
    print(f"{kind}: {len(rows)} original training trajectories", flush=True)


def records(kind, fold):
    item = READZ(location(kind, fold))
    if item["config"] != DIGEST(CONFIG):
        raise ValueError(f"wrong {kind} checkpoint")
    return item["rows"]


def assemble(rows):
    rows = [row for row in rows if row["origins"]]
    groups = np.concatenate([np.repeat(row["cluster"], len(row["origins"])) for row in rows])
    window_ids = [(row["system"], origin) for row in rows for origin in row["origins"]]
    native = {(row["system"], start) for row in rows for start in row["native_origins"]}
    native_mask = np.array([key in native for key in window_ids])
    targets = np.concatenate([row["targets"] for row in rows])
    initial = np.concatenate([np.eye(3)[row["cores"]].reshape(-1, 6) for row in rows])
    refs = np.concatenate([np.tile(row["target_reference"], (len(row["origins"]), 1)) for row in rows])
    static = [initial, np.sin(refs), np.cos(refs)]
    actual, swap, available = {}, {}, {}
    for role in ROLES:
        mask = np.concatenate([np.full(len(row["origins"]), role in row["programs"]) for row in rows])
        fixed = np.concatenate([np.full(len(row["origins"]), row["programs"].get(role, {}).get(
            "actual", {}).get("reference", 0.)) for row in rows])
        angular = role.endswith(("phi", "psi"))
        static.extend((mask[:, None], np.column_stack((np.sin(fixed), np.cos(fixed))) if angular else fixed[:, None]))
        available[role] = mask
        for variant, result in (("actual", actual), ("swap", swap)):
            values = np.concatenate([np.asarray(row["context"][role][variant]) - row["programs"][role][variant]["reference"]
                                     if role in row["programs"] else np.zeros((len(row["origins"]), 2)) for row in rows])
            encoded = np.column_stack((np.sin(values), np.cos(values) - 1.)) if angular else values
            result[role] = encoded
    designs = {}
    for h in (3, 4, 21):
        history = targets[:, :, -h:].reshape(len(groups), -1)
        designs[f"target_h{h}"] = np.column_stack((*static, np.sin(history), np.cos(history)))
    return dict(ids=window_ids, native=native_mask, groups=groups, targets=designs, actual=actual, swap=swap,
                available=available)


def features(data, name, selected):
    if name in data["targets"]:
        return data["targets"][name]
    reference = data["targets"]["target_h3"]
    values = data["swap" if name.endswith("_swap") else "actual"]
    roles = (selected,) if name.startswith("add") else ROLES
    return np.column_stack((reference, *(values[role] for role in roles)))


def onset_cdf(onsets, leads):
    return np.asarray(onsets)[..., None] <= np.arange(1, leads+1)


def margin_fit(x, y, alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x, y.reshape(len(y), -1).astype(float))


def margin_prediction(model, x, leads):
    fit = model.predict(x).reshape(len(x), 2, leads)
    return np.maximum.accumulate(np.clip(fit, 0., 1.), axis=-1)


def cluster_mean(groups, values):
    return np.array([values[groups == group].mean(0) for group in sorted(set(groups))])


def fit_fold(job):
    cfg, outer = job
    started = perf_counter()
    fit_folds = sorted(set(range(FOLDS)) - {outer})
    data = assemble([row for fold in fit_folds for row in records("prefix", fold)])
    test = assemble(records("prefix", outer))
    fold_id = np.array([cfg["folds"][group] for group in data["groups"]])
    if outer in fold_id or set(data["groups"]) & set(test["groups"]):
        raise ValueError("held sequence appeared in fitting data")
    # Only the four fitting folds' truth files are opened here.
    keys = {(row["system"], origin): (a, b) for i in fit_folds for row in records("truth", i)
            for origin, a, b in row["rows"]}
    if set(keys) != set(data["ids"]):
        raise ValueError("prefix and labels disagree on eligible starts")
    y = onset_cdf([keys[key] for key in data["ids"]], cfg["leads"])
    joint = y.all(axis=1)
    x3 = features(data, "target_h3", None)
    inner = np.empty(y.shape, dtype=float)
    alternatives = {role: np.empty(y.shape, dtype=float) for role in ROLES}
    for held in fit_folds:
        keep = fold_id != held
        inner[~keep] = margin_prediction(margin_fit(x3[keep], y[keep], cfg["ridge_alpha"]), x3[~keep], cfg["leads"])
        for role in ROLES:
            x = features(data, "add", role)
            alternatives[role][~keep] = margin_prediction(margin_fit(x[keep], y[keep], cfg["ridge_alpha"]),
                                                          x[~keep], cfg["leads"])
    loss = {}
    for role, prob in alternatives.items():
        available = data["available"][role]
        prob[~available] = inner[~available]
        errors = np.mean((prob.prod(axis=1) - joint) ** 2, axis=1)
        loss[role] = float(cluster_mean(data["groups"], errors).mean())
    chosen = min(loss, key=loss.get)
    margin_models = {name: margin_fit(features(data, name, chosen), y, cfg["ridge_alpha"])
                     for name in ("target_h3", "target_h4", "target_h21", "add", "wide")}
    coupling_models = {label: fit_dependence(features(data, name, chosen), inner, joint,
                                             penalty=cfg["dependence_penalty"])
                       for label, name in (("history_dependence", "target_h3"), ("add_dependence", "add"),
                                           ("wide_dependence", "wide"))}
    fit_path = MODELS / f"fold_{outer}.joblib"
    snapshot = dict(config=DIGEST(CONFIG), margin=margin_models, coupling=coupling_models, chosen=chosen)
    joblib.dump(snapshot, fit_path, compress=3)
    arrays = forecast(snapshot, test, cfg)
    output = DEST / f"forecast_{outer}.npz"
    with output.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    native = np.flatnonzero(test["native"])
    ids = [test["ids"][i] for i in native]
    groups = test["groups"][native]
    return dict(fold=outer, ids=ids, groups=groups.tolist(), fit_groups=sorted(set(data["groups"])),
                train_windows=len(y), train_events=int(joint[:, -1].sum()), chosen=chosen, selection_scores=loss,
                model=str(fit_path), model_sha256=DIGEST(fit_path), forecast=str(output), forecast_sha256=DIGEST(output),
                seconds=perf_counter() - started)


def forecast(snapshot, test, cfg):
    chosen = snapshot["chosen"]
    available = test["available"][chosen]
    have_any = np.sum([test["available"][role] for role in ROLES], axis=0)
    margins = {}
    for name in MARGINS:
        model = snapshot["margin"][name.removesuffix("_swap")]
        values = margin_prediction(model, features(test, name, chosen), cfg["leads"])
        if name.startswith("add"):
            values[~available] = margins["target_h3"][~available]
        if name.startswith("wide"):
            values[have_any == 0] = margins["target_h3"][have_any == 0]
        margins[name] = values
    base_cdf, _ = dependence_basis(margins["target_h3"])
    couplings = {}
    for name, design in zip(COUPLINGS, ("target_h3", "add", "add_swap", "wide", "wide_swap"), strict=True):
        model = snapshot["coupling"][name.replace("_swap", "")]
        values = predict_dependence(model, features(test, design, chosen), margins["target_h3"])
        if design.startswith("add"):
            values[~available] = couplings["history_dependence"][~available]
        if design.startswith("wide"):
            values[have_any == 0] = couplings["history_dependence"][have_any == 0]
        if np.any(np.diff(values, axis=1) < -1e-12) or np.any(abs(values - base_cdf) > .25 + 1e-12):
            raise ValueError("joint forecast left its probability support")
        couplings[name] = values
    mask = test["native"]
    storage = 48 + 16 * available[mask]
    if np.any(storage > cfg["diagnostic_limits"]["compact_max_storage_bytes"]):
        raise ValueError("compact comparison exceeds its matched storage")
    return {name: value[mask] for name, value in (margins | couplings).items()} | {
        "add_bytes": storage, "wide_bytes": 48 + 16 * have_any[mask],
    }


def predict(workers):
    cfg = registered()
    required = [CONFIG, *(location(kind, f) for kind in ("prefix", "truth") for f in range(FOLDS))]
    committed(required)
    if any((DEST / f"forecast_{fold}.npz").exists() for fold in range(FOLDS)):
        raise FileExistsError("joint forecast files already exist")
    MODELS.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        folds = list(pool.map(fit_fold, ((cfg, i) for i in range(FOLDS))))
    WRITE(DEST / "seal.json", dict(config=DIGEST(CONFIG), sources={str(path): DIGEST(path) for path in required},
          folds=folds, wall_seconds=perf_counter()-start, workers=workers))
    print(f"sealed {sum(len(fold['ids']) for fold in folds)} original risk windows", flush=True)


def committed(paths):
    for path in paths:
        blob = subprocess.check_output(["git", "rev-parse", f"HEAD:{path}"]).strip()
        if subprocess.check_output(["git", "hash-object", str(path)]).strip() != blob:
            raise ValueError(f"{path} is not sealed by the current history")


def score():
    cfg, sealed = registered(), base.read(DEST / "seal.json")
    committed([DEST / "seal.json", *(Path(item["forecast"]) for item in sealed["folds"])])
    if any(DIGEST(Path(path)) != hashed for path, hashed in sealed["sources"].items()):
        raise ValueError("sealed input source changed")
    native = {(row["system"], item["origin"]): item["lead"] or cfg["leads"]+1 for row in READZ(audit.LEGACY)
              if row["track"] == "train" for item in row["rows"] if item["eligible"]}
    rows, coverage = [], {}
    all_groups = sorted(cfg["folds"])
    for item in sealed["folds"]:
        outer = item["fold"]
        if set(item["fit_groups"]) != {group for group in all_groups if cfg["folds"][group] != outer}:
            raise ValueError("sealed fitting cohort violates the sequence split")
        truth = {(row["system"], origin): (a, b) for row in records("truth", outer)
                 for origin, a, b in row["rows"]}
        ids = list(map(tuple, item["ids"]))
        onsets = [truth[key] for key in ids]
        if any(max(lead) != native.pop(key) for key, lead in zip(ids, onsets, strict=True)):
            raise ValueError("registered task label changed")
        y = onset_cdf(onsets, cfg["leads"])
        joint = y.all(axis=1)
        forecast_path = Path(item["forecast"])
        if DIGEST(forecast_path) != item["forecast_sha256"]:
            raise ValueError("sealed forecast hash changed")
        with np.load(forecast_path) as predictions:
            scores = {a: np.mean((predictions[a].prod(axis=1) - joint)**2, axis=1) for a in MARGINS}
            scores.update({a: np.mean((predictions[a] - joint)**2, axis=1) for a in COUPLINGS})
            leaves = {a: np.mean((predictions[a] - y)**2, axis=-1) for a in MARGINS}
            for i, (key, group) in enumerate(zip(ids, item["groups"], strict=True)):
                rows.append(dict(key=key, cluster=group, onsets=onsets[i], fold=outer,
                                 brier={arm: float(value[i]) for arm, value in scores.items()},
                                 leaf_brier={arm: value[i].tolist() for arm, value in leaves.items()},
                                 add_bytes=int(predictions["add_bytes"][i]), wide_bytes=int(predictions["wide_bytes"][i])))
        coverage[outer] = dict(windows=len(ids), joint_events=int(joint[:, -1].sum()), chosen=item["chosen"])
    if native or len(rows) != 1547 or len({row["key"] for row in rows}) != 1547:
        raise ValueError("held forecasts changed original training risk set")
    groups = np.asarray([row["cluster"] for row in rows])
    arms = MARGINS + COUPLINGS
    stacked = np.array([[row["brier"][arm] for arm in arms] for row in rows])
    per_group = cluster_mean(groups, stacked)
    rng = np.random.default_rng(cfg["seed"])
    sampled = rng.integers(len(per_group), size=(cfg["bootstrap_draws"], len(per_group)))
    comparisons = {}
    for a, b in PAIRS:
        difference = per_group[:, arms.index(a)] - per_group[:, arms.index(b)]
        comparisons[f"{a}_minus_{b}"] = dict(delta=float(difference.mean()),
              ci95=np.quantile(difference[sampled].mean(1), [.025, .975]).tolist())
    leaf_mean = {arm: cluster_mean(groups, np.array([row["leaf_brier"][arm] for row in rows])).mean(0).tolist()
                 for arm in MARGINS}
    packed = DEST / "scores.json.gz"
    WRITEZ(packed, rows)
    summary = dict(config_sha256=DIGEST(CONFIG), seal_sha256=DIGEST(DEST / "seal.json"), raw_sha256=DIGEST(packed),
        windows=len(rows), clusters=len(per_group), joint_events=sum(max(r["onsets"]) <= cfg["leads"] for r in rows),
        leaf_events=np.sum(np.array([row["onsets"] for row in rows]) <= cfg["leads"], axis=0).tolist(),
        means=dict(zip(arms, per_group.mean(0).tolist(), strict=True)), leaf_brier=leaf_mean, paired=comparisons,
        dynamic_storage={arm: dict(Counter(row[f"{arm}_bytes"] for row in rows)) for arm in ("add", "wide")},
        fold_coverage=coverage, failures=[])
    WRITE(DEST / "summary.json", summary)
    print(summary, flush=True)


def verify(workers):
    cfg, sealed = registered(), base.read(DEST / "seal.json")
    packed = {row["cluster"]: row for fold in range(FOLDS) for row in records("prefix", fold)}
    jobs = [(cfg, case, packed[case["cluster"]]["programs"]) for case in base.frozen()["train"]]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for replay in pool.map(prefix_case, jobs):
            expected = packed[replay["cluster"]]
            if any(replay[key] != expected[key] for key in expected if key != "seconds"):
                raise ValueError("native prefix replay did not match the sealed archive")
    for fold in sealed["folds"]:
        model = Path(fold["model"])
        if DIGEST(model) != fold["model_sha256"]:
            raise ValueError("coupling model changed after forecasting")
        snapshot = joblib.load(model)
        actual = forecast(snapshot, assemble(records("prefix", fold["fold"])), cfg)
        with np.load(fold["forecast"]) as expected:
            if any(not np.array_equal(value, expected[name]) for name, value in actual.items()):
                raise ValueError("saved weights did not exactly reproduce sealed forecast")
    WRITE(DEST / "audit.json", dict(config_sha256=DIGEST(CONFIG), seal_sha256=DIGEST(DEST / "seal.json"),
        native_prefix_trajectories=len(packed), replayed_windows=sum(len(f["ids"]) for f in sealed["folds"]),
        replayed_arrays=len(MARGINS)+len(COUPLINGS)+2, exact=True, wall_seconds=perf_counter()-started))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "prefix", "truth", "predict", "score", "verify"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage in ("prefix", "truth"):
        collect(args.stage, args.workers)
    elif args.stage in ("predict", "verify"):
        {"predict": predict, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "score": score}[args.stage]()
