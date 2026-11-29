"""Test contextual angular emission tables under the fixed T03 dwell transition."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from prism.v3 import angular_emission as emission
from scripts import v3_compare_t03_angular_mobility as harness


prior, old, artifact = harness.prior, harness.old, harness.artifact
base, parent, layouts = harness.base, harness.parent, harness.layouts
digest, readz, write, joblib = harness.digest, harness.readz, harness.write, harness.joblib
DEST = prior.DEST.with_name("atlas_v3_t03_angular_emissions_v1")
CONFIG, FIT, MODEL, CAL, SELECTION, PRED, RAW, SUMMARY, AUDIT = (DEST / name for name in (
    "config.json", "fit.json", "emissions.joblib", "calibration.json.gz", "selection.json",
    "forecasts.json.gz", "scores.json.gz", "summary.json", "audit.json"))
ARMS = ("base", "residue", "dwell")


def freeze():
    cfg = prior.registered()
    files = (Path(__file__), Path(emission.__file__), Path(harness.__file__), prior.CONFIG, prior.MODEL,
             prior.PRED, prior.FIT)
    write(CONFIG, dict(
        git_base=artifact.support.git("rev-parse", "HEAD"),
        sources={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files},
        **{key: cfg[key] for key in ("fit_groups", "calibration_groups", "rollout", "truth_sha", "equilibrium_leads",
                                  "jump_thresholds", "calibration_seeds", "layout_roles", "state_bytes")},
        arms=ARMS, shrinkage=32.,
        fit_protocol="Retain the frozen R1 base departure and successor classifiers. Fit conditional 5-degree "
                     "angular histograms by existing static residue identity or four combinations of signed age "
                     "and above/below family median rolling angular movement. Fit on the same 96 R1 physical groups "
                     "and shrink each cell toward the exact base table with 32 equivalent counts. No new state.",
        selection_protocol="On disjoint R1 physical calibration groups, select by the mean of the original "
                           "multilead occupancy and jump-count Brier scores. Conditional one-step angular bin "
                           "NLL is secondary and receives the observed next region only for offline diagnosis.",
        evaluation_protocol="Use the original 21-frame, 24-byte rollout contract and seed list, direct and wrong "
                            "layouts, readout, risk sets, and 49-lead T03 Brier. Publish all arms on the same "
                            "three exposed development tracks and preserve the 0.01/10% ranking gate. The "
                            "selection and predictions are sealed before development labels are opened."))


def registered():
    cfg = base.read(CONFIG)
    if any(digest(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("conditional emission freeze changed")
    previous = prior.registered()
    if any(cfg[k] != previous[k] for k in ("fit_groups", "calibration_groups", "rollout", "state_bytes", "truth_sha")):
        raise ValueError("conditional emission changed the original physical contract")
    return cfg


def transition_data(cfg, blocks, static, family):
    rc = cfg["rollout"]
    history, future = np.split(blocks, [rc["history"]], axis=1)
    settings = dict(age_cap=rc["age_cap"], decay=rc["decay"])
    boundary = old.memory.initialize(history, signed=True, **settings)
    snapshots = []
    for theta in future.T:
        snapshots.append(boundary)
        boundary = old.memory.advance(boundary, theta, **settings)
    state = np.concatenate(snapshots)
    return state, future.T.ravel(), np.tile(family, rc["horizon"]), np.tile(emission.residue_groups(static), rc["horizon"])


def fit():
    cfg = registered()
    artifact.committed(CONFIG, prior.MODEL, old.previous.TRAIN)
    tick = perf_counter()
    sites = [s for k, row in prior.archive(cfg).items() if k in cfg["fit_groups"] for s in row["mapped"]]
    blocks, static, family = prior.tensors(sites)
    state, following, families, residues = transition_data(cfg, blocks, static, family)
    if (len(sites), len(blocks), len(state)) != (576, 8064, 403200):
        raise ValueError("conditional emission fitting lost canonical physical windows")
    if not np.all(static[:, 6:].sum(axis=1) == 1.):
        raise ValueError("exactly one frozen residue identity is required per map")
    midpoint = np.asarray([np.median(state[families == i, 2]) for i in range(len(old.phase.FAMILIES))])
    frozen = joblib.load(prior.MODEL)
    group_ids = {"residue": residues, "dwell": emission.dwell_groups(state, families, midpoint)}
    group_sizes = {"residue": static.shape[1] - 6, "dwell": 4}
    tables = {a: emission.fit_table(frozen["emission"], families, groups, state[:, 0], following,
                                   groups=group_sizes[a], strength=cfg["shrinkage"]) for a, groups in group_ids.items()}
    with MODEL.open("xb") as stream:
        joblib.dump(dict(midpoint=midpoint, tables=tables), stream, compress=3)
    write(FIT, dict(config=digest(CONFIG), model=digest(MODEL), physical_sites=len(sites),
                    blocks=len(blocks), transitions=len(state), amplitude_median=midpoint.tolist(),
                    group_counts={a: np.bincount(g, minlength=group_sizes[a]).tolist() for a, g in group_ids.items()},
                    wall_s=perf_counter()-tick))


def models():
    artifact.committed(FIT, MODEL)
    record = base.read(FIT)
    if (record["config"], record["model"]) != (digest(CONFIG), digest(MODEL)):
        raise ValueError("conditional emission fit is not sealed")
    return joblib.load(prior.MODEL), joblib.load(MODEL)


def generate(cfg, model, trained, history, static, family, draws):
    for arm in cfg["arms"]:
        yield arm, emission.paths(model, trained["tables"].get(arm), arm, trained["midpoint"],
                                  history, static, family, draws)


def calibration_group(job):
    cfg, model, trained, row = job
    tick = perf_counter()
    rc = cfg["rollout"]
    blocks, static, family = prior.tensors(row["mapped"])
    history, future = np.split(blocks, [rc["history"]], axis=1)
    observed = prior.measures(cfg, future[:, None], history[:, -1])
    state, actual, families, residues = transition_data(cfg, blocks, static, family)
    chart = (families, old.phase.angle_bins(state[:, 0]), old.phase.physical_states(actual))
    group = {"residue": residues, "dwell": emission.dwell_groups(state, families, trained["midpoint"])}
    angle_index = old.phase.angle_bins(actual)
    density = {}
    for arm in cfg["arms"]:
        cdf = model["emission"][chart] if arm == "base" else trained["tables"][arm][(group[arm], *chart)]
        valid = old.phase.physical_states(-np.pi + old.phase.STEP * (angle_index+.5)) == chart[2]
        index = np.nonzero(valid)[0]
        prob = cdf[index, angle_index[index]] - np.where(
            angle_index[index] == 0, 0., cdf[index, angle_index[index] - 1])
        density[arm] = [float(-np.log(np.maximum(prob, 1e-12)).mean()), len(index)]
    records = {}
    for seed in cfg["calibration_seeds"]:
        rnd = old.previous.earlier.phase_draws((row["cluster"], "physical-calibration"), seed,
                                               len(history) * rc["draws"], rc["horizon"])[0]
        draws = rnd.reshape(len(history), rc["draws"], rc["horizon"], 3)
        records[str(seed)] = {}
        for arm, paths in generate(cfg, model, trained, history, static, family, draws):
            metrics = prior.physics_brier(prior.measures(cfg, paths, history[:, -1]), observed)
            records[str(seed)][arm] = dict(physical=[float(x.mean()) for x in metrics],
                                          hash=sha256(paths.tobytes()).hexdigest())
    return dict(cluster=row["cluster"], records=records, conditional_angle_nll=density), perf_counter() - tick


def calibration(cfg, workers):
    model, trained = models()
    rows = prior.archive(cfg)
    return harness.evaluate(calibration_group, ((cfg, model, trained, rows[k]) for k in cfg["calibration_groups"]), workers)


def choose(cfg, rows):
    by_arm = {}
    for arm in cfg["arms"]:
        phys = np.asarray([s[arm]["physical"] for row in rows for s in row["records"].values()]).mean(axis=0)
        nll = np.asarray([r["conditional_angle_nll"][arm] for r in rows])
        by_arm[arm] = dict(occupancy=float(phys[0]), jump_count=float(phys[1]), combined=float(phys.mean()),
                           angle_bin_nll=float(nll[:, 0].mean()), nll_transitions=int(nll[:, 1].sum()))
    return dict(selected=min(by_arm, key=lambda a: by_arm[a]["combined"]), physical=by_arm)


def calibrate(workers):
    cfg = registered()
    rows, wall, worker = calibration(cfg, workers)
    artifact.seal(CAL, dict(config=digest(CONFIG), model=digest(MODEL), rows=rows, wall_s=wall, worker_s=worker))
    write(SELECTION, dict(config=digest(CONFIG), calibration=digest(CAL), **choose(cfg, rows)))


def selection():
    artifact.committed(CAL, SELECTION)
    chosen = base.read(SELECTION)
    if (chosen["config"], chosen["calibration"]) != (digest(CONFIG), digest(CAL)):
        raise ValueError("conditional emission selection seal changed")
    return chosen


def forecast_group(job):
    cfg, model, trained, rows, bridge = job
    rc = cfg["rollout"]
    tick = perf_counter()
    pending = [(r, l, r["layouts"][l]) for r in rows for l in layouts]
    history, static, family = (np.asarray([m[k] for _, _, m in pending]) for k in ("history", "static", "family"))
    out = {parent.key(r): dict(**{k: r[k] for k in prior.matrix.IDENTITY}, initial_basin=r["initial_basin"],
           layouts={l: {a: [] for a in cfg["arms"]} for l in layouts},
           native_metrics={a: [] for a in cfg["arms"]}) for r in rows}
    for seed in rc["seeds"]:
        draws = np.stack([old.previous.earlier.phase_draws((r["system"], r["replica"], r["origin"]), seed,
                          rc["draws"], rc["horizon"])[0] for r, _, _ in pending])
        for arm, paths in generate(cfg, model, trained, history, static, family, draws):
            metrics = prior.measures(cfg, paths, history[:, -1])
            for i, (row, layout, spec) in enumerate(pending):
                entry, angles = out[parent.key(row)], paths[i]
                physical_hash = sha256(angles.tobytes()).hexdigest()
                if spec["direct"]:
                    entry["native_metrics"][arm].append([v[i].tolist() for v in metrics])
                else:
                    residuals = (np.asarray(row["bridge_u"][str(seed)]) * len(bridge["residual"])).astype(int)
                    angles = prior.bridge_angles("torsion", angles, spec["reference"], row["target_reference"],
                                                 bridge, residuals)
                entry["layouts"][layout][arm].append(dict(
                    cdf=old.previous.physical.forecast_cdf(angles, row["initial_basin"]).tolist(),
                    physical=old.previous.physical.path_summary(angles), physical_sha=physical_hash,
                    readout_sha=sha256(angles.tobytes()).hexdigest()))
    return list(out.values()), perf_counter() - tick


def forecasts(cfg, workers):
    selection()
    artifact.committed(old.previous.PREFIX)
    model, trained = models()
    bridge = base.read(parent.DEST / "fit.json")["readouts"]["torsion"]
    groups = defaultdict(list)
    for row in readz(old.previous.PREFIX)["rows"]:
        groups[row["system"], row["replica"]].append(row)
    batches, wall, worker = harness.evaluate(forecast_group, (
        (cfg, model, trained, rows, bridge) for rows in groups.values()), workers)
    rows = [row for batch in batches for row in batch]
    if len(rows) != 2961 or len({parent.key(row) for row in rows}) != 2961:
        raise ValueError("conditional emission lost original T03 risk windows")
    return rows, wall, worker


def forecast(workers):
    rows, wall, worker = forecasts(registered(), workers)
    artifact.seal(PRED, dict(config=digest(CONFIG), fit=digest(FIT), selection=digest(SELECTION), rows=rows,
                             wall_s=wall, worker_s=worker))


def checked_forecast():
    artifact.committed(PRED)
    p = readz(PRED)
    if (p["config"], p["fit"], p["selection"]) != tuple(digest(z) for z in (CONFIG, FIT, SELECTION)):
        raise ValueError("conditional emission prediction seal changed")
    return p


def summarize(cfg, rows):
    rc = cfg["rollout"]
    criteria, reports = rc["criteria"], {}
    direct, swap = layouts
    for track, count in rc["tracks"].items():
        here = [r for r in rows if r["track"] == track]
        strata = [r for r in here if r["lower_bound_core"]]
        boot = np.random.default_rng(criteria["bootstrap_seed"]).integers(count, size=(criteria["bootstrap_draws"], count))

        def aggregate(get, data=here):
            return artifact.support.equal_clusters((r["cluster"], get(r)) for r in data)

        def risk(row, role, arm, band="all"):
            return float(np.mean(row["scores"][role][arm][band]))

        def contrast(x, baseline):
            d = x - baseline
            return dict(delta=float(d.mean()), ci95=np.quantile(d[boot].mean(axis=1), [.025, .975]).tolist())

        references = {"ar_var": aggregate(lambda r: risk(r, direct, "ar_var")-risk(r, swap, "ar_var")),
                      "legacy": aggregate(lambda r: r["legacy_representation"])}
        references.update({h: aggregate(lambda r: r["matched_representation"][h]) for h in prior.representation.HEADS})
        base_task = aggregate(lambda r: risk(r, direct, "base"))
        base_physical = aggregate(lambda r: np.mean(r["physics"]["base"]))
        report = {}
        for arm in cfg["arms"]:
            task = aggregate(lambda r: risk(r, direct, arm))
            physical = aggregate(lambda r: np.mean(r["physics"][arm]))
            swapped = aggregate(lambda r: risk(r, swap, arm))
            edge, cut = task - swapped, criteria["material_brier"]
            rank = {}
            for ref, r in references.items():
                material = abs(r) >= cut
                resolved = material & (abs(edge) >= cut)
                rank[ref] = dict(reversed=int((resolved & (edge * r < 0.)).sum()), resolved=int(resolved.sum()),
                                 material=int(material.sum()))
            report[arm] = dict(task=float(task.mean()), physical=float(physical.mean()), rank=rank,
                               swapped=float(swapped.mean()), task_delta=contrast(task, base_task),
                               physical_delta=contrast(physical, base_physical),
                               terminal=float(aggregate(lambda r: risk(r, direct, arm, "prob49")).mean()),
                               lower_bound_terminal=float(aggregate(lambda r: risk(r, direct, arm, "prob49"), strata).mean()),
                               core_bias=float(aggregate(lambda r: risk(r, direct, arm, "core") - r["native"]["core"]).mean()))
        reports[track] = dict(windows=len(here), clusters=count, lower_bound_windows=len(strata), arms=report,
                              native_terminal=float(aggregate(lambda r: r["native"]["prob49"]).mean()),
                              native_lower_bound=float(aggregate(lambda r: r["native"]["prob49"], strata).mean()))
    return dict(selected=selection()["selected"], tracks=reports)


def score():
    cfg, p = registered(), checked_forecast()
    tick = perf_counter()
    rows = harness.scored(cfg, p)
    artifact.seal(RAW, rows)
    write(SUMMARY, dict(forecast=digest(PRED), scores=digest(RAW), wall_s=perf_counter()-tick, **summarize(cfg, rows)))


def verify(workers):
    cfg, p, chosen = registered(), checked_forecast(), selection()
    artifact.committed(RAW, SUMMARY)
    training, *_ = calibration(cfg, workers)
    if training != readz(CAL)["rows"] or any(chosen[k] != v for k, v in choose(cfg, training).items()):
        raise ValueError("conditional emission calibration failed exact replay")
    previous = {r["cluster"]: r for r in readz(prior.CAL)["rows"]}
    for row in training:
        for record in previous[row["cluster"]]["scores"]:
            old_base = record["results"][0]
            result = row["records"][str(record["seed"])]["base"]
            if result != dict(physical=[old_base["occupancy"], old_base["jumps"]], hash=old_base["path_sha"]):
                raise ValueError("R1 base no longer matches the frozen calibration")
    paths, *_ = forecasts(cfg, workers)
    rows = harness.scored(cfg, p)
    expected = base.read(SUMMARY)
    if paths != p["rows"] or rows != readz(RAW) or any(expected[k] != v for k, v in summarize(cfg, rows).items()):
        raise ValueError("conditional emission development replay was not exact")
    write(AUDIT, dict(exact=True, calibration_clusters=len(training), development_windows=len(paths),
                     development_groups=len(paths) * len(layouts) * len(cfg["arms"]) * len(cfg["rollout"]["seeds"])))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "fit", "calibrate", "forecast", "score", "verify"))
    cli.add_argument("--workers", type=int, default=16)
    args = cli.parse_args()
    if args.stage in ("calibrate", "forecast", "verify"):
        {"calibrate": calibrate, "forecast": forecast, "verify": verify}[args.stage](args.workers)
    else:
        {"freeze": freeze, "fit": fit, "score": score}[args.stage]()
