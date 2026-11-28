"""Adapt the four frozen pilot protocols without opening source trajectories."""

from collections.abc import Iterator
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


_CANONICAL = "data/splits/global_canonical.json"
_CANONICAL_SHA = "71296e0013693548f477f8cd3685f72ca2b047fa20df116cf5c099c767d67679"

# Configs and derived coverage are sufficient to reconstruct the task manifest.
# Large historical prediction/score files are checked when replay is requested.
_ATLAS_DISTANCE = "results/v2/p2/atlas_t01_pilot"
_ATLAS_EVENT = "results/v2/p2/atlas_t11"
_MDCATH_DISTANCE = "results/v2/p4/mdcath_t01_coarse"
_MDCATH_EVENT = "results/v2/p3/mdcath_event_selectability"

_SOURCE_DIGESTS = {
    _CANONICAL: _CANONICAL_SHA,
    f"{_ATLAS_DISTANCE}_config.json": "228575234c6ba05634082515a47d7b06a3ca2c95401a9a8ca5bf65d574c801b2",
    f"{_ATLAS_DISTANCE}_raw.json": "baa704669f5f723fee713805ef281d0f6d3436460aa9cbaa31b610680b6fcdab",
    f"{_ATLAS_EVENT}_dev_config.json": "f5bf11033b6e19dd945d9efefb144e07e847d748241c62a01e28205702a4ae55",
    f"{_ATLAS_EVENT}_dev_coverage.json": "b40339a5a2415cb2d18bcc9ea0be191cbef83522d938965bfc96b9c91b25be89",
    f"{_ATLAS_EVENT}_expanded_dev_config.json": "cb7ad69401c4275638f82b31e9773d3d2053fe5be6755eaa9c1e896c1d741a74",
    f"{_ATLAS_EVENT}_expanded_dev_coverage.json": "d1f35a18bb9c23d4a0c550bb32a09d4127226aac6ed5b8713e8e4a3f3fb451d6",
    f"{_ATLAS_EVENT}_expanded_dev_replay_config.json": "e1e270ea7a00e212e83a6f934a57b961ba57826aea6b0f4da7201c048bddf1c5",
    f"{_ATLAS_EVENT}_expanded_dev_replay_raw.json": "cd7070ef616fb034a7a8507a07eb4f126441951b564cbdc76c420b138bc97e46",
    f"{_MDCATH_DISTANCE}_config.json": "4a727f31beaf54eacb632bc80f1f12730e5895e4116d2a2529b7cf89c4cdc5bf",
    f"{_MDCATH_DISTANCE}_selection.json": "03ccf5b1653c5265dc97999d5c403dbde5b095bebef35376fe5b8c12d7b3d90f",
    f"{_MDCATH_DISTANCE}_raw.json": "c943a0484ce6ebd8c4196248e54253b7aa7812f49368418b92f88982287506ab",
    "results/v2/p3/mdcath_cohort_scale_config.json": "0dc57ea0bfe6605e3d59f1462966fc8c90e6d7ad46b8aed3ee20e7b7ee9d3305",
    f"{_MDCATH_EVENT}_config.json": "3084c8e2df165e11030399da3792ad7e3aea70aeb68f69e545eb727c1302d445",
    f"{_MDCATH_EVENT}_coverage.json": "d275f809748b7b12a41d3860e1a7019c5086edc03f4fc0fb28ca3795227123dc",
    f"{_MDCATH_EVENT}_raw.json": "d5caeb4534e730b683e2356fea6d7ac117c7c201324f200ca1e3f02b88033c64",
}


def _load(root: Path, relative: str) -> dict:
    expected = _SOURCE_DIGESTS[relative]
    payload = (root / relative).read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f"changed historical source: {relative}")
    return json.loads(payload)


def _sources(raw_path, *references):
    return {path: _SOURCE_DIGESTS[path] for path in (_CANONICAL, *references, raw_path)}


def _replica(row, replica, temperature):
    return {key: row[key] for key in ("system", "cluster", "n_residues", "seq_hash", "path", "source")
            if key in row} | {"replica": replica, "temperature_k": temperature}


def _track(status, replicas):
    return {"status": status, "replicas": list(replicas)}


def _distance_observable(fractions):
    return {"operator": "ca_distance", "unit": "nm", "target_pair_fractions": fractions,
            "position_rule": "floor((n_CA - 1) * fraction), in topology C-alpha order"}


def _event_fields(scale, dwell, horizon, stride, semantics):
    return {
        "observable": {"operator": "gyration", "unit": "nm", "mass_weighted": True},
        "event": {"training_scale_nm": scale, "direction": "above", "dwell_frames": dwell,
                  "dwell_ns": round(dwell * stride, 12), "query_count": 1,
                  "threshold_rule": "training_scale_nm * n_CA ** (1 / 3)",
                  "initial_risk_set": "initial last observed Rg <= threshold",
                  "censoring": "administrative after the complete future window"},
        "metric": {"name": "onset_brier", "lead_count": horizon - dwell + 1,
                   "semantics": semantics},
    }


def _atlas_distance(root):
    config_path, raw_path = (f"{_ATLAS_DISTANCE}_{part}.json" for part in ("config", "raw"))
    config = _load(root, config_path)
    history = config["history_frames"]
    assignments = (
        ("train", "train", "training"),
        ("validation_seen", "train", "development"),
        ("validation_unseen", "validation", "development"),
        ("test_seen", "train", "historical_test"),
        ("test_unseen", "test", "historical_test"),
    )
    tracks = {track: _track(status, (
        _replica(row, replica, 300) for row in config["systems"][fold]
        for replica in config["replicas"][track]
    )) for track, fold, status in assignments}
    return {
        "id": "atlas-t01-p2", "dataset": "ATLAS", "task_family": "T01",
        "stride_ns": config["stride_ns"], "observed_history_ns": config["history_ns"],
        "retained_history_frames": [history], "prediction_ns": config["horizon_ns"],
        "horizon_frames": config["horizon_frames"], "rollout_samples": config["rollout_samples"],
        "seeds": config["seeds"], "ridge": config["ridge"],
        "training_window_step_frames": config["training_window_step_frames"],
        "window_grid": {"first_end_frame": history - 1,
                        "spacing_frames": config["evaluation_window_step_frames"]},
        "observable": _distance_observable(config["target_pair_fractions"]),
        "metric": {"name": "crps", "lead_count": config["horizon_frames"],
                   "semantics": config["metric"]},
        "controls": config["controls"], "tracks": tracks,
        "raw_path": raw_path, "sources": _sources(raw_path, config_path),
    }


def _atlas_event(root, atlas_groups):
    config_path = f"{_ATLAS_EVENT}_dev_config.json"
    parent_coverage_path = f"{_ATLAS_EVENT}_dev_coverage.json"
    cohort_path = f"{_ATLAS_EVENT}_expanded_dev_config.json"
    coverage_path = f"{_ATLAS_EVENT}_expanded_dev_coverage.json"
    replay_path = f"{_ATLAS_EVENT}_expanded_dev_replay_config.json"
    raw_path = f"{_ATLAS_EVENT}_expanded_dev_replay_raw.json"
    config, parent_coverage, cohort, coverage, replay = (
        _load(root, path) for path in
        (config_path, parent_coverage_path, cohort_path, coverage_path, replay_path)
    )
    train = config["cohort"]["train"]
    history, horizon, stride = (config[key] for key in ("history_frames", "horizon_frames", "stride_ns"))
    return {
        "id": "atlas-t11-expanded-dev", "dataset": "ATLAS", "task_family": "T11",
        "stride_ns": stride, "observed_history_ns": config["history_ns"],
        "retained_history_frames": [history], "prediction_ns": config["horizon_ns"],
        "horizon_frames": horizon, "rollout_samples": config["rollout_samples"],
        "seeds": config["seeds"], "ridge": config["ridge"],
        "training_window_step_frames": config["training_window_step_frames"],
        "window_grid": {"first_end_frame": history - 1,
                        "spacing_frames": config["evaluation_window_step_frames"]},
        **_event_fields(parent_coverage["training_quantile_nm"],
                        round(config["threshold"]["dwell_ns"] / stride),
                        horizon, stride, config["scoring"]["primary"]),
        "tracks": {
            "train": _track("training", (
                _replica(atlas_groups[system], replica, 300) for system in train["systems"]
                for replica in train["replicas"]
            )),
            "validation_unseen": _track("development", (
                _replica(row, cohort["replica"], 300) for row in cohort["cohort"]
            )),
        },
        "controls": replay["controls"], "coverage": {"validation_unseen": coverage["totals"]},
        "raw_path": raw_path, "sources": _sources(
            raw_path, config_path, parent_coverage_path, cohort_path, coverage_path, replay_path
        ),
    }


def _mdcath_distance(root):
    config_path, selection_path, raw_path = (
        f"{_MDCATH_DISTANCE}_{part}.json" for part in ("config", "selection", "raw")
    )
    config = _load(root, config_path)
    _load(root, selection_path)
    stride, horizon = config["native_stride_ns"], config["prediction_ns"]
    train_temp, val_temp = (config["temperatures"][key] for key in ("train", "validation"))
    tracks = {
        "train": _track("training", (_replica(row, 0, train_temp) for row in config["cohort"]["train"])),
        "validation": _track("development", (
            _replica(row, 0, val_temp) for row in config["cohort"]["validation"]
        )),
    }
    for temperature in config["temperatures"]["test"]:
        tracks[f"test_{temperature}"] = _track("historical_test", (
            _replica(row, 0, temperature) for row in config["cohort"]["test"]
        ))
    horizon_frames = round(horizon / stride)
    return {
        "id": "mdcath-t01-p4", "dataset": "mdCATH", "task_family": "T01",
        "stride_ns": stride, "observed_history_ns": config["observations_ns"],
        "retained_history_frames": config["retained_history_frames"], "prediction_ns": horizon,
        "horizon_frames": horizon_frames, "rollout_samples": config["samples"],
        "seeds": [config["seed"]], "ridge": config["ridge"], "training_window_step_frames": 1,
        "window_grid": {"first_end_frame": round(config["observations_ns"] / stride),
                        "spacing_frames": config["eval_spacing_frames"], "source_frames": config["frames"]},
        "observable": _distance_observable(config["targets"]),
        "metric": {"name": "crps", "lead_count": horizon_frames, "semantics": config["primary"]},
        "controls": ["persistence", *config["candidate_mapping"]], "tracks": tracks,
        "raw_path": raw_path, "sources": _sources(raw_path, config_path, selection_path),
    }


def _mdcath_event(root):
    original_path = "results/v2/p3/mdcath_cohort_scale_config.json"
    grid_path = f"{_MDCATH_DISTANCE}_config.json"
    config_path, coverage_path, raw_path = (
        f"{_MDCATH_EVENT}_{part}.json" for part in ("config", "coverage", "raw")
    )
    original, config, coverage = (_load(root, path) for path in (original_path, config_path, coverage_path))
    stride = _load(root, grid_path)["native_stride_ns"]
    horizon = config["horizon"]
    return {
        "id": "mdcath-t11-p3", "dataset": "mdCATH", "task_family": "T11",
        "stride_ns": stride, "observed_history_ns": original["observations_ns"],
        "retained_history_frames": config["history_lengths"], "prediction_ns": horizon * stride,
        "horizon_frames": horizon, "rollout_samples": config["samples"],
        "seeds": [config["seed"]], "ridge": config["ridge"], "training_window_step_frames": 1,
        "window_grid": {"first_end_frame": config["window_starts"][0],
                        "spacing_frames": config["window_spacing_frames"], "source_frames": config["frames"]},
        **_event_fields(coverage["training_scale_nm"], config["event"]["dwell_frames"],
                        horizon, stride, config["scoring"]),
        "tracks": {
            name: _track(status, (
                _replica(row, row["replica"], config["temperature"])
                for row in config["cohort_records"][name]
            ))
            for name, status in (("train", "training"), ("validation", "development"))
        },
        "controls": ["training_event_climatology", "persistence", "target_only"],
        "coverage": {
            "train": {key: sum(row[key] for row in coverage["training_rows"]) for key in ("at_risk", "events")},
            "validation": coverage["validation_coverage"],
        },
        "raw_path": raw_path, "sources": _sources(raw_path, grid_path, original_path, config_path, coverage_path),
    }


def load_protocols(root: Path) -> tuple[dict, ...]:
    """Return the track and scoring metadata for the previously opened cohorts."""
    canonical = _load(root, _CANONICAL)["systems"]
    atlas_groups = {row["system"]: row for row in canonical if row["dataset"] == "ATLAS"}
    return (_atlas_distance(root), _atlas_event(root, atlas_groups),
            _mdcath_distance(root), _mdcath_event(root))


def _archived_atlas_distance(raw):
    for row in raw["scores"]:
        yield {"track": row["track"], "system": row["system"], "replica": row["replica"],
               "temperature_k": 300, "start": row["initial_end_frame"], "query": row["target"],
               "arm": row["arm"], "seed": row["seed"], "score": row["crps_nm"]}


def _archived_atlas_event(raw, protocol):
    replicas = {row["system"]: row["replica"] for row in protocol["tracks"]["validation_unseen"]["replicas"]}
    for row in raw["rows"]:
        cdf, truth = row["cdf"], row["truth"]
        yield {"track": "validation_unseen", "system": row["system"], "replica": replicas[row["system"]],
               "temperature_k": 300, "start": row["start"], "query": 0, "arm": row["arm"],
               "seed": row.get("seed"), "cdf": cdf, "truth": truth,
               "score": mean((predicted - observed) ** 2
                             for predicted, observed in zip(cdf, truth, strict=True))}


def _archived_mdcath_distance(raw, protocol):
    blocks = [("validation", 320, raw["validation"])]
    blocks.extend((f"test_{temperature}", int(temperature), block) for temperature, block in raw["test"].items())
    grid = protocol["window_grid"]
    for track, temperature, block in blocks:
        for name, systems in block["scores"].items():
            query, arm, history = name.split(":")
            for system, windows in systems.items():
                for index, scores in enumerate(windows):
                    start = grid["first_end_frame"] + index * grid["spacing_frames"]
                    yield {"track": track, "system": system, "replica": 0,
                           "temperature_k": temperature, "start": start, "query": int(query),
                           "arm": arm, "history": int(history), "score": mean(scores)}


def _archived_mdcath_event(raw):
    truth = {(row["split"], row["system"], row["replica"], row["start"]): row["truth"]
             for row in raw["windows"]}
    for track, key in (("train", "training"), ("validation", "validation")):
        for row in raw[key]:
            system, replica, start = (row[key] for key in ("system", "replica", "start"))
            yield {"track": track, "system": system, "replica": replica, "temperature_k": 320,
                   "start": start, "query": 0, "context_id": row["task"], "history": row["history"],
                   "subset": row["subset"], "cdf": row["cdf"], "truth": truth[track, system, replica, start],
                   "score": row["brier"]}


def iter_reference_scores(root: Path, protocol: dict) -> Iterator[dict]:
    """Read archived window scores or CDFs. Continuous sample paths were not retained."""
    raw = _load(root, protocol["raw_path"])
    if protocol["id"] == "atlas-t01-p2":
        return _archived_atlas_distance(raw)
    if protocol["id"] == "atlas-t11-expanded-dev":
        return _archived_atlas_event(raw, protocol)
    if protocol["id"] == "mdcath-t01-p4":
        return _archived_mdcath_distance(raw, protocol)
    if protocol["id"] == "mdcath-t11-p3":
        return _archived_mdcath_event(raw)
    raise ValueError(f"unknown historical protocol: {protocol['id']}")
