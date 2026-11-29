"""Instantiate and audit the registered T16 thermal-unfolding passage readout."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import h5py
import mdtraj as md
import numpy as np

from prism import data
from prism.v2.registry import TASKS
from prism.v2.taskspec import Prediction
from prism.v3 import t16_unfolding as unfold
from prism.v3.t11_gyration_shape import measure
from prism.v3.t15_native_contacts import native_edges, project
from scripts import train_mdcath_instability as parent
from scripts import v3_audit_atlas_q3_contact as io
from scripts import v3_mdcath_t15_native_contacts as t15


DEST = t15.DEST.with_name("mdcath_v3_t16_unfolding_v1")
CONFIG, TRAIN, DEVELOPMENT, LABELS, SUMMARY, AUDIT = (DEST / p for p in (
    "config.json", "train.json.gz", "development.json.gz", "labels.json.gz", "summary.json", "audit.json"))
STAGES = ("train", "development")
ORIGINS = (2, 52, 102, 152, 202)
HORIZONS = (20, 50, 100, 200)
EVENT = (.65, 1.10, .35)
NATIVE = (.80, 1.05, .25)
PRIMARY = (450, 100)
DWELL = 5
WIDTH = 3
TRACKS = ("fit", "calibration", "unseen", "replica4")
COMPONENTS = ("q", "rg", "dssp")


def file_tag(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def registration():
    cohort, cfg, root, digest = parent.protocol()
    prior = t15.config()
    confirm = t15.coverage._reference_file("data/splits/relational_confirmation.json")
    sealed = set(t15.registered_groups(json.loads(confirm)))
    fitting, calibration = set(prior["fit_clusters"]), set(prior["calibration_clusters"])
    if (len(fitting), len(calibration), len(sealed)) != (128, 32, 120) or fitting & calibration:
        raise ValueError("T16 requires the frozen T15 training/calibration cohorts")
    membership = [{r["cluster"] for r in cohort[a]} for a in ("train", "validation", "test")]
    seen, unseen, historical_test = membership
    if (fitting | calibration != seen or len(unseen) != 24 or len(historical_test) != 24
            or seen & unseen or (seen | unseen) & historical_test
            or (seen | unseen | historical_test) & sealed):
        raise ValueError("T16 cohort overlaps historical or relational confirmation")
    all_original = [r for track in ("train", "validation", "test") for r in cohort[track]]
    if len({r["system"][:4] for r in all_original}) != len(all_original):
        raise ValueError("T16 accession uniqueness changed")
    train = [("fit" if r["cluster"] in fitting else "calibration", r, cfg["train_replicas"])
             for r in cohort["train"]]
    development = [("unseen", r, [4]) for r in cohort["validation"]]
    development.extend(("replica4", r, [4]) for r in cohort["train"][64:88])
    return root, digest, sha256(confirm).hexdigest(), cfg["temperatures"], dict(train=train, development=development)


def freeze():
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    task = next(row for row in TASKS if row.id == "T16")
    root, digest, confirmation, temperatures, rows = registration()
    if task.prediction != "first_passage" or task.horizon_ns != (20., 200.):
        raise ValueError("T16 family no longer matches the preregistered contract")
    for horizon in HORIZONS:
        Prediction(task.prediction, horizon, threshold=0., direction="above", dwell_ns=DWELL)
    source_paths = (Path(__file__), Path(unfold.__file__), Path("prism/v2/taskspec.py"),
        Path("prism/v2/registry.py"), Path("prism/data.py"), Path("prism/v3/t11_gyration_shape.py"),
        Path("prism/v3/t15_native_contacts.py"), Path(parent.__file__), t15.CONFIG)
    fingerprints = {str(p.resolve().relative_to(Path.cwd())): io.DIGEST(p) for p in source_paths}
    roster = {phase: [
        dict(track=track, identity=case["system"], cluster=case["cluster"], replicas=replicas,
             file=case["file"], file_stat=file_tag(root/case["file"]))
        for track, case, replicas in values] for phase, values in rows.items()}
    io.WRITE(CONFIG, dict(commit=io.support.git("rev-parse", "HEAD"), sources=fingerprints,
        dependency_versions=dict(numpy=np.__version__, mdtraj=md.__version__, h5py=h5py.__version__),
        task=task.id, task_status_in_base_registry=task.status, metric="identifiable-onset CDF Brier",
        fixed_cohort_hash=digest, confirmation_hash=confirmation, roster=roster, temperatures=temperatures,
        stride_ns=1, observed_frames=WIDTH, origins=ORIGINS, horizons=HORIZONS, primary=PRIMARY,
        event_thresholds=EVENT, native_thresholds=NATIVE, dwell_frames=DWELL,
        minimum_event_clusters=dict(fit=12, calibration=5, unseen=8, replica4=8),
        reference="One static embedded protein PDB, atom aligned through the stored PDB and PSF ordering. "
                  "C-alpha edges require sequence-index separation >=4 and static distance <0.8 nm. "
                  "Q is the fraction of those edges with separation <0.8 nm in each generated or native frame. "
                  "Rg uses all protein PSF masses and divides by the static value. H/G/I and E/B are two "
                  "regular DSSP classes measured on N/CA/C/O with verified peptide-chain breaks. "
                  "Loss is the fraction of static regular residues that no longer have their native class.",
        condition="All three legal prefix frames must satisfy Q>0.80, relative Rg<1.05 and DSSP loss<0.25. "
                  "Each of five consecutive future frames must simultaneously satisfy Q<0.65, relative "
                  "Rg>1.10, DSSP loss>0.35. First onset is reported only after full dwell confirmation. "
                  "An origin is fixed on the physical clock. Eligibility uses only that origin's prefix.",
        censoring="Observe each horizon or terminate at the available end of trajectory. Record partial "
                  "event evidence if dwell is confirmed. Otherwise report last identifiable onset lead and "
                  "whether follow-up ended administratively, ended early or cannot confirm any onset.",
        scope="Initial T16 protocol and coverage audit. Warm-temperature controls are descriptive. "
              "Thresholds are frozen before measuring event incidence. The physical first-passage adapter "
              "uses existing passage semantics without changing the public grammar or any existing task. "
              "Old test and final confirmation remain sealed. This is a measurement on simulated structures."))


def registered():
    cfg = json.loads(CONFIG.read_bytes())
    if any(io.DIGEST(Path(name)) != digest for name, digest in cfg["sources"].items()):
        raise ValueError("T16 frozen source or evaluator changed")
    root, digest, sealed, temperatures, rows = registration()
    if (digest, sealed, temperatures) != (cfg["fixed_cohort_hash"], cfg["confirmation_hash"], cfg["temperatures"]):
        raise ValueError("T16 group source contract changed")
    return cfg, root, rows


def backbone_reference(records, keys, xyz, bonds):
    """Use named backbone atoms and PSF peptide connectivity for static and dynamic DSSP."""
    rows = {}
    for i, (key, line) in enumerate(zip(keys, records, strict=True)):
        name = line[12:16].strip()
        atoms = rows.setdefault(key, {})
        if name in atoms:
            raise ValueError("T16 found duplicate atoms in the static residue addresses")
        atoms[name] = i
    chain_pairs = {tuple(sorted(pair)) for pair in bonds}
    topology = md.Topology()
    take, names = [], []
    previous = None
    for key, residue_atoms in rows.items():
        try:
            oxygen = residue_atoms["O"] if "O" in residue_atoms else residue_atoms["OT1"]
            selected = [residue_atoms[k] for k in ("N", "CA", "C")] + [oxygen]
        except KeyError as exc:
            raise ValueError("T16 requires all named DSSP backbone atoms") from exc
        if previous is None or tuple(sorted((previous, selected[0]))) not in chain_pairs:
            chain = topology.add_chain()
        residue = topology.add_residue(records[selected[1]][17:20].strip(), chain)
        for name, element in zip(("N", "CA", "C", "O"),
                (md.element.nitrogen, md.element.carbon, md.element.carbon, md.element.oxygen), strict=True):
            topology.add_atom(name, element, residue)
        take.append(selected)
        names.append(":".join(key))
        previous = selected[2]
    take = np.asarray(take)
    classes = dssp_codes(md.compute_dssp(md.Trajectory(xyz[None, take.ravel()], topology), simplified=True))[0]
    return take, topology, classes, names


def dssp_codes(labels):
    labels = np.asarray(labels).astype("U2")
    return np.select([np.isin(labels, ("H", "G", "I")), np.isin(labels, ("E", "B"))], [1, 2], 0)


def read_one(job):
    cfg, root, case, identity = job
    start = perf_counter()
    path = root/identity["file"]
    if file_tag(path) != identity["file_stat"]:
        raise ValueError("T16 trajectory changed after source registry freeze")
    rep = data.inspect_mdcath(path, cfg["temperatures"][0], identity["replicas"][0])
    masses, _, bonds = data.atom_metadata(rep)
    if (rep.system, rep.n_residues, rep.dt_ns) != (identity["identity"], case["n_residues"], cfg["stride_ns"]):
        raise ValueError("T16 differing source identity, sequence or stride")
    frame_limit = max(cfg["origins"]) + max(cfg["horizons"]) + 1
    output = []
    with h5py.File(path, "r") as file:
        domain = data.md_group(file)
        records = data.mdcath_pdb_records(domain)
        reference = np.asarray([[float(line[i:i+8]) for i in (30, 38, 46)] for line in records]) * .1
        atom_ids, topology, ref_dssp, names = backbone_reference(records, data.md_residue_keys(records),
                                                                  reference, bonds)
        ca = atom_ids[:, 1]
        if not np.array_equal(ca, np.asarray(case["backbone"])[:, 1]):
            raise ValueError("static T16 C-alpha addresses disagree with the registered source")
        edges, _ = native_edges(reference[ca])
        regular = ref_dssp != 0
        rg_reference = float(measure(reference[None], masses)[0][0])
        physical = dict(
            native_edge_addresses=[[names[i], names[j]] for i, j in edges],
            reference_regular=[[names[i], int(ref_dssp[i])] for i in np.flatnonzero(regular)],
            reference_rg_nm=rg_reference)
        for temperature in cfg["temperatures"]:
            for replica in identity["replicas"]:
                trace = domain[str(temperature)][str(replica)]
                coords, archived_ss, archived_radius = (trace[name] for name in ("coords", "dssp", "gyrationRadius"))
                if (coords.shape != (int(trace.attrs["numFrames"]), rep.n_atoms, 3)
                        or coords.attrs.get("unit") != "Angstrom" or archived_radius.attrs.get("unit") != "nm"
                        or archived_ss.shape != (len(coords), len(names)) or archived_radius.shape != (len(coords),)):
                    raise ValueError("native T16 data arrays do not share the registered time grid")
                available = min(len(coords), frame_limit)
                row = {k: identity[k] for k in ("track", "identity", "cluster")}
                row.update(temperature=temperature, replica=replica, frames=available, original_frames=len(coords))
                if not len(edges) or not regular.any() or not rg_reference > 0:
                    row.update(failure="empty_static_support", values=[], reference=physical)
                    output.append(row)
                    continue
                xyz = coords[:available] * .1
                rg, _ = measure(xyz, masses)
                counts, _ = project(xyz[:, ca], edges, {})
                computed = dssp_codes(md.compute_dssp(md.Trajectory(xyz[:, atom_ids.ravel()], topology), simplified=True))
                loss = np.mean(computed[:, regular] != ref_dssp[regular], axis=1)
                if np.any((counts < 0) | (counts > len(edges))) or not np.isfinite(loss).all():
                    raise ValueError("T16 generated invalid physical readout")
                audited = np.unique(np.clip([0, 2, 20, 100, available-1], 0, available-1))
                src = dssp_codes(archived_ss[audited])
                rg_delta = abs(rg[audited] - archived_radius[audited])
                row.update(failure=None, values=np.column_stack((counts/len(edges), rg/rg_reference, loss)).tolist(),
                           archive_audit=dict(check_frames=audited.tolist(), mean_abs_rg_nm=float(rg_delta.mean()),
                                              max_abs_rg_nm=float(rg_delta.max()),
                                              dssp_disagreements=int((src != computed[audited]).sum()),
                                              dssp_audited=int(src.size)))
                output.append(row)
        atom_residues = data.md_residue_keys(records)
        physical["dssp_backbone_atom_addresses"] = [[
            ":".join((*atom_residues[j], records[j][12:16].strip())) for j in ids] for ids in atom_ids]
    if file_tag(path) != identity["file_stat"]:
        raise ValueError("T16 source changed during read-only native projection")
    return dict(identity=identity["identity"], reference=physical, trajectories=output), perf_counter()-start


def project_stage(stage, workers):
    cfg, root, roster = registered()
    io.committed(CONFIG)
    jobs = []
    for (track, case, reps), fingerprint in zip(roster[stage], cfg["roster"][stage], strict=True):
        if (track, case["system"], case["cluster"], reps) != (
                fingerprint["track"], fingerprint["identity"], fingerprint["cluster"], fingerprint["replicas"]):
            raise ValueError("T16 native roster changed")
        jobs.append((cfg, root, case, fingerprint))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(read_one, jobs))
    return [r for r, _ in result], sum(t for _, t in result)


def project_native(stage, workers):
    start = perf_counter()
    rows, worker_s = project_stage(stage, workers)
    dest = TRAIN if stage == "train" else DEVELOPMENT
    io.seal(dest, dict(config=io.DIGEST(CONFIG), rows=rows, wall_s=perf_counter()-start, worker_s=worker_s))


def compiled_labels(cfg, rows):
    output = []
    for domain in rows:
        for row in domain["trajectories"]:
            path = np.asarray(row["values"])
            failed = row["failure"] is not None
            for origin in cfg["origins"]:
                prefix_available = not failed and origin < len(path)
                eligible = prefix_available and unfold.eligible(
                    path[origin + 1 - cfg["observed_frames"]:origin + 1], cfg["native_thresholds"])
                for horizon in cfg["horizons"]:
                    base = {k: row[k] for k in ("track", "identity", "cluster", "temperature", "replica")}
                    base.update(origin=origin, horizon=horizon, prefix_available=prefix_available, eligible=eligible)
                    if not eligible:
                        status = "invalid_reference" if failed else ("missing_prefix" if not prefix_available else "out_of_risk")
                        output.append(base | dict(status=status))
                        continue
                    earliest = origin + 1 - cfg["observed_frames"]
                    outcome = unfold.window_outcomes(path[earliest:origin+1], path[origin+1:origin+horizon+1],
                         cfg["event_thresholds"], cfg["native_thresholds"], horizon, cfg["dwell_frames"])
                    output.append(base | outcome)
    keys = [tuple(r[k] for k in ("track", "identity", "temperature", "replica", "origin", "horizon")) for r in output]
    if len(set(keys)) != len(keys):
        raise ValueError("T16 registered origins lost uniqueness")
    return output


def summarize(cfg, labels, sources):
    groups = defaultdict(list)
    for row in labels:
        groups[row["track"], row["temperature"], row["horizon"]].append(row)
    out = {}
    for (track, temperature, horizon), rows in groups.items():
        counts = Counter(r["status"] for r in rows)
        events = [r for r in rows if r["status"] == "event"]
        available = [r for r in rows if r["eligible"]]
        complete = [r for r in available if r["available_frames"] == horizon]
        component = {symbol: sum(r["components"][i] is not None for r in available)
                     for i, symbol in enumerate(COMPONENTS)}
        out.setdefault(track, {}).setdefault(str(temperature), {})[str(horizon)] = dict(
            planned=len(rows), statuses=dict(counts), eligible=len(available), complete=len(complete),
            eligible_clusters=len({r["cluster"] for r in available}),
            event_clusters=len({r["cluster"] for r in events}),
            observed_event_windows=len(events), event_onset_count=len({
                (r["identity"], r["replica"], r["origin"]+r["event_lead"]) for r in events}),
            onset_median_ns=float(np.median([r["event_lead"] for r in events])) if events else None,
            component_windows=component,
            asynchronous_only=sum(r["asynchronous"] and r["status"] != "event" for r in available),
            complete_event_rate=sum(r["status"] == "event" for r in complete)/len(complete) if complete else None)
    t, horizon = map(str, cfg["primary"])
    gate = {a: out[a][t][horizon]["event_clusters"] >= n for a, n in cfg["minimum_event_clusters"].items()}
    archive = [r["archive_audit"] for domain in sources for r in domain["trajectories"] if not r["failure"]]
    return dict(cells=out, coverage_gate=gate, coverage_supported=all(gate.values()),
                audit=dict(trajectory_archive_checks=len(archive),
                           max_rg_disagreement_nm=max(a["max_abs_rg_nm"] for a in archive),
                           mean_trajectory_abs_rg_nm=float(np.mean([a["mean_abs_rg_nm"] for a in archive])),
                           dssp_disagreements=sum(a["dssp_disagreements"] for a in archive),
                           dssp_audited=sum(a["dssp_audited"] for a in archive)))


def checked_projections():
    cfg, _, _ = registered()
    paths = (TRAIN, DEVELOPMENT)
    io.committed(CONFIG, *paths)
    sources = [io.READZ(p) for p in paths]
    if any(s["config"] != io.DIGEST(CONFIG) for s in sources):
        raise ValueError("T16 reduced paths do not match the frozen protocol")
    return cfg, sources


def score():
    cfg, sources = checked_projections()
    start = perf_counter()
    reduced = [domain for source in sources for domain in source["rows"]]
    labels = compiled_labels(cfg, reduced)
    io.seal(LABELS, dict(config=io.DIGEST(CONFIG), rows=labels))
    io.WRITE(SUMMARY, summarize(cfg, labels, reduced) | dict(
        labels=io.DIGEST(LABELS), sources=[io.DIGEST(TRAIN), io.DIGEST(DEVELOPMENT)], wall_s=perf_counter()-start))


def verify(workers):
    cfg, sources = checked_projections()
    start = perf_counter()
    rebuilt = [project_stage(stage, workers)[0] for stage in STAGES]
    for rows, source in zip(rebuilt, sources, strict=True):
        if rows != source["rows"]:
            raise ValueError("T16 reference or native physical path replay failed")
    reduced = [domain for source in rebuilt for domain in source]
    labels = compiled_labels(cfg, reduced)
    if labels != io.READZ(LABELS)["rows"]:
        raise ValueError("T16 risk sets or onset labels failed replay")
    summary = json.loads(SUMMARY.read_bytes())
    for key, value in summarize(cfg, labels, reduced).items():
        if value != summary[key]:
            raise ValueError("T16 cohort summary failed replay")
    io.WRITE(AUDIT, dict(exact=True, trajectories=sum(len(r["trajectories"]) for r in reduced),
                        physical_frames=sum(d["frames"] for r in reduced for d in r["trajectories"]),
                        labels=len(labels), wall_s=perf_counter()-start))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", *STAGES, "score", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage in STAGES:
        project_native(args.stage, args.workers)
    elif args.stage == "verify":
        verify(args.workers)
    else:
        globals()[args.stage]()


if __name__ == "__main__":
    main()
