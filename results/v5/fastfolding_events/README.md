# Goal 4.1 preflight checkpoint

This directory is incomplete research work, not the final audit.

`inventory_preflight_v1.json` records a fresh streaming SHA-256 check of all
12 existing cache files against the previous provenance manifest. All match.
Reading bytes for identity does not validate coordinates or physical clocks.
No coordinate arrays, confirmation outcomes, or predictive-model scores were
opened by the preflight. No data were transformed or downloaded.

The cache producer asserts a universal 200 ps interval based on a sibling
CLN025 export. This is insufficient evidence for all source trajectories.
The existing `prism/v2/fastfolding_clock_link.py` verifies time-labelled
sidecars against PDB atom identity and distance geometry and can be reused.
Its two regression tests passed (0.21 s) at this checkpoint.

Remaining work, in dependency order:

1. Inventory static sequences and source lineage; resolve overlap with sealed
   confirmation components and freeze grouped development/evaluation roles
   before reading dynamic coordinates.
2. Trace per-source physical clock metadata and frame indices. Audit cache
   topology correspondence, finite values, adjacent-residue geometry,
   rigid-body motion and boundary artifacts. Preserve unknown statuses.
3. Register executable observables, training-only basin calibration, regional
   events, dwell times, recrossing, episode independence and censoring before
   scoring pathway families. Freeze spec and local Git checkpoint.
4. Run coverage and all five candidate classes for each trajectory and protein;
   retain missing values and reasons for unverified clocks or sealed sources.
5. Run existing and new regression tests, write the final gate-by-gate report,
   commit and push completed evidence to research/prism-v2-benchmark.

No gate A–E is claimed satisfied here. No Goal 4.2 work is authorized by this
checkpoint. Runtime and CPU cost are recorded in the JSON; GPU/training and
download costs are zero. Preserve prior negative results and `.claude/` files.

## Episode extractor checkpoint

`prism/v2/fastfolding_events.py` implements frame-index episode extraction,
with labels 0/1 for basins, -1 for intermediate and -2 for missing/invalid.
This interface does not define physical basin thresholds. Those must still be
registered before real coverage scoring. Destination entry requires consecutive
basin dwell; a brief origin return resets departure. Missing data censor the
current observation and discard the origin. A new qualified origin is required
across every gap. No overlapping-window sampling is used.

`tests/test_v5_fastfolding_events.py` covers known passages, recrossing,
repeated origin visits, gaps, unresolved starts, right censoring, nonoverlap
and invalid inputs. Together with existing audit and clock-link unit tests:
15 passed in 0.28 seconds. The initial missing-module test run failed at
collection before implementation. These checks do not establish real-data
coverage, statistical independence, physical timing, or leakage prevention.
The full regression suite remains pending. No trajectory coordinates were
read at this checkpoint.

## Geometry evaluator checkpoint

`geometry_observables` now computes native-contact Q (reference distance
<0.8 nm, sequence separation >=4, formation <=1.2 reference distance),
equal-mass C-alpha Rg, proper-rotation aligned RMSD, sequence-third internal
Q, the three inter-third Q values, and per-third mean i-to-i+3 C-alpha
distance. Empty contact sets yield NaN. Sequence thirds are deterministic
candidate regions, not atomistic secondary-structure assignments. A separately
registered native reference is required; cache reference naming alone does not
validate native status. These implementation constants are not yet a frozen
real-data transition spec. The contact definition is a proposed Goal 4.1
audit observable, not a change to any previously registered task metric.

New tests check translation/rotation invariance, reflection rejection,
analytical Rg, contact formation thresholds, regional masks, absent contacts
and invalid inputs. The two initial new tests failed before implementation;
the final combined event/audit/clock test invocation passed 22 tests in 0.38 s.
No physical trajectory observations or coverage results have been computed.

## Static screening checkpoint (incomplete)

`python -m scripts.v5_fastfolding_static_screen` hashes all opened static
reference PDBs and validates canonical sequence hashes. It supplements the
existing transitive canonical groups and PDB identities with exact substring
checks and a fresh MMseqs2 search of 12 FastFolding references against all
available canonical sequences and each other (30% identity, 75% bilateral
coverage). It opens no coordinate trajectories or confirmation outcomes.

The canonical manifest includes 100 mdCATH systems absent from the verified
5298-entry FASTA. Initial execution exposed this as a KeyError; the revised
screen records every missing ID and blocks all 12 trajectories from dynamic
access until completion. None of the available sequences links to sealed
members, but incomplete screening is NOT evidence of no overlap. The first
attempt also exposed that importing prepare_splits transitively requires
h5py, unavailable in the current interpreter. The static FASTA validation
is therefore local to this script and needs no trajectory-reading imports.

`static_screen_v1.json` stores static input hashes, sequences, components,
raw search hits, missing IDs, code version and measured wall/CPU time. The
successful incomplete-screen run took 4.52 s wall time; MMseqs subprocess
CPU is not included in the parent-process CPU measurement. No downloads,
training, or GPU use occurred. This artifact does not freeze train/test
roles or satisfy leakage prevention until the 100 missing static sequences
are supplied from local topology and the complete screen is rerun.

## Complete static screening and provisional grouped roles

The 100 missing sequences have now been read from local HDF5 static topology
fields (`pdbProteinAtoms`, atom/residue count attributes), with every sequence
checked against its canonical hash. No dynamic HDF5 dataset was read.
`static_screen_v1.json` now covers all canonical entries, retains input hashes,
and finds no sealed-component overlap. The earlier incomplete result remains
in Git commit 31ba003. Complete screening took 17.66 s wall time.

`source_roles_v1.json` groups connected sequence/source components before any
trajectory coordinate reads, assigning a deterministic 60% of components to
training/development and the rest to coverage evaluation. These assignments
must be merged/refrozen if provenance reveals additional common lineage;
they do not certify independent replicas or unseen proteins. Basin fitting
must never use the evaluation components. Existing confirmation sets stay
sealed, including their dynamic trajectories.

Installed h5py 3.16.0 from a verified-size 5,400,417-byte wheel; see the download
ledger. The local HDF5 files and large trajectory caches were not copied.
Added cache-mutation regressions; combined targeted suite: 24 passed in 0.37 s.
Per-source clock/index integrity, basin registration and real coverage remain
pending; no acceptance gate or candidate admission is claimed.

## Full-cache integrity audit in progress

`python -m scripts.v5_fastfolding_integrity` scans all cached frames in bounded
chunks for finite coordinates, adjacent C-alpha distances (diagnostic range
0.25–0.50 nm), raw/centered/COM steps, all source filename indices, and five
fixed raw-PDB/cache topology-coordinate comparisons per trajectory. No repairs
are made. Centered steps retain rotation. PBC remains unresolved without box
metadata; large raw displacements alone do not diagnose discontinuity.

At this checkpoint the process is running (unified exec session 1170), writing
`integrity_v1.json` after each trajectory. That partial output is not yet a
12-trajectory audit and is deliberately not committed until the run completes.
The first source 1FME-0 has 1,114,545 finite frames, complete source indices,
no flagged adjacent-residue distances, and five matching raw/cache samples.
Its physical clock remains unverified. Targeted regressions including the new
source-index and abnormal-geometry tests: 26 passed in 1.24 s. Revalidate the
live process before resuming; never restart solely because observation times
out. The source scan is I/O limited (first trajectory 71 s wall time).

## Timestamp inventory in progress

`python -m scripts.v5_fastfolding_clock_inventory` is running in unified exec
session 37509. It inventories all explicit timestamp filenames under the
existing preprocessedfold root, checks their mapping against the previously
registered 10000-index-offset/200-ps protocol, and tests five predetermined
source/sidecar geometry and topology anchors for each possible source alias.
It records both rejected links and successful partial links. An anchor match
is deliberately not extrapolated into a full-source clock or valid duration.
The reference PDB title identifies MDAnalysis frame 0; native status must be
verified separately. Files in a directory named native are not by themselves
sufficient evidence of a physically validated native reference.

Integrity session 1170 remains live and has completed 6/12 trajectories at
this checkpoint. Partial integrity output remains uncommitted. Targeted unit
suite with registered basin predicates: 27 passed in 0.54 s. Full regression
suite has not run; current interpreter lacks mdtraj, scikit-learn and joblib.
No new downloads in this checkpoint.

## Executable pathway definitions checkpoint

`regional_pathway` now provides first dwell-qualified regional formation order
(region 0, region 2, tied or unresolved) and competing intermediate entry,
with intermediate membership required for the complete entry dwell. This
function consumes exactly one pre-extracted episode, not overlapping windows.
Missing observations interrupt dwell. `target_bin` implements the fixed,
zero-origin Q/RMSD comparability bins from the registered specification.
Synthetic known-order, tie, censoring, intermediate masking and invalid-target
cases pass; the three new tests first failed before implementation.

Fresh full regression after this change: 636 passed in 21.89 s; see
regression_pathways_v1.json and its log. Source hashes identify the tested code
before this checkpoint commit. Existing 633-test evidence remains preserved.
Integrity session 1170 and clock session 37509 are still live; integrity has
9 completed records. Their unverified results do not yet establish physical
event counts. No new downloads occurred at this checkpoint.

## Coverage assembly guard checkpoint

`scripts/v5_fastfolding_event_audit.py` can assemble explicit unmeasured
coverage and all five candidate classes when complete source audits establish
that full physical clocks remain unresolved. It rejects missing/duplicate
source records, stale source-role screens, sealed components and any resolved
clock needing actual event scoring. This is an unresolved-record assembler,
not a substitute for real event extraction on a physically valid source.
Event counts, occupancy, time distributions, censoring and ESS remain null;
none is converted to zero. Cache/reference hash failures override clock
status. Four new regression tests passed in 0.05 s after first failing with a
missing-module error. Coverage generation has NOT run because input audits
are still live; no candidate table or coverage results are claimed here.

Integrity has now completed 10/12 sources; GTT-0 source scan took 206.58 s.
Clock inventory is still scanning explicit timestamp exports. Both live
processes were re-polled, without restarting either on observation timeout.

## Clock inventory terminal and native-reference provenance

Timestamp inventory session 37509 completed in 634.09 s wall time. All nine
aliases contain filenames violating the old uniform clock mapping, so this
first inventory skipped anchor matching for every alias. This establishes a
problem with full-clock extrapolation, not an absence of valid timestamped
subsets. A follow-up must verify consistent anchors and characterize the
violating filenames. Do not claim the existing certified short windows are
invalid solely from the full-directory result.

Located local FoldFlow experimental-reference inputs and find_native.py.
The latter selects near-experimental MD frames from target trajectories;
those min_RMSD products must not define evaluation-native references.
`native_inventory_v1.json` records direct static-reference candidate sequences,
coordinates, hashes, exact matches and genuine variants. Experimental identity
and modified-residue correspondence still require explicit verification.

Corrected static screening to normalize HSD/HSE/HSP and HID/HIE/HIP to H.
The original parser had encoded noncanonical histidine names as X. Repeated
full static screening finds the same connected components and no sealed
members; grouped roles were revalidated before event fitting/scoring (none
has occurred). NLE remains nonstandard, not silently converted. Added a
histidine-alias regression; targeted event/coverage suite: 28 passed in 0.53 s.
All earlier static outputs remain recoverable in Git history. Integrity
session 1170 is still live, with 11/12 trajectories complete.

## Completed integrity, partial clocks and motion diagnostics

Integrity session 1170 completed normally: 12 sources, 20,764,978 cached frames,
all finite, no missing/extra raw indices, no flagged adjacent C-alpha distances,
all hashes matching provenance. Wall time 1255.06 s; parent CPU 155.37 s.
Raw topology/cache coordinate correspondence remains sampled at five indices
per source. No complete raw-source topology or PBC certification is implied.
The run began before histidine screening correction; the corrected screen
retains the same connected source components and no sealed overlap.

`clock_anchors_v1.json` supplements the whole-directory timestamp inventory:
1FME-1 and CLN025 have matching exact-time geometry/topology anchors; other
tested mappings fail or lack files. Sampled anomalous filenames often have a
normal-timestamp sibling at the same numeric export index. Full-source clock
remains unverified even where anchors succeed. Fixed the clock-link parser's
histidine aliases and added a regression; BBL anchors still fail backbone
identity and cannot be accepted on alias name alone.

`rigid_motion_v1.json` records raw, COM, centered and proper-rotation-aligned
motion on 100 fixed adjacent pairs per source. Alignment is temporary analysis,
not a rewrite of cached coordinates. No data-dependent event selection occurs.
Fresh complete regression: 642 passed in 16.95 s. No new downloads or training.
Next: characterize accepted clock subsets, determine whether registered physical
episodes can be scored there, then generate coverage/registry and final report.

## Verified physical short-window scoring

`subset_spec_v1.json` was committed at 50f5ab1 before new event scoring.
`python -m scripts.v5_fastfolding_subset_events` reverified all 910 raw frames,
clock sidecars and cached coordinates in the ten previously frozen windows.
No window was selected or omitted based on the new event results. Static
experimental-reference candidate coordinates (not selected MD min_RMSD frames)
were used, with the fixed registered basin predicates. No parameters were fit.

All ten windows verify: CLN025 has eight 18 ns windows (144 ns) and 1FME-1 two
18 ns windows (36 ns). Under the new rules both directions have zero completed
transitions. All qualified-origin observation intervals end right censored.
Intermediate occupancy, raw per-frame observables/labels, dwell runs and full
frame hashes are in subset_events_v1.json. Empty regional contact sets export
JSON null, not a false zero. This is a 180 ns verified subset, not full-source
exposure, independent replicas, statistical ESS, or a task-admission result.
The initial run took 33.90 s wall and 4.09 s CPU; a repeat after correcting
standard JSON serialization is recorded in the delivered JSON.

The unresolved full-source assembler now also ran successfully, creating
coverage_v1.json for all 12 sources/8 proteins and candidate_tasks_v1.csv with
40 records (all five classes per protein). Those records intentionally retain
null full-source metrics and INVALID_PHYSICAL_CLOCK screening status. They
must be supplemented with the separately scoped verified-subset evidence in
the final report; neither unknown nor censored counts may be reported as a
full-source zero. Fresh full regression: 643 passed in 12.91 s. Final report,
requirement audit and push remain pending. No new downloads or training.

## Final negative audit delivery

Independent review identified censored-origin pathway selection, missing
both/neither entry accounting, unused target bins and stale partial-clock
statuses. All were corrected; a coverage-command runtime shadowing bug found
in review also received an end-to-end regression. Dwell revision1.1 requires
six observations to span1ns at200ps; revision1.2 retains all qualified-origin
observations, their censoring and first-state/branch records. Original outputs
are preserved in prior commits. Final full tests:648 passed in13.44s.

The final report and acceptance_audit_v1.json explicitly pass the five audit
gates as negative coverage ACCOUNTING. Whole-source physical event metrics
remain unmeasurable, not zero. The reverified180ns short subset contains zero
completed passages; its regional and censoring records are retained without
conditioning on completed folding. Full-source registry:40 candidates, none
eligible. Do not proceed to Goal4.2. Stage notes above are historical and do
not supersede the final report/acceptance artifact. Original raw data and cache
remain unchanged. No source dataset or weight download or neural research
training was performed; dependency download ledger stays below50MB.
