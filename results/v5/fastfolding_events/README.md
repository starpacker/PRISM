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
