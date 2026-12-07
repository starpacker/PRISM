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
