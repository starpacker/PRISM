# Goal 4.1 implementation plan

**Goal:** Complete the user-supplied FastFolding event and pathway coverage audit.
**Architecture:** Static provenance and sealed-source screening precede dynamic reads. Deterministic geometry feeds frozen basin and regional labels; a nonoverlapping episode extractor records completed and censored events. Coverage-only eligibility never reads model results.
**Tech stack:** Python, NumPy, pytest; existing local caches and clock-link verifier.
**Spec:** User attachment pasted-text-1.txt, Goal 4.1; RESEARCH_PLAN.md.

Constraints: read-only sources; no training, downloads, online logging, confirmation outcome reads, or Goal 4.2 execution. Preserve negative results. All unknown physical clocks remain explicit.

- [ ] Static sequence/source inventory and transitive homology screening against sealed roster. Freeze source-group roles before coordinate access.
- [ ] Per-source clock and index verification using local metadata and clock-link module; inspect topology, units, coordinate continuity and boundary artifacts.
- [ ] Implement `extract_episodes(labels, dwell_frames)` with synthetic tests for stable entry, recrossing rejection, repeated same-state visits, gaps, left/right censoring and nonoverlap. Preserve episode bounds and dwell/path lengths in frames; convert only with verified clocks.
- [ ] Implement deterministic Q, aligned RMSD, Rg, regional Q, interregion contacts and regional C-alpha geometry with rigid-transform regression tests.
- [ ] Freeze spec_v1.json and Git checkpoint before candidate-family scoring: basin fitting only on registered training sources; define intermediates, competing entry, ordering, initial-state comparability and static coverage thresholds.
- [ ] Run all permitted sources; write coverage_v1.json and all five candidate classes per protein in candidate_tasks_v1.csv, including negative/unresolved records.
- [ ] Run existing and new regression suite; record actual runtime, CPU/GPU cost, hashes, versions, transformations and failures. Produce report with all five gates and Goal 4.2 recommendation.
- [ ] Audit requirements against evidence, commit and push research/prism-v2-benchmark; return immutable links and per-protein table.

Review focus: gaps must split episodes; brief excursions must not become transitions; same-source overlapping windows are not independent; unverified clocks cannot produce physical dwell times; missing or sealed data cannot become zero-event observations.
