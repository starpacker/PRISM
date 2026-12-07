# Goal 4.1 FastFolding event and pathway coverage audit

Status: complete negative audit. No candidate is admitted; Goal 4.2 must not start.

All 12 cached sources (20,764,978 frames, 8 proteins) have explicit integrity and clock records. Full-source physical clocks remain unverified, so full-source event counts, rates, durations and ESS are null, not zero. Ten historical windows (910 frames, 180 ns) were reverified per frame and scored against separately stored static experimental-reference candidates. Their completed folding/unfolding counts are zero.

| Protein | Sources | Cached frames | Full-source clock | Verified subset (ns) | Subset F→U / U→F | Subset intermediate occupancy |
|---|---:|---:|---|---:|---|---:|
| 1FME | 2 | 1,625,195 | Unverified | 36.0 | 0 / 0 | 0.0000 |
| 2F4K | 1 | 627,907 | Unverified | — | Unmeasured | Unmeasured |
| 2JOF | 1 | 1,044,000 | Unverified | — | Unmeasured | Unmeasured |
| 2WAV | 2 | 2,150,146 | Unverified | — | Unmeasured | Unmeasured |
| A3D | 2 | 3,535,447 | Unverified | — | Unmeasured | Unmeasured |
| CLN025 | 1 | 534,743 | Unverified | 144.0 | 0 / 0 | 0.1058 |
| GTT | 2 | 5,686,712 | Unverified | — | Unmeasured | Unmeasured |
| NTL9 | 1 | 5,560,828 | Unverified | — | Unmeasured | Unmeasured |

The subset is not a random or exhaustive sample of the full trajectory. Its occupancy must not be extrapolated. Disjoint windows are not independent mother trajectories. Independent episode counts and ESS remain unresolved. All ten qualified-origin observations are right censored (subset censoring rate 1.0); there are no completed transition-path durations. Raw observables, labels, dwell spans, censoring and frame hashes are retained. CLN025 sequence thirds have no intraregional native contacts, so its regional labels are unresolved rather than zero.

## Candidate screening

The registry contains all five requested classes for each of eight proteins: folding first passage, unfolding first passage, competing intermediate entry, ordered regional contact formation and comparable-target pathway branching. All 40 full-source entries are INVALID_PHYSICAL_CLOCK. This is screening, not formal task admission. Verified-subset first passage is INSUFFICIENT_EVENTS; CLN025 regional pathways are LABEL_UNRESOLVED. No candidate was ranked by predictive performance.

## Integrity, reference and physical-clock findings

- All cache SHA-256 values match the original provenance; source filename indices are complete. All cached coordinates are finite, with no adjacent Cα diagnostic violations. Raw topology/coordinate correspondence was checked at five fixed indices per source, not every raw PDB.
- Raw PDB coordinates are Å; the original cache producer converts by 0.1 to float16 nm. Original sources/cache were never rewritten. Temporary centering and proper-rotation alignment only support geometric diagnostics. Box metadata are absent from the cache; absence of bond anomalies is not a full PBC certificate.
- Full timestamp directories violate the previously assumed index-offset/200 ps mapping. Successful anchors for 1FME-1 and CLN025 verify individual frames only. 1FME-0/NTL9 candidate anchors disagree geometrically; BBL candidates disagree in backbone identity. Off-grid samples can have a same-index normal-time sibling, so numeric export indices alone are not unique clocks.
- No clock is inferred from frame count or paper trajectory duration. Previously certified short windows were reverified individually and retain their scope.
- MDAnalysis frame-0 topology references are not automatically native structures. Local FoldFlow static experimental-reference candidates were separately inventoried. Target-trajectory min_RMSD reference selection was excluded. 2JOF/GTT contain sequence variants; 2F4K has nonstandard NLE. Native accession/source provenance remains a documented local limitation.
- CHARMM/AMBER histidine aliases were corrected in static sequence and clock parsing, and the complete sealed-source screen rerun. Connected components and grouped roles remained unchanged; no sealed native trajectory was opened.

## Definitions, censoring and leakage

Fixed Q/RMSD basin predicates, physical dwell, recrossing, gaps, intermediate entry, regional order and fixed initial-target bins are versioned in spec_v1.json. There was no fitting of thresholds, normalization or statistical rules on evaluation or confirmation data. Training/evaluation source-component roles were frozen before event scoring; no independent-replica or unseen-protein success is claimed.

Acceptance audit corrected the physical dwell off-by-one: at 200 ps, six observations are required for a first-to-last span of at least 1 ns. Revision 1.1 tightens the original five-observation rule without changing basin or admission thresholds. Original results remain in bc6fc2e; the corrected rule was committed in d2f5537 before rerunning. Residence durations now report observed first-to-last spans and retain boundary censoring. Revision 1.2 incorporates independent review corrections: regional events are scored on every qualified unfolded-origin observation, including censored ones, from qualification rather than last departure. BOTH/NEITHER first intermediate outcomes and later exclusive entries remain separate. Actual fixed target-bin/branch/censoring records are retained; no bins were fit on evaluation data. Folding-observation censoring is distinct from unresolved regional order (the regional function’s right_censored field).

## Gate decisions

| Gate | Current decision | Evidence / limit |
|---|---|---|
| 4.1-A | PASS for explicit status accounting | 12 integrity and clock records; physical validity is unresolved, not certified |
| 4.1-B | PASS for implementation tests | Synthetic basins, physical dwell, recrossing, gaps, censoring, order and binning tests |
| 4.1-C | PASS for complete negative coverage accounting | All 12 sources / 8 proteins have every requested metric field with explicit unknown reasons; 180 ns independently clock-reverified short-window measurements are separately scoped. This does not certify full-source rates |
| 4.1-D | PASS for current screening | Only static provenance and coverage prerequisites used; no model performance or confirmation outcomes |
| 4.1-E | PASS at latest test run | 648 tests passed in 13.44 s; tested source hashes and complete log retained in regression_delivery_v1.json |

## Measured resource use

- Full-cache/source-index scan: 1255.06 s wall, 155.37 s parent CPU.
- Whole timestamp-directory scan: 634.09 s wall, 39.98 s parent CPU.
- Other stages record their own runtime in the corresponding JSON; directory scans overlapped, so wall times must not be added as total elapsed time. Parent CPU does not include external MMseqs subprocess CPU.
- Downloaded dependency wheels: 26,944,010 bytes, checked against recorded SHA-256. Metadata/transport overhead is not metered. No model/data download, new neural-network research training, GPU experiment, online logging or Proposer redesign.
- First regression attempts failed at collection due to missing cloudpickle/narwhals; dependencies were installed and failures preserved in the regression records. No previous negative scientific result was removed.

## Evidence and reproduction

Artifacts: [coverage](../results/v5/fastfolding_events/coverage_v1.json), [all candidate classes](../results/v5/fastfolding_events/candidate_tasks_v1.csv), [registered definitions](../results/v5/fastfolding_events/spec_v1.json), [raw verified-subset records](../results/v5/fastfolding_events/subset_events_v1.json), [integrity](../results/v5/fastfolding_events/integrity_v1.json), [timestamp inventory](../results/v5/fastfolding_events/clock_inventory_v1.json), [clock anchors](../results/v5/fastfolding_events/clock_anchors_v1.json), [static screen](../results/v5/fastfolding_events/static_screen_v1.json), [native candidates](../results/v5/fastfolding_events/native_inventory_v1.json), [stage notes](../results/v5/fastfolding_events/README.md).

Commands: `python -m scripts.v5_fastfolding_static_screen`, `python -m scripts.v5_fastfolding_integrity`, `python -m scripts.v5_fastfolding_clock_inventory`, `python -m scripts.v5_fastfolding_clock_anchors`, `python -m scripts.v5_fastfolding_native_inventory`, `python -m scripts.v5_fastfolding_rigid_motion`, `python -m scripts.v5_fastfolding_subset_events`, `python -m scripts.v5_fastfolding_event_audit`, `python -m pytest -q`. Run in the stated dependency order and preserve hash/role registration prerequisites. Large source-index and timestamp scans take minutes on this filesystem.

Recommendation: insufficient evidence to proceed to Goal 4.2. Resolve source clock/provenance and meaningful regional labels before claiming pathway coverage. This work makes no causal-mechanism claim. Immutable commit and report links accompany the final verified push. Prior incomplete and negative checkpoints remain in Git history. Independent review identified and verified resolution of censored-path selection, simultaneous/neither state loss, unused origin binning and stale partial-clock statuses. An input-path variable-shadowing runtime error found during review was fixed and a synthetic end-to-end coverage command regression added.

Final acceptance assertions verified all 12/8 records, all 40 candidate classes, current pipeline input hashes, source-role hash, all cache hashes/finite/index checks, all 910 per-frame clock records, nonoverlapping subset intervals and six-observation physical dwell. See [acceptance audit](../results/v5/fastfolding_events/acceptance_audit_v1.json) and [final regression](../results/v5/fastfolding_events/regression_delivery_v1.json).
