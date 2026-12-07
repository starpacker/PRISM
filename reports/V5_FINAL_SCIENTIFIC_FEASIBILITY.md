# Final scientific feasibility decision — 4.1-R3-FINAL

**Recommendation: SCIENTIFIC_NO_GO. Reason: NO_DEMONSTRATED_INFORMATION_GAP. Active PRISM research is frozen pending PI review; recommend in-place archival.** Engineering delivery is complete, with actual native coverage, frozen OOF predictions and passing regression checks. No subsequent goal is authorized or started.

The existing data made the registered competing-destabilization question evaluable. Gate A passed; Gate B failed decisively for the frozen empirical comparison. This is an investment/feasibility stop, not a universal refutation of non-Markovian protein dynamics or proof that the target histories are exactly sufficient. The larger finite probe performed worse and cannot exclude information that this bounded learner/dictionary failed to exploit.

## Measured data and gates

The preregistration62c4d01 froze400 canonical training-only sequence clusters, one domain per complete cluster/PDB-accession component, before new dynamic outcomes. Components touching nontrain or sealed sources were excluded transitively. Only original authorized training replicas0/1 were used;2/3/4 retain their reserved roles. All native observations are mdCATH413K; canonical group names may use another dataset's representative ID, which does not mean other-source observations were pooled.

| Coverage denominator or outcome | Actual |
|---|---:|
| Frozen domains / sequence clusters | 400 |
| Static valid first/last region pairs | 334 |
| No static pair, retained in denominator | 66 |
| Registered source/origin opportunities | 800 / 2,400 |
| Measured native sources, all replica0/1 | 668 |
| Static-unavailable origins | 396 |
| Known initial-state ineligible origins | 1,354 |
| Complete risk-eligible origins / clusters | 650 / 233 |
| A-first deduplicated events / event clusters | 80 / 60 |
| B-first deduplicated events / event clusters | 117 / 89 |
| Simultaneous / fully observed no-confirmed-event | 2 / 451 |
| No-event fraction | 451/650 = 0.693846 |
| Genuinely unresolved futures / source failures | 0 / 0 |
| Static-pair clusters with zero eligible origin | 101 |

Gate A passes the unchanged30-cluster,50-events-per-exclusive-branch,10-event-clusters-per-branch,100-origins and<=0.80-censoring requirements. The inherited event helper labels pre-risk failures UNRESOLVED by default; their recorded reason identifies all1,354 as known initially nonintact, not unknown future observations. Zero-exposure groups are not negative-event groups. Deduplication keys retain system, temperature, replica, winning region and absolute onset. Replicas are source labels, not independent mother-source certificates; all statistics group sequence clusters.

Targets reuse the registered nonheldout T07 H/E regions>=6residues, first/last in residue order with>=10sequence-position separation. The selection reproduces all prior128-domain static decisions. Origins2/36/68ns use3 legal samples over2ns and16 future observations. Both targets must be below25% loss at the origin and preceding sample;>=25% loss for3 consecutive observations confirms an onset, spanning2ns. Native1ns sampling follows the inherited mdCATH/T07 documented sampling contract. Local HDF5 files lack per-frame timestamps; source identities, units, shapes and residue mapping were verified, without claiming a new complete timestamp certificate or sub-ns event order.

| Frozen OOF result | NLL, nats [95% CI] | Mean cause-specific CDF Brier [95% CI] |
|---|---:|---:|
| A: both target histories, causal joint features, static metadata | 2.102547 [1.899920, 2.322306] | 0.076905 [0.067897, 0.086635] |
| E: A + global progress + named interactions + bounded extras | 2.339150 [2.098716, 2.598477] | 0.082795 [0.072148, 0.094263] |
| Paired A−E | -0.236603 [-0.346509, -0.134779] | -0.005890 [-0.010339, -0.001631] |

**Gate B FAIL:** the paired total-gap lower bound-0.346509 is below0.02nats. Positive values would favor E. The interval excludes a practically meaningful positive improvement for this frozen empirical comparison, not an unobservable full-state information gap. No secondary endpoint or subgroup overrides this result.

The proper joint competing likelihood has A/B/simultaneous onset bins1–14 plus a survivor bin:43 outcomes. Onset14 is the last confirmable with3-sample dwell in16 future observations. Missing futures are never negatives. A is a joint4-category conditional-hazard predictor, not a product of independently predicted regional marginals. E is an exact append-only feature superset of C, C of B, and B of A; all dynamic features use only origin−2..origin. Q, Rg and global SS retention use static PDB references, never an earlier dynamic frame outside the allowed prefix.

Five outer cluster folds and three inner folds select among logistic C=0.1/1 and HGB7/15 leaves, with identical registered grids across arms. A selected logistic C=0.1 in every fold; E selected HGB7 in every fold. Train-only scaling, fixed1e−5 uniform joint-hazard smoothing, and equal-cluster inner NLL were frozen before fitting. All650 OOF identities/43-bin PMFs are retained. Paired differences average origins within cluster, then weight233 clusters equally; intervals use2,000 percentile bootstrap draws, seed20261130. Calibration at4/8/14ns and fixed probability bins is in the summary; no calibration-based rescue was attempted. The130-dimensional finite E probe can face higher-dimensional estimation/model limitations despite having more information.

| Remaining stage | Status and reason |
|---|---|
| B/C predictive fitting; residual/global/named-coordinate contrasts | NOT_RUN — mandatory Gate B failed |
| Gate D matched wrong-region coverage and budget/readout feasibility | NOT_RUN — upstream mandatory gate failed; only the prospective construction rule was registered |
| Existing128-cluster development replication | NOT_RUN — continuation not justified; no new validation-native reads |
|450K diagnostic | NOT_RUN by registration; cannot rescue413K |
| Equal-budget gain/region admission, retention, confirmation | NOT_RUN; not ADMIT |
| Scientific figure | NOT_RUN — concise paired table states the decision; no extra plotting pipeline |

## Resources, failures and verification

The fixed whole-goal cap is90minutes from2026-12-07 19:21:39UTC to20:51:39UTC. The predictive cap is45minutes from the first fit, with a persisted deadline and external timeout; it was never reset. At report generation the complete goal had used1690.19s; final delivery receipt records the later elapsed time.

| Measured stage | Wall seconds | CPU seconds |
|---|---:|---:|
| Static cohort/regions | 50.579805 | 17.487633 |
| Native DSSP coverage | 36.600120 | 20.081549 |
| Stable-content provenance correction | 4.591507 | 4.368492 |
| Legal physical prefix extraction | 5.607875 | 3.978831 |
| A/E nested fitting, inference and archive preparation | 364.281114 | 468.586464 |
| Full regression subprocess | 22.990753 | 42.393038 |

These are measured process/stage costs, not an exhaustive CPU total for editing/review. Model runs used at most2 CPU threads. Raw source data stayed read-only; no GPU, downloads, installations, new MD/OpenMM preparation, new ATLAS/FastFolding research audit, or sealed confirmation-native access occurred. Per-fit/inference costs, legal input dimensions28/46/82/130 and static native-contact mappings are archived; no equal-state/total-cost certification follows from feature counts.

The initial coverage content hash accidentally hashed object pointers for variable-length DSSP strings. The original artifact is preserved as coverage_original_pointer_hash_v1.json; validated S1 content hashes were corrected before fitting, with every outcome/label/gate unchanged. A shell here-document editing error briefly caused test collection failure and was corrected before predictive fitting; no raw data or research output changed. Weighted constant-column scaling produced sklearn sqrt warnings; selected scaling arrays and all scored PMFs are finite. There were no failed predictive fits or missing OOF predictions.

An initial full regression exposed one old ATLAS unit test coupled to its expired administrative deadline (1failed/687passed). Its clock dependency was isolated in the unit test, without changing the prior experiment deadline, protocol or results. Final full regression: **689 passed, exit0**. Ten selected outer models replayed real heldout prefix forecasts to<=1e−12; inner/outer cluster sets are disjoint. An independent read-only reviewer recomputed both paired effects and intervals exactly. No new framework, figure pipeline, or broad recovery cycle was introduced.

## Archival status and reusable assets

PROJECT_STATUS.md and PROJECT_OVERVIEW.md now mark active research **FROZEN_PENDING_PI_REVIEW** and recommend in-place archival. Historical “next steps” are retained as history, not current authorization. Nothing is deleted, moved or irreversibly disabled.

Reusable assets retained: DSL/TaskSpec and physical operators (`prism/v2/operators.py`, `prism/v2/taskspec.py`); controlled Gaussian/nonlinear mechanism evidence ([M1](M1_report.md)); native dataset/clock interfaces and benchmark ([benchmark](BENCHMARK_V1.md)); stochastic/streaming kernels (`prism/v2/dynamics.py`, `streaming_memory.py`, `volatility_memory.py`); canonical grouping, cluster statistics and scoring; frozen positive/negative pilot evidence and all checkpoints. These remain useful infrastructure, not validation of PRISM's unproven flagship claims.

The scientific question concerns competing high-temperature structural destabilization, not physiological function or causal mechanism. It matters independently of PRISM because global progress may or may not conceal pathway-relevant information. This run did not establish that additional coordinates are needed. There is no authorized next experiment. Reopening requires a new PI decision based on a concrete independent prerequisite/evidence that changes feasibility; no speculative task list, tuning cycle or simulation is proposed.

Registration62c4d01, static9c42814, coverage/model implementationda55182, sealed legal features and exact predictive source3cef70a. Sources, numerical protocol, seeds and original absolute deadlines remain frozen. [Specification](../results/v5/final_feasibility/spec_v1.json) · [coverage](../results/v5/final_feasibility/coverage_v1.json) · [OOF predictions](../results/v5/final_feasibility/oof_predictions_v1.json.gz) · [summary/calibration](../results/v5/final_feasibility/summary_v1.json) · [decision](../results/v5/final_feasibility/decision_v1.json) · [tests](../results/v5/final_feasibility/tests_v1.json). Final immutable commit/report links are supplied in the PI handoff.
