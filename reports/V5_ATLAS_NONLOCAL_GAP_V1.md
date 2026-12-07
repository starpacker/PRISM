# Goal4.1-R2: ATLAS nonlocal information-gap test

**Primary scientific outcome: NO_DEMONSTRATED_INFORMATION_GAP.** Close the current nonlocal rotamer candidate family under this frozen protocol; no further auxiliary-model development or Goal4.2.

This is a training-cluster predictive-information feasibility experiment. It is not ADMIT, independent free-rollout retention, a full-state sufficiency proof or a causal gate discovery. Historical negative results and frozen confirmation sets are unchanged.

## Training coverage and static controls

| Cohort | Clusters / eligible site-windows / events / event clusters |
|---|---:|
| Original30 R1, static nonlocal candidates | 24 / 474 / 148 / 20 |
| Original30 R1, geometry-matched controls | 3 / 40 / 11 / 3 |
| One frozen expansion, full candidate cohort | 92 / 1772 / 481 / 74 |
| Geometry-matched five-arm cohort | 6 / 77 / 25 / 6 |
| Strict mapping-parity region cohort | 4 / 51 / 13 / 4 |

The original30-cluster cohort recovered all815 inherited T03 risk-eligible windows before static filtering. Its24 candidate clusters cannot reach the30-cluster floor, so the registered one-time expansion was activated. The cap was120 canonical-training-only R1 clusters, drawn deterministically from the existing static120-cluster roster, with SHA256(seed:cluster) ordering for additions. No development clusters or positive-event selection were used.

The120 sources register 3360 site-origins: 134 fail initial-core eligibility; 1454 are risk-eligible but lack a static candidate; 1772 remain. The full cohort passes30 clusters,50 positive windows and10 event clusters. The matched cohort fails all three floors. All exclusions and zero-exposure sites remain in [cohort](../results/v5/atlas_nonlocal_gap/cohort_v1.json).

Static matching yields 6/132 candidate sites (4.55%), or 6/240 original target sites (2.50%). Only4 sites also pass exact mapping-serializer parity. Each matched candidate has exactly one valid alternative; no additional distinct random-region control is available, so that diagnostic is NOT_RUN.

Eligible remote CAs share the target chain, have sequence separation>=12 and static distance<=0.8nm. Contact-graph components link eligible residues only when sequence separation<=3 and CA distance<=0.65nm. Candidates are ranked by target-sidechain/region-heavy-atom contacts<=0.45nm, then centroid distance and residue list. The scalar is targetCA-to-regionCA-centroid distance, using the existing distance operator and its default0.001nm quantization. Wrong regions are separate graph components with exactly equal region size, radial difference<=0.15nm, sequence-separation ratio<=2, centroid separation>=0.6nm, all cross-region sequence separations>=6 and minimum cross-region CA distance>=0.45nm. No thresholds were widened after results.

Two sites (`7bwf_B/T03_chi1_32`, `1f3u_G/T03_chi1_81`) have unequal canonical JSON mapping lengths. They remain in the six-cluster descriptive five-arm results but are excluded from the strict region endpoint. This does not certify total-cost equality for the other sites. [Static regions](../results/v5/atlas_nonlocal_gap/region_matches_v1.json) · [budget ledger](../results/v5/atlas_nonlocal_gap/budget_ledger_v1.json).

## Frozen predictive procedure

T03 is unchanged:100ps samples,21-frame/2ns legal prefix,50 future observations, cores centered at−60/60/180 degrees with45-degree half-width, same non-gap core in the final two prefix frames, two consecutive new-core samples for an event. CDF Brier averages onset leads1–49; sample50 confirms onset49. Complete observation windows are required. The proper event-time NLL uses49 first-onset bins plus an explicit no-event-by49 survivor bin; administratively censored windows are not assigned an observed event.

Five outer folds group every trajectory/site/window by canonical sequence cluster; three inner folds select learners and hyperparameters by equal-cluster event-time NLL. All scalers fit only inner-training or final outer-training data. Four common learners are logistic C=0.1/1 and HGB7/15 leaves with60 iterations. A additionally includes fold-fitted existing circular duration and VAR21 controls, each with96 deterministic paths and frozen event-PMF smoothing. Candidate selection is entirely static, so no auxiliary is selected on its outer evaluation fold. Full-cohort A/E and matched-cohort A/B/C/D/E are fitted separately; C and D always use identical training origins, learner grids, feature capacity and target history.

| Arm | Retained physical observations | Dynamic state bytes | Materialized feature bytes |
|---|---|---:|---:|
| A | 21 target angles, sin/cos; 2ns | 336 | 464 |
| B | 14 target angles, sin/cos; 1.3ns | 224 | 464 |
| C | 14 target angles +14 candidate-region distances | 336 | 464 |
| D | Same target history, wrong-region distances | 336 | 464 |
| E | 21 target angles +up to6 distances x21 samples | 1344 | 1680 |

B uses zero padding to preserve fitted feature width, without recovering deleted observations. Derived features use only the retained history. E includes the top4 static nonlocal region distances and two same-chain local CA distances at±2 residues, with explicit missing-channel masks. It is a bounded empirical reference, not an exact full-state oracle or equal-budget competitor. Retained state and separately materialized feature arrays would total800bytes for A/C/D,688 for B and3024 for E, excluding shared loader/Python/model overhead.

## OOF results and paired uncertainty

| Population / arm | Event-time NLL, nats | Mean cumulative first-passage Brier |
|---|---:|---:|
| Full92-cluster / A | 1.686493 [1.441027, 1.944846] | 0.130778 [0.111522, 0.150530] |
| Full92-cluster / E | 1.662820 [1.431043, 1.893952] | 0.130887 [0.112309, 0.149585] |
| Matched6-cluster / A | 8.217815 [1.946594, 16.985675] | 0.306993 [0.113829, 0.556977] |
| Matched6-cluster / B | 4.298878 [1.792517, 7.414421] | 0.272265 [0.103096, 0.487965] |
| Matched6-cluster / C | 2.734976 [1.596949, 3.913285] | 0.189984 [0.103755, 0.280073] |
| Matched6-cluster / D | 2.612866 [1.686029, 3.521533] | 0.176608 [0.131142, 0.228765] |
| Matched6-cluster / E | 3.008400 [1.459741, 4.872825] | 0.183446 [0.103579, 0.266811] |

| Paired endpoint | Mean difference [95% CI] | Effective clusters / windows | Registered result |
|---|---:|---:|---|
| Gap A−E, NLL | 0.023672 [-0.027415, 0.087205] | 92 / 1772 | FAIL registered LCB margin |
| Matched gap A−E, NLL | 5.209415 [-0.704925, 14.206088] | 6 / 77 | INSUFFICIENT_COVERAGE_OR_CONTROLS |
| Gain A−C, Brier | 0.117009 [-0.000372, 0.321284] | 6 / 77 | INSUFFICIENT_COVERAGE_OR_CONTROLS |
| Region D−C, strict cost subset, Brier | -0.001165 [-0.062632, 0.050063] | 4 / 51 | INSUFFICIENT_COVERAGE_OR_CONTROLS |
| Region D−C, geometry-only diagnostic | -0.013376 [-0.062623, 0.033093] | 6 / 77 | INSUFFICIENT_COVERAGE_OR_CONTROLS |
| Memory loss B−A, Brier | -0.034727 [-0.071115, -0.004374] | 6 / 77 | Descriptive; no registered decision margin |
| Compensation B−C, Brier | 0.082282 [-0.012630, 0.251307] | 6 / 77 | Descriptive; no registered decision margin |

Positive differences favor the auxiliary/probe, except memory loss where positive means removing history hurts. Intervals use paired cluster means, equal cluster weights and2000 percentile bootstrap replicates with inherited seed20261130. Gate lower bounds must reach0.02nats for gap or0.01Brier for gain/region, in addition to all coverage floors. No bootstrap model refitting or multiplicity correction was performed. Uncertainty is conditional on the frozen OOF procedure; six/four-cluster intervals are descriptive and cannot pass the scientific gate.

Missing predictions: full=0, matched=0. Every registered heldout identity and every50-bin PMF is checked. The6 geometry-matched sites contribute77 paired origins; strict region comparison excludes the two serialization failures. Full and matched gap estimates are reported separately.

The full information-gap test does not clear its registered lower-bound margin with adequate coverage. This is NO_DEMONSTRATED_INFORMATION_GAP under this protocol, not mathematical proof of target-history sufficiency. The frozen initial five-arm evaluation is complete; no additional auxiliary architecture, coordinate search or dictionary development was undertaken after this result.

The matched-cohort A estimate is unstable (NLL8.218 and Brier0.307), and reduced-history B has lower mean risk than A. With only six training clusters this is a finite-sample model-selection/calibration diagnostic, not evidence that memory is unnecessary. The apparent C gain or compensation cannot establish a representation benefit: coverage fails, intervals include zero, and region specificity does not pass. The full92-cluster gap result is the primary closure decision.

## Measured costs, validation and replication

Static registration took 4.501s. Native training extraction took 40.592s wall, including 4.109s of combined prefix operators/features. Whole nested fitting/tuning/inference took 1080.546s wall and 1573.620s process CPU. Allocated fit wall=1036.152s and inference wall=42.649s; detailed per-arm/learner/fold CPU and wall costs are in the ledger. Legacy fit cost shared by its two predictors is split once across their cost records. There are35 saved selected outer models, with measured compressed and uncompressed serialization sizes.

| Arm, identical77-prefix benchmark | Extraction wall seconds | Calls |
|---|---:|---:|
| A | 0.063227 | 77 |
| B | 0.057533 | 77 |
| C | 0.076885 | 77 |
| D | 0.072247 | 77 |
| E | 0.118019 | 77 |

The benchmark independently reprojects the14- or21-frame layouts on identical origins and reproduces all fitted features exactly. Timings are a single hardware-specific pass, run concurrently with fitting, and do not establish equal compute. The separate full1772-prefix benchmark has a different denominator and is not used as a matched C/D timing comparison. The actual loader reads all-atom sources and shares full trajectory/prefix caches. Minimal atomic leaves, coordinate requirements, complete AST/history/mask serialization, source PDB bytes and shared static atom-table payloads are charged separately. No native-I/O saving is inferred from minimal leaf counts. The circular angle representation uses two float64 values, not one. Full total-cost equality and formal budget binding remain NOT_CERTIFIED.

The120 training sources span12,000ns of nominal source time. Eligible1772 site-origins correspond to1244 distinct system-origins; simultaneous sites share physical futures and are not independent samples. Independent replicas and unseen proteins were not pooled into the training statistics. Each native read validates requested XTC timestamps against the100ps grid.

The3600s predictive-process cap was met. The initial model loop checked the absolute90-minute deadline between work units; a supplemental live-process watchdog enforced the3600s fitting cap. The delivered replay entry point also checks that cap internally; neither boundary check claims to preempt an arbitrary individual estimator call. All work, including design/review/tests/push, is checked against the90-minute goal budget.

Full regression: **678 passed**, exit0. Tests cover censor/survivor probabilities, physical controls, circular byte accounting, causal memory removal, grouped folds, source-role guards, hazard risk rows, static Cartesian contacts and missing prediction identities. Actual heldout forecasts are additionally replayed from saved selected models. A pre-extraction NumPy broadcasting error was fixed with a regression test; its failure record is preserved. Weighted near-constant-feature scaling emitted sklearn sqrt RuntimeWarnings; all selected scaling arrays and all inner/outer scored probabilities are explicitly checked finite, with no missing predictions.

| Existing development track | Status |
|---|---|
| validation_protein | NOT_RUN |
| validation_replica (R2) | NOT_RUN |
| validation_replica_3 (R3) | NOT_RUN |

Training continuation criteria are not met, so no development replication or tuning was run. These previously examined cohorts remain development evidence, never prospective confirmation. There were no new datasets, weights, installations, downloads, GPU training, MD/OpenMM runs, FastFolding work, mdCATH expansion or sealed confirmation native access.

The registered VAR21 and circular-duration baselines generate target-angle control paths from legal prefixes. The original prediction archive metadata overstated the scope by saying no dynamical rollout; an [explicit scope erratum](../results/v5/atlas_nonlocal_gap/artifact_metadata_errata_v1.json) corrects that wording while preserving every original prediction byte. No auxiliary-coordinate propagator or retention test was run.

## Figures and reproducibility

![Paired cluster effects](../figures/v5_atlas_nonlocal_gap/paired_effects_v1.png)

Figure1. All available paired cluster differences and equal-cluster mean95% intervals. Full gap uses92 clusters; gain uses6 geometry-matched clusters; region uses4 strict mapping-parity clusters. Dashed lines are the registered margins. Sparse matched intervals are descriptive only.

![Risk versus retained state](../figures/v5_atlas_nonlocal_gap/risk_state_budget_v1.png)

Figure2. Measured A–E risk versus actual retained circular/scalar bytes on the same6-cluster cohort. There are no interpolated or unmeasured frontier points. Error bars are equal-cluster95% bootstrap intervals. Static/derived/model/loader overhead is separate, and E is a higher-information reference. Editable PDF/SVG, source CSVs and rendering QA accompany both figures.

The numerical registration is checkpoint68f8478; pre-fit clarification/static freeze is5c35154; native features and exact loaded fitting implementation aree6d122f. Initial hand-written timestamp and hazard-weight/population wording were corrected before extraction/fitting; no post-score scientific thresholds, regions, features, learners or folds changed. Later edits add audit/report/cost accounting and replay runtime guards. Seed20261207 drives folds and predictive controls; bootstrap seed20261130 is inherited. Package/hardware versions are recorded in environment_v1.json.

Reproduce in a fresh output directory by setting PRISM_ATLAS_GAP_OUTPUT and copying spec_v1.json there. Renew only administrative start/deadline timestamps for that new run (the archived absolute deadline intentionally expires), preserving the scientific numerical contract and source lineage. Then run: static registration, extraction, CPU nested models, cost benchmarks, evaluation, figures, full pytest and delivery audit. Stages refuse to overwrite measured artifacts. [Frozen specification](../results/v5/atlas_nonlocal_gap/spec_v1.json) · [OOF predictions](../results/v5/atlas_nonlocal_gap/oof_predictions_v1.json.gz) · [summary](../results/v5/atlas_nonlocal_gap/summary_v1.json) · [decision](../results/v5/atlas_nonlocal_gap/decision_v1.json) · [acceptance audit](../results/v5/atlas_nonlocal_gap/acceptance_audit_v1.json).
