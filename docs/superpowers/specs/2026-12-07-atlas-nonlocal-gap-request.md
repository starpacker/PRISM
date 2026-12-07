# Goal 4.1-R2 — ATLAS Non-local Gating Information-Gap Test

## 0. Context

Repository: starpacker/PRISM

Branch: research/prism-v2-benchmark

Reference commit: 78344350a2d395e2d946b97f6d424d575a61a885

Target publication: Nature Methods.

Goal 4.1-R completed multi-source opportunity screening with PARTIAL_OPPORTUNITY.

ATLAS nonlocal rotamer candidates have substantial development event coverage, executable physical coordinates, and accessible target histories. Their remaining blockers are matched-region controls, complete budget accounting and actual predictive-information tests.

Do not conduct another broad dataset audit.

## 1. Scientific objective

Test whether additional named physical coordinates contain reproducible information about future χ1 conformational switching beyond the strongest legal target-history baseline.

Separately determine whether:

1. An empirical information gap exists.
2. Auxiliary spatial information can compensate for reduced temporal memory.
3. The selected physical region matters beyond generic additional information.

This is a targeted representation-discovery feasibility experiment, not formal hard-task admission or causal-mechanism validation.

## 2. Required reading

- reports/V5_MULTISOURCE_OPPORTUNITY_SCREEN_V1.md
- reports/ATLAS_T03_ROTAMER_V1.md
- reports/ATLAS_V3_T03_CRITICS_V1.md
- scripts/v5_multisource_expressiveness.py
- scripts/v2_benchmark_atlas_rotamer.py
- prism/v3/task_admission.py
- results/v3/task_admission_v1/contract_v2.json
- results/benchmark/atlas_t03_rotamer_v1/config.json
- results/v5/multisource_opportunities/atlas_coverage_v1.json
- results/v5/multisource_opportunities/atlas_expressiveness_v1.json
- Existing ATLAS confirmation and canonical split manifests.

Reuse existing loaders, evaluators, event labels, physical operators and scoring implementations.

## 3. Resource budget

- Maximum elapsed execution budget: 90 minutes.
- CPU-based lightweight predictive models are authorized.
- No GPU training.
- No new MD simulations or OpenMM.
- No new datasets or model downloads.
- No FastFolding recovery.
- No mdCATH expansion in this goal.
- No large neural-network development.
- No Proposer or propagator redesign.
- No sealed confirmation access.

Freeze the experiment specification before fitting or scoring new predictions.

## 4. Task A — Construct a valid nonlocal gating cohort

Reuse the registered ATLAS T03 rotamer task:

- Sampling interval: 0.1 ns.
- Observation prefix: 2 ns.
- Forecast observation horizon: 5 ns.
- Existing rotamer cores, risk eligibility and dwell confirmation rules.
- Existing registered onset leads 1–49.

Use the existing training R1 cohort first.

Perform formal gate statistics only on authorized training clusters with out-of-fold predictions.

The previous validation_protein, R2 and R3 tracks are development evidence, not new sealed confirmation sets.

Do not pool them with training clusters to satisfy formal coverage requirements.

If the original training cohort has insufficient eligible coverage after static matching, allow one prospectively registered expansion from canonical training-only clusters using deterministic static selection. Freeze the expansion cap before reading new event labels.

Retain all exclusions and denominators.

If coverage remains insufficient, return INSUFFICIENT_COVERAGE rather than relaxing thresholds.

## 5. Task B — Register candidate regions and matched controls

Retain the existing nonlocal candidate eligibility rule as a starting point:

- Same-chain residue.
- Sequence separation of at least 12 residues.
- Static C-alpha distance no greater than 0.8 nm.

Define physically meaningful candidate regions using static topology and contact-graph structure.

Prioritize candidate partners based on registered static interaction criteria rather than residue-index order alone.

Construct:

- A physically motivated candidate region.
- A physically distinct matched control region.
- A reproducible random-region control if feasible.

Match relevant geometry, operator type, scalar count, region size, sequence separation and static mapping complexity.

Register exact matching tolerances and tie-breaking rules before scoring.

Two residues from the same physical region are not a valid region-swap control.

If no valid match exists, record the failure and exclude that instance from the region-specificity comparison, while preserving its eligibility for other scientifically valid comparisons.

Do not describe the selected region as a causal gate before intervention evidence.

## 6. Task C — Run the five-arm experiment

Implement the following matched predictive arms.

A: Full target-history baseline.

Use the complete legal χ1 history and derived causal features. Include strong existing circular/history-aware controls.

B: Reduced target-history baseline.

Remove the registered portion of target memory without introducing auxiliary information.

C: Reduced target history plus named nonlocal auxiliary coordinate.

Allocate the released state budget to the candidate auxiliary variable.

D: Reduced target history plus matched wrong-region coordinate.

Use the same operator, history allocation and representation capacity as C.

E: Full-information probe.

Use the complete target history plus a bounded collection of legal local and nonlocal physical observations.

E is an empirical predictive-information reference, not an exact full-state oracle and not a budget-matched competitor.

Pre-register feature encoding, model capacity, hyperparameter grids and fitting budgets.

Recommended lightweight learners:

- Regularized logistic or multinomial models.
- HistGradientBoosting.
- Existing strong target-history prediction controls.

Use identical learner classes and tuning opportunities across applicable arms. Any learner selection must occur inside training folds.

Do not select the best auxiliary coordinate on the same held-out fold used to estimate its value.

Use fold-internal selection and refitting where multiple candidates are considered.

## 7. Task D — Physical and computational fairness

All input features must originate from the permitted observation prefix.

No future-derived feature, normalization, region selection or event-conditioned input is allowed.

Record separately:

- Dynamic state bytes, including actual circular-angle representation.
- Explicit memory and derived-feature storage.
- Static mapping bytes.
- Atomic leaves and coordinate-read requirements.
- Feature-extraction time.
- Model fit and inference costs.

Do not claim complete equal-cost certification from scalar count alone.

Match A/C/D dynamic-state budgets where feasible. Report mapping and runtime differences explicitly and apply any registered total-cost constraints.

Audit that region replacement does not change model capacity or access to target history.

## 8. Task E — Statistical evaluation

Use grouped cross-fitting by canonical sequence cluster.

Preserve trajectory, site and cluster identities.

Primary information-gap endpoint:

- A preregistered proper event NLL in nats, with explicit finite-horizon/censoring handling.

Primary gain and region endpoints:

- Existing T03 mean cumulative first-passage Brier over onset leads 1–49.

Use identical risk origins for paired comparisons. Report full-cohort gap results separately from the matched-region subset.

Calculate:

- Gap = risk(A) - risk(E).
- Gain = risk(A) - risk(C).
- Region = risk(D) - risk(C).
- Memory loss = risk(B) - risk(A).
- Auxiliary compensation = risk(B) - risk(C).

Reuse the existing admission contract margins:

- Gap: 0.02 nats.
- Gain: 0.01 in the registered Brier risk.
- Region: 0.01 in the registered Brier risk.
- Minimum 30 training clusters.
- Minimum 10 event-bearing training clusters.
- 2,000 cluster bootstrap replicates.

Retain the inherited task coverage requirements.

Use paired equal-cluster-weight statistics and the registered lower confidence-bound decision rules.

Report uncertainty, missing predictions, excluded pairs and effective comparison coverage.

Do not interpret failure to clear the effect margin as mathematical proof that the target history is sufficient.

If the information-gap test fails with adequate coverage, stop additional auxiliary-model development for this candidate family.

## 9. Task F — Limited development replication

Only if the training-cluster information-gap and auxiliary-coordinate results justify continuation:

Freeze the learned procedure and evaluate the existing validation_protein, R2 and R3 development tracks separately.

Use the same registered definitions and matching procedure.

Do not tune on these replication results.

Do not label previously examined development cohorts as prospective confirmation.

If the training experiment fails, record replication as NOT_RUN unless a specific preregistered diagnostic requires otherwise.

## 10. Scientific decision

Return one primary outcome:

### REPRESENTATION_CANDIDATE_FOUND

Coverage is adequate and the registered gap, gain and region comparisons all pass with valid matched controls.

Recommend proceeding to Goal 4.2 and subsequent free-rollout retention tests.

This is not ADMIT. Budget binding and retention still require formal verification.

### GAP_PRESENT_BUT_COORDINATES_INSUFFICIENT

The information-gap test passes, but candidate physical coordinates do not achieve the required gain.

Recommend one targeted physical-dictionary improvement.

### GAIN_NOT_REGION_SPECIFIC

Additional spatial information improves prediction, but the registered region comparison fails.

Do not claim physical region discovery.

### NO_DEMONSTRATED_INFORMATION_GAP

Adequate coverage, but the information-gap comparison does not meet the registered margin.

Close this candidate family under the current protocol.

### INSUFFICIENT_COVERAGE_OR_CONTROLS

The experiment lacks sufficient training clusters, valid region matches, cost parity or other necessary evidence.

Specify the exact limiting requirement.

### RESOURCE_LIMIT_REACHED

The registered execution cap was reached before a defensible scientific decision.

Preserve partial results.

## 11. Deliverables

Suggested paths:

- scripts/v5_atlas_nonlocal_gap.py
- tests/test_v5_atlas_nonlocal_gap.py
- results/v5/atlas_nonlocal_gap/spec_v1.json
- results/v5/atlas_nonlocal_gap/cohort_v1.json
- results/v5/atlas_nonlocal_gap/region_matches_v1.json
- results/v5/atlas_nonlocal_gap/budget_ledger_v1.json
- results/v5/atlas_nonlocal_gap/oof_predictions_v1.json.gz
- results/v5/atlas_nonlocal_gap/summary_v1.json
- results/v5/atlas_nonlocal_gap/decision_v1.json
- reports/V5_ATLAS_NONLOCAL_GAP_V1.md

Adapt to existing repository conventions.

Generate two scientific figures:

1. Paired cluster-level gap, gain and region effect estimates with confidence intervals.
2. Predictive risk versus retained spatial/temporal state budget for evaluated layouts.

Do not fabricate unmeasured curve points.

## 12. Final acceptance

Return:

- Actual training coverage and exclusions.
- Valid candidate/wrong-region matching rate.
- Five-arm results with paired uncertainty.
- Gap, gain and region decisions.
- Memory compensation results.
- Measured resource costs.
- Development replication results, if run.
- Regression test results.
- One primary scientific outcome.
- Recommended next goal.
- Immutable GitHub commit and report links.

Preserve all previous negative results and frozen confirmation sets.

Commit and push to research/prism-v2-benchmark.

Do not automatically start the subsequent goal.