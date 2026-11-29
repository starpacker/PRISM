# Hard-Task Admission, Propagator Hardening and Proposer Training

**Goal** · Build a suite of tasks whose answer needs a chosen, multi-variable layout, certify each task on training clusters only, bring the shared propagator up to the strongest matched control, then train a Proposer on the admitted tasks.

**Standing rules** · Primary metrics, task definitions and eligibility rules do not change after a task has been scored. Admission uses training clusters only. Confirmation sets stay sealed. No downloads. Every stage records config, seeds, code commit, raw results and a local Git checkpoint. Items not run keep the status `NOT_RUN`.

## Stage A · Admission gates (code first, data later)

- [x] Define the outcome-blind admission contract in `prism/v3/task_admission.py` with five gates (budget, gap, gain, region, retention) and coverage floors. Thresholds are contract fields, frozen before any cluster is scored.
- [x] Freeze the contract file `results/v3/task_admission_v1/contract.json` (v1) before scoring.
- [x] Contract v2 (`contract_v2.json`, supersedes v1) adds the region gate. This was a retroactive amendment: the first H1 pass had already shown that a same-operator wrong-region layout kept about 89% of the gain. Cluster rosters are still to be frozen per family.
- [x] Retrospective H1 pass on ATLAS-Q3 subgroup memory (32 B, R1 leave-cluster-out, 120 clusters, 720 rows): gain +0.0260 [0.0204, 0.0315] passes, region +0.0029 [0.0014, 0.0042] fails the 0.01 margin. Status `NOT_SELECTIVE`. Budget, gap and retention were `NOT_RUN`. The budget gate has no registered rule for target-internal refinement, so that rule must be registered before any new family relies on it. Result: `results/v3/task_admission_v1/h1_q3_r1.json`.
- [ ] Register candidate families with static eligibility rules only.
  - H1 budget-bound aggregates: region contact retention, loss and exchange (extends Q3 and MDCATH-G4).
  - H2 gated local events: contact break, chi1 flip or entrance opening with a remote gate. Known positives CypA Phe113 and AdK LID/NMP are existence checks, not cohort evidence.
  - H3 frame-dependent variables: hinge angle, aligned loop displacement, regional SASA. These need the static expressiveness oracle of design v2.0 §4.2 before any new operator is registered.
  - H4 competing or ordered events: kept as a propagator stress test, not a selection test.
  - Deferred with reason: T14 (no independent cavity evaluator or labels, status unmeasured), T16 (target observables are directly executable, so it tests calibration only).
- [ ] Score each family on training clusters: budget binding, closure gap, in-dictionary gain, propagator retention. Report full denominators and cluster counts.
- [ ] Publish the admission table. Statuses: `ADMIT`, `ENGINE_LIMITED`, `REJECT`, `INSUFFICIENT`, `NOT_SELECTIVE`.

## Stage B · Propagator hardening

Definition of "not a drag" (frozen with the contract):
1. On every admitted layout, free-rollout score is no worse than the strongest same-information control by more than a registered margin.
2. Marginal first-passage CDFs are calibrated within a registered band.
3. Layout rankings agree across at least three propagators with a reversal rate at or below 10%.

- [ ] Complete the T16 empirical block plan (`2026-11-29-t16-empirical-dynamics.md`), all four items still unrun.
- [ ] Compare type-aware cores, empirical donor blocks, multistep-loss conditional densities and train-set marginal calibration under one protocol. Select on held training multi-horizon CRPS and calibration only.
- [ ] Charge donor library size, state bytes and inference time.

## Stage C · Proposer

- [ ] Train on admitted tasks only. Supervision comes from out-of-fold representation gains first, free-rollout gains only where the propagator passes Stage B.
- [ ] Controls: task-blind, pooled fusion, same-operator wrong region, direct AST, finite search at equal scoring budget, strongest same-byte target history.
- [ ] Report retained-variable maps, per-variable deletion curves, task and region swaps, and cross-protein and cross-replica consistency.
- [ ] Unseen-protein and independent-replica tracks are reported separately. Confirmation stays sealed until the strategy and statistics are frozen.

## Admission results so far

| Family / task | Evidence | Status |
| --- | --- | --- |
| H1 ATLAS-Q3 subgroup memory (32 B) | R1 leave-cluster-out, 120 clusters. Gain +0.0260 passes. Region +0.0029 fails the 0.01 margin. Budget, gap and retention not run. Retrospective. | `NOT_SELECTIVE` |
| T16 auxiliary-geometry layout | 8-fold leave-cluster-out on 96 fit clusters (23 event-bearing). Gain over target history +0.0006 [−0.0003, +0.0018], needs 0.01. Not outcome-blind, because the dev result was seen first. | `REJECT` |
| ATLAS-T03 χ1 + Cα distance closure | Gap gate on R2/R3 development tracks (same 30 groups). 3 of 18 MLP cells pass, all Cα distance at 0.1 or 0.5 ns. Source closure certificate was not registered. | no status (gap only) |
| H1 mdCATH T15 native-contact subgroups (MDCATH-G2/G4 family) | Dev-track evidence only, from `reports/MDCATH_V3_T15_REPRESENTATION_V1.md`: given the full target history, the long-range subgroup adds +0.00043 [−0.00041, +0.00128] (unseen) and −0.00047 [−0.00128, +0.00038] (R4) CRPS. Long-range minus swapped region is +0.00044 and −0.00070, both intervals include 0. No candidate reached the registered 5%. No training-cluster score exists, so this is not an admission score. | `INSUFFICIENT` (evidence points to `REJECT`) |

No task is `ADMIT`. H2, H3, H4 and MDCATH-G4 have not been scored.
