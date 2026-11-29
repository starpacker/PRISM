# Hard-Task Admission, Propagator Hardening and Proposer Training

**Goal** · Build a suite of tasks whose answer needs a chosen, multi-variable layout, certify each task on training clusters only, bring the shared propagator up to the strongest matched control, then train a Proposer on the admitted tasks.

**Standing rules** · Primary metrics, task definitions and eligibility rules do not change after a task has been scored. Admission uses training clusters only. Confirmation sets stay sealed. No downloads. Every stage records config, seeds, code commit, raw results and a local Git checkpoint. Items not run keep the status `NOT_RUN`.

## Stage A · Admission gates (code first, data later)

- [x] Define the outcome-blind admission contract in `prism/v3/task_admission.py` with four gates and coverage floors. Thresholds are contract fields, frozen before any cluster is scored.
- [ ] Freeze the contract file `results/v3/task_admission_v1/contract.json` (thresholds, seeds, cluster rosters) before scoring any family.
- [ ] Register candidate families with static eligibility rules only.
  - H1 budget-bound aggregates: region contact retention, loss and exchange (extends Q3 and MDCATH-G4).
  - H2 gated local events: contact break, chi1 flip or entrance opening with a remote gate. Known positives CypA Phe113 and AdK LID/NMP are existence checks, not cohort evidence.
  - H3 frame-dependent variables: hinge angle, aligned loop displacement, regional SASA. These need the static expressiveness oracle of design v2.0 §4.2 before any new operator is registered.
  - H4 competing or ordered events: kept as a propagator stress test, not a selection test.
  - Deferred with reason: T14 (no independent cavity evaluator or labels, status unmeasured), T16 (target observables are directly executable, so it tests calibration only).
- [ ] Score each family on training clusters: budget binding, closure gap, in-dictionary gain, propagator retention. Report full denominators and cluster counts.
- [ ] Publish the admission table. Statuses: `ADMIT`, `ENGINE_LIMITED`, `REJECT`, `INSUFFICIENT`.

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
