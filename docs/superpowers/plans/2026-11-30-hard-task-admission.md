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
| ATLAS T01 distance (40 B, R1 time-block C, 120 clusters) | Gain over H5 +0.0119 [−0.0006, +0.0346]. Region +0.0219 [+0.0124, +0.0340]. Unit is nm CRPS, so the 0.01 margin is not the registered 5% relative effect. | `REJECT` (retrospective) |
| ATLAS T02 backbone φ/ψ | Gain over H5 +0.0079 [+0.0043, +0.0116], lower bound below 0.01. BUNDLE is 0.0080 worse than the shorter H3 layout. Region +0.0259 [+0.0198, +0.0328]. Free rollout under the shared kernel is worse than H5 (+0.0098 to +0.0108). | `REJECT` (retrospective) |
| ATLAS T03 side-chain switch | Gain −0.0064 [−0.0155, +0.0024]. Region +0.0065 [−0.0014, +0.0153]. | `REJECT` (retrospective) |
| ATLAS T04 contact | Gain +0.0061 [−0.0083, +0.0217]. Region +0.0179 [+0.0025, +0.0342]. | `REJECT` (retrospective) |
| ATLAS T11 gyration first passage | 78 clusters, 16 event-bearing. Gain −0.0012 [−0.0113, +0.0089]. Region +0.0122 [−0.0004, +0.0262]. | `REJECT` (retrospective) |
| MDCATH-G4 retained inter-segment contacts (450 K, 20 ns, 302 clusters, 264 event-bearing, 8,428 windows) | Frozen spec before any frame was read. 8-fold leave-cluster-out. Gap (target-history NLL minus full-summary NLL) is +0.0278 nat [+0.0181, +0.0372]. The mean clears the 0.02 margin and the lower bound does not. Gain, region, budget and retention not run. The `decide()` reason text "target history is sufficient" overstates this: the failure is on the lower bound only. The full arm includes pooled all-edge and other-pair summaries that are not region-specific, so the gap does not show that choosing a region matters. | `REJECT` by the registered rule (narrow) |
| MDCATH-G4 v2 (region-tied summaries; same 8,428 windows, retrospective redesign after the v1 gap was seen) | Gap +0.0113 [+0.0059, +0.0164] on all windows (302 clusters). On the 272 clusters with two chosen pairs: gap +0.0067 [+0.0013, +0.0119]. Wrong-region minus own-region NLL −0.0092 [−0.0175, −0.0013], so another pair's summaries predict slightly better than the queried pair's own. Budget, gain and retention not run. The control is not distance-matched. | `REJECT` |
| H3 loop displacement after core alignment (5 ns, 96 of 120 ATLAS R1 clusters had an eligible loop, 52 event-bearing, 3,720 windows) | v1 gap +0.0469 [+0.0135, +0.0928], lower bound below 0.02. The v1 anchor arms lacked reference anchor distances, a design flaw found after the result. v2 (reference distances in both arms, post-hoc) gap −0.0250 [−0.0753, +0.0137]. Same-frame oracle R2 with a shared tree learner: 4 near anchors 0.03, near + far 0.41, aligned vector ceiling 0.87. Deterministic trilateration (v3, no fitting): R2 0.41 [0.15, 0.63] for 4 near anchors, 0.38 for 8, median condition number about 2. So named distances express part of the aligned displacement, not most of it, and the shortfall is not conditioning. Anchor motion in the aligned frame and the linearization are untested explanations. Budget, gain, region and retention not run. | `REJECT` by the registered gap rule (v1 and v2). Expressiveness inconclusive |

All five ATLAS rows come from `scripts/v3_admission_auxiliary_opportunity.py` on stored per-window scores. The summary report was read before this pass, so these are not outcome-blind. Budget, gap and retention were not run.

No task is `ADMIT`. H2, H3, H4 and MDCATH-G4 have not been scored as admission tasks.

## H4 environment reorganization — direct descriptive study (not an admission score)

Separate from the admission program, [`reports/V4_H4_THERMAL_REORGANIZATION_V1.md`](../../../reports/V4_H4_THERMAL_REORGANIZATION_V1.md) tests the masterplan H4/T04 null (temperature only rescales time) directly on mdCATH multi-temperature trajectories, at matched global nativeness Q, with no propagator and no fitting. Frozen spec `results/v4/h4_reorganization/spec_v1.json`; 400 discovery (train) + 300 replication (validation) domains, test sealed.

- 413↔450 K: whole-signature between-minus-within statistic D≈0 (≤2% of cross-temperature distance exceeds replica noise, CI includes 0 in both splits). The rate-scaling null is **not rejected** at this adjacent-temperature step.
- 379↔450 K: a positive D replicates (Wilcoxon p=1.1e−5) but decays to a CI touching 0 once domains are restricted to <0.01 Q-mismatch. Ensemble shift is partly a Q-mismatch confound; **marginal**.
- H4c (direction, replicated `GO`, tier E3): at matched Q, strand residues keep native contacts above the global mean and helix below it, and this split **strengthens** with temperature. delta_HE = −0.0147 [−0.0231,−0.0059] (discovery), −0.0115 [−0.0188,−0.0040] (replication), driven by helices losing extra contacts at 450 K. delta_CO (contact-order shift) is null, so it is not a simple "long-range breaks first" effect.
- Structural-class stratification (`composition_v1.json`): the helix/strand split lives in mixed alpha/beta domains (helix residual slope < 0, strand > 0, both splits); mainly-alpha helices track global Q (slope CI includes 0). It is an allocation rule inside mixed domains, not intrinsic helix heat fragility.
- Sealed-test one-shot confirmation (`confirm_spec_v1.json` frozen before test frames, `confirm_result_v1.json`): **NOT_CONFIRMED**. P1 single-step delta_HE(413->450) −0.0063 [−0.0165, +0.0039] fails; P2 mixed-domain ladder slopes, P3 mainly-alpha null, P4 no whole-signature reorganization, P5 degree-controlled is_helix < 0 all hold. A runner key-type bug left P2/P3 on empty groups on the first run; recomputed from the saved blob with unchanged functions after P1 was already seen (disclosed).
- Predictive admission of (q_H, q_E) history for future Q (`reports/V4_H4_PREDICTIVE_ADMISSION_V1.md`, spec frozen before frames): **REJECT**. Gain over Q history +1.3% (discovery) / +0.7% (replication), far below 5%; a random equal-size residue partition matches helix/strand in replication; zero gain on mixed domains in replication. H4c is an ensemble allocation rule, not an extra dynamical degree of freedom; it is kept as a physical-consistency readout for generated paths, not a proposer input.
- Rate-scaling transfer to unseen 450 K (`reports/V4_H4_RATE_TRANSFER_V1.md`, spec frozen before frames): **NO_GO** by the frozen 5% gate. A 413 K Q model with Arrhenius-extrapolated time rescaling (s450=1.72 vs oracle 1.82, no 450 K data) beats no scaling by 1.5% [CI excl. 0] and temperature-as-feature by 2.3% [CI excl. 0], closes 55% of the gap to a 450 K refit, and the one-parameter scaling oracle is within 1.1% of the refit. The gate had no power: total recoverable headroom R0 vs refit is only 2.8%. Future environment gates should be stated as fraction of the R0-to-refit gap, preregistered on a new temperature/dataset.
- Rate-scaling transfer v2, held-out 320 K, gap-fraction gate (`spec_v2.json`, frozen before scoring): **NO_GO**. Power precondition met (headroom 12.5%). Arrhenius extrapolation closes 87% [84%, 89%] of the gap with no 320 K data, but a temperature-feature model (348–450 K) beats it by ~1% [CI excl. 0]. Opposite of 450 K, where the feature model was worse than no scaling. One-parameter time rescaling is the only extrapolation stable in both directions (within 1.1–1.7% of refit), but not the best in each.
- T03 local helix segment native retention (`reports/V4_T03_LOCAL_HELIX_V1.md`, frozen before frames; 191 train / 156 validation domains): **REJECT** for neighborhood (L1) and global-rest (L3) arms. Gains 0.7–0.8% (CIs exclude 0) vs 5% gate; neighborhood is not selective over a random equal-count region on the primary score, and global-rest matches or beats it. Cross-task diagnosis: on mdCATH (1 ns stride, 413/450 K), both global and local native-contact futures are near-Markov in the target's own 10-frame history; all extra information totals about 1%.
