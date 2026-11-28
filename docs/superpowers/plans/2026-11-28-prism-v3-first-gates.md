# PRISM v3.0 First Gates Implementation Plan

**Goal.** Start the independently scored dynamics and Task–Protein Alignment work, with a common DSL path for the registered dual-site event.

**Architecture.** Keep the v2 scalar contracts and add an AND node to the existing Prediction AST. The independent evaluator labels leaf events from native trajectories and the readout combines onset indicators within paired generated paths. Run the fixed-layout dynamics matrix and dual encoder work in parallel.

**Spec.** [PRISM v3.0](../../../PRISM_Research_Design_v3.0.md), especially §§4–7.

- [x] Test and implement ordered event leaves, common protocol, joint eligibility, right censoring and paired-path prediction in the existing scalar parser, labeler and readout.
- [x] Freeze and replay the general AST on the existing 120 training and 111 development trajectories. Compare every origin with the previously registered independent archive. Record input hashes, failures, counts and cost.
- [x] Fit and independently score the initial, matched-input T03 layout × dynamics matrix. Separate representation probe scores from free rollout scores and use the native Brier and split contracts.
- [x] Register and run the paired-path, independent dynamics, within-window shuffled, and marginal product controls on the frozen dual-site task.
- [ ] Extend the layout × dynamics matrix to hand-specified auxiliary and training-search layouts, improve core residence fidelity, and pass the shared-kernel ordering gate before training on rollout utility.
- [x] Implement and verify the v3 dual encoders and region pointer. Train and score within the declared local development protocol, retaining candidate, arm and per-protein evidence.
- [x] Replay learned single-site and compound ASTs on identical native prefixes. Audit every hard first-action binding and retain a task-blind and pooled control.
- [x] Train the fixed-target conditional ADD rankers on T03/T04 R1 and score T03 with separate R1-only representation and independent physical rollout models. Match physical storage for ADD and the extra target sample. Audit ranked atom support and task-swapped, pooled, blind and finite-search controls.
- [x] Replay identical frozen ADD weights and shared dynamics on all registered T04 development windows with the original terminal Brier and matched histories. Archive the operator concentration and counterfactual controls.
- [x] Fit and separately score multi-horizon physical closure probes and a hidden-driver sensitivity control. Test a task-independent circular phase model and archive both its improvement and remaining T03 rank reversals.
- [x] Replay the two frozen T03 torsion layouts with a causal dwell/activity state and a factorized departure hazard. Verify unchanged physics under task substitution and separately ablate the gap hazard. The original rank gate remains open.
- [x] Replay the wrong-support T03 paths under three frozen engines. Isolate the static and temporal contributions of the original bridge, and audit that bridge on native wrong-support projections after sealing. Preserve the original rank test. [Readout audit](../../../reports/ATLAS_V3_T03_READOUT_AUDIT_V1.md)
- [x] Separate operator choice from region ranking with R1 cluster-fold offers. Evaluate both registered task families with matched-history and same-operator counterfactuals.
- [x] Integrate the circular transition into a bidirectional mixed-layout generator and evaluate a fixed-layout two-message ablation on native T03 development.
- [x] Cross the factorized T03 layouts with the frozen bidirectional kernel. Replay both direct history baselines and evaluate operator, same-operator region and same-layout message interventions.
- [x] Audit zero-refit native FastFolding transfer under its original clock and score. Record the accuracy shortfall.
- [x] Lock chronological R1 fit, selection and held-score blocks for the existing T01/T02/T03/T04/T11 families. Compare ADD, BUNDLE, same-operator replacement and multiple direct-target histories. Archive the T03 diagnostic budget amendment and verify exact parity for all other tasks.
- [x] Cross the R1-frozen T02 layouts with a common relational kernel and per-layout mixed-history VAR on the original independent R2 and R3 rollout windows. Seal generated paths before independent scoring and preserve the negative equal-storage findings.
- [x] Audit query-local and nonlocal coverage with identical per-operator search counts and matched-budget history probes on the five R1 families. Recheck equal probe capacity and held-cluster static ranking. The candidate and alignment gain gates remain open.
- [x] Add pooled T02 H3/H5/H21 free rollouts with actual angular scalar queues and reproduce the archived 336-byte ambient H21 model. Verify bit-exact 40-byte replay for the prior mixed H5 and BUNDLE.
- [x] Cross fixed R1 T04 region layouts with per-layout physical VAR, two frozen task-independent shared kernels and strong exact-replayed target rolling controls on independent replicas. Record the negative region and rank-transfer gates.
- [x] Hold T04 physical mappings fixed, select equal-storage history layouts in R1 and replay both independent tracks. More auxiliary history did not recover the region benefit.
- [x] Audit the existing T07 observable on frozen sequence and source folds across all three training temperatures. Archive the equal-budget Cα and backbone O–N comparisons, outcome-fixed region interventions and larger-budget diagnostic. The transfer gate remains open.
- [x] Score the registered native dual-site T03 conjunction on sequence-held R1 folds. Preserve both target histories and test same-storage geometry, region replacements, and joint dependence with fixed marginal CDFs. The candidate opportunity gate remains open.
- [x] Screen native residue position and persistence cues within T07 at the original event endpoint and the 1/4/8 ns physical leads. Use count-preserving controls, re-fitted controls and exact original risk windows. The equal-storage gate remains open.
- [x] Reuse the registered ATLAS Q3 edge observable on canonical R1. Compare typed contact supports and refitted region swaps, then compare recurrent moment memory and spatial context with equal dynamic state. Archive held-window CRPS and preserve the original rollout contract.
- [x] Replay Q3 with the R1-frozen three-scalar causal memory and 3/4/21 raw-history layouts. Score the original path metric on separately reported unseen-protein, R2 and R3 development tracks under two innovation settings. Retain the resulting compact pure-target control.
- [x] Compare equal-storage fourth-state spatial and time layouts in free Q3 rollout on held R1 sequence folds. Refit address swaps, remove spatial feedback in a frozen model, and check same-query selection across nonoverlapping chronological windows.
- [x] Freeze the R1-selected weighted-variance action and replay it against the original 24-byte baseline on all three Q3 development tracks. Preserve 24- and 32-byte pure-target references for future spatial layouts.
- [x] Test exact additive Q3 subgroups with the aggregate observation and two existing memory moments held fixed. Compare same-budget time, refitted edge swaps, and removal of spatial feedback. The threshold-bound edge group improves against its swap but has yet to clear the time-control gate. [Partition rollout](../../../reports/ATLAS_V3_Q3_CONTACT_PARTITION_V1.md)
- [ ] Select a registered collective or compound task with a cross-replica conditional benefit over intact target history. Use matched static and same-operator region controls to localize the useful information before supervised Proposer training.
- [ ] Train conditional and compound layouts with separate future-risk and closure targets. Demonstrate a reproducible gain over same-budget extended target history, pooled fusion, swapped support and training-only finite search in independent rollout.
- [ ] Preserve confirmation cohorts for the eventual independent cross-mechanism and cross-source claims. The first gates do not establish strong generalization or an end-to-end GO.
