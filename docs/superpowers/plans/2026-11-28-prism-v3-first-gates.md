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
- [ ] Train conditional auxiliary and compound layouts with separate future-risk and closure targets. Compare against exact AST, same-budget extended target history, pooled fusion and training-only finite search in independent rollout.
- [ ] Preserve confirmation cohorts for the eventual independent cross-mechanism and cross-source claims. The first gates do not establish strong generalization or an end-to-end GO.
