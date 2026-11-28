# PRISM Proposer supervision implementation plan

**Goal.** Train a shared physical region and variable selector on a frozen, multi-protein, multi-task ATLAS panel.

**Spec.** PRISM Research Design v2.0 §2, §3, §4.2, §5 and §6. Tasks keep their registered physical outcomes. The learned policy can propose direct or indirect coordinates via executable atom selections. Offline diagnostics study representation, forecast sufficiency and closure before training a new production dynamics model.

- [x] Implement and test the static whole-protein candidate bank and legal-prefix task encoding in `prism/v2/region_proposer.py`. Preserve stable named atom bindings, use physical geometry, and keep candidate programs independent of subsequent frames.
- [x] Implement and test temporally disjoint candidate readout, future-task, and conditional closure probes. Use separate development protein and replica tracks; any per-protein probe fitted there serves as retrospective evaluation only.
- [x] Freeze the nested 30/60/120 R1 roster, all five registered task families, candidate scope, block boundaries, and diagnostic weights before raw extraction. Keep per-source task coverage, failures, program IDs, and costs.
- [x] Train the first-action proposer, then compare nested training sizes and task-blind, static-region and wrong-region controls on independent development proteins. Record the expert candidate frontier as a retrospective diagnostic.
- [x] Add whole-chain side-chain candidates and train a matched-region supervision control on the existing five tasks and 120 ATLAS training clusters.
- [x] Measure one- and two-variable layouts under three physical history slots. Train and calibrate ADD, BUNDLE, and STOP in R1 and report predictive and retrospective pair choices separately.
- [x] Train and ablate component critics for representation, task prediction and closure. Independently score first-action T03 layouts with shared dynamics and a same-history angular kernel. Archive strong and matched-input controls separately.
- [x] Register and audit the paired-path dual-site T03 conjunction on the frozen ATLAS cohorts. Compare the raw joint labels with the independently derived child event labels.
- [ ] Extend the existing Task DSL with the v2.0 Prediction AST. Compile dual-site AND through the ordinary evaluator, task encoder and Proposer. Preserve the registered scalar tasks and use the independent paired-path scorer as a replay check.
- [ ] Use the R1 panel and frozen training-only blocks to supervise region pointers and ordered ADD/BUNDLE/STOP on direct, emergent and compound tasks. Evaluate task and region swaps, atom support and per-variable deletions at matched state cost. Measure joint events from paired paths and compare against the child-marginal product control. Compare independent free rollout with strong controls, alongside independent closure probes.
- [ ] Extend to registered mdCATH and FastFolding tracks and audit flagship pocket coverage. Test a text-to-DSL or text-to-task-embedding input on existing benchmark tasks after the structured interface has a stable reference. Compare paraphrases against numerical and regional counterfactual prompts.
