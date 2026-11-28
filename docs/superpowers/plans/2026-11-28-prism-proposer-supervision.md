# PRISM Proposer supervision implementation plan

**Goal.** Train a shared physical region and variable selector on a frozen, multi-protein, multi-task ATLAS panel.

**Spec.** PRISM Research Design v2.0 §2, §3, §4.2, §5 and §6. Tasks keep their registered physical outcomes. The learned policy can propose direct or indirect coordinates via executable atom selections. Offline diagnostics study representation, forecast sufficiency and closure before training a new production dynamics model.

- [x] Implement and test the static whole-protein candidate bank and legal-prefix task encoding in `prism/v2/region_proposer.py`. Preserve stable named atom bindings, use physical geometry, and keep candidate programs independent of subsequent frames.
- [x] Implement and test temporally disjoint candidate readout, future-task, and conditional closure probes. Use separate development protein and replica tracks; any per-protein probe fitted there serves as retrospective evaluation only.
- [x] Freeze the nested 30/60/120 R1 roster, all five registered task families, candidate scope, block boundaries, and diagnostic weights before raw extraction. Keep per-source task coverage, failures, program IDs, and costs.
- [x] Train the first-action proposer, then compare nested training sizes and task-blind, static-region and wrong-region controls on independent development proteins. Record the expert candidate frontier as a retrospective diagnostic.
- [x] Add whole-chain side-chain candidates and train a matched-region supervision control on the existing five tasks and 120 ATLAS training clusters.
- [x] Measure one- and two-variable layouts under three physical history slots. Train and calibrate ADD, BUNDLE, and STOP in R1 and report predictive and retrospective pair choices separately.
- [ ] Improve reward prediction and stability of the temporal probes, validate on compound tasks, and evaluate learned layouts with independently trained shared dynamics and strong rollout controls. Extend to registered mdCATH and FastFolding tracks as the task and topology contracts permit.
