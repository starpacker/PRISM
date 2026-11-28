# PRISM Proposer supervision implementation plan

**Goal.** Train a shared physical region and variable selector on a frozen, multi-protein, multi-task ATLAS panel.

**Spec.** PRISM Research Design v2.0 §2, §3, §4.2, §5 and §6. Tasks keep their registered physical outcomes. The learned policy can propose direct or indirect coordinates via executable atom selections. Offline diagnostics study representation, forecast sufficiency and closure before training a new production dynamics model.

- [ ] Implement and test the static whole-protein candidate bank and legal-prefix task encoding in `prism/v2/region_proposer.py`. Preserve stable named atom bindings, use physical geometry, and keep candidate programs independent of subsequent frames.
- [ ] Implement and test temporally disjoint candidate readout, future-task, and conditional closure probes. Use separate development protein and replica tracks; any per-protein probe fitted there serves as retrospective evaluation only.
- [ ] Freeze the nested 30/60/120 R1 roster, all five registered task families, candidate scope, block boundaries, and diagnostic weights before raw extraction. Keep per-source task coverage, failures, program IDs, and costs.
- [ ] Train the first-action proposer, then compare nested training sizes and task-blind, static-region and wrong-region controls on independent development proteins. Record the expert candidate frontier as a retrospective diagnostic.
- [ ] Reuse the learned proposer and frozen diagnostics to extend candidate combinations, hard incremental actions and independent rollout evaluation. Expand to the registered mdCATH and FastFolding tracks as task and topology support permit.
