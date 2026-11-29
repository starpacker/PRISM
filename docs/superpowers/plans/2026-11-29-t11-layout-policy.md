# T11 Conditional Layout Policy

**Goal** · Train and independently test a single T11 auxiliary action from the verified short-history physical feedback family.

- [x] Freeze native 60-group R0–R2 and separate R3, R4 and unseen development tracks. Use only four-fold source-held R0–R2 forecasts as supervised action labels and retain original risk sets and Brier.
- [x] Train task-prefix conditional risk differences for the physical region and time actions. Compare locked fixed, target-history-only and shape-swap policies with the same candidate rollouts. Record chosen physical supports and per-action predicted gains.
- [x] Seal models, prefix-only decisions and physical paths before evaluating independent tracks. Replay parameters, policies, risks and paths, and separate realized policy gain from retrospective menu opportunity.

Action changes under shape intervention replicated, with unresolved task benefit on all held tracks. Retrospective menu gains fell below the original threshold. [Experiment report](../../../reports/MDCATH_V3_T11_LAYOUT_POLICY_V1.md)
