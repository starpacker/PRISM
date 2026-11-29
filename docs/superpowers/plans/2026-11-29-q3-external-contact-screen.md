# Q3 External Contact Implementation Plan

**Goal** · Check whether a hard physical measurement outside the registered task observable improves Q3 in free rollout on held sequences.

**Spec** · PRISM_Research_Design_v3.0.md §§3.2 and 6.3.

- [ ] Bind adjacent non-native pairs outside both Q3 operand sets using static distance or incremental prefix motion. Build a strictly distance- and separation-matched opposite-side binding with complete match or explicit fallback.
- [ ] Extend the frozen 20-byte specialist with a 2-byte external count and its 8-byte causal mean. Match the existing 30-byte time residual. Test independent external and target capacity and exact zero-feedback parity.
- [ ] Freeze native labels, cutoffs, original folds and path scores. Project the external measurements on the 120 native R1 groups. Fit on the original three inner folds, select on one, and seal the remaining group's free paths before independent scoring.
- [ ] Compare to the equal-byte time residual, strict region swap, the strong 20-byte threshold and toggling specialists. Report all original risk windows, common support, temporal coverage and the original 5% promotion rule. Replay projections, paths and scores.

The same projection also supports a separate representation check. Match the static and dynamic models under the compact anchor and under all 21 target frames plus the anchor. Calibrate predictive variance on the inner holdout only and preserve exact held labels. This check uses CRPS and NLL at the frozen physical leads and keeps the original free-path result separate.
