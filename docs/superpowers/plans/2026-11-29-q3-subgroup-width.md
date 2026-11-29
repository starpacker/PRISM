# Q3 Subgroup Width Implementation Plan

**Goal** · Measure whether varying the breadth of a named contact subgroup improves the established 20-byte Q3 layout, and whether a query-conditioned ranking can capture that gain on held sequence groups.

**Spec** · PRISM v3.0 §§3.1, 3.2, 5.1 and 6.3. Reuse the original Q3 contact operands, 21-frame initialization, physical clock, seeds, held windows and primary W1/ACF aggregate. Use the existing 72/24/24 R1 partitions. Keep development and confirmation sealed.

- [x] Test nested threshold and switching group bindings at multiple widths, a prefix-only transition-coverage rule and its disjoint, capacity-matched swap. Reuse the archived quarter-group bindings and compact two-count, two-EMA dynamics.
- [x] Compare per-role specialist fits at 20 persistent bytes, including exact quarter specialist replay. Fit a regularized conditional action ranking using out-of-engine-fit calibration predictions. Compare a global calibration rule, the same model with protein-shared features, and sister-query feature swaps. Record selected widths, atom support and actual costs.
- [x] Seal models, actions and held free paths before original-label scoring. Verify boundary and switching path parity, all original denominators and exact refits. Apply the original 5% promotion threshold against strong 20-byte specialists and the 32-byte time baseline. Treat held-outcome minima as diagnostic.

The calibrated width selector preserved the time-control advantage. Query-conditioned choices did not improve the registered risk, and the best retrospective width per held query fell below the promotion threshold. [Experiment report](../../../reports/ATLAS_V3_Q3_SUBGROUP_WIDTH_V1.md)
