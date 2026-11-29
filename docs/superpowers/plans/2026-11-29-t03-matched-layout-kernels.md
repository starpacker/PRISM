# T03 Matched Layout and Dynamics Implementation Plan

**Goal** · Separate the predictive value of an executable auxiliary layout from the ability of a physical engine to evolve it, on the original T03 developer tracks.

**Spec** · PRISM_Research_Design_v3.0.md §§3.2, 5.1, 6.3 and RESEARCH_PLAN.md.

- [ ] Test and implement an exact four-scalar state for H4 and H3+H1. Fit a wrapped linear innovation model and a categorical angular kernel to the same R1 physical transitions. Verify bounded physical coordinates, deterministic innovations, and rejection of extra dynamic inputs.
- [ ] Register and measure fixed manual nonlocal Cα separation, its static-distance-matched replacement, the R1 finite-rule choice, the frozen learned pointer, and H4. Report unsupported matched pairs and use an explicit H4 fallback. Keep 21-frame access, initial basin, 0.1 ns clock, 5 ns horizon, three seeds, and the original 49-point Brier.
- [ ] Use retained-state probability probes, wrapped VAR, a circular core kernel, and the previously fitted shared kernel. All free rollouts use four float64 physical slots. Train only on registered R1. Seal all predictions and mappings before accessing development outcome labels.
- [ ] Score unseen-protein development and R2/R3 separately. Compare each auxiliary against H4, the matched region and search controls, with cluster-paired intervals and material concordance counts. Keep the historic Phase 01 threshold and archives unchanged. Reproduce sealed paths and independently recompute summaries.
