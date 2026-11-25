# PRISM Phase Two Implementation Plan

> Use the inline Superpowers execution and verification workflows. Verify each experiment before expanding its scope.

**Goal:** Identify conditions under which learned task-conditioned space and memory selection improves observable rollouts beyond matched strong controls.

**Architecture:** Separate projection readout, fixed-map transition, and candidate selection experiments. Use reference-coordinate readout only as a diagnostic. Fit transition models on past windows and freeze candidate choices before reading the test replica.

**Stack:** Existing Python, NumPy, SciPy, and local ATLAS. Follow RESEARCH_PLAN.md §§3–10 and AGENTS.md.

- [x] Implement exact-budget contiguous maps that keep both Q2 query residues as singleton beads. Compare a uniform remainder, sequence-local refinement, reference-geometry-local refinement, and distributed refinement.
- [x] Measure projected readout error and compare H=1, ordered H=8 and matched shuffled H=8 on the existing pilot at 1/5 ns. Preserve R1/R2 fit versus purged R1 selection versus R3 diagnosis. Report CPU timings without presenting them as GPU performance.
- [x] Compare validation-selected candidates against the fixed endpoint baseline at matched K/H. Analyze effects per protein and by horizon. Confirm raw evidence and preserve possible negative outcomes.
- [ ] Profile closure, fit a more expressive shared model if the diagnostic supports it, and freeze a fresh cluster-disjoint confirmation cohort for E4–E7. Run the paired task and budget grid, external matching, mdCATH E8, and the remaining submission gates in that order.

Validation and negative results are recorded in reports/PHASE2_TASK_SUFFICIENCY.md. The 40-system prospective queue is divided into 24 development, 8 validation and 8 final test clusters. Only development and validation trajectories were opened.
