# mdCATH prospective structural instability pilot

- Freeze topology/sequence groups before reading coordinates. Sample R0–R2 from train proteins and R4 from new and seen development proteins. Keep original PRISM final cohorts closed. Save task choices, time-grid, masks and exclusions.
- Use the already screened 25% loss of frame-zero regular secondary-structure classes sustained over three future frames. Predeclare reference starts and horizons. Keep the 16 ns first-window event Brier as primary. Score 4–64 ns separately and report available cases. Use evenly spaced 1 ns trajectory observations and a 2 ns history.
- Train a common geometry encoder on radius, native contact retention, block separation and future DSSP instability. Use soft sparse pooling over overlapping spatial support and a shared auxiliary-memory model. Preserve group provenance and check causal rollout.
- Compare task-agnostic projection, retrained Markov, same-map memory disabled, coordinate-history direct prediction and privileged observable-history prediction. Report held-out scores, sample support, costs and task-conditioned coordinates.
