# Bidirectional T03 phase dynamics

This experiment advances a native H3 target torsion and an optional H1 auxiliary in one stochastic update. The target hazard receives the current auxiliary. The auxiliary's chart increment receives the current target H3. Both read the same pre-step state and the generator receives physical values, static descriptors, and innovations. A matched H4 target-only arm and an H3 target-only arm share the frozen phase model. The attention ablation holds the layout and weights fixed while removing messages in both directions.

The generator is `prism.v3.coupled_phase.generate`. For a new selector, supply a batch of retained target histories, PDB descriptors and phase uniforms, plus the optional homogeneous typed auxiliary batch, static references, and independent innovations. Task eligibility and passage readout are applied outside the generator.

Use a separate worktree at source checkpoint `dd2108f` with the existing local ATLAS configuration and prior frozen artifacts. Run `python -m scripts.v3_score_t03_coupled_phase` with `freeze`, `fit`, and `forecast`. Commit the generated config, fit, forecasts, and seal to authorize the independent `evaluate` stage. The confirmation set remains sealed.

[Results and limitations](../../../reports/ATLAS_V3_T03_COUPLED_PHASE_V1.md)
