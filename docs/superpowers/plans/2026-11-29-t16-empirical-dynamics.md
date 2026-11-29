# T16 Empirical Physical Dynamics

**Goal** · Test whether native multistep physical fluctuations reduce the original T16 marginal and joint passage biases compared with an empirical one-step process and the strong archived state kernel.

- [x] Test conditional blocks with exact same-anchor transport, causal continuation at block boundaries, integer count support and sequence-group exclusion.
- [ ] Freeze a single empirical donor library from the expanded T16 fitting groups. Reuse three-frame prefixes, statics and simulation clock. Fit all model statistics on training physical coordinates. Use a shared maximum block size of 20, 3 ns fitting stride and 12 nearest eligible donor anchors. Exclude the query sequence group on both development tracks.
- [ ] Compare 1, 5 and 20 ns chunks with a common correction, prefix, randomness schedule and independent calibration data. Select duration with held-training multi-horizon physical CRPS. Charge 72 bytes for the rolling history plus an 8-byte donor index and block phase upper bound. Report the physical library size and inference time separately.
- [ ] Seal all development forecasts, with 3 seeds and 64 paths per seed. Compare identifiable T16 event CDF Brier, physical CRPS, three marginal CDFs and full-window re-pairing on the original 82 unseen and 102 R4 windows. Preserve the old 72-byte state and re-paired controls and their exact forecasts. Replay the bank and independent outputs. Keep confirmation unopened.
