# T15 Matched-Context Dynamics

**Goal** · Localize the direct-versus-rollout T15 gap at the same 20-byte target state and distinguish common static graph and known physical clock information from multistep transition failure.

- [x] Verify exact old time-path parity when corrections are disabled and verify that clock conditioning advances only from the supplied physical origin.
- [x] Fit stationary, graph, clock and joint input controls on frozen R0–R2 training. Match direct quantile input controls and fit task-independent one-step innovations. Select correction strength by held-training physical CRPS across multiple leads before development predictions are sealed.
- [x] Independently score original endpoint CRPS and per-lead path bias, replay all physical fits and forecast hashes, and report both original tracks, costs and gate status. Keep historical test and confirmation sealed.

The external simulation clock captures most of the original endpoint gap and establishes a stronger time-only dynamic state reference in this protocol. [Experiment report](../../../reports/MDCATH_V3_T15_CONTEXT_DYNAMICS_V1.md)
