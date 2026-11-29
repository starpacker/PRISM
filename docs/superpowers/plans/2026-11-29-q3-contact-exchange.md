# Q3 Balanced Contact Exchange

**Goal** · Determine whether the identities of exchanging contacts add reproducible prediction information after all permitted aggregate count observations are retained.

**Design** · Reuse the registered Q3 native boundary subgroup and its same-capacity, distance-matched swap. For each interval, retain the minimum of the number formed and number broken. Together with the count difference this recovers both fluxes exactly. Measure whole-query and subgroup exchange in the legal 21-frame prefix. Compare exact target history, named subgroup counts, global exchange, local exchange and a disjoint cluster shuffle under identical probability estimators.

- [x] Test that zero net count change can contain exchange and that subgroup supports and flux reconstruction are exact. Implement the closed-prefix projection in `prism/v3/q3_contact_exchange.py`.
- [x] Freeze that protocol in `scripts/v3_q3_contact_exchange.py`, including 96 R1 fit clusters, 24 R1 calibration clusters, the original development tracks, horizons of 0.1/1/5 ns, and the 0.05 nat diagnostic margin. Use integer likelihood and common static metadata. Verify both estimator sizes have power to detect a known driver before reading the native scores.
- [x] Seal native prefix counts, hard addresses and forecasts before reading the previously archived and independently verified target labels. Score both layouts and all three development tracks, retain absolute risk, calibration, and adjusted cluster intervals, and rederive the forecasts and scores. [Report](../../../reports/ATLAS_V3_Q3_CONTACT_EXCHANGE_V1.md)

The original 5 ns full rollout score continues to use W1 and ACF. This experiment tests the representation critic. Final confirmation remains sealed. A promising variable must still be co-generated and compared against the 20-byte specialist before Proposer training can use rollout labels.
