# T07 Distance Feedback Implementation Plan

**Goal** · Determine whether the existing named O–N geometry improves generated T07 physical paths and event prediction, conditional on an equal-storage target memory.

**Spec** · PRISM_Research_Design_v3.0.md §§3.2, 5.1 and 6.3.

- [x] Test and implement a task-independent feedback law on the exact 14-byte bounded count kernel. Adjust only the probability of a negative, zero or positive next increment and retain support and the intra-direction conditional law. Evolve the soft distance and time-reference state from generated coordinates. Require exact zero-feedback parity.
- [x] Use the frozen original and strictly matched supports on their intersection. Re-measure native scalar traces by address, verify all permitted prefixes, and put complete traces in separate sequence-fold archives. Keep the original risk windows and use exact base fallback on unavailable windows.
- [x] Fit only on three complement folds, calibrate feedback strength using physical count CRPS in the fourth, and refit on all four. Compare both unscaled and frozen strengths for native support, strict region swap and faster target memory. Seal original paired free paths before evaluating task outcomes.
- [x] Report original 16 ns Brier and count/persistence statistics by temperature and replica. Replay models, paths, scores, and complete denominator. Unseen-development and confirmation are outside this training-stage diagnostic.
