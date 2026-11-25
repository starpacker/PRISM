# ATLAS Phase Two Validation

Use the eight previously registered validation clusters. The eight final test clusters stay unopened.

- Q2 retains both query endpoints exactly at K=8/16. Compare single frame, last two frames, pooled eight frames, and an exponential state initialized from eight observed frames. The principal validation comparison uses a 5 ns independent R3 rollout, streaming memory versus pooled history and versus the two-frame model. Decay is selected on the purged R1 suffix, separately for each forecast horizon.
- Q1 uses identical generated centroid trajectories across the affine, static-moment and dynamic-moment readouts. The principal validation comparison uses a 1 ns independent R3 rollout and compares the dynamic moment with the training mean constant moment. Track the extra scalar per history frame.
- For both, train only on the original R1/R2 prefixes, use the existing W1/ACF composite, report energy score and failure counts, and pair at the protein level. This is a prospective validation-set test of representation mechanisms with within-protein fitting. Subsequent unseen-protein tests require training a shared model with development proteins and freezing method and cost settings before the eight final systems are opened.
