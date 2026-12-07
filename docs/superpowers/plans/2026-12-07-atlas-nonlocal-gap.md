# ATLAS nonlocal information-gap implementation plan

**Goal:** Execute the supplied Goal4.1-R2 feasibility experiment, preserving negative outcomes and sealed sets.
**Spec:** docs/superpowers/specs/2026-12-07-atlas-nonlocal-gap-request.md
**Architecture:** Reuse native T03 operators/labels and canonical cluster roles. Freeze static region selection, state layouts, nested grouped predictive evaluation and gate rules before new predictions. Execute inline; obtain a fresh final review.
**Tech stack:** Existing Python, MDTraj, NumPy, sklearn, matplotlib; no installation/download.

## Global constraints
90 minute elapsed cap from 2026-12-07 17:58:00 UTC; CPU only; no sealed confirmation native access, new MD, datasets or weights. Original 0.1ns /21-prefix /50-future task, onsets1..49, original rotamer cores and two-observation dwell unchanged. No rollout/admission or causal claim.

## Design decisions
Use a discrete-time conditional hazard model with an explicit survivor bin after lead49, yielding proper event-time NLL. Group all windows/sites per canonical cluster in 5 outer and3 inner folds. Inner tuning uses equal-cluster NLL. Candidate region is static nonlocal contact-graph component; region swaps require genuinely separate components and geometry matching. C/D replace seven target-angle observations by fourteen distance samples:42 float64 circular/scalar slots,336 bytes, equal to A. Derived/static/compute overhead is charged separately. E observes bounded six auxiliary distances with complete target history and is not equal-budget. One deterministic expansion to120 canonical training clusters is allowed only if original30 fail coverage. No auxiliary coordinate search on outer folds.

Alternatives considered: direct multinomial49-bin model is sparse at this sample size; a temporal hazard pools lead information while preserving the original endpoints. No new neural model is warranted within the authorized scope.

## Review focus
- No future-derived input or heldout normalization/model selection.
- Static topology-based regions are physically distinct under frozen separation rules.
- Zero-exposure groups and unmatched controls are never negative event groups.
- NLL uses first-event/survivor probabilities, Brier uses original onset leads.
- Full and matched subsets use paired equal-cluster inference; no post-score widening of coverage/cost tolerances.

## Tasks
- [ ] 1. Freeze numerical protocol and source/role provenance; test leakage, geometry, hazard scoring, folds and decision rules RED→GREEN.
- [ ] 2. Build static original/expansion regions, extract legal native prefixes independently from future labels, retain all failures and denominators; checkpoint.
- [ ] 3. Run nested training-only five-arm models with strong circular/history-aware controls; preserve OOF arrays, model selection and actual costs; checkpoint.
- [ ] 4. Evaluate2000 cluster bootstrap replicates, conditional development replication, two measured-data figures; review, full regression, audit all requirements, commit and push.

## Progress / rulings
User supplied the scientific design and authorized execution/commit/push; routine numerical choices are recorded in spec_v1.json before any new fitting/scoring. Work stays on the user-requested existing research branch (clean except preexisting .claude/).
