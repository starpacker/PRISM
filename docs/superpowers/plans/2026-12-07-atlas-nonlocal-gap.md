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
- [x] 1. Freeze numerical protocol and source/role provenance; test leakage, geometry, hazard scoring, folds and decision rules RED→GREEN.
- [x] 2. Build static original/expansion regions, extract legal native prefixes independently from future labels, retain all failures and denominators; checkpoint.
- [x] 3. Run nested training-only five-arm models with strong circular/history-aware controls; preserve OOF arrays, model selection and actual costs; checkpoint.
- [x] 4. Evaluate2000 cluster bootstrap replicates, conditional development replication, two measured-data figures; review, full regression, audit all requirements, commit and push.

## Progress / rulings
User supplied the scientific design and authorized execution/commit/push; routine numerical choices are recorded in spec_v1.json before any new fitting/scoring. Work stays on the user-requested existing research branch (clean except preexisting .claude/).

### Verified progress
- Task1 complete: numeric protocol checkpoint68f8478; seven behavioral tests RED then GREEN; static-contact and hazard-row guards added. Pre-fit source/spec finalized before new fitting/scoring.
- Task2 complete: checkpoint5c35154 static120, checkpoint e6d122f features/cohort; original T03 training risk815 reproduced. Original candidate24clusters474windows148events20eventclusters; deterministic expansion reaches92clusters1772windows481events74eventclusters. Geometry-matched6clusters77windows25events6eventclusters. No adequate region coverage.
- Task3 running: authorized CPU2 nested fit started2026-12-07 18:08:09UTC from implementation e6d122f. Full-population A/E then frozen matched five-arm evaluation. Incremental fold artifacts preserved. Supplementary external watchdog enforces19:08:09UTC fitting cap; entire-goal deadline19:28UTC.
- Task4 accounting implementation checkpoint58f5e36; full and matched projection benchmarks reproduced all fitted features exactly; matched77-origin timing is separate from full1772 timing. Original code loaded all-atom sources; no minimal-leaf I/O savings claim.

### Review rulings
- Ruling: preserve6 geometry matches in descriptive five-arm evaluation, but exclude2 variable-length JSON mapping mismatches from strict region comparison — frozen exact serializer-length rule means only4 strictly cost-valid region clusters; no post-score rematching or refitting.
- Ruling: fixed five-arm initial experiment proceeds as registered after full A/E fit; stop rule forbids subsequent dictionary/model development and development replication after failed adequate gap, not completion of the already registered five-arm evaluation. Fresh reviewer agreed this boundary.
- Ruling: framework did not originally check separate3600s fit limit internally; independent live-process watchdog installed before cap, actual process elapsed and normal exit will be verified. No claim of per-call preemption from original loop.
- Reporting corrections from independent read-only review: complete per-layout AST/history/mask serialization and shared PDB bytes added; missing prediction identity/PMF audit added with failing regression then11tests GREEN; fair per-layout timings measured on identical77-prefix subset.

### Completion evidence
Task3 complete: original frozen model run1080.546s wall/1573.620s process CPU; complete OOF PMFs and35 selected outer models saved. Main gap0.023672455nats95%CI[-0.027415051,0.087204846], fails0.02 lower-bound margin across92clusters. Primary NO_DEMONSTRATED_INFORMATION_GAP; close family under this protocol, no Goal4.2 or development replication.
Task4 complete: two measured-data figures visually/automatically audited;678full-suite tests passed;289delivery assertions including35real-prefix model replays passed; independent reviewer independently recomputed gap. Existing target-only VAR/circular-duration generated path controls are explicitly distinguished from unrun auxiliary propagator/retention experiments (original raw prediction metadata scope erratum preserved). Final source hashes match verified test manifest.
