# PRISM Goal 4.1-R — Multi-source Dynamics Opportunity Screening

## 0. Project context

Repository: starpacker/PRISM

Branch: research/prism-v2-benchmark

Reference commit: 648bcd9bb6ff57de3f0bffbef15f3fb7aef8ce6a

Target publication: Nature Methods.

PRISM aims to autonomously discover physically interpretable, task-dependent spatial coordinates and necessary temporal memory for protein conformational dynamics, generate independent stochastic trajectories, and produce experimentally testable mechanism predictions.

Goal 4.1 passed as a complete negative FastFolding coverage audit.

All 12 FastFolding caches containing 20,764,978 frames were audited, but all 40 candidate tasks remain INVALID_PHYSICAL_CLOCK.

FastFolding is not a mandatory dependency of the scientific project.

Three existing local datasets are available:

- ATLAS
- mdCATH
- FastFolding

OpenMM-based targeted simulation is a future fallback and is explicitly excluded from this goal.

## 1. Objective

Identify physically meaningful, statistically evaluable conformational event tasks across all three existing datasets that warrant subsequent target-history information-gap testing.

Prioritize scientific opportunity rather than any particular dataset.

This goal concerns data eligibility, event coverage, physical expressiveness and benchmark feasibility.

It does not establish auxiliary-coordinate superiority, dynamical sufficiency or causal mechanisms.

## 2. Required reading

Inspect existing code, manifests and research evidence before implementing anything:

- PROJECT_OVERVIEW.md
- PROJECT_STATUS.md
- PRISM_Research_Masterplan_v4.0.md
- RESEARCH_PLAN.md
- reports/M0_report.md
- reports/BENCHMARK_V1.md
- reports/V5_FASTFOLDING_EVENT_AUDIT_V1.md
- reports/ATLAS_T03_ROTAMER_V1.md
- reports/ATLAS_V3_JOINT_PASSAGE_V1.md
- reports/MDCATH_T07_UNSEEN_EXPANSION_V1.md
- reports/V4_T03_LOCAL_HELIX_V1.md
- reports/FASTFOLDING_MOTHER_SOURCES_V1.md
- docs/superpowers/plans/2026-11-30-hard-task-admission.md
- results/benchmark/development_tasks_release_v1/index.json
- Existing canonical dataset splits and source-role manifests.
- Existing FastFolding clock, integrity, reference and event audit artifacts.

Reuse existing evaluators, loaders, source manifests, event definitions and regression tests wherever possible.

Do not repeat previously completed full-dataset integrity scans unless an identified discrepancy requires it.

## 3. Research restrictions

- No OpenMM simulations.
- No new MD data generation.
- No new trajectory or model downloads.
- No neural-network training.
- No GPU experiments.
- No Proposer redesign.
- No propagator redesign.
- No fitting or scoring of predictive models.
- No access to sealed confirmation outcomes.
- No weakening of previously frozen coverage or task-admission thresholds.
- Preserve previous negative scientific results.
- Do not automatically proceed to Goal 4.2.

Proposed total execution budget: two CPU-based wall-clock hours.

Reserve approximately 30 minutes for ATLAS, 45 minutes for mdCATH, 25 minutes for FastFolding recovery and 20 minutes for integration, testing and reporting.

These are allocation guidelines within the total resource cap, not mandatory consumption targets. Existing valid artifacts should be reused to reduce costs.

Stop and checkpoint when the total resource budget is reached.

## 4. Task R1 — Unified dataset capability inventory

Build a unified capability registry for ATLAS, mdCATH and FastFolding.

For each source, record:

- Available protein systems and sequence clusters.
- Available independent mother trajectories and replicas.
- Physical clock provenance.
- Native sampling intervals and registered downsampled intervals.
- Simulation conditions and temperature.
- Coordinate and topology availability.
- Available atom-level, residue-level and interaction observables.
- Existing event labels and risk sets.
- Available train/development and independent evaluation tracks.
- Existing coverage certificates.
- Known failure conditions and previously rejected scientific tasks.

Distinguish directory counts, verified systems and scientifically eligible systems.

Use existing global canonical grouping and cross-source homology controls.

Keep independent replica, unseen protein and cross-source generalization as separate concepts.

Do not treat the same frame count, numerical replica identifier or simulation condition as proof of independence.

Deliver a machine-readable dataset capability matrix.

## 5. Task R2 — ATLAS conformational event screening

Priority: P0.

Reuse the existing physical-clock and benchmark infrastructure.

Candidate family A: Non-local conformational gating.

Investigate static eligibility and event coverage for:

- Side-chain rotamer switching.
- Local contact formation or rupture.
- Local loop or structural rearrangement.
- Events with geometrically plausible, spatially separated interaction partners.

Candidate auxiliary variables may include:

- Non-local contacts.
- Remote residue distances.
- Regional relative orientation.
- Contact-network connectivity.
- Coupled regional geometric states.

Candidate family B: Coupled conformational switching.

Reuse existing multi-site and joint-event infrastructure to screen:

- Sequential transitions.
- Competing transitions.
- Relative transition delays.
- Joint AND/OR events.

Treat ordered and joint events as propagator stress-test candidates unless subsequent information-gap and region-selectivity tests establish their suitability for representation discovery.

Do not assume that two coupled events necessarily require an additional physical variable.

For every candidate:

1. Verify registered physical time and source identity.
2. Reuse existing risk sets where definitions match.
3. Register new definitions and static selection rules before extracting new event labels.
4. Count events, eligible origins, censoring, protein clusters and replicas.
5. Report event-bearing and non-event-bearing groups.
6. Verify that target histories and candidate auxiliary variables can be computed without future information.

Record cryptic pocket opening as a deferred candidate unless an independent, validated cavity evaluator and adequate labels already exist.

Do not introduce a distance proxy and call it a verified pocket-opening event.

## 6. Task R3 — mdCATH competing structural event screening

Priority: P0.

The existing continuous global-Q and local-helix studies did not establish sufficient auxiliary-coordinate value.

Do not repeat these rejected protocols as new experiments.

Instead, screen genuinely distinct event-based tasks.

Candidate family C: Competing regional destabilization.

Examples:

- Which of two registered structural regions first enters a sustained destabilized state?
- Which contact network loses structural integrity first?
- Does a locally destabilized region recover or proceed toward more extensive unfolding?
- Do comparable structural states enter different subsequent destabilization pathways?

Reuse existing DSSP, native-contact and T07 evaluators when valid.

Define structural regions from static structures or training-only registered procedures.

Before reading new event outcomes, freeze:

- Region eligibility.
- State and event definitions.
- Physical dwell requirements.
- Observation and prediction horizons.
- Competing-risk categories.
- Censoring rules.
- Coverage floors.
- Grouping and statistical units.

Use each registered temperature separately unless a pooled protocol is physically justified and registered.

Check that sampling resolution is adequate for the proposed events.

A 1 ns sampling interval must not be used to claim resolution of faster transition sequences.

Do not treat temperature-induced unfolding as physiological functional switching.

Do not condition eligibility only on completed unfolding episodes.

Retain simultaneous, unresolved and censored competing outcomes.

## 7. Task R4 — Bounded FastFolding recovery

Priority: P1, conditional.

Do not repeat exhaustive scanning of all 20,764,978 cached frames.

Begin with provenance discovery:

- Original MD files, if locally available.
- Original physical-clock metadata.
- Export and preprocessing scripts.
- Source manifests.
- Independent mother-trajectory records.
- Timestamp-labelled sidecars.

Primary recovery candidate:

- Raw source: 1FME-1-protein.
- Candidate timestamp alias: BBA_325K_102ms.

This source belongs to the frozen training/development group and has previously verified geometric timestamp anchors.

Separate frame identity verification from physical-clock provenance.

Do not globally reject an alias solely because some files violate its nominal time grid.

Do not resolve duplicate timestamp candidates simply by choosing the nominal-grid match.

Only certify continuous segments when source identity, clock provenance, frame consistency and physical continuity are established.

Split at unresolved gaps or conflicts.

Reuse existing longer verified-window artifacts, including the previously registered CLN025 long-window protocol, when appropriate. Preserve their original definitions, roles and evidentiary scope.

Do not use the CLN025 coverage-evaluation role for development decisions or threshold fitting.

Apply the existing Goal 4.1 specification revision 1.2 to new coverage measurements within that protocol.

Do not pool historical event counts obtained under incompatible basin or dwell definitions.

Retain the existing FastFolding directional-event, branch-event and independent-source coverage requirements.

If original physical-clock provenance cannot be established within the allocated resource budget, return RECOVERY_BLOCKED or RECOVERY_PARTIAL and continue the other dataset tracks.

FastFolding recovery failure must not block completion of ATLAS or mdCATH screening.

## 8. Task R5 — Unified scientific opportunity registry

Construct one candidate-task registry spanning all three datasets.

Each entry must contain:

- Unique task ID and version.
- Dataset and protein cohort.
- Physical question.
- Target observable and event definition.
- Candidate auxiliary physical variable families.
- Observation prefix and prediction horizon.
- Physical clock certificate.
- Source and reference provenance.
- Eligible protein clusters and independent sources.
- Eligible risk origins.
- Positive and negative event counts.
- Competing branch counts where applicable.
- Censoring rate.
- Effective sample size or explicit unresolved status.
- Physical expressiveness of the target and auxiliary variables.
- Existing negative evidence relevant to this task.
- Estimated future scoring cost.
- Screening status and reason.

Use the following screening statuses:

- ELIGIBLE_FOR_GAP_TEST
- ELIGIBLE_AS_PROPAGATOR_STRESS_TEST
- COVERAGE_ONLY
- INSUFFICIENT_EVENTS
- INSUFFICIENT_INDEPENDENCE
- INVALID_PHYSICAL_CLOCK
- LABEL_UNRESOLVED
- EXPRESSIVENESS_LIMITED
- PREVIOUSLY_REJECTED
- RESOURCE_LIMIT_REACHED
- NOT_RUN

Do not use ADMIT.

Formal admission requires later budget, gap, gain, region and free-rollout retention tests.

## 9. Task R6 — Outcome-blind candidate prioritization

Rank eligible tasks by:

1. Validity of physical clock and provenance.
2. Independent protein and trajectory coverage.
3. Event counts, balance and censoring.
4. Physical interpretability.
5. Availability of a strong target-history control.
6. Availability of valid equal-budget and wrong-region controls.
7. Feasibility of subsequent information-gap tests.

Freeze prioritization rules before new event-coverage results are examined.

Historical negative results may inform which research directions are not repeated, but all such choices must be disclosed.

Do not rank tasks using model performance or confirmation outcomes.

Select at most three highest-priority candidates for subsequent Goal 4.2 development.

At least one eligible representation-discovery candidate is required to recommend advancing the primary PRISM scientific roadmap.

A propagator stress-test candidate alone is insufficient.

## 10. Task R7 — OpenMM fallback assessment, planning only

If no candidate is eligible, identify exactly what is missing:

- Reliable physical clock.
- Independent replicas.
- Sufficient conformational transitions.
- Atom-level observability.
- Valid event labels.
- Statistical power.
- Other source-provenance requirements.

Determine whether the deficiency can be resolved through existing local data or would require targeted simulation.

If OpenMM appears necessary, return a concise proposed future data-generation strategy specifying the scientific task, candidate system, missing evidence and intended independent-replica protocol.

Do not install OpenMM, prepare simulation systems or generate trajectories in this goal.

## 11. Acceptance gates

Gate R-A — Existing asset reuse:

All three datasets have explicit capability and provenance records. Previously completed valid evidence is reused.

Gate R-B — Candidate registration:

Candidate event families have executable definitions, frozen eligibility rules and explicit scientific rationale.

Gate R-C — Coverage validity:

All measured event counts have verified physical time, correct scope, valid censoring and appropriate independence accounting.

Gate R-D — Scientific opportunity decision:

Every attempted candidate receives a documented screening outcome. Candidate selection follows frozen non-predictive criteria. Existing negative results remain visible.

Gate R-E — Reproducibility:

New regression tests and the existing test suite pass. Record configuration, seeds where applicable, input hashes, code commit, runtime and actual resource costs.

An engineering PASS with no scientifically eligible candidate is valid.

## 12. Required regression tests

Add or reuse tests covering:

- Cross-dataset physical time unit conversion.
- Sampling-resolution restrictions.
- Independent replica versus overlapping-window accounting.
- Competing-event labels and censoring.
- Simultaneous and unresolved events.
- Native-reference and topology requirements.
- Clock ambiguity and gap segmentation.
- Frozen source roles and sealed-data restrictions.
- No predictive-performance-based candidate selection.
- No unsupported task-admission certification.

## 13. Required deliverables

Suggested repository paths:

- scripts/v5_multisource_opportunity_screen.py
- tests/test_v5_multisource_opportunity_screen.py
- results/v5/multisource_opportunities/spec_v1.json
- results/v5/multisource_opportunities/dataset_capabilities_v1.json
- results/v5/multisource_opportunities/atlas_coverage_v1.json
- results/v5/multisource_opportunities/mdcath_coverage_v1.json
- results/v5/multisource_opportunities/fastfolding_recovery_v1.json
- results/v5/multisource_opportunities/candidate_registry_v1.csv
- results/v5/multisource_opportunities/decision_v1.json
- reports/V5_MULTISOURCE_OPPORTUNITY_SCREEN_V1.md

Adapt paths to existing repository conventions.

Preserve all Goal 4.1 artifacts and historical reports.

## 14. Final decision

Return exactly one primary scientific outcome:

GO_TO_GOAL_4_2:

At least one scientifically relevant representation-discovery candidate passes all applicable coverage, provenance, independence and physical-expressiveness prerequisites.

PARTIAL_OPPORTUNITY:

Potential candidates exist but one or more specific prerequisites remain unresolved.

NO_ELIGIBLE_TASK:

No existing candidate satisfies the registered scientific coverage requirements within the completed screening.

RESOURCE_LIMIT_REACHED:

The registered execution budget was reached before a defensible decision could be made.

Report the engineering acceptance gates separately from the scientific outcome.

Include:

- Per-dataset capability and coverage summary.
- Full candidate registry and failure denominator.
- Top three eligible candidates, if available.
- Explicit reasons for selection or rejection.
- FastFolding recovery status.
- Whether OpenMM is likely to be needed later.
- Tests, measured costs and immutable GitHub links.
- GO/NO-GO recommendation for Goal 4.2.

Commit and push all completed evidence to research/prism-v2-benchmark.

Do not automatically execute the next goal.