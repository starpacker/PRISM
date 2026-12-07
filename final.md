# PRISM — Final Scientific Feasibility Gate

**Goal ID:** 4.1-R3-FINAL  
**Repository:** `starpacker/PRISM`  
**Branch:** `research/prism-v2-benchmark`  
**Starting evidence:** [`755db4e0c00875e875c4d03747b2966fc7b8a25e`](https://github.com/starpacker/PRISM/commit/755db4e0c00875e875c4d03747b2966fc7b8a25e)  
**Publication ambition:** Nature Methods  
**Priority:** P0 — project continuation decision, not routine development

## 1. Read this first: the project is at a critical decision point

PRISM was conceived to discover which physically interpretable spatial coordinates and how much temporal memory are necessary to describe a specified protein conformational process, generate its stochastic dynamics independently, and ultimately make testable mechanistic predictions.

Despite substantial implementation and several rounds of experimentation, **we have not established a single real-protein task family that passes the complete representation-discovery admission contract.** This is no longer a routine engineering bottleneck. It is a fundamental risk to the scientific justification of the project.

We have access to ATLAS, mdCATH and FastFolding. We cannot justify indefinitely developing a sophisticated method while repeatedly searching for a dataset or task on which it happens to look useful. If we cannot identify a scientifically meaningful, adequately supported problem in the existing data, the PI's direction is to stop the project rather than keep searching indefinitely.

**The purpose of this goal is to decide whether PRISM deserves further investment. A justified NO-GO is a successful delivery of this goal.** Do not interpret pressure to produce a decision as pressure to obtain a positive scientific result.

## 2. Current evidence and what it does not establish

| Evidence | Current result | Implication |
|---|---|---|
| M0–M3 | Pilot infrastructure, controlled mechanisms, real-protein rollout and automatic selection implemented | Engineering foundations exist; flagship efficacy is unproven |
| FastFolding Goal 4.1 | 12 caches, 20,764,978 frames; 40/40 full-source candidates `INVALID_PHYSICAL_CLOCK` | Not eligible for long-time pathway claims; not evidence of zero transitions |
| Multi-source Goal 4.1-R | 73 task/track/scope entries, 10 stress-test eligible, zero representation-discovery candidates | `PARTIAL_OPPORTUNITY`; no authorization to advance |
| ATLAS Goal 4.1-R2 | 92 training clusters, 1,772 eligible windows, 481 event windows | Adequate registered coverage for the tested information-gap comparison |
| ATLAS primary gap | 0.023672 nats, 95% CI [−0.027415, 0.087205] | Lower bound fails the registered 0.02-nat margin |
| ATLAS regional controls | 6/132 candidate sites geometrically matched; only 4 clusters with strict mapping parity | No certified gain or region selectivity; six-cluster five-arm results are descriptive only |
| mdCATH prior competition screen | 128 validation clusters, one replica per temperature; at 413 K, 17 A-first / 14 B-first, 108 eligible origins, 70.4% censoring | Inadequate branch coverage; a bounded training-cohort expansion remains a plausible opportunity |
| Earlier mdCATH continuous local-helix work | Auxiliary-history gain approximately 0.7–0.8%, below the registered 5% margin | Do not repeat this protocol or represent it as a positive result |
| Latest delivery | 678 regression tests and 289 delivery checks reported passing | Implementation verification is not scientific validation |

The ATLAS candidate family is closed under its frozen protocol. Failure to demonstrate an information gap is not a mathematical proof of target-history sufficiency. Likewise, a failure of this final feasibility gate will be a decision about the project's current scientific viability and resource allocation, not a universal refutation of non-Markovian protein dynamics.

## 3. One final scientific question

Focus on **mdCATH competing regional destabilization**:

> For a protein with two initially intact secondary-structure regions, can the histories of both target regions and the overall conformational progress predict which region will destabilize first, or is there a reproducible predictive-information gap that requires additional physically identifiable interaction coordinates?

This question matters independently of PRISM: it concerns the predictability of competing structural destabilization pathways in atomistic simulation and whether global progress coordinates conceal relevant regional information.

High-temperature unfolding is not physiological functional switching. Do not claim a causal mechanism, general folding law, or experimental discovery from this dataset alone. A positive result must have a plausible subsequent validation path, not merely a better classifier score.

## 4. Non-negotiable execution boundaries

- **One final bounded research goal.** Proposed hard cap: 90 minutes total elapsed time, including implementation, execution, review and delivery; maximum 45 minutes of predictive fitting within that cap. Register a fresh absolute deadline at execution start; do not reset it mid-run.
- Use existing local mdCATH data and lightweight CPU models. No GPU training, neural architecture work, Proposer/propagator redesign, new downloads, or repeated ATLAS/FastFolding audits.
- **Do not use OpenMM or generate any new MD data.** No system preparation or installation for future simulation. An eventual targeted simulation would require a new, explicit PI decision justified by a specific independently meaningful question and missing observation.
- Reuse existing loaders, DSSP evaluators, event definitions, grouping, cross-fitting and statistical infrastructure. Avoid creating a new framework, elaborate figure pipeline, or redundant audit machinery.
- Preserve all prior negative results, frozen protocols and sealed confirmation sets. Do not widen thresholds, alter labels, select convenient outcomes, or recycle validation/confirmation data as training to rescue the result.
- Stop on decisive failure of a mandatory gate. Do not automatically start another goal, expand the experiment beyond the frozen scope, or request a further speculative recovery cycle.

## 5. Required reading — reuse, do not reinvent

Read the current branch and inspect the following before implementation:

- `PROJECT_OVERVIEW.md`, `PROJECT_STATUS.md`, `PRISM_Research_Masterplan_v4.0.md`
- `reports/V5_ATLAS_NONLOCAL_GAP_V1.md`
- `reports/V5_MULTISOURCE_OPPORTUNITY_SCREEN_V1.md`
- `reports/MDCATH_T07_UNSEEN_EXPANSION_V1.md`
- `reports/V4_T03_LOCAL_HELIX_V1.md`
- `results/v5/multisource_opportunities/spec_v1.json`
- `results/v5/multisource_opportunities/mdcath_static_pairs_v1.json`
- `scripts/v5_multisource_opportunity_screen.py` (reuse `competing_event`, physical dwell and source guards)
- `scripts/v2_mdcath_t07_unseen_expansion.py`, `prism/instability_data.py`, existing native-contact operators
- `scripts/v5_atlas_nonlocal_gap_models.py` (reuse grouped fitting machinery where appropriate)
- `prism/v3/task_admission.py`, `results/v3/task_admission_v1/contract_v2.json`
- `data/splits/global_canonical.json` and all applicable sealed-source rosters.

If the branch has advanced, record the actual starting SHA and reconcile any changes without silently altering the scientific protocol below.

## 6. Execution plan and gates

### Gate A — Data availability and event coverage (fail fast)

Before reading new dynamic outcomes, freeze the cohort, static region selection, replica policy, exact event definitions, statistics, feature families, seed, deadline, and continuation rules in one versioned specification. Commit the specification first.

Use at most 400 canonical training-only sequence clusters, one domain per cluster, selected deterministically from static metadata. Use up to three authorized training replicas per domain, applying the existing replica-role policy and verifying source identities. Exclude all sealed clusters, accessions and related components. Do not infer independence merely from replica numbers.

Use **413 K as the single primary temperature**. This choice is informed by previous development coverage, not by a new prediction result. If authorized by the frozen spec and resources, 450 K may be examined only as a secondary diagnostic after primary success; it cannot rescue a failed primary decision. Do not pool temperatures. Keep the earlier 128-cluster validation cohort separate.

Retain the existing competition protocol:

- First and last statically eligible non-heldout H/E regions, each at least six residues, separated by at least ten sequence positions; reuse the exact registered eligibility implementation.
- Native 1 ns sampling under the documented mdCATH sampling contract; verify applicable source metadata, units, topology and sampling support. Do not claim sub-ns event order.
- Legal observation history: 2 ns (three samples); decision origins 2, 36 and 68 ns; 16 ns future observation window.
- Both regions have less than 25% loss of reference DSSP class at the origin and preceding sample.
- Sustained destabilization: at least 25% loss for three consecutive future samples, spanning 2 ns. Event onset is the first sample of the qualifying run, confirmed within the available horizon.
- Preserve A-first, B-first, simultaneous, fully observed no-event-by-horizon, and genuinely unresolved/incomplete outcomes. Do not condition eligibility on completed unfolding.

Required coverage at 413 K (unchanged registered floors):

| Criterion | Minimum/maximum |
|---|---:|
| Training sequence clusters with evaluable risk origins | ≥30 |
| Deduplicated A-first events | ≥50 |
| Deduplicated B-first events | ≥50 |
| Event-bearing sequence clusters per exclusive branch | ≥10 |
| Eligible origins | ≥100 |
| No-event/right-censored fraction under the registered coverage definition | ≤0.80 |

Preserve all denominators, exclusions, deduplication keys, source/replica identities, and zero-exposure groups. Use cluster-level statistics; windows and replicas are not independent proteins. Distinguish unresolved future from a completely observed finite-horizon no-event outcome. If data or provenance cannot support the registered analysis, report the limitation explicitly.

**If Gate A fails, stop. Do not train a model or search another dataset.** Return a data/coverage NO-GO.

### Gate B — Strong target-history baseline and empirical information gap

Only execute after Gate A passes.

Use a shared set of eligible origins and a proper competing-event likelihood. Freeze outcome bins before fitting: at the 1 ns grid the last confirmable onset is lead 14 for a three-sample dwell in 16 future observations. Include A-first, B-first and simultaneous onset bins, and a survivor/no-confirmed-event bin. Handle genuinely missing/incomplete outcomes with a preregistered censoring-aware procedure or a prospectively defined exclusion with complete denominator accounting. Never relabel unknown outcomes as negatives.

Run a small number of fixed, nested information arms:

| Arm | Legal information |
|---|---|
| A | Both target-region loss histories, causal differences and common static region metadata |
| B | A plus global conformational-progress histories: Q, Rg and global secondary-structure retention |
| C | B plus a bounded prospectively specified set of named regional interaction coordinates (e.g. inter-region native contacts, region-to-rest contact retention, regional compactness or relative distance) |
| E | C plus a bounded deterministic set of additional legal physical summaries, with explicit missing masks |

Ensure E is a true input superset of C, C of B, and B of A. All dynamic features must originate within the permitted prefix. Static support may be shared across arms; no future-derived features, thresholds, normalization or region choices. E is a finite empirical probe, not a full-state oracle. A must be a strong joint-history baseline, not a product of independent marginal probabilities. Report model/probe limitations.

Use existing lightweight regularized multinomial/competing-risk models and HistGradientBoosting where appropriate. Use the same learner families, tuning opportunities and declared fitting resources for comparable arms. Use five outer sequence-cluster folds, grouped inner model selection, and train-only preprocessing. Retain every out-of-fold prediction and identity. Freeze the exact grids and any probability smoothing before fitting; no post-score model rescue.

For efficiency, fit A and E first. Only fit B and C if the total information gap passes; retain skipped arms as `NOT_RUN`.

Primary endpoint: finite-horizon competing-event NLL (nats). Secondary endpoint: cumulative cause-specific Brier over confirmable leads; report calibration and failure denominators. Neither AUROC nor isolated subgroups can override the primary gate.

Compute paired equal-cluster-weight differences and 95% percentile bootstrap intervals using 2,000 draws and inherited seed `20261130`. Use the registered lower-bound rule:

`Gap_total = NLL(A) − NLL(E)`

**PASS only if the lower confidence bound is ≥0.02 nats**, with adequate coverage and valid probe implementation.

If this fails, stop with `NO_DEMONSTRATED_INFORMATION_GAP`. Report whether the interval is compatible with practically meaningful improvement; do not claim exact sufficiency.

### Gate C — Is there information beyond global progress?

Only execute if Gate B passes. Fit B and C with the same frozen cross-fitting procedure.

- `Gap_residual = NLL(B) − NLL(E)`
- `Global_contribution = NLL(A) − NLL(B)`
- `Named_coordinate_contribution = NLL(B) − NLL(C)`

The residual gap must also have a lower 95% confidence bound ≥0.02 nats. Apply the total then residual gate hierarchically. These are project feasibility tests; they do not establish formal task admission.

Require the named-coordinate contrast to have a positive lower 95% confidence bound as an **additional project-continuation screen**. This is a newly proposed, prospectively frozen feasibility criterion, not a replacement for the formal 0.01 equal-budget gain margin. C has additional information and is not yet an equal-budget competitor. No regional specificity claim follows from this contrast.

If the residual gap fails, report `NO_DEMONSTRATED_RESIDUAL_GAP` (global information may account for the observed gain, but that explanation is not proved). If only the named-coordinate contrast fails, report `NAMED_COORDINATES_NOT_ESTABLISHED`. Neither result authorizes further PRISM development under this goal.

### Gate D — Is there a credible path to a usable method?

Only execute if Gates A–C pass.

Perform a **small feasibility check**, not another large experiment:

1. Show that the candidate coordinates are physically named and executable, and that the task has a plausible readout from a retained/generated state.
2. Demonstrate a prospectively fixed static procedure for constructing physically distinct, matched wrong-region controls. Report actual match coverage. Avoid ATLAS's mistake of discovering after fitting that only a handful of clusters permit a fair comparison. Require a credible matched cohort meeting the inherited 30-cluster/10-event-cluster floors and applicable event-coverage requirements, or report control feasibility as insufficient.
3. Specify how a binding spatial–memory budget could be tested, including actual encoding, static mapping, history, feature extraction and runtime costs. Do not claim parity from feature count alone; do not claim budget binding until measured under the formal contract.
4. If sufficient time remains, evaluate the frozen procedure once on the existing 128-cluster development cohort, at 413 K, without tuning or threshold changes. Report coverage and uncertainty separately. This cohort is not prospective confirmation. If replication is unavailable or underpowered, record the reason and limit the strength of the recommendation.
5. Explain in a few sentences why the scientific task matters to a researcher who does not use PRISM, and identify a credible independent validation route. No new MD is authorized.

If these prerequisites are not credible, return a control/translation feasibility NO-GO. Do not generate a new speculative task list.

## 7. Final project-level decision — mandatory

Return exactly one project recommendation, separate from the engineering completion status:

### `SCIENTIFIC_GO`

Gates A–D pass: adequate existing data, demonstrated total and residual information gaps, reproducible OOF value of named coordinates, credible matched-control/budget feasibility, and a meaningful validation path. Report any unrun or underpowered development replication and why the evidence remains provisional. Recommend **one** narrowly scoped next experiment for formal equal-budget gain and region selectivity. PI approval is required before starting it.

This is permission to consider continued investment, not `ADMIT`, proof of mechanism, independent free-rollout validation, or Nature Methods submission readiness. Formal budget, gain, region, retention and subsequent confirmation remain necessary.

### `SCIENTIFIC_NO_GO`

Any mandatory scientific gate fails, or sufficient scientific evidence cannot be established within the final bounded effort. Freeze further active PRISM development and recommend project archival. Record the precise reason code, e.g.:

- `DATA_OR_PROVENANCE_INSUFFICIENT`
- `INSUFFICIENT_COVERAGE`
- `NO_DEMONSTRATED_INFORMATION_GAP`
- `NO_DEMONSTRATED_RESIDUAL_GAP`
- `NAMED_COORDINATES_NOT_ESTABLISHED`
- `CONTROL_OR_TRANSLATION_INFEASIBLE`
- `PROBE_OR_IMPLEMENTATION_LIMITED`
- `RESOURCE_LIMIT_REACHED`

For a resource/probe/implementation-limited outcome, explicitly state that the science remains unresolved rather than falsified. The project-level stop decision reflects the investment limit, not a scientific proof of absence.

Do not propose another broad dataset search, relaxed admission contract, a new Proposer, more tuning, or OpenMM as an automatic next step. If a specific external prerequisite could change the decision, record it as a condition for possible future reopening, not a new authorized goal.

## 8. Minimal delivery and archival requirements

Use a new output directory; never overwrite prior results. Suggested paths:

- `results/v5/final_feasibility/spec_v1.json` — frozen protocol and source hashes
- `results/v5/final_feasibility/coverage_v1.json` — all registered denominators and failures
- `results/v5/final_feasibility/oof_predictions_v1.json.gz` — if fitting runs
- `results/v5/final_feasibility/summary_v1.json` — effects, intervals and gates
- `results/v5/final_feasibility/decision_v1.json` — scientific recommendation, reason codes, skipped stages, resources
- `reports/V5_FINAL_SCIENTIFIC_FEASIBILITY.md` — concise decision report

Reuse scripts and add only essential code/tests. Run relevant tests and the full regression suite within the goal cap; report actual results, not assumed passes. Save one simple scientific figure only if it materially clarifies measured results and fits the remaining budget. Do not spend research time on extensive visualization or delivery tooling at the expense of the decision.

Update `PROJECT_STATUS.md` (and the overview if needed) with the measured decision and its limitations. For NO-GO, mark active research as frozen pending PI review; do not delete the repository, code, data, checkpoints or prior evidence. Inventory reusable assets (DSL/physical operators, controlled-system results, benchmark, stochastic kernels, grouping and evaluation infrastructure). Record exact elapsed/CPU costs, failed runs, incomplete stages, configuration and immutable commit links. Commit and push to `research/prism-v2-benchmark`.

## 9. Final response to the PI

Keep the handoff short and decision-oriented:

1. **Recommendation: SCIENTIFIC_GO or SCIENTIFIC_NO_GO.**
2. Actual data coverage and whether the scientific question was evaluable.
3. Primary/secondary effect sizes, paired intervals and gate decisions, or explicit `NOT_RUN`.
4. The decisive reason to continue or stop, with limitations.
5. Actual resource consumption, test status, immutable commit and report links.
6. If GO: exactly one proposed next experiment, subject to PI review. If NO-GO: reusable assets and archival status, no automatic follow-up goal.

**Final instruction:** We are not trying to save PRISM at any cost. We are trying to determine whether there is a real scientific reason for PRISM to exist. A clean, reproducible negative decision is more valuable than a positive-looking result obtained by moving the goalposts. Stop when the evidence or the resource cap requires it.
