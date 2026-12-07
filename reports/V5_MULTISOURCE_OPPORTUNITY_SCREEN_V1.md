# Goal4.1-R: Multi-source Dynamics Opportunity Screening

**Primary scientific outcome: PARTIAL_OPPORTUNITY.** No representation-discovery candidate satisfies every applicable prerequisite, and no task is selected for Goal4.2. Ten entries have stress-test coverage only. No propagator/model training, predictive scoring, GPU experiment, new MD, OpenMM preparation or trajectory/model download was performed.

The full registry contains73 task/track/scope entries. This denominator is not a count of independent tasks, proteins, trajectories or statistical samples. Existing negative results remain visible and all prior Goal4.1 artifacts are unchanged.

## Dataset capability and evidence scope

| Dataset | Canonical systems / per-dataset clusters | Clock and coordinate capability | Screened scope |
|---|---|---|---|
| ATLAS |1,389 /1,294 | Native fitted all-atom XTC10ps; registered100ps task grid; static PDB | Existing rotamer/contact/paired labels;141 permitted0–2ns prefixes for program audit |
| mdCATH |5,398 /4,894 | Protein HDF5, native DSSP, coordinates/forces; registered1ns interval; temperatures separate |128 frozen validation clusters;107 separated static region pairs,21 static failures;321 native DSSP sources |
| FastFolding |12 cached sources /8 names; separate cross-source component screen |20,764,978 cached CA frames already audited; whole-source clock unresolved |Bounded1FME-1 provenance recovery plus8 originally registered CLN025 long evaluation windows |

Per-dataset cluster counts are not additive because canonical components cross data sources. Directory counts, M0 sampled integrity certificates and task-specific eligibility are separate fields in dataset_capabilities_v1.json. Nominal replica labels and temperature changes are not independence certificates. Independent mother counts and ESS remain explicit unknowns unless separately documented.

The published mdCATH data descriptor corroborates coordinates/forces saved every1ns; this supports the inherited T07 sampling contract rather than inferring time from frame count. Local protein-only files lack per-frame timestamps. Primary-source indexed abstract/table excerpts were inspected; full HTML access was blocked, so no full-article inspection is claimed. [mdCATH data descriptor](https://pmc.ncbi.nlm.nih.gov/articles/PMC11604666/) · [sampling provenance](../results/v5/multisource_opportunities/sampling_provenance_v1.json).

## ATLAS: native labels, static partners and executability

| Track | Original rotamer eligible /positive | Static nonlocal subset eligible /positive | Positive nonlocal clusters | Paired AND /OR positives |
|---|---:|---:|---:|---:|
|validation_protein|1347 /422|944 /271|38|68 /334|
|validation_replica|815 /287|476 /155|20|43 /241|
|validation_replica_3|799 /324|469 /165|19|71 /241|

Original rotamer counts exactly reproduce the independent native audit. The old contact-label certificate is also retained:999 unseen-protein and702 known-protein R2 positive query-origin events; no R3 contact coverage certificate exists here, so R3 is unmeasured rather than zero. Contact query/site overlap is not independent replication.

All282 target programs execute on permitted two-ns prefixes;176 queries have executable nonlocal distance auxiliaries,128 permit a second same-operator partner. Equal dynamic scalar storage can be prototyped with target-history21 versus target-history20 plus one current auxiliary (168bytes atfloat64). This does not certify static mapping overhead, equal compute, or a physically distinct matched wrong region. Two partners may be on the same physical region. Accordingly, the three nonlocal task tracks are COVERAGE_ONLY, not evidence for auxiliary superiority or causal gating. Other auxiliary families such as regional orientation/connectivity remain proposed unless separately audited.

AND/OR/competing-order/delay records are propagator stress tests only. Simultaneous events and unobserved second-event delays are retained; censored delays are never imputed. Original single-site/contact admission negatives remain PREVIOUSLY_REJECTED. Aligned-loop expressiveness remains limited; cryptic pockets remain LABEL_UNRESOLVED without a validated independent cavity evaluator, with no distance proxy substituted.

## mdCATH: distinct competing destabilization events

The new task uses the first and last eligible nonheldout registered H/E regions, each at least6residues and separated by at least10sequence positions. Both must be below25% loss at the origin and preceding sample. Sustained loss is at least25% for3native observations, spanning2ns. Origins are2/36/68ns with16ns future and2ns prefix. Definitions were frozen before new DSSP outcomes.

| Temperature | Registered domains /static pairs | Eligible origins | A-first | B-first | Simultaneous | Censored | Censor rate |
|---|---:|---:|---:|---:|---:|---:|---:|
|320K|128 /107|187|15|9|0|163|0.872|
|413K|128 /107|108|17|14|1|76|0.704|
|450K|128 /107|68|19|12|0|37|0.544|

Each temperature has384 registered domain-origin opportunities;63 are statically unavailable due to the21 failed region pairs, and321 pair-origin outcomes are retained before current-state eligibility filtering. Risk-eligible protein clusters are80/63/49 at320/413/450K;27/44/58 measured static groups have no eligible origin and are not negative-event groups. This exposure-only correction was recomputed from archived per-origin records without native rereading or label changes. All exclusive branches miss the frozen50-event floor;320K also exceeds80% censoring and450K has fewer than100eligible origins. Event-bearing/non-event-bearing clusters and source/region/onset deduplication are archived. No temperatures are pooled and these conditional risk-set counts are not cross-temperature kinetic-rate estimates. High-temperature destabilization is not physiological functional switching;1ns sampling cannot resolve faster event ordering.

Recovery is a landmark task beginning at observed first-destabilization confirmation, with its preceding2ns history. Followup ends at the original decision+16ns and is therefore variable, not a full16ns forecast from each landmark. Per-landmark source IDs, history indices, followup, recovery/no-recovery/insufficient-support categories are retained. Insufficient-followup cases are not negative labels. No completed global unfolding is required for eligibility. Native DSSP requires atomic/backbone support; CA geometry is not labelled exact DSSP or hydrogen bonding.

## Bounded FastFolding recovery

Status: RECOVERY_PARTIAL. The known original MD/source absolute roots are unavailable and bounded local code/source discovery did not find an original physical-clock export manifest. No full cache or exhaustive integrity scan was repeated. Secondary descriptions stating200ps were not promoted into original clock provenance.

All five previously frozen BBA_325K_102ms anomaly samples match timestamp-derived tail frames, while old fixed-offset hypotheses fail. Their normal-timestamp siblings independently match other raw frames. This diagnoses changed export offsets and distinguishes frame identity from clock provenance; it does not choose duplicates merely by nominal-grid agreement. No new continuous1FME-1 source segment is certified, and primary recovery stays within its frozen training/development role.

All4,088frames in eight original CLN025 long windows were reverified with their original sidecar/raw identity protocol. The coverage-evaluation role is preserved and never used to fit thresholds or guide other dataset development. Goal4.1 revision1.2 is unchanged: six200ps observations span the1ns dwell. Four registered origins qualify for unfolding;20ns primary and100ns additional horizons both have zero first passages, while four origins are ineligible rather than negative. Whole102ns observational accounting contains one unfolding and one folding transition in one window. Those are not registered-origin positives, not independent mother sources, and not pooled with historical incompatible definitions. The40 inherited whole-source candidate records remain INVALID_PHYSICAL_CLOCK; the four long-window directional/horizon entries fail independence and event coverage.

## Unified registry, ranking and next-step decision

| Screening status | Entries |
|---|---:|
|PREVIOUSLY_REJECTED|6|
|COVERAGE_ONLY|3|
|ELIGIBLE_AS_PROPAGATOR_STRESS_TEST|10|
|INSUFFICIENT_EVENTS|8|
|LABEL_UNRESOLVED|1|
|EXPRESSIVENESS_LIMITED|1|
|INVALID_PHYSICAL_CLOCK|40|
|INSUFFICIENT_INDEPENDENCE|4|

The seven qualitative priorities were committed before new event labels: clock/provenance; independent protein/source coverage; events/balance/censoring; interpretability; target-history control; equal-budget/wrong-region controls; gap-test feasibility. Historical negatives informed disclosed exclusions only. No predictive performance or confirmation outcomes were used for ranking.

**Ranking limitation:** the exact numerical display key was implemented after coverage results, and was not exactly preregistered. The comparison ledger now explicitly retains independent-source unknowns, branch/binary balance and uncertified controls. The following stress-test ordering is descriptive/provisional only; it confers no Goal4.2 selection authorization. No representation-discovery candidate or other task was selected for next-goal development. A prospectively fixed exact numerical ranking would be needed before making such a selection claim.

| Descriptive stress-test entry | Role /qualification |
|---|---|
|ATLAS_paired_OR_validation_protein_v1|Stress-test coverage only; provisional order|
|ATLAS_paired_competing_validation_protein_v1|Stress-test coverage only; provisional order|
|ATLAS_paired_AND_validation_protein_v1|Stress-test coverage only; provisional order|

PARTIAL_OPPORTUNITY is retained because physically executable, event-bearing ATLAS nonlocal candidates exist but matched region/control and complete cost prerequisites remain uncertified. mdCATH competing branches are underpowered, and FastFolding clock/independent-path coverage is insufficient. A stress-test candidate alone cannot advance the primary PRISM roadmap. Delay-task positive/negative coverage counts refer to both-event observability, not the sign of a relative delay; missing delay values remain censored. Future-scoring work counts are rough path-time/readout proxies, not certified atomic-leaf/inference runtime or complete cost parity. The decision helper also rejects a representation gap-test status lacking explicit prerequisite certificates; it is not a formal task-admission certifier.

OpenMM is **not yet demonstrated necessary**: first resolve region/control contracts in existing ATLAS data and original FastFolding metadata. A conditional future-only BBA/1FME folding-path plan specifies multiple independently sourced basin structures, separately randomized velocities, retained parent/source groups, explicit raw clocks/conditions, and independently justified mother groups, while preserving directional20/branch10 event floors. No installation, system preparation or trajectories were generated, and no transition rate or compute feasibility is promised.

## Engineering gates

| Gate | Decision and boundary |
|---|---|
|R-A|PASS: all three capability/provenance records and valid historical certificates reused; no exhaustive integrity rescan|
|R-B|PASS for attempted families: executable definitions, frozen static eligibility and rationale; deferred targets remain explicitly unresolved|
|R-C|PASS for scoped measured counts: physical-unit provenance, native identity, censoring, distinct temperatures/roles and independence limits retained|
|R-D|PASS for complete outcome accounting, preserved negatives and zero Goal4.2 selections/advance. R6 exact numerical prioritization remains uncertified; displayed stress ordering is descriptive only|
|R-E|PASS subject to final recorded hash/test audit: full regression665passed, targeted tests cover time/resolution, censoring/simultaneity, ambiguity, source roles, no unsupported certification and non-predictive selection|

Engineering acceptance is distinct from the scientific outcome. These gates do not establish dynamical sufficiency, auxiliary-coordinate advantage, independent free rollout retention or a causal mechanism.

## Costs, failures and reproduction

| Successful phase | Wall seconds | Parent CPU seconds |
|---|---:|---:|
|ATLAS label/static coverage|1.89|1.54|
|ATLAS permitted-prefix programs|7.15|5.01|
|mdCATH native competing events|30.63|9.80|
|FastFolding bounded recovery/long windows|53.08|14.12|

Full tests:665passed in12.45s (complete log and source hashes in tests_v1.json/log). Successful-phase CPU excludes small subprocess overhead and is not an exhaustive aggregate CPU meter. Final wall-clock accounting includes reading, implementation, tests, review and waits, and is checked against the two-hour deadline in execution_budget_v1.json. Allocation guidelines were not mandatory consumption targets. No new scientific model fitting/scoring, GPU experiment, data/model download, or online logging occurred. Existing synthetic implementation unit tests are distinct from a new research fitting/scoring run.

Failures retained: expected initial missing-module red tests; duplicate-index clock ambiguity regression initially failed and was corrected; the first prefix-program call used the wrong operator API argument names and was fixed; heterogeneous registry scope fields initially broke CSV output, now covered by an atomic-publish regression. Independent review identified completed-stage metadata and ranking-audit limitations; both are disclosed/corrected within their stated boundaries. No failed scientific result or prior negative evidence was deleted.

For a future reproduction, register a new two-hour execution budget in an isolated checkout while preserving all thresholds, roles and cohort rules; do not silently reset this run’s historical deadline. `python -m scripts.v5_multisource_delivery_audit` can check archived evidence and source-version witnesses without new trajectory-label extraction.

Run `python -m scripts.v5_multisource_opportunity_screen mdcath`, `python -m scripts.v5_multisource_opportunity_screen atlas`, `python -m scripts.v5_multisource_fastfolding_recovery`, `python -m scripts.v5_multisource_expressiveness`, `python -m scripts.v5_multisource_registry`, and `python -m pytest -q`. Respect the registered deadline and source-role prerequisites. Artifact input hashes identify the actual phase code/spec versions; later additive implementation changes do not silently replace earlier executed versions, which remain in Git history.

Artifacts: [spec](../results/v5/multisource_opportunities/spec_v1.json), [capability matrix](../results/v5/multisource_opportunities/dataset_capabilities_v1.json), [ATLAS coverage](../results/v5/multisource_opportunities/atlas_coverage_v1.json), [mdCATH coverage](../results/v5/multisource_opportunities/mdcath_coverage_v1.json), [FastFolding recovery](../results/v5/multisource_opportunities/fastfolding_recovery_v1.json), [full registry](../results/v5/multisource_opportunities/candidate_registry_v1.csv), [decision](../results/v5/multisource_opportunities/decision_v1.json). Immutable commit/report links accompany final pushed delivery.

**Recommendation: do not proceed to Goal4.2.** Preserve the stress tests, but establish the remaining representation-discovery prerequisites under a prospectively frozen contract first.

Exposure correction provenance: mdCATH native per-origin labels and raw region series are unchanged from the committed extraction; only registered/static versus eligible/zero-exposure summaries were separated. Registered physical hypotheses and coverage floors were not tuned after observing outcomes.
