# Phase 4 · Learned projector and shared memory

## Task language and inference

Task conditioning uses a declarative JSON expression. A task supplies an observable, atom operands and a horizon in steps. A scalar task can be composed with a strict threshold, direction and a minimum count of consecutive sampled frames. At 0.1 ns per frame, 50 steps represent 5 ns. For example:

```json
{
  "op": "distance",
  "atoms": ["A:35:CA", "A:71:CA"],
  "steps": 50,
  "threshold": 0.8,
  "below": true,
  "dwell": 3
}
```

Atom operands are `chain:resSeq:atom` or zero-based topology indices. Use the chain index if the PDB chain ID is blank. An ambiguous name is an error. Primitive operators are `distance` (nm), `torsion` (ordered quadruplet; display in degrees), `radius` (unweighted point radius, nm) and `contact_fraction` (fraction of nonconsecutive operand pairs below 0.8 nm). The event output gives the zero-based index of the first observed run or −1 for no run in the generated window. A new event composition uses the frozen primitive predictor and evaluates the event on its generated trace.

```bash
python -m scripts.inspect_learned_projector CHECKPOINT reference.pdb task.json
python -m scripts.inspect_learned_projector CHECKPOINT reference.pdb task.json --history-xtc initial.xtc
```

The first command lists selected operators and their atom support. The second additionally returns an ensemble of generated task curves and reads only eight subsampled initial frames. The XTC must match the topology atom order and fitted time grid. The evaluated horizon range is 1–5 ns.

## Representation and training

The geometric dictionary is produced by one task-independent recipe from static atom positions and topology. It includes atom-pair distances, backbone and side-chain torsions, and local compactness and contact fractions. Operators can share atoms. There is no protein-specific coordinate recipe. The experiment uses 144 available channels per topology sampled from the geometry grammar. A shared scoring network sees the operator description, task operator, relative spatial support and horizon, and selects eight distinct channels. The projection uses hard selection during inference. The learned readout is a weighted sum and records the coefficient and atom provenance of every selected channel. This version can select nonlinear geometric variables and combine their readouts. General learned nonlinear encoder channels are outside this checkpoint.

The fit uses an empirical ranking objective from the fit trajectories, projection-only readout error, and task error on four-step autoregressive paths. The learned propagator is a discrete stochastic process with two auxiliary exponential memory modes per channel. The same propagator parameters apply across proteins and queries within each arm. This is an effective discrete GLE-style model. Memory decay, amplitude and noise are estimated within the observed sampling grid. The model does not include explicit cross-channel stochastic coupling or tests for a physical equilibrium kernel.

The cohort has sequence-cluster-disjoint 80/8/8 proteins and excludes earlier PRISM cohorts. The registry records reference hashes, operator definitions and DSL tasks before trajectory reads. Each training protein supplies two 120-frame windows at 0.1 ns from R1 and R2. The retained measurements consist of 19,200 sampled development frames and 2,560 task instances. Half of the task observables were left out of the operator dictionary by construction. Unseen-system evaluation uses R3, and a separate set of R3 windows on previously seen training systems measures independent-replica behavior. No previous phase-two final test proteins are used.

## Controls

The controls are a task-agnostic learned projection with shared stochastic memory, a separately trained Markov projector, the identical fitted projector with memory coefficients set to zero at rollout, direct observable dynamics with authorized reference observable history, and persistence of the observed task scalar. Projection-only accuracy uses true projected frames for diagnosis; those frames are unavailable to rollout. Memory and coordinate costs are recorded explicitly. Both GLE projection variants use 16 coordinate-state scalars and 32 recurrent scalars. The fixed-map ablation tests memory at the same map and parameters, and the Markov model is separately refit. Neither has 32 additional scalars in its Markov state.

The evaluated event is a sustained crossing of a static reference distance threshold. Whole-pocket volume, folding and unfolding paths, and genuinely new primitive task families require their own trajectory support and evaluation protocols.

## Measured results

Both seeds ran all 48 epochs and 1,152 updates per model, using 36,864 sampled query windows per model and seed. Each CPU training run spent about 303 s loading and describing the 80 systems, and 13 s fitting its task-conditioned memory model. The mean objective over the first and last eight epochs went from 1.615 to 1.137 and from 1.460 to 1.011 for the two projector seeds. Completion of this schedule does not establish convergence at larger training scales.

On the eight final unseen proteins, the task-conditioned model selected the exact operator in **261/272** eligible query–seed evaluations, including 80/80 distances and 64/64 torsions. The task-agnostic learned control selected 6/272. The projector produced on average 32 distinct selected-state sets for 33 DSL queries per protein and seed. The task-agnostic control produced one. These counts retain both seeds without treating the seeds or tasks as new proteins. The observed main-score pairs include 521 of 528 query–seed evaluations against the learned controls. No rollout produced nonfinite values.

| On unseen proteins | True-projection readout MAE, learned projector | True-projection readout MAE, task-agnostic | Rollout score difference vs task-agnostic |
| --- | ---: | ---: | ---: |
| Distance | 0.0396 nm | 0.0705 nm | −0.029 |
| Torsion | 16.90° | 27.20° | −0.017 |
| Region radius | 0.0158 nm | 0.0245 nm | −0.036 |
| Region contact fraction | 0.0383 | 0.0335 | +0.043 |

The examples below use the first final test protein, `2end_A`, and seed 261126. They show readout on true projected frames. They do not use generated future frames for readout-error estimation.

| DSL task | Highest-ranked retained variable | Projector MAE | Task-agnostic MAE |
| --- | --- | ---: | ---: |
| Phe28 Cα to Thr88 Cα distance | Distance between those two atoms | 0.030 nm | 0.127 nm |
| Asp14 backbone dihedral | Ala13 C–Asp14 N–Cα–C dihedral | 0.22° | 7.22° |
| Contact fraction for a frozen 16-atom region | Radius of that region | 0.0102 | 0.0094 |

The primary score is the mean of normalized marginal Wasserstein-1 and ACF RMSE over the registered windows. For the torsions the component scores use sine and cosine; finite paired scores are averaged within protein before computing the all-protein difference. Entries below are paired differences of projector minus comparator. Exploratory 95% intervals resample proteins and retain both seeds and all their queries within the sampled protein.

| Comparison | Unseen protein R3 | Seen protein, independent R3 |
| --- | ---: | ---: |
| Task-agnostic shared memory | −0.010 [−0.021, −0.001] | −0.016 [−0.030, −0.002] |
| Same projector and weights, memory off | −0.093 [−0.097, −0.087] | −0.091 [−0.096, −0.085] |
| Separately trained Markov projector | −0.090 [−0.096, −0.084] | See summary |
| Direct observable dynamics, given observable history | +0.025 [−0.014, +0.071] | +0.025 [+0.001, +0.045] |
| Task-agnostic, exact target excluded from dictionary | +0.002 [−0.007, +0.011] | −0.007 [−0.026, +0.010] |

Mean marginal W1 is 0.391 for the projector and 0.432 for the task-agnostic control on unseen protein R3. Persistence has marginal W1 of 0.108, but the ACF-based primary score is defined on only 82/528 persistence query–seed evaluations. Its primary average should be compared only on that finite subset. For the held-out distance-threshold composition the projector Brier score is 0.151, task-agnostic 0.175, and direct observable dynamics 0.120. Threshold information is applied in the readout and is not used in the trained projector scores.

The main gain that transfers is locating interpretable geometric channels for new proteins and queries of the supported task types. When the exact observable is outside the dictionary the learned projection does not show a clear advantage over task-agnostic projection. Region contact fraction is a consistent failure mode for the current configuration. The comparator with direct access to observable history remains strong. Stochastic memory helps conditional dynamics in the fixed-map ablation, with a larger recurrent state. The model supports the stated fit and inference scope. It does not establish sufficiency for a new primitive, folding or physical pocket kinetics, or state-size-matched GLE superiority.

Reproduce with `python -m scripts.train_learned_projector` and `--seed-offset 1` after verifying the frozen registry. Run `python -m scripts.evaluate_learned_projector runs/phase4/seed_261126 --also-checkpoint runs/phase4/seed_261127 --fold FOLD` for `validation`, `test`, and `replica`, then `python -m scripts.analyze_learned_projector runs/phase4/seed_261126 runs/phase4/seed_261127`. The two fitted checkpoints and example DSL files live under `artifacts/phase4/`. Raw evaluation rows are archived under `results/phase4/` as gzip JSON. Every row records the selected operators and their atom support, readout coefficients, physical window, mutable state size and failure counts. No new external data or weights were downloaded.
