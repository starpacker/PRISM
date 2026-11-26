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

Atom operands are `chain:resSeq:atom` or zero-based topology indices. An ambiguous name is an error. Primitive operators are `distance` (nm), `torsion` (ordered quadruplet; display in degrees), `radius` (unweighted point radius, nm) and `contact_fraction` (fraction of nonconsecutive operand pairs below 0.8 nm). The event output gives the zero-based index of the first observed run or −1 for no run in the generated window. A new event composition uses the frozen primitive predictor and evaluates the event on its generated trace.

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
