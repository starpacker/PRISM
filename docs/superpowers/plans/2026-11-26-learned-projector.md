# Learned projector and shared memory implementation plan

The phase-four goal is a fitted, inspectable projector on a frozen local benchmark. The approved direction is to learn a task-conditioned state directly from atom geometry, then propagate it with shared stochastic dynamics with a finite-dimensional memory. Follow AGENTS.md and RESEARCH_PLAN.md. Earlier held-out cohorts stay sealed.

- Freeze fresh sequence-cluster-disjoint ATLAS development, validation and evaluation groups from the global registry before opening trajectories. Fit on R1/R2 and report unseen protein and seen protein R3 separately.
- Implement and test an auditable JSON task DSL with geometric operands, horizon, and optional threshold event semantics. Generate task instances from frozen geometry and a seed, independent of trajectory values. Hold out query instances and a DSL composition.
- Build generic atom-geometry operators with exact source provenance. Learn a shared task-conditioned sparse projector. Report the actual selected operators and atoms, along with weights and readout error. There are no protein-specific recipes.
- Fit stochastic dynamics and evaluate a shared auxiliary-state GLE, a memory-free control, a task-agnostic projection, a direct observable dynamics baseline, and persistence. Track permitted history, state size, independent rollout metrics and costs. Preserve code, seeds, metadata and fitted weights.
- Report the scope, task support, failure counts and results against the controls. Pocket open/close and folding claims require suitable independently frozen reference paths and task implementations.
