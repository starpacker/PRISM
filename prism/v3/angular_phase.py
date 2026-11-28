"""Task-independent, H3 circular transition with core-specific angular emissions."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from prism.v2.relational_dynamics import wrap
from prism.v3.t03_critics import CORES, HISTORY

BINS = 72
STEP = 2. * np.pi / BINS
FAMILIES = ("sidechain", "backbone")
GAP = 3
MODES = 2


def physical_states(angles):
    state = CORES.classify(angles)
    return np.where(state < 0, GAP, state)


def block_labels(angles):
    """Count movement between physical core/gap regions in an R1 block."""
    states = physical_states(angles)
    return np.count_nonzero(states[..., 1:] != states[..., :-1], axis=-1)


def phase_features(history, static, families, mode=None):
    """Features of the mapped site's H3 physical state with no task inputs."""
    observed = np.asarray(history)
    if observed.ndim != 2 or observed.shape[1] != HISTORY:
        raise ValueError("the angular transition requires exactly three observed samples")
    static = np.asarray(static)
    families = np.asarray(families)
    if static.ndim != 2 or len(static) != len(observed) or families.shape != (len(observed),):
        raise ValueError("expected one frozen site description per physical history")
    state = physical_states(observed)
    delta = wrap(np.diff(observed, axis=1))
    dwell = 1 + (state[:, -1] == state[:, -2]) * (1 + (state[:, -2] == state[:, -3]))
    slow_features = np.column_stack((np.sin(observed), np.cos(observed),
                                    delta, np.abs(delta), state, dwell, static, families))
    if mode is None:
        return slow_features
    return np.column_stack((slow_features, mode))


def angle_bins(angles):
    return np.minimum(np.floor((wrap(angles) + np.pi) / STEP).astype(int), BINS - 1)


def train_emissions(families, angles, following):
    """Empirical angle placement by site family, current bin and next state."""
    families = np.asarray(families)
    counts = np.zeros((len(FAMILIES), BINS, GAP + 1, BINS))
    np.add.at(counts, (families, angle_bins(angles), physical_states(following), angle_bins(following)), 1)
    mask = physical_states(-np.pi + STEP * (np.arange(BINS) + .5))[None, :] == np.arange(GAP + 1)[:, None]
    pooled = counts.sum(axis=1) + mask[None]
    pooled /= pooled.sum(axis=-1, keepdims=True)
    conditional = counts + .5 * np.roll(counts, -1, axis=1) + .5 * np.roll(counts, 1, axis=1)
    conditional += 4 * pooled[:, None]
    conditional *= mask[None, None]
    cdf = np.cumsum(conditional / conditional.sum(axis=-1, keepdims=True), axis=-1)
    np.clip(cdf, 0., 1., out=cdf)
    cdf[..., -1] = 1.
    return cdf


def emit_angles(cdf, families, current, state, selection, phase):
    """Sample a circular angle inside the already selected core or gap."""
    rows = cdf[np.asarray(families), angle_bins(current), state]
    choice = np.sum(np.asarray(selection)[:, None] >= rows, axis=-1)
    return wrap(-np.pi + STEP * (choice + np.asarray(phase)))


def fit_transition(features, next_state):
    """Fit a categorical core/gap hazard from physical one-step transitions."""
    return HistGradientBoostingClassifier(
        max_iter=55, max_leaf_nodes=15, learning_rate=.12, min_samples_leaf=80,
        l2_regularization=5., early_stopping=False, random_state=20261128,
    ).fit(features, next_state)


def fit_mixture(features, modes):
    return HistGradientBoostingClassifier(
        max_iter=40, max_leaf_nodes=9, learning_rate=.1, min_samples_leaf=30,
        l2_regularization=5., early_stopping=False, random_state=20261128,
    ).fit(features, modes)


def sample_paths(transition, emission, history, static, families, draws, *, mixture=None, mode_uniform=None):
    """Generate only from supplied histories, static descriptors and innovations."""
    observed = np.asarray(history)
    static = np.asarray(static)
    families = np.asarray(families)
    draws = np.asarray(draws)
    if draws.ndim != 4 or draws.shape[0] != len(observed) or draws.shape[-1] != 3:
        raise ValueError("expected window by draw by time by three uniforms")
    if not np.isfinite(draws).all() or np.any((draws < 0) | (draws >= 1)):
        raise ValueError("innovations must be in [0, 1)")
    windows, samples, steps, _ = draws.shape
    features = phase_features(observed, static, families)
    if mixture is None:
        mode = None
    else:
        if mixture.classes_.tolist() != [0, 1] or np.shape(mode_uniform) != (windows, samples):
            raise ValueError("a two-mode model requires one uniform phase draw per path")
        high = mixture.predict_proba(features)[:, 1]
        mode = (mode_uniform < high[:, None]).ravel()

    ensemble = np.repeat(observed, samples, axis=0)
    descriptors = np.repeat(static, samples, axis=0)
    layout = np.repeat(families, samples)
    draws = draws.reshape(windows * samples, steps, 3)
    paths = np.empty((windows * samples, steps))
    for lead in range(steps):
        inputs = phase_features(ensemble, descriptors, layout, mode)
        cdf = np.cumsum(transition.predict_proba(inputs), axis=1)
        np.clip(cdf, 0., 1., out=cdf)
        cdf[:, -1] = 1.
        state = transition.classes_[np.sum(draws[:, lead, 0, None] >= cdf, axis=1)]
        new = emit_angles(emission, layout, ensemble[:, -1], state, draws[:, lead, 1], draws[:, lead, 2])
        ensemble[:, :-1] = ensemble[:, 1:]
        ensemble[:, -1] = new
        paths[:, lead] = new
    return paths.reshape(windows, samples, steps)
