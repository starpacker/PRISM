"""Task-independent free-path calibration of the signed angular dwell kernel."""

from dataclasses import dataclass

import numpy as np

from prism.v3.angular_phase import GAP, physical_states


def rescale_odds(probability, factor):
    probability, factor = np.broadcast_arrays(np.asarray(probability, dtype=float), np.asarray(factor, dtype=float))
    if (not np.isfinite(probability).all() or np.any((probability < 0.) | (probability > 1.))
            or not np.isfinite(factor).all() or np.any(factor <= 0.)):
        raise ValueError("angular departure calibration needs positive odds factors and valid probabilities")
    adjusted = factor*probability/(1.-probability+factor*probability)
    return np.where(factor == 1., probability, adjusted)


@dataclass(frozen=True)
class RescaledDeparture:
    base: object
    lower_bound_core: float
    known_core: float
    gap: float

    def predict_proba(self, x):
        probability = self.base.predict_proba(x)[:,1]
        factor = np.where(x[:,2] == GAP, self.gap, np.where(x[:,-1] > 0., self.lower_bound_core, self.known_core))
        p = rescale_odds(probability, factor)
        return np.column_stack((1.-p,p))


def occupancy_and_jumps(paths, initial, *, leads, thresholds):
    """Measure state distributions and jump frequencies from complete free paths."""
    paths, initial = np.asarray(paths,dtype=float), np.asarray(initial,dtype=float)
    steps, thresholds = np.asarray(leads,dtype=int)-1, np.asarray(thresholds,dtype=int)
    if (paths.ndim != 3 or initial.shape != paths.shape[:1] or np.any((steps < 0) | (steps >= paths.shape[2]))
            or not np.isfinite(paths).all() or not np.isfinite(initial).all() or np.any(thresholds <= 0)):
        raise ValueError("invalid trajectory or physical multistep probe")
    region = physical_states(paths)
    start = np.broadcast_to(physical_states(initial)[:,None,None], (*region.shape[:2],1))
    observed_and_generated = np.concatenate((start,region),axis=2)
    transitions = np.cumsum(observed_and_generated[:,:,1:] != observed_and_generated[:,:,:-1],axis=2)
    at_steps = region[:,:,steps]
    count = transitions[:,:,steps]
    occupancy = (at_steps[...,None] == np.arange(GAP+1)).mean(axis=1)
    jumps = (count[...,None] >= thresholds).mean(axis=1)
    return occupancy,jumps


def physics_brier(estimated, observed):
    occupancy,jumps = (np.square(x-y) for x,y in zip(estimated,observed,strict=True))
    return occupancy.sum(axis=-1).mean(axis=-1)/2.,jumps.mean(axis=(-1,-2))
