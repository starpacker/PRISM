"""Path-consistent circular readout of generated scalar physical state."""

import numpy as np

from prism.v2.relational_dynamics import chart, generate_paths, wrap


def bridge_features(kind, values, reference, target_reference):
    value, origin = chart(kind, values), chart(kind, reference)
    delta = value - origin
    if kind == "torsion":
        phi = np.sin(delta)
        tau = np.cos(delta) - 1.
    else:
        phi = np.tanh(delta)
        tau = phi**2
    const = np.ones_like(phi)
    return np.stack((const, phi, tau, const*np.sin(target_reference), const*np.cos(target_reference),
                     phi*np.sin(target_reference), phi*np.cos(target_reference)), axis=-1)


def bridge_angles(kind, values, reference, target_reference, bridge, offsets):
    basis = bridge_features(kind, values, reference, target_reference)
    moment = basis @ np.asarray(bridge["coef"])
    increments = np.arctan2(moment[..., 0], moment[..., 1])
    residual = np.asarray(bridge["residual"])[offsets]
    return wrap(target_reference + increments + residual[:, None])


def forecast_angles(model, kind, retained, reference, target_reference, innovations, *,
                    direct, bridge=None, offsets=None):
    coordinate = generate_paths(model, (kind,), (retained,), (reference,), innovations=innovations)[0,:,:,0]
    if direct:
        return coordinate
    return bridge_angles(kind, coordinate, reference, target_reference, bridge, offsets)
