"""Matched and intact-history inputs for direct T15 probability probes."""

import numpy as np

from prism.v3.q3_partition_memory import initialize, joint_values
from prism.v3.t15_native_contacts import time_features, time_state


QUANTILES = (.025, .10, .25, .50, .75, .90, .975)


def features(total, subgroup, edges, half, common, layout):
    total, common = np.asarray(total), np.asarray(common)
    if layout == "intact":
        values = np.column_stack((total / edges, common))
        if subgroup is None:
            return values
    elif layout == "compact":
        if subgroup is None:
            count, moments = time_state(total, edges, half)
            dynamic = time_features(count, moments, edges)[:, [0, 1, 2, 4]]
            return np.column_stack((dynamic, common))
    else:
        raise ValueError("T15 representation probe needs a compact or intact input contract")
    group = np.asarray(subgroup)
    state = initialize(joint_values(total, group, edges, edges//4), 1., half)
    memory_q, memory_g, q, g = state.T
    if layout == "intact":
        return np.column_stack((values, g, memory_g - g))
    return np.column_stack((q, memory_q - q, memory_g - g, g, common))


def endpoint_counts(quantiles, capacities, draws):
    levels = (np.arange(draws) + .5) / draws
    sorted_ = np.sort(np.clip(quantiles, 0., 1.), axis=1)
    mapped = np.array([np.interp(levels, QUANTILES, r) for r in sorted_])
    return np.rint(mapped * np.asarray(capacities)[:, None]).astype(np.uint16)
