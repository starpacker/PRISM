"""Task-independent stochastic evolution for an addressed contact fraction."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from prism.v3.physical_moment_memory import init_moments


LAYOUTS = {"history3": 3, "history4": 4, "history21": 21, "moments3": 3}


def retained_state(prefix, layout, dt_ns, half_lives):
    count = LAYOUTS[layout]
    if prefix.shape[-1] < count:
        raise ValueError("insufficient authorized prefix for this layout")
    if layout == "moments3":
        return np.concatenate((init_moments(prefix,dt_ns,half_lives)[...,:2], prefix[...,-1:]),axis=-1)
    return prefix[..., -count:].copy()


def advance_state(state, value, layout, dt_ns, half_lives):
    if layout == "moments3":
        alpha = -np.expm1(-np.log(2.)*dt_ns/np.asarray(half_lives))
        means = state[...,:2] + alpha*(value[...,None]-state[...,:2])
        return np.concatenate((means,value[...,None]),axis=-1)
    return np.concatenate((state[...,1:],value[...,None]),axis=-1)


def _features(state, edge_count):
    current = state[...,-1:]
    anchors = np.broadcast_to(np.log(edge_count),current.shape[:-1])[...,None]
    return np.concatenate((current,state[...,:-1]-current,anchors),axis=-1)


def _cell(state, level_edges, trend_edges):
    level = state[...,-1]
    trend = np.mean(abs(state[...,:-1]-level[...,None]),axis=-1)
    return np.searchsorted(level_edges,level,side="right"), np.searchsorted(trend_edges,trend,side="right")


def fit_contact_kernel(traces, layout, *, width, dt_ns, half_lives, ridge=.001, pooling=32,
                       recursions=(0,1,4,12,24,48)):
    """Fit pooled next-step drift and two noise estimators on the same R1 traces."""
    rows, response, states = [], [], []
    for trace, edges in traces:
        trace = np.asarray(trace,dtype=float)
        for phase, depth in enumerate(recursions):
            if len(trace)<=width+depth+phase:
                continue
            windows = sliding_window_view(trace,width+depth+1)[phase::len(recursions)]
            # Match the memory age reached after depth closed-loop updates.
            state = retained_state(windows[:,:-1],layout,dt_ns,half_lives)
            rows.append(_features(state,edges))
            response.append(windows[:,-1]-state[:,-1])
            states.append(state)
    x, y, all_states = np.concatenate(rows), np.concatenate(response), np.concatenate(states)
    center = x.mean(0)
    scale = np.maximum(x.std(0),1e-8)
    design = (x-center)/scale
    offset = y.mean()
    coef = np.linalg.solve(design.T@design + len(x)*ridge*np.eye(x.shape[1]),design.T@(y-offset))
    error = y-offset-design@coef
    variance = max(float(np.mean(error**2)),1e-12)
    level = all_states[:,-1]
    trend = abs(all_states[:,:-1]-level[:,None]).mean(1)
    level_edges = np.unique(np.quantile(level,[.1,.3,.5,.7,.9]))
    trend_edges = np.unique(np.quantile(trend,[.25,.50,.75]))
    cells = _cell(all_states,level_edges,trend_edges)
    counts = np.zeros((len(level_edges)+1,len(trend_edges)+1))
    squared = np.zeros_like(counts)
    np.add.at(counts,cells,1)
    np.add.at(squared,cells,error**2)
    return dict(layout=layout,width=width,dt_ns=dt_ns,half_lives=list(half_lives), n_transitions=len(y),
        center=center.tolist(),scale=scale.tolist(),coef=coef.tolist(),offset=float(offset),
        global_sigma=np.sqrt(variance),level_edges=level_edges.tolist(),trend_edges=trend_edges.tolist(),
        cell_sigma=np.sqrt((squared+pooling*variance)/(counts+pooling)).tolist())


def forecast_contact(model, prefix, edge_count, noise, *, state_noise):
    """Generate integer contact counts, feeding back only the generated scalars."""
    prefix, noise = np.asarray(prefix), np.asarray(noise)
    if (prefix.ndim != 2 or prefix.shape[-1] != model["width"] or noise.ndim != 3
            or len(prefix) != len(noise) or not 0 < edge_count <= np.iinfo(np.uint16).max):
        raise ValueError("forecast requires the registered prefix, contact lattice and innovation shape")
    layout, dt, half_lives = model["layout"],model["dt_ns"],model["half_lives"]
    initial = retained_state(prefix,layout,dt,half_lives)
    state = np.broadcast_to(initial[:,None,:],(*noise.shape[:-1],initial.shape[-1])).copy()
    counts = np.empty(noise.shape,dtype=np.uint16)
    center, scale, coef = (np.asarray(model[key]) for key in ("center","scale","coef"))
    sigma = np.asarray(model["cell_sigma"])
    for lead in range(noise.shape[-1]):
        x = (_features(state,edge_count)-center)/scale
        drift = np.einsum("...i,i->...",x,coef)+model["offset"]
        spread = (sigma[_cell(state,model["level_edges"],model["trend_edges"])]
                  if state_noise else model["global_sigma"])
        value = state[...,-1]+drift+spread*noise[...,lead]
        following = np.clip(np.rint(value*edge_count),0,edge_count).astype(np.uint16)
        state = advance_state(state,following/edge_count,layout,dt,half_lives)
        counts[...,lead] = following
    return counts
