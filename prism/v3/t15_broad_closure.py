"""Physical side descriptors and an integer-likelihood T15 closure probe."""

import numpy as np
from scipy.special import expit, log_ndtr, ndtri
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor

from prism.instability_data import torsion
from prism.v3 import t15_native_contacts as old
from prism.v3.t11_gyration_shape import measure


def _edge_features(distances, pairs):
    features = []
    separation = pairs[:, 1] - pairs[:, 0]
    for chosen in (np.ones(len(pairs), dtype=bool), separation < 12,
                   (separation >= 12) & (separation < 24), separation >= 24):
        if not chosen.any():
            features.extend([np.zeros(len(distances))]*4)
            continue
        d = distances[:, chosen]
        features.extend(((d < .8).mean(1), expit((.8-d)/.05).mean(1), d.mean(1), d.std(1)))
    return features


def describe(xyz, dssp):
    """Project the exact registered target plus backbone and DSSP summaries."""
    n, ca, c = xyz.transpose(2, 0, 1, 3)
    edges, _ = old.native_edges(ca[0])
    distances = np.linalg.norm(ca[:, edges[:, 0]] - ca[:, edges[:, 1]], axis=-1)
    target = (distances < .8).sum(1)
    i, j = np.triu_indices(ca.shape[1], 4)
    span = np.linalg.norm(ca[0, i] - ca[0, j], axis=-1)
    close = (span >= .8) & (span <= 1.2)
    off_graph = np.column_stack((i[close], j[close]))
    nonnative = np.linalg.norm(ca[:, off_graph[:, 0]] - ca[:, off_graph[:, 1]], axis=-1)
    geometry = [*_edge_features(distances, edges), *_edge_features(nonnative, off_graph)]
    radius, shape = measure(ca, np.ones(ca.shape[1]))
    geometry.extend((radius/(radius[0]+1e-12), shape))
    phi = torsion(c[:, :-1], n[:, 1:], ca[:, 1:], c[:, 1:])
    psi = torsion(n[:, :-1], ca[:, :-1], c[:, :-1], n[:, 1:])
    for angles in (phi, psi):
        geometry.extend((np.cos(angles).mean(1), np.square(np.sin(angles)).mean(1)))
    step = np.linalg.norm(ca[:, 3:] - ca[:, :-3], axis=-1)
    geometry.extend((step.mean(1), step.std(1)))
    h, e = np.isin(dssp, [b"H",b"G",b"I"]), np.isin(dssp, [b"E",b"B"])
    ref_h, ref_e = h[0], e[0]
    sec = np.column_stack((h.mean(1), e.mean(1), np.count_nonzero(~h[:,ref_h],axis=1)/max(1,ref_h.sum()),
        np.count_nonzero(~e[:,ref_e],axis=1)/max(1,ref_e.sum()), (h|e).mean(1)))
    return target, np.column_stack(geometry), sec, edges


def log_mass(k, n, mean, sd):
    """Stable log mass of a rounded and support-clipped Gaussian count."""
    k, n, mean, sd = np.broadcast_arrays(k,n,mean,sd)
    low = np.where(k==0,-np.inf,((k-.5)/n-mean)/sd)
    high = np.where(k==n,np.inf,((k+.5)/n-mean)/sd)
    a = np.where(low >= 0., log_ndtr(-low), log_ndtr(high))
    b = np.where(low >= 0., log_ndtr(-high), log_ndtr(low))
    return a + np.log(-np.expm1(b-a))


def endpoint_counts(mean, deviation, n, draws):
    z = ndtri((np.arange(draws)+.5)/draws)
    p = np.clip(mean[:,None]+deviation[:,None]*z,0.,1.)
    return np.rint(p*np.asarray(n)[:,None]).astype(np.uint16)


def fit_probe(features, future, cal_features, cal_future, *, leaves, seed):
    head = HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=leaves,min_samples_leaf=70,learning_rate=.09,
        l2_regularization=3.,early_stopping=False,random_state=seed).fit(features,future-features[:,0])
    loc = np.clip(cal_features[:,0]+head.predict(cal_features),0.,1.)
    residual = cal_future-loc
    center, scale = cal_features.mean(0), np.maximum(cal_features.std(0),1e-8)
    design = np.clip((cal_features-center)/scale,-5.,5.)
    spread = GammaRegressor(alpha=.35,max_iter=200,tol=1e-8).fit(design,np.square(residual)+1e-7)
    return dict(location=head,spread=spread,center=center,scale=scale)


def apply(model, features):
    mean = np.clip(features[:,0]+model["location"].predict(features),0.,1.)
    design = np.clip((features-model["center"])/model["scale"],-5.,5.)
    sigma = np.sqrt(np.clip(model["spread"].predict(design),.002**2,.3**2))
    return mean, sigma
