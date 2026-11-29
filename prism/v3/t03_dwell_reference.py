"""Same-input T03 representation probes for the registered first-passage CDF."""

import numpy as np

from prism.v3.angular_censor import initialize


def observation_features(history, *, static, target_reference, basin, age_cap, decay):
    """Derive transient probe features from either raw angles or the fixed state."""
    history, static, reference, basin = map(np.asarray, (history, static, target_reference, basin))
    if (history.ndim != 2 or history.shape[1] < 3 or static.ndim != 2 or len(static) != len(history)
            or reference.shape != (len(history),) or basin.shape != reference.shape
            or np.any(~np.isin(basin, (0, 1, 2)))):
        raise ValueError("T03 probes need aligned histories, basin and mapped static references")
    base = np.column_stack((static,np.sin(reference),np.cos(reference),np.eye(3)[basin.astype(int)]))
    state = initialize(history,age_cap=age_cap,decay=decay,signed=True)
    theta, age, activity = state.T
    return dict(static=base, H3=np.column_stack((base,np.sin(history[:,-3:]),np.cos(history[:,-3:]))),
                H21=np.column_stack((base,np.sin(history),np.cos(history))),
                state=np.column_stack((base,np.sin(theta),np.cos(theta),np.log1p(abs(age)),age<0.,activity)))


def discrete_at_risk(features, onset, *, last_identifiable):
    """Expand a registered first onset into discrete hazards before censoring."""
    features, onset = np.asarray(features,dtype=float), np.asarray(onset)
    if (features.ndim != 2 or onset.shape != (len(features),) or not np.isfinite(features).all()
            or np.any(onset != np.rint(onset)) or np.any((onset < 1) | (onset > last_identifiable+1))):
        raise ValueError("invalid T03 onset or feature rows for hazard fitting")
    leads = np.arange(1,last_identifiable+1)
    rows, active = np.nonzero(leads[None,:] <= onset[:,None])
    h = leads[active]
    return np.column_stack((features[rows],h)), h == onset[rows]


def cdf_from_hazards(hazard):
    """Compose valid conditional event probabilities into a normalized survival process."""
    hazard = np.asarray(hazard,dtype=float)
    if (hazard.ndim != 2 or not np.isfinite(hazard).all() or np.any((hazard < 0.) | (hazard > 1.))):
        raise ValueError("invalid conditional onset probabilities")
    return 1.-np.cumprod(1.-hazard,axis=-1)


def hazard_cdf(model, features, *, last_identifiable):
    rows = np.repeat(features,last_identifiable,axis=0)
    leads = np.tile(np.arange(1,last_identifiable+1),len(features))
    p = model.predict_proba(np.column_stack((rows,leads)))[:,1]
    return cdf_from_hazards(p.reshape(len(features),last_identifiable))
