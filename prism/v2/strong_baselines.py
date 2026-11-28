"""Frozen, target-only physical and direct forecasting baselines on the ATLAS 0.1 ns grid."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np

from prism.v2 import dynamics
from prism.v2.neural_memory import generate_physical
from prism.v2.query_projector import project_query
from prism.v2.streaming_memory import _encode

DIRECT=("direct_hgb","hgb_ema_rms3","hgb21_cdf","hgb3_cdf")
FAMILY_METHODS={
    "T02":("var21","same_h_var","four_multi_20261231","four_multi_20270101","four_multi_20270102"),
    "T03":("var21","same_h_var","target_ema","direct_hgb"),
    "T04":("var21","same_h_var","rolling_target","hgb_ema_rms3","direct_hgb"),
    "T11":("var21","same_h_var","rolling_target","linear_typed_noise","hgb21_cdf","hgb3_cdf")}
SCHEMA="prism-strong-baselines-atlas-v1"
T11_SCALE_NM=0.3135522476887498


@dataclass(frozen=True)
class Bound:
    task: object
    family: str
    group: str
    encoded_width: int
    scale: float
    binding_sha256: str


@dataclass(frozen=True)
class BaselineOutput:
    paths: np.ndarray | None = None  # [B,S,50], rad or nm
    event_probability: np.ndarray | None = None  # T04 [B]
    onset_cdf: np.ndarray | None = None  # T03/T11 [B,49]


def bind(task, reference):
    if (reference.n_frames!=1 or task.protocol.stride_ns!=.1 or task.protocol.history_frames!=21
            or task.horizon_frames!=50):
        raise ValueError("registered physical clock requires one static PDB, H21/W=2 ns, dt=0.1 ns, horizon=5 ns")
    b=project_query(task,reference)
    op=task.observable.op
    p=task.prediction
    if op=="torsion":
        operands=b.operand_atom_indices
        if len(operands)!=4 or any(len(o)!=1 for o in operands):
            raise ValueError("a supported physical torsion requires four individually named atoms")
        i=[o[0] for o in operands]
        names=tuple(str(reference.atom_name[a]) for a in i)
        residues=tuple((str(reference.chain_id[a]),int(reference.residue_index[a])) for a in i)
        if len({r[0] for r in residues})!=1:
            raise ValueError("torsion spans multiple protein chains")
        order=list(dict.fromkeys((str(c),int(r)) for c,r in zip(reference.chain_id,reference.residue_index,strict=True)))
        seq=tuple(order.index(r) for r in residues)
        if p.type=="path" and names==("C","N","CA","C") and seq==(seq[1]-1,seq[1],seq[1],seq[1]):
            family,group="T02","phi"
        elif p.type=="path" and names==("N","CA","C","N") and seq==(seq[0],seq[0],seq[0],seq[0]+1):
            family,group="T02","psi"
        elif (p.type=="circular_first_passage" and names[:3]==("N","CA","CB") and len(set(residues))==1
              and names[3] in {"CG","CG1","OG","OG1","SG"}):
            core=p.circular_cores
            if (task.dwell_frames!=2 or core.initial_dwell_frames!=2 or
                    not np.allclose(core.centers_rad,np.deg2rad([-60,60,180]),rtol=0,atol=1e-12)
                    or abs(core.half_width_rad-np.pi/4)>1e-12):
                raise ValueError("chi1 direct and rolling references require the original three basin cores and dwell")
            family,group="T03","chi1"
        else:
            raise ValueError("unsupported named torsion or prediction form")
    elif op=="distance" and p.type=="first_passage":
        if p.threshold!=.8 or task.dwell_frames!=2 or p.direction not in ("below","above"):
            raise ValueError("registered T04 requires the 0.8 nm threshold and two-frame dwell")
        labeled=[]
        for node,support in zip(task.observable.args[:2],b.operand_atom_indices,strict=True):
            idx=support[0]
            key=(reference.chain_id[idx],reference.residue_index[idx])
            present=np.flatnonzero((reference.chain_id==key[0]) & (reference.residue_index==key[1]))
            if node.op!="center" or set(support)!=set(present):
                raise ValueError("T04 requires two complete single-residue centroids")
            labeled.append(key)
        if len(labeled)!=2 or labeled[0]==labeled[1] or task.observable.args[2]!=-1:
            raise ValueError("T04 requires two distinct unquantized residue centroids")
        family,group="T04","distance"
    elif op=="gyration" and p.type=="first_passage" and p.direction=="above" and task.dwell_frames==2:
        if (not np.isclose(p.threshold,T11_SCALE_NM*np.count_nonzero(reference.atom_name=="CA")**(1/3),rtol=0,atol=1e-12)
                or task.observable.args!=(True,)):
            raise ValueError("T11 requires its R1-trained size threshold and mass-weighted global gyration")
        family,group="T11","gyration"
    else:
        raise ValueError("unsupported strong-baseline physical task")
    if (family in ("T02","T03") and p.unit!="rad") or (family in ("T04","T11") and p.unit!="nm"):
        raise ValueError("unregistered physical unit")
    return Bound(task,family,group,2 if family in ("T02","T03") else 1,
                 p.threshold if family=="T11" else 1.,b.binding_hash)


def load_bundle(directory):
    """Load the release's locally trusted joblib weights after a digest check."""
    directory=Path(directory)
    with (directory/"manifest.json").open() as f:
        manifest=json.load(f)
    model=directory/"models.joblib"
    with model.open("rb") as f:
        h=sha256()
        for block in iter(lambda:f.read(1048576),b""): h.update(block)
    if manifest["schema"]!=SCHEMA or manifest["model_sha256"]!=h.hexdigest():
        raise ValueError("unrecognized or altered strong baseline bundle")
    return joblib.load(model)


def _features(x, bound):
    if bound.family=="T03":
        core=bound.task.prediction.circular_cores.classify(x)
        age=np.ones(len(x),dtype=int)
        for j in range(1,x.shape[1]):
            age=np.where(core[:,j]==core[:,j-1],np.minimum(8,age+1),1)
        return np.column_stack((np.sin(x[:,-1]),np.cos(x[:,-1]),np.sin(x).mean(axis=1),np.cos(x).mean(axis=1),
            np.sin(x[:,-5:]).mean(axis=1),np.cos(x[:,-5:]).mean(axis=1),
            np.mean(2*np.abs(np.sin(np.diff(x,axis=1)/2)),axis=1),age,*((core==j).mean(axis=1) for j in (-1,0,1,2))))
    raise ValueError("unsupported angle features")


def _direct(bundle, bound, arm, raw, enc):
    if bound.family=="T03":
        features=_features(raw,bound)
        time=np.arange(1,50)/49
    else:
        decay=bundle["decays"][bound.family]
        last=enc[...,0]
        if arm in ("hgb_ema_rms3","hgb3_cdf"):
            reduced=_encode(enc,(decay,))[...,0]
            features=np.column_stack((reduced,np.sqrt(np.mean(np.diff(last,axis=1)**2,axis=1))))
        else:
            features=last
        time=np.arange(2,51)/50
    model=bundle["direct"][bound.family,arm]
    if bound.family=="T04":
        classifier=model["formation" if bound.task.prediction.direction=="below" else "break"]
        return BaselineOutput(event_probability=classifier.predict_proba(features)[:,1])
    joined=np.column_stack((np.repeat(features,49,axis=0),np.tile(time,len(features))))
    cdf=model.predict_proba(joined)[:,1].reshape(len(features),49)
    if bound.family=="T03":
        cdf=np.maximum.accumulate(cdf,axis=1)
    if np.any(np.diff(cdf,axis=1)<-1e-12):
        raise ValueError("nonmonotonic direct CDF")
    return BaselineOutput(onset_cdf=cdf)


def predict(bundle,bound,method,physical_prefix,*,innovations=None,seed=None,draws=None):
    """Use only the raw observed physical target. Named static binding is reusable across batches.

    The registry-based sampling seed used in retrospective tests is constructed by the
    evaluator; this interface requires no system, replica, or window identifier.
    """
    f=bound.family
    if method not in FAMILY_METHODS[f]:
        raise ValueError("method is not registered for the bound physical family")
    raw=np.atleast_2d(np.asarray(physical_prefix,dtype=float))
    retained=(3 if bound.encoded_width==2 else 4) if method=="same_h_var" else 21
    if raw.ndim!=2 or not len(raw) or raw.shape[1] not in {retained,21} or not np.isfinite(raw).all():
        raise ValueError("incorrect or nonfinite permitted physical history")
    if f in ("T04","T11") and np.any(raw<=0):
        raise ValueError("physical length must be positive")
    if f=="T03":
        recent=bound.task.prediction.circular_cores.classify(raw[:,-2:])
        if np.any((recent[:,0]<0)|(recent[:,0]!=recent[:,1])):
            raise ValueError("chi1 requires an initially established rotamer core")
    if f in ("T04","T11"):
        state=(raw[:,-1]<bound.task.prediction.threshold if bound.task.prediction.direction=="below"
               else raw[:,-1]>bound.task.prediction.threshold)
        if state.any():
            raise ValueError("prefix outside original first-passage risk set")
    if bound.encoded_width==2:
        enc=np.stack((np.sin(raw),np.cos(raw)),axis=-1)
    else:
        enc=np.log(raw/bound.scale)[...,None]
    if method in DIRECT:
        if any(x is not None for x in (innovations,seed,draws)):
            raise ValueError("direct forecasts do not consume sampling innovations")
        return _direct(bundle,bound,method,raw,enc)
    if innovations is None:
        if seed is None or not isinstance(draws,(int,np.integer)) or draws<1:
            raise ValueError("specify a seed and positive draws, or explicit innovations")
        z=np.random.default_rng(seed).standard_normal((len(raw),draws,50,bound.encoded_width))
    else:
        z=np.asarray(innovations,dtype=float)
        if (seed is not None or draws is not None or z.ndim!=4 or z.shape[0]!=len(raw) or z.shape[1]<1
                or z.shape[2:]!=(50,bound.encoded_width) or not np.isfinite(z).all()):
            raise ValueError("invalid physical sampling noise")
    if method.startswith("four_multi_"):
        paths=generate_physical(bundle["neural"][method],f,raw,z,bundle["neural_norms"],bound.scale)
        return BaselineOutput(paths=paths)
    model=bundle["generators"][bound.group,method]
    if method=="linear_typed_noise":
        norm=bundle["typed_norms"][f]
        loc,scale=np.asarray(norm["location"]),np.asarray(norm["scale"])
        out=model.generate_batch((enc-loc)/scale,z)*scale+loc
    elif isinstance(model,dynamics.TokenDynamics):
        out=dynamics.generate_batch(model,enc[:,-retained:],z)
    else:
        out=model.generate_batch(enc,z)
    if bound.encoded_width==2:
        if np.any((out==0).all(axis=-1)):
            raise ValueError("undefined circular resultant")
        paths=np.arctan2(out[...,0],out[...,1])
    else:
        paths=np.exp(out[...,0])*bound.scale
    if not np.isfinite(paths).all():
        raise ValueError("nonfinite free physical rollout")
    return BaselineOutput(paths=paths)
