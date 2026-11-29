"""Task-anchored ranking of hard, additive Q3 contact subgroup programs."""

import numpy as np
import torch
from torch import nn

from prism.v3.alignment import _CrossDirection
from prism.v3.q3_contact_partition import bind_partitions


ROLES = ("boundary", "hub", "swap", "toggling", "collective")


def candidate_bank(static, observed, edges, cutoff):
    """Use a fixed contact universe and the initial authorized observation only."""
    static, observed, edges = np.asarray(static), np.asarray(observed), np.asarray(edges, dtype=int)
    if observed.ndim != 3 or observed.shape[1:] != static.shape or len(observed) < 2:
        raise ValueError("Q3 proposal requires one finite, addressed initial coordinate prefix")
    if not np.isfinite(static).all() or not np.isfinite(observed).all():
        raise ValueError("nonfinite Q3 proposal geometry")
    partitions = bind_partitions(static, edges, cutoff)
    i, j = edges.T
    separation = np.linalg.norm(static[i] - static[j], axis=-1) - cutoff
    prefix_margin = np.linalg.norm(observed[:, i] - observed[:, j], axis=-1) - cutoff
    occupied = prefix_margin < 0
    deltas = np.diff(occupied.astype(float), axis=0)
    q = deltas.mean(1, keepdims=True)
    coupling = (deltas*q).mean(0)
    toggles = abs(deltas).mean(0)
    degree = np.bincount(edges.ravel(), minlength=len(static))
    scale = max(len(static)-1, 1)
    features = np.column_stack((separation, abs(i-j)/scale, (i+j)/(2*scale),
        np.log1p(degree[i]+degree[j]), occupied.mean(0), toggles, coupling,
        prefix_margin.mean(0), prefix_margin.std(0), prefix_margin[-1]))
    size = len(edges)//4
    # Ties in unavailable dynamic cues return to the registered static margin.
    functions = [partitions["boundary"]["native"], partitions["hub"]["native"], partitions["boundary"]["swap"],
                 np.lexsort((abs(separation), -toggles))[:size].tolist(),
                 np.lexsort((abs(separation), -coupling))[:size].tolist()]
    choices = {role: sorted(idx) for role, idx in zip(ROLES, functions, strict=True)}
    return choices, features.astype(np.float32)


def encode_query(edge_features, cutoff, horizon, budget):
    """Compile the registered contact/path parameters and anchored static operand tokens."""
    ordered = np.argsort(edge_features[:, 2], kind="stable")
    # Only the role of the anchored task region changes in the task-swap control.
    # The same legal physical subgroup bank serves all scoring modes.
    tokens = []
    for group in np.array_split(ordered, 3):
        anchor = edge_features[group, :4].mean(0)
        tokens.append([*anchor, cutoff, horizon/5., budget/32., len(group)/len(ordered),
                       float(anchor[2] > .5), 1.])
    return np.asarray(tokens, dtype=np.float32)


class Q3Ranker(nn.Module):
    """Reuse bidirectional fusion on anchored query tokens and contact edge tokens."""

    def __init__(self, width=16, *, mode="attention"):
        super().__init__()
        if mode not in {"attention", "pooled", "blind"} or width < 4 or width % 4:
            raise ValueError("unsupported contact ranker width or fusion mode")
        self.mode = mode
        self.query_encoder = nn.Sequential(nn.Linear(10, width), nn.LayerNorm(width), nn.GELU())
        self.edge_encoder = nn.Sequential(nn.Linear(10, width), nn.LayerNorm(width), nn.GELU())
        self.read_edges = _CrossDirection(width, 4)
        self.read_query = _CrossDirection(width, 4)
        self.head = nn.Sequential(nn.Linear(2*width+10, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, edges, supports, query):
        if self.mode == "blind":
            query = torch.zeros_like(query)
        anchors = -8*(query[:, 2, None]-edges[None, :, 2]).square()
        mode = "attention" if self.mode == "attention" else "pooled"
        protein = self.edge_encoder(edges)
        task = self.read_edges(self.query_encoder(query), protein, anchors, mode)
        interactions = self.read_query(protein, task, anchors.T, mode)
        region = interactions[supports].mean(1)
        physical = edges[supports].mean(1)
        return self.head(torch.cat((region, task.mean(0).expand_as(region), physical), dim=-1)).squeeze(-1)
