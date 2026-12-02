"""Node/edge embeddings and the three SG encoders (TSG: GTrm, DSG & HSG: R-GTrm + STGD-GTrm)."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from ..data.graph_batch import GraphTensors
from ..sg.structures import EDGE_TYPE_TO_ID, EDGE_TYPES, NODE_TYPES
from .graph_ops import scatter_mean, scatter_sum
from .layers import GATLayer, GTrmLayer, RGNNLayer, RGTrmLayer


class TimeEmbedding(nn.Module):
    """Sinusoidal embedding of raw keyframe timestamps tau (seconds)."""

    def __init__(self, d_out: int, n_freq: int = 32, min_period: float = 0.25, max_period: float = 2000.0):
        super().__init__()
        freqs = 2 * math.pi / torch.logspace(math.log10(min_period), math.log10(max_period), n_freq)
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Linear(2 * n_freq, d_out)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        x = t.float().unsqueeze(-1) * self.freqs
        return self.proj(torch.cat([x.sin(), x.cos()], -1))


class NodeEmbedding(nn.Module):
    """Initial node representations.

    TSG nodes: embedding of the textual label (Sec. IV-A).
    DSG nodes: concat(f_i, emb(c_i), emb(tau_i)) -> linear (Sec. IV-B).
    A node-type embedding is added to both.
    """

    def __init__(self, vocab_size: int, d: int, feat_dim: int = 0, dropout: float = 0.1):
        super().__init__()
        self.label = nn.Embedding(vocab_size, d, padding_idx=0)
        self.ntype = nn.Embedding(len(NODE_TYPES), d)
        self.feat_dim = feat_dim
        self.feat_proj = nn.Linear(feat_dim, d) if feat_dim > 0 else None
        self.no_feat = nn.Parameter(torch.zeros(d))
        self.time = TimeEmbedding(d)
        self.fuse = nn.Linear(3 * d, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.label.weight, std=0.02)
        nn.init.normal_(self.ntype.weight, std=0.02)

    def forward(self, g: GraphTensors) -> torch.Tensor:
        c = self.label(g.label)
        visual = g.has_time | g.has_feat
        x = c
        if visual.any():
            if self.feat_proj is not None:
                f = torch.where(g.has_feat.unsqueeze(-1), self.feat_proj(g.feat.to(c.dtype)), self.no_feat.expand_as(c))
            else:
                f = self.no_feat.expand_as(c)
            tau = self.time(g.time) * g.has_time.unsqueeze(-1).to(c.dtype)
            x = torch.where(visual.unsqueeze(-1), self.fuse(torch.cat([f, c, tau], -1)), c)
        return self.drop(self.norm(x + self.ntype(g.ntype)))

    @torch.no_grad()
    def init_labels(self, vectors: torch.Tensor, ids: Optional[torch.Tensor] = None) -> None:
        """Initialise label embeddings, e.g. from host-VLM text embeddings of the label strings."""
        v = vectors.to(self.label.weight)
        if v.shape[1] != self.label.weight.shape[1]:
            raise ValueError("dimension mismatch; project the vectors to d_model first")
        if ids is None:
            self.label.weight[: len(v)] = v
        else:
            self.label.weight[ids] = v


def motion_ratio(g: GraphTensors, eps: float = 1e-6, max_ratio: float = 50.0) -> torch.Tensor:
    """Neighbour-normalised squared centroid displacement along temporal coreference links (Eq. 30).

    Neighbours are the adjacent (non-[CLS]) scene-graph nodes of the same frame.  Nodes without a
    tracked neighbour fall back to the mean displacement of all tracked nodes of the frame, which
    plays the role of the camera-motion reference.  Untracked nodes get 0 (kappa = 1).
    """
    n = g.num_nodes
    p = g.pred.clamp_min(0)
    tracked = (g.pred >= 0) & g.has_box & g.has_box[p]
    cen = (g.box[:, :2] + g.box[:, 2:]) / 2
    d2 = torch.where(tracked, ((cen - cen[p]) ** 2).sum(-1), torch.zeros_like(cen[:, 0]))
    src, dst = g.edge_index
    sg_edge = (src != dst) & (g.edge_type != EDGE_TYPE_TO_ID["cls"]) & (g.edge_type != EDGE_TYPE_TO_ID["cls_rev"])
    m = sg_edge & tracked[src]
    nsum = scatter_sum(d2[src[m]], dst[m], n)
    ncnt = scatter_sum(torch.ones_like(d2[src[m]]), dst[m], n)
    key = g.sample * (int(g.frame.max().item()) + 1 if n else 1) + g.frame
    nk = int(key.max().item()) + 1 if n else 1
    fmean = scatter_mean(d2[tracked], key[tracked], nk) if tracked.any() else d2.new_zeros(nk)
    fcnt = scatter_sum(tracked.to(d2.dtype), key, nk)
    ratio = torch.where(ncnt > 0, ncnt * d2 / (nsum + eps), d2 / (fmean[key] + eps))
    ratio = torch.where(tracked & ((ncnt > 0) | (fcnt[key] > 1)), ratio, torch.zeros_like(ratio))
    return ratio.clamp(max=max_ratio)


def frame_groups(g: GraphTensors) -> List[torch.Tensor]:
    """Indices of nodes that have a predecessor, grouped by frame (ascending)."""
    has = g.pred >= 0
    if not has.any():
        return []
    frames = g.frame[has]
    idx = torch.nonzero(has, as_tuple=True)[0]
    order = torch.argsort(frames, stable=True)
    frames, idx = frames[order], idx[order]
    uniq, counts = torch.unique_consecutive(frames, return_counts=True)
    return list(torch.split(idx, counts.tolist()))


class SGEncoder(nn.Module):
    """Stack of graph layers. ``kind`` in {gtrm, rgtrm, gat, rgnn}."""

    def __init__(self, kind: str, layers: int, d: int, heads: int, ffn_ratio: float = 4.0, dropout: float = 0.1,
                 use_stgd: bool = True, recurrent: bool = True, stgd_sigma_range: Tuple[float, float] = (0.1, 20.0),
                 last_edge_update: bool = True):
        super().__init__()
        self.kind = kind
        if kind == "gtrm":
            mk = lambda last=False: GTrmLayer(d, heads, ffn_ratio, dropout, not last or last_edge_update)  # noqa: E731
        elif kind == "rgtrm":
            mk = lambda last=False: RGTrmLayer(d, heads, ffn_ratio, dropout, use_stgd, recurrent,  # noqa: E731
                                               stgd_sigma_range, not last or last_edge_update)
        elif kind == "gat":
            mk = lambda last=False: GATLayer(d, heads, ffn_ratio, dropout)  # noqa: E731
        elif kind == "rgnn":
            mk = lambda last=False: RGNNLayer(d, heads, ffn_ratio, dropout)  # noqa: E731
        else:
            raise ValueError(kind)
        self.layers = nn.ModuleList([mk(last=i == layers - 1) for i in range(layers)])
        self.temporal = kind in ("rgtrm", "rgnn")
        self.use_stgd = use_stgd and kind == "rgtrm"

    def forward(self, h: torch.Tensor, e: torch.Tensor, g: GraphTensors) -> Tuple[torch.Tensor, torch.Tensor]:
        kw = {}
        if self.temporal:
            kw["pred"] = g.pred
            kw["frame_groups"] = frame_groups(g)
            if self.use_stgd:
                kw["motion"] = motion_ratio(g)
        for layer in self.layers:
            h, e = layer(h, e, g.edge_index, **kw)
        return h, e


class EdgeEmbedding(nn.Embedding):
    def __init__(self, d: int):
        super().__init__(len(EDGE_TYPES), d)
        nn.init.normal_(self.weight, std=0.02)
