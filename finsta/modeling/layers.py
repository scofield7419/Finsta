"""Graph Transformer layers of Finsta (paper Sec. IV).

* ``GTrmLayer``       Graph Transformer with edge features (Eq. 11-18), after Dwivedi & Bresson.
* ``STGDBlock``       Spatial-temporal Gaussian differential attention (Eq. 30-33).
* ``RGTrmLayer``      Recurrent Graph Transformer (Eq. 19-27) whose queries are fused with the
                      query of the temporally co-referred node of the previous frame through an
                      automatic gate (Eq. 23-24), optionally extended with the STGD feature
                      (Eq. 34-36).

All layers operate on flattened sparse graphs (``edge_index[0]`` = source/neighbour ``j``,
``edge_index[1]`` = receiver ``i``).
"""
from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_ops import scatter_softmax, scatter_sum


class FFN(nn.Module):
    def __init__(self, d: int, ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        hidden = int(d * ratio)
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphAttention(nn.Module):
    """Edge-aware multi-head graph attention.

    w_ij^k = softmax_j(Q_i^k . K_j^k / sqrt(d_k)) * E_ij^k          (Eq. 14 / 22)
    h_i'   = O_h || _k sum_j w_ij^k * V_j^k                          (Eq. 11 / 19)
    e_ij'  = O_e || _k w_ij^k                                         (Eq. 16 / 25)
    """

    def __init__(self, d: int, heads: int, dropout: float = 0.1, edge_update: bool = True):
        super().__init__()
        assert d % heads == 0
        self.d, self.h, self.dk = d, heads, d // heads
        self.q, self.k, self.v, self.e = (nn.Linear(d, d) for _ in range(4))
        self.o_h = nn.Linear(d, d)
        self.o_e = nn.Linear(d, d) if edge_update else None
        self.drop = nn.Dropout(dropout)

    def qkv(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = h.shape[0]
        return (self.q(h).view(n, self.h, self.dk), self.k(h).view(n, self.h, self.dk),
                self.v(h).view(n, self.h, self.dk))

    def attend(self, Q, K, V, e, edge_index) -> Tuple[torch.Tensor, torch.Tensor]:
        n, ne = Q.shape[0], e.shape[0]
        src, dst = edge_index
        score = (Q[dst] * K[src]).sum(-1) / math.sqrt(self.dk)
        alpha = self.drop(scatter_softmax(score, dst, n))
        w = alpha.unsqueeze(-1) * self.e(e).view(ne, self.h, self.dk)
        agg = scatter_sum(w * V[src], dst, n)
        de = self.o_e(w.reshape(ne, self.d)) if self.o_e is not None else None
        return self.o_h(agg.reshape(n, self.d)), de


class GTrmLayer(nn.Module):
    """One GTrm layer: attention + Add&Norm + FFN + Add&Norm on both node and edge streams."""

    def __init__(self, d: int, heads: int, ffn_ratio: float = 4.0, dropout: float = 0.1, edge_update: bool = True):
        super().__init__()
        self.attn = GraphAttention(d, heads, dropout, edge_update)
        self.edge_update = edge_update
        self.norm_h1, self.norm_h2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn_h = FFN(d, ffn_ratio, dropout)
        if edge_update:
            self.norm_e1, self.norm_e2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ffn_e = FFN(d, ffn_ratio, dropout)
        self.drop = nn.Dropout(dropout)

    def _update(self, h, e, dh, de):
        h = self.norm_h1(h + self.drop(dh))                    # Eq. 12 / 20
        h = self.norm_h2(h + self.drop(self.ffn_h(h)))         # Eq. 13 / 21
        if self.edge_update:
            e = self.norm_e1(e + self.drop(de))                # Eq. 17 / 26
            e = self.norm_e2(e + self.drop(self.ffn_e(e)))     # Eq. 18 / 27
        return h, e

    def forward(self, h, e, edge_index, **_):
        Q, K, V = self.attn.qkv(h)
        dh, de = self.attn.attend(Q, K, V, e, edge_index)
        return self._update(h, e, dh, de)


class STGDBlock(nn.Module):
    """Spatial-temporal Gaussian differential graph attention (Eq. 30-33).

    ``motion`` is the neighbour-normalised displacement of every node along its track,
    r_i = |N_i| * ||p_i^t - p_i^{t'}||^2 / sum_{j in N_i} ||p_j^t - p_j^{t'}||^2,
    so that kappa_i = exp(-r_i / sigma^z) (Eq. 30).  Every head owns ``d_k`` learnable scales
    sigma^z, yielding a multi-scale Gaussian kernel embedding kappa_i^k in R^{d_k} that plays the
    role of the key in Eq. 31: z_i^k = sum_j softmax_j(Q_i^{k,t'} . kappa_j^k / sqrt(d_k)) V_j^{k,t'},
    where Q^{t'} / V^{t'} are taken from the co-referred nodes of the previous frame.
    """

    def __init__(self, d: int, heads: int, ffn_ratio: float = 4.0, dropout: float = 0.1,
                 sigma_range: Tuple[float, float] = (0.1, 20.0)):
        super().__init__()
        self.d, self.h, self.dk = d, heads, d // heads
        sig = torch.logspace(math.log10(sigma_range[0]), math.log10(sigma_range[1]), heads * self.dk)
        self.log_sigma = nn.Parameter(sig.log().view(heads, self.dk))
        self.o_z = nn.Linear(d, d)
        self.ffn = FFN(d, ffn_ratio, dropout)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def kernel(self, motion: torch.Tensor) -> torch.Tensor:
        return torch.exp(-motion.view(-1, 1, 1) / self.log_sigma.exp().unsqueeze(0))

    def forward(self, Q, V, motion, edge_index, pred) -> torch.Tensor:
        n = Q.shape[0]
        kappa = self.kernel(motion).to(Q.dtype)
        prev = torch.where(pred >= 0, pred, torch.arange(n, device=pred.device))
        Qp, Vp = Q[prev], V[prev]
        src, dst = edge_index
        logit = (Qp[dst] * kappa[src]).sum(-1) / math.sqrt(self.dk)        # Eq. 31
        a = self.drop(scatter_softmax(logit, dst, n))
        z = scatter_sum(a.unsqueeze(-1) * Vp[src], dst, n)
        zbar = self.o_z(z.reshape(n, self.d))                                # Eq. 32
        return self.norm(self.drop(self.ffn(zbar)) + zbar)                   # Eq. 33


class RGTrmLayer(GTrmLayer):
    """Recurrent Graph Transformer layer with optional STGD-GTrm (Eq. 19-27, 34-36)."""

    def __init__(self, d: int, heads: int, ffn_ratio: float = 4.0, dropout: float = 0.1,
                 use_stgd: bool = True, recurrent: bool = True, stgd_sigma_range=(0.1, 20.0), edge_update: bool = True):
        super().__init__(d, heads, ffn_ratio, dropout, edge_update)
        self.h, self.dk = heads, d // heads
        self.recurrent = recurrent
        self.w_q = nn.Parameter(torch.zeros(heads, self.dk))
        self.b_q = nn.Parameter(torch.zeros(heads))
        self.stgd = STGDBlock(d, heads, ffn_ratio, dropout, stgd_sigma_range) if use_stgd else None
        if use_stgd:
            self.w_z = nn.Parameter(torch.zeros(heads, self.dk))
            self.b_z = nn.Parameter(torch.full((heads,), -2.0))
        nn.init.normal_(self.w_q, std=0.02)
        if use_stgd:
            nn.init.normal_(self.w_z, std=0.02)

    def forward(self, h, e, edge_index, pred=None, motion=None, frame_groups=None, **_):
        Q, K, V = self.attn.qkv(h)
        if pred is not None and frame_groups:
            Z = None
            eta_z = None
            if self.stgd is not None:
                Z = self.stgd(Q, V, motion, edge_index, pred).view_as(Q)
                eta_z = torch.sigmoid((Z * K * self.w_z).sum(-1) + self.b_z).unsqueeze(-1)   # Eq. 36
            eta_q = torch.sigmoid((Q * K * self.w_q).sum(-1) + self.b_q).unsqueeze(-1)       # Eq. 24 / 35
            Q = self._fuse(Q, pred, eta_q, Z, eta_z, frame_groups)
        dh, de = self.attn.attend(Q, K, V, e, edge_index)
        return self._update(h, e, dh, de)

    def _fuse(self, Q, pred, eta_q, Z, eta_z, frame_groups: List[torch.Tensor]) -> torch.Tensor:
        """Eq. 23 / 34. With ``recurrent=True`` the fused query of the predecessor is used, so the
        state is carried along the whole track (frames processed in temporal order)."""
        def mix(idx, prev_q):
            out = (1 - eta_q[idx]) * prev_q + eta_q[idx] * Q[idx]
            if Z is not None:
                out = out - eta_z[idx] * prev_q + eta_z[idx] * Z[idx]
            return out

        if not self.recurrent:
            idx = torch.cat(frame_groups)
            return Q.index_put((idx,), mix(idx, Q[pred[idx]]))
        Qh = Q.clone()
        for idx in frame_groups:
            Qh[idx] = mix(idx, Qh[pred[idx]])
        return Qh


# --------------------------------------------------------------------------- ablation encoders
class GATLayer(nn.Module):
    """GAT (Velickovic et al. 2018) layer; replaces GTrm in the "w/o GTrm" ablation."""

    def __init__(self, d: int, heads: int, ffn_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.w = nn.Linear(d, d, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dk) * 0.02)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dk) * 0.02)
        self.o = nn.Linear(d, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = FFN(d, ffn_ratio, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, e, edge_index, **_):
        n = h.shape[0]
        x = self.w(h).view(n, self.h, self.dk)
        src, dst = edge_index
        score = F.leaky_relu((x[src] * self.a_src).sum(-1) + (x[dst] * self.a_dst).sum(-1), 0.2)
        a = self.drop(scatter_softmax(score, dst, n))
        agg = scatter_sum(a.unsqueeze(-1) * x[src], dst, n).reshape(n, -1)
        h = self.norm1(h + self.drop(self.o(agg)))
        return self.norm2(h + self.drop(self.ffn(h))), e


class RGNNLayer(nn.Module):
    """Recurrent space-time GNN (Nicolicioiu et al. 2019) style layer for the "w/o R-GTrm" ablation:
    spatial message passing within frames, then a GRU update along temporal coreference links."""

    def __init__(self, d: int, heads: int = 8, ffn_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.gru = nn.GRUCell(d, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, e, edge_index, pred=None, frame_groups=None, **_):
        n = h.shape[0]
        src, dst = edge_index
        m = self.msg(torch.cat([h[src], e], -1))
        cnt = scatter_sum(torch.ones_like(dst, dtype=h.dtype), dst, n).clamp_min(1).unsqueeze(-1)
        h = self.norm(h + self.drop(scatter_sum(m, dst, n) / cnt))
        if pred is not None and frame_groups:
            hh = h.clone()
            for idx in frame_groups:
                hh[idx] = self.gru(hh[pred[idx]], h[idx])
            h = hh
        return h, e
