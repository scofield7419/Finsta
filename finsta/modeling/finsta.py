"""The Finsta module: TSG / DSG / HSG encoders + OSC / PTC alignment (paper Sec. IV, V-A)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

import torch
import torch.nn as nn

from ..data.graph_batch import GraphBatch, GraphTensors, merge_hsg
from .alignment import structural_contrast
from .encoders import EdgeEmbedding, NodeEmbedding, SGEncoder


@dataclass
class FinstaConfig:
    vocab_size: int = 30000
    feat_dim: int = 512
    d_model: int = 768
    heads: int = 8
    ffn_ratio: float = 4.0
    dropout: float = 0.1
    tsg_layers: int = 12
    dsg_layers: int = 12
    hsg_layers: int = 6
    tsg_encoder: str = "gtrm"          # gtrm | gat   (Table VIII ablation)
    dsg_encoder: str = "rgtrm"         # rgtrm | rgnn
    hsg_encoder: str = "rgtrm"         # rgtrm | rgnn
    use_stgd: bool = True              # STGD-GTrm on/off
    recurrent_query: bool = True       # carry the fused query along tracks
    stgd_sigma_range: tuple = (0.1, 20.0)
    tau_osc: float = 0.8
    tau_ptc: float = 0.8
    rho_osc: float = 0.7
    rho_ptc: float = 0.6
    fallback_argmax: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "FinstaConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "stgd_sigma_range" in known:
            known["stgd_sigma_range"] = tuple(known["stgd_sigma_range"])
        return cls(**known)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Injection:
    """Host-VLM first-layer features already projected to ``d_model`` (H^{l0} <- X + R^{l1})."""

    text: Optional[torch.Tensor] = None
    video: Optional[torch.Tensor] = None
    multimodal: Optional[torch.Tensor] = None


@dataclass
class FinstaOutput:
    h_tsg: torch.Tensor
    h_dsg: torch.Tensor
    h_hsg: Optional[torch.Tensor]
    tsg_cls: torch.Tensor          # [B, d]        H^T  ([CLS] of the TSG)
    dsg_cls: torch.Tensor          # [B, T, d]     H^D_t (frame [CLS] of the DSG)
    dsg_mask: torch.Tensor         # [B, T]
    hsg_cls: Optional[torch.Tensor]  # [B, T+1, d] H^C_t (frame 0 = TSG)
    hsg_mask: Optional[torch.Tensor]  # [B, T+1]
    hsg: Optional[GraphTensors]
    losses: Dict[str, torch.Tensor] = field(default_factory=dict)
    stats: Dict[str, float] = field(default_factory=dict)


def gather_cls(h: torch.Tensor, cls_index: torch.Tensor):
    mask = cls_index >= 0
    out = h[cls_index.clamp_min(0)] * mask.unsqueeze(-1).to(h.dtype)
    return out, mask


class Finsta(nn.Module):
    def __init__(self, cfg: FinstaConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.node_embed = NodeEmbedding(cfg.vocab_size, d, cfg.feat_dim, cfg.dropout)
        self.edge_embed = EdgeEmbedding(d)
        kw = dict(d=d, heads=cfg.heads, ffn_ratio=cfg.ffn_ratio, dropout=cfg.dropout,
                  recurrent=cfg.recurrent_query, stgd_sigma_range=tuple(cfg.stgd_sigma_range))
        self.tsg_encoder = SGEncoder(cfg.tsg_encoder, cfg.tsg_layers, use_stgd=False, **kw)
        self.dsg_encoder = SGEncoder(cfg.dsg_encoder, cfg.dsg_layers, use_stgd=cfg.use_stgd, **kw)
        self.hsg_encoder = SGEncoder(cfg.hsg_encoder, cfg.hsg_layers, use_stgd=cfg.use_stgd, last_edge_update=False, **kw)
        self.tau_osc, self.tau_ptc = cfg.tau_osc, cfg.tau_ptc

    def set_temperature(self, tau_osc: float, tau_ptc: float) -> None:
        self.tau_osc, self.tau_ptc = float(tau_osc), float(tau_ptc)

    def forward(self, batch: GraphBatch, inject: Optional[Injection] = None, compute_align: bool = True,
                compute_hsg: bool = True) -> FinstaOutput:
        """``compute_hsg=False`` skips the HSG encoder, e.g. for hosts without a cross-modal encoder
        whose HSG features would not be distilled anywhere (paper Sec. V-B remark)."""
        inject = inject or Injection()
        t, v = batch.tsg, batch.dsg
        x_t = self.node_embed(t)
        x_v = self.node_embed(v)
        if inject.text is not None:
            x_t = x_t + inject.text
        if inject.video is not None:
            x_v = x_v + inject.video
        h_t, e_t = self.tsg_encoder(x_t, self.edge_embed(t.edge_type), t)       # GTrm      (Sec. IV-A)
        h_v, e_v = self.dsg_encoder(x_v, self.edge_embed(v.edge_type), v)       # R-GTrm    (Sec. IV-B/C)
        hsg = h_c = hsg_cls = hsg_mask = None
        if compute_hsg:
            hsg = merge_hsg(t, v, batch.cross_pred)
            x_c = torch.cat([h_t, h_v], 0)                                      # Eq. 29
            if inject.multimodal is not None:
                x_c = x_c + inject.multimodal
            h_c, _ = self.hsg_encoder(x_c, torch.cat([e_t, e_v], 0), hsg)      # Eq. 28
            hsg_cls, hsg_mask = gather_cls(h_c, hsg.cls_index)

        tsg_cls, _ = gather_cls(h_t, t.cls_index[:, :1])
        dsg_cls, dsg_mask = gather_cls(h_v, v.cls_index)
        out = FinstaOutput(h_t, h_v, h_c, tsg_cls[:, 0], dsg_cls, dsg_mask, hsg_cls, hsg_mask, hsg)

        if compute_align and batch.align is not None:
            al = batch.align
            out.losses["osc"], s1 = structural_contrast(
                h_t, h_v, al.osc_anchor, al.osc_anchor_sample, al.osc_cand, al.osc_cand_sample, al.osc_cand_group,
                self.tau_osc, self.cfg.rho_osc, self.cfg.fallback_argmax)
            out.losses["ptc"], s2 = structural_contrast(
                h_t, h_v, al.ptc_anchor, al.ptc_anchor_sample, al.ptc_cand, al.ptc_cand_sample, al.ptc_cand_group,
                self.tau_ptc, self.cfg.rho_ptc, self.cfg.fallback_argmax)
            out.stats.update({f"osc/{k}": v for k, v in s1.items()})
            out.stats.update({f"ptc/{k}": v for k, v in s2.items()})
        return out
