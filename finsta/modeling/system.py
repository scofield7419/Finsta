"""Registering Finsta into a host VLM (paper Sec. V-B, Fig. 6) and the overall objective (Eq. 42).

* Importing: the host's first-layer text / video / multimodal representations are pooled onto the
  SG nodes they cover (text spans for TSG nodes, bounding boxes on the patch grid of the nearest
  host frame for DSG nodes) and added to Finsta's node embeddings: ``H^{l0} <- X + R^{l1}``.
* Distilling: the instance-level host outputs are pulled towards Finsta's [CLS] features of the
  TSG, DSG frames and HSG frames (``L_TRS``, Eq. 41); a linear map on the host side handles
  dimension mismatches.  With ``detach_teacher='tsg_dsg'`` (default) the TSG / DSG features act
  as fixed teachers (they are shaped by OSC / PTC), while the HSG term is two-way, which is what
  trains the HSG encoder (it has no alignment loss of its own).  ``'all'`` / ``'none'`` are
  also available.
* After post-training, ``host.save_pretrained`` exports the enhanced host alone; Finsta and the
  scene graphs are not needed for fine-tuning or inference.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.graph_batch import GraphBatch, GraphTensors
from ..hosts.base import HostOutputs, HostVLM
from .finsta import Finsta, FinstaOutput, Injection


def _apply(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run a Finsta-side projection on host features that may come in another dtype (e.g. bf16 LVLMs)."""
    return module(x.to(next(module.parameters()).dtype))


def _proj(din: Optional[int], d: int) -> Optional[nn.Module]:
    if not din:
        return None
    return nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d))


def map_boxes(box: torch.Tensor, hw: torch.Tensor, mode: str) -> torch.Tensor:
    """Map boxes normalised w.r.t. the raw frame into the host's input crop (CLIP-style
    shortest-side resize + centre crop when ``mode == 'center'``)."""
    if mode != "center":
        return box
    h, w = hw[:, 0].to(box.dtype), hw[:, 1].to(box.dtype)
    s = torch.minimum(h, w)
    ox, oy = (w - s) / (2 * w), (h - s) / (2 * h)
    sx, sy = w / s, h / s
    x = (box[:, [0, 2]] - ox.unsqueeze(1)) * sx.unsqueeze(1)
    y = (box[:, [1, 3]] - oy.unsqueeze(1)) * sy.unsqueeze(1)
    return torch.stack([x[:, 0], y[:, 0], x[:, 1], y[:, 1]], 1).clamp(0, 1)


def pool_text(tokens: torch.Tensor, offsets: torch.Tensor, g: GraphTensors) -> torch.Tensor:
    out = tokens.new_zeros(g.num_nodes, tokens.shape[-1])
    valid_tok = offsets[..., 1] > offsets[..., 0]
    for b in range(tokens.shape[0]):
        nodes = torch.nonzero(g.sample == b, as_tuple=True)[0]
        if nodes.numel() == 0:
            continue
        span = g.span[nodes]
        off = offsets[b]
        m = ((off[None, :, 0] < span[:, None, 1]) & (off[None, :, 1] > span[:, None, 0])
             & valid_tok[b][None] & (span[:, :1] >= 0))
        cls = g.ntype[nodes] == 0
        m = m | (cls[:, None] & valid_tok[b][None])
        w = m.to(tokens.dtype)
        out[nodes] = (w / w.sum(1, keepdim=True).clamp_min(1)) @ tokens[b, : off.shape[0]]
    return out


def pool_video(patches: torch.Tensor, grid: Tuple[int, int], g: GraphTensors, frame_map: torch.Tensor,
               frame_hw: Optional[torch.Tensor], crop_mode: str) -> torch.Tensor:
    b_, th, p, d = patches.shape
    gh, gw = grid
    out = patches.new_zeros(g.num_nodes, d)
    hf = frame_map[g.sample, g.frame.clamp(max=frame_map.shape[1] - 1)].clamp(max=th - 1)
    box = g.box
    if frame_hw is not None:
        box = map_boxes(box, frame_hw[g.sample], crop_mode)
    ys = (torch.arange(gh, device=box.device, dtype=box.dtype) + 0.5) / gh
    xs = (torch.arange(gw, device=box.device, dtype=box.dtype) + 0.5) / gw
    cy, cx = torch.meshgrid(ys, xs, indexing="ij")
    cy, cx = cy.reshape(-1), cx.reshape(-1)
    inside = ((cx[None] >= box[:, 0:1]) & (cx[None] <= box[:, 2:3]) & (cy[None] >= box[:, 1:2]) & (cy[None] <= box[:, 3:4]))
    centre = torch.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1)
    nearest = ((cx[None] - centre[:, :1]) ** 2 + (cy[None] - centre[:, 1:]) ** 2).argmin(1)
    inside[torch.arange(len(box), device=box.device), nearest] |= ~inside.any(1)
    inside &= g.has_box.unsqueeze(1)
    inside |= (g.ntype == 0).unsqueeze(1)                         # frame [CLS]: all patches
    key = g.sample * th + hf
    for k in torch.unique(key).tolist():
        idx = torch.nonzero(key == k, as_tuple=True)[0]
        w = inside[idx].to(patches.dtype)
        out[idx] = (w / w.sum(1, keepdim=True).clamp_min(1)) @ patches[k // th, k % th]
    return out


def nearest_frames(frame_time: torch.Tensor, host_times: torch.Tensor) -> torch.Tensor:
    return (frame_time.unsqueeze(-1) - host_times.unsqueeze(1)).abs().argmin(-1)


class FeatureInjector(nn.Module):
    def __init__(self, dims: Dict[str, Optional[int]], d_model: int):
        super().__init__()
        self.text = _proj(dims.get("text_l1"), d_model)
        self.video = _proj(dims.get("video_l1"), d_model)
        self.mm = _proj(dims.get("mm_l1"), d_model)

    def forward(self, batch: GraphBatch, ho: HostOutputs, hsg: Optional[GraphTensors], frame_map: torch.Tensor,
                frame_hw: Optional[torch.Tensor], crop_mode: str) -> Injection:
        inj = Injection()
        t, v = batch.tsg, batch.dsg
        if self.text is not None and ho.text_l1 is not None and ho.text_offsets is not None:
            inj.text = _apply(self.text, pool_text(ho.text_l1, ho.text_offsets, t))
        if self.video is not None and ho.video_l1 is not None:
            inj.video = _apply(self.video, pool_video(ho.video_l1, ho.video_grid, v, frame_map, frame_hw, crop_mode))
        if self.mm is not None and hsg is not None:
            if ho.mm_text_l1 is not None or ho.mm_video_l1 is not None:
                parts = []
                if ho.mm_text_l1 is not None and ho.mm_text_offsets is not None:
                    parts.append(pool_text(ho.mm_text_l1, ho.mm_text_offsets, t))
                else:
                    parts.append(ho.mm_video_l1.new_zeros(t.num_nodes, ho.mm_video_l1.shape[-1]))
                if ho.mm_video_l1 is not None:
                    parts.append(pool_video(ho.mm_video_l1, ho.mm_video_grid, v, frame_map, frame_hw, crop_mode))
                else:
                    parts.append(parts[0].new_zeros(v.num_nodes, parts[0].shape[-1]))
                inj.multimodal = _apply(self.mm, torch.cat(parts, 0))
            elif ho.mm_cls_l1 is not None:
                inj.multimodal = _apply(self.mm, ho.mm_cls_l1)[hsg.sample]
        return inj


class TransferHead(nn.Module):
    """L_TRS (Eq. 41) with host-side linear maps into Finsta's space."""

    def __init__(self, dims: Dict[str, Optional[int]], d_model: int, normalize: bool = True,
                 detach_teacher: str = "tsg_dsg"):
        super().__init__()
        self.p_t = nn.Linear(dims["text_cls"], d_model) if dims.get("text_cls") else None
        self.p_v = nn.Linear(dims["video_cls"], d_model) if dims.get("video_cls") else None
        self.p_c = nn.Linear(dims["mm_cls"], d_model) if dims.get("mm_cls") else None
        if detach_teacher is True:
            detach_teacher = "all"
        elif detach_teacher is False or detach_teacher is None:
            detach_teacher = "none"
        self.normalize = normalize
        self.detach = {"all": {"t", "d", "c"}, "tsg_dsg": {"t", "d"}, "none": set()}[detach_teacher]

    def _dist(self, r: torch.Tensor, h: torch.Tensor, which: str) -> torch.Tensor:
        h = h.detach() if which in self.detach else h
        if self.normalize:
            r, h = F.normalize(r.float(), dim=-1), F.normalize(h.float(), dim=-1)
        return ((r - h) ** 2).sum(-1)

    def forward(self, fo: FinstaOutput, ho: HostOutputs, frame_map: torch.Tensor,
                lambdas: Tuple[float, float, float]) -> Dict[str, torch.Tensor]:
        lt, ld, lc = lambdas
        out: Dict[str, torch.Tensor] = {}
        b = fo.tsg_cls.shape[0]
        ar = torch.arange(b, device=fo.tsg_cls.device)
        if self.p_t is not None and ho.text_cls is not None:
            out["trs_t"] = self._dist(_apply(self.p_t, ho.text_cls), fo.tsg_cls, "t").mean()
        if self.p_v is not None and ho.video_frame_cls is not None:
            th = ho.video_frame_cls.shape[1]
            r = _apply(self.p_v, ho.video_frame_cls[ar.unsqueeze(1), frame_map.clamp(max=th - 1)])
            m = fo.dsg_mask.float()
            out["trs_d"] = (self._dist(r, fo.dsg_cls, "d") * m).sum() / m.sum().clamp_min(1)
        if self.p_c is not None and fo.hsg_cls is not None and (ho.mm_frame_cls is not None or ho.mm_cls is not None):
            m = fo.hsg_mask.float()
            if ho.mm_frame_cls is not None:
                th = ho.mm_frame_cls.shape[1]
                fmap = torch.cat([frame_map[:, :1], frame_map], 1).clamp(max=th - 1)
                r = _apply(self.p_c, ho.mm_frame_cls[ar.unsqueeze(1), fmap])
                dist = self._dist(r, fo.hsg_cls, "c")
                if ho.mm_cls is not None:                       # frame 0 (= TSG) vs. the global output
                    dist = torch.cat([self._dist(_apply(self.p_c, ho.mm_cls), fo.hsg_cls[:, 0], "c").unsqueeze(1),
                                      dist[:, 1:]], 1)
                out["trs_c"] = (dist * m).sum() / m.sum().clamp_min(1)
            else:
                pooled = (fo.hsg_cls * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
                out["trs_c"] = self._dist(_apply(self.p_c, ho.mm_cls), pooled, "c").mean()
        terms = [(lt, "trs_t"), (ld, "trs_d"), (lc, "trs_c")]
        if any(k in out for _, k in terms):
            out["trs"] = sum(w * out[k] for w, k in terms if k in out)
        return out


@dataclass
class SystemConfig:
    inject: bool = True
    trs_lambdas: Tuple[float, float, float] = (0.3, 0.35, 0.35)   # (lambda^T, lambda^D, lambda^C)
    trs_normalize: bool = True
    detach_teacher: str = "tsg_dsg"           # all | tsg_dsg | none


class FinstaSystem(nn.Module):
    """Finsta + host VLM post-training system."""

    LOSS_KEYS = ("osc", "ptc", "trs", "vla", "mlm", "lm", "vtm")

    def __init__(self, finsta: Finsta, host: HostVLM, cfg: Optional[SystemConfig] = None):
        super().__init__()
        self.cfg = cfg or SystemConfig()
        self.finsta, self.host = finsta, host
        dims = host.feature_dims()
        d = finsta.cfg.d_model
        self.injector = FeatureInjector(dims, d)
        self.transfer = TransferHead(dims, d, self.cfg.trs_normalize, self.cfg.detach_teacher)

    def finsta_parameters(self):
        for m in (self.finsta, self.injector, self.transfer):
            yield from m.parameters()

    def forward(self, batch: Dict, stage: int = 2, weights: Optional[Dict[str, float]] = None
                ) -> Tuple[torch.Tensor, Dict[str, float], FinstaOutput]:
        weights = weights or {}
        graphs: GraphBatch = batch["graphs"]
        hin = batch["host_inputs"]
        ctx = torch.no_grad() if stage == 1 else contextlib.nullcontext()
        with ctx:
            ho = self.host(hin, need_l1=self.cfg.inject, compute_losses=stage >= 2)
        fmap = nearest_frames(graphs.dsg.frame_time, batch["host_times"])
        use_hsg = bool(self.host.has_cross)
        inj = None
        if self.cfg.inject:
            from ..data.graph_batch import merge_hsg

            hsg = merge_hsg(graphs.tsg, graphs.dsg, graphs.cross_pred) if use_hsg else None
            inj = self.injector(graphs, ho, hsg, fmap, hin.get("frame_hw"), self.host.crop_mode)
        fo = self.finsta(graphs, inj, compute_hsg=use_hsg)
        losses = dict(fo.losses)
        if stage >= 2:
            losses.update(self.transfer(fo, ho, fmap, tuple(self.cfg.trs_lambdas)))
            losses.update(ho.losses)
        total = sum(weights.get(k, 0.0) * losses[k] for k in self.LOSS_KEYS if k in losses)
        if not torch.is_tensor(total):
            total = fo.tsg_cls.sum() * 0
        logs = {k: float(v.detach()) for k, v in losses.items()}
        logs.update(fo.stats)
        logs["loss"] = float(total.detach())
        return total, logs, fo
