"""High-order object-centred spatial contrast (OSC, Eq. 37-38) and predicate-centred temporal
contrast (PTC, Eq. 39-40).

Both losses share one formulation.  Anchors are n-order TSG regions centred on objects (OSC) or
dynamic predicates (PTC); candidates are n-order DSG regions centred on objects of frame ``t``
(OSC) or on predicates of frame ``t`` and tracked over the interval ``t:t+m`` (PTC).  Region
representations are mean-pooled node features (App. A).  For every anchor ``i`` and every
candidate group ``g`` of the paired video (a frame ``t`` for OSC, a pair ``(t, m)`` for PTC) that
contains a positive, we add

    -log( sum_{j* in pos(i, g)} exp(S_ij*/tau) / Z_ig ),
    Z_ig = sum_{j in g} exp(S_ij/tau) + sum_{j in other videos of the batch} exp(S_ij/tau),

where positives are candidates with S > rho (pseudo-alignment discovered without supervision).
If an anchor has no candidate above rho, its most similar candidate in the paired video is used
(``fallback_argmax``) so that every anchor receives a learning signal.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .graph_ops import region_pool


def structural_contrast(h_text: torch.Tensor, h_video: torch.Tensor, anchor_members, anchor_sample: torch.Tensor,
                        cand_members, cand_sample: torch.Tensor, cand_group: torch.Tensor, tau: float, rho: float,
                        fallback_argmax: bool = True) -> Tuple[torch.Tensor, Dict[str, float]]:
    na, nc = anchor_sample.numel(), cand_sample.numel()
    zero = h_text.sum() * 0 + h_video.sum() * 0
    if na == 0 or nc == 0:
        return zero, {"pos_rate": 0.0, "n_terms": 0}
    a = F.normalize(region_pool(h_text, anchor_members, na), dim=-1)
    c = F.normalize(region_pool(h_video, cand_members, nc), dim=-1)
    sim = a @ c.T                                                    # Eq. 37 / 39
    same = anchor_sample.unsqueeze(1) == cand_sample.unsqueeze(0)
    with torch.no_grad():
        pos = same & (sim > rho)
        if fallback_argmax:
            masked = sim.masked_fill(~same, float("-inf"))
            best = masked.argmax(1)
            need = (~pos.any(1)) & same.any(1)
            pos[need, best[need]] = True
    logits = sim / tau
    logits = logits - logits.max(1, keepdim=True).values.detach()
    ex = logits.exp()
    ng = int(cand_group.max().item()) + 1
    grp = torch.zeros(na, ng, device=ex.device, dtype=ex.dtype).index_add_(1, cand_group, ex * same)
    psum = torch.zeros(na, ng, device=ex.device, dtype=ex.dtype).index_add_(1, cand_group, ex * pos)
    other = (ex * (~same)).sum(1, keepdim=True)
    valid = psum > 0
    if not valid.any():
        return zero, {"pos_rate": 0.0, "n_terms": 0}
    terms = -(psum[valid].log() - (grp[valid] + other.expand_as(grp)[valid]).log())
    stats = {
        "pos_rate": float(pos.sum().item()) / max(1, int(same.sum().item())),
        "n_terms": int(valid.sum().item()),
        "sim_pos": float(sim[pos].mean().item()) if pos.any() else 0.0,
        "sim_neg": float(sim[same & ~pos].mean().item()) if (same & ~pos).any() else 0.0,
    }
    return terms.mean(), stats
