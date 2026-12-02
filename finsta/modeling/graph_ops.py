"""Pure-PyTorch sparse graph primitives (no torch-scatter / PyG dependency)."""
from __future__ import annotations

import torch


def scatter_softmax(score: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Softmax of ``score [E, H]`` over edges sharing the same ``index [E]`` (destination node)."""
    h = score.shape[1]
    idx = index.unsqueeze(-1).expand(-1, h)
    smax = torch.full((num_nodes, h), float("-inf"), device=score.device, dtype=score.dtype)
    smax = smax.scatter_reduce(0, idx, score, reduce="amax", include_self=True)
    ex = (score - smax.gather(0, idx)).exp()
    denom = torch.zeros((num_nodes, h), device=score.device, dtype=score.dtype).index_add_(0, index, ex)
    return ex / denom.gather(0, idx).clamp_min(1e-12)


def scatter_mean(src: torch.Tensor, index: torch.Tensor, num: int) -> torch.Tensor:
    out = torch.zeros((num, *src.shape[1:]), device=src.device, dtype=src.dtype).index_add_(0, index, src)
    cnt = torch.zeros(num, device=src.device, dtype=src.dtype).index_add_(0, index, torch.ones_like(index, dtype=src.dtype))
    return out / cnt.clamp_min(1).view(-1, *([1] * (src.dim() - 1)))


def scatter_sum(src: torch.Tensor, index: torch.Tensor, num: int) -> torch.Tensor:
    return torch.zeros((num, *src.shape[1:]), device=src.device, dtype=src.dtype).index_add_(0, index, src)


def region_pool(h: torch.Tensor, members, num_regions: int) -> torch.Tensor:
    """Mean-pool node features ``h`` over regions given as ``(region_id, node_id)`` pairs."""
    rid, nid = members
    if num_regions == 0:
        return h.new_zeros(0, h.shape[-1])
    return scatter_mean(h[nid], rid, num_regions)
