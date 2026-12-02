"""Evaluation metrics (retrieval R@K / MdR / MnR, top-k accuracy)."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch


def retrieval_metrics(sim: torch.Tensor, gt: Sequence[int] = None, ks=(1, 5, 10)) -> Dict[str, float]:
    """``sim[i, j]``: score of query i vs. item j; ``gt[i]`` = index of the correct item (default i)."""
    sim = sim.float().cpu()
    gt = torch.arange(sim.shape[0]) if gt is None else torch.as_tensor(gt)
    target = sim[torch.arange(sim.shape[0]), gt].unsqueeze(1)
    ranks = (sim > target).sum(1).numpy() + 1
    out = {f"R@{k}": float((ranks <= k).mean() * 100) for k in ks}
    out["MdR"] = float(np.median(ranks))
    out["MnR"] = float(ranks.mean())
    return out


def topk_accuracy(logits: torch.Tensor, labels: Sequence[int], ks=(1, 5)) -> Dict[str, float]:
    labels = torch.as_tensor(labels)
    top = logits.topk(max(ks), dim=1).indices.cpu()
    return {f"Top-{k}": float((top[:, :k] == labels.unsqueeze(1)).any(1).float().mean() * 100) for k in ks}
