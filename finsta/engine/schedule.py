"""Linear coefficient schedules (paper Sec. VI-A: lambda^OSC, lambda^PTC 0.5 -> 0.15, lambda^TRS
0.2 -> 0.5, lambda^VLA = lambda^MLM = 0.3) and the warm-up + decay learning-rate schedule."""
from __future__ import annotations

import math
from typing import Dict, Sequence, Union

Number = Union[float, int]


def linear(start: Number, end: Number, progress: float) -> float:
    progress = min(max(progress, 0.0), 1.0)
    return float(start) + (float(end) - float(start)) * progress


class LossWeights:
    """``spec[name]`` is a constant or ``[start, end]`` interpolated linearly over training."""

    def __init__(self, spec: Dict[str, Union[Number, Sequence[Number]]]):
        self.spec = spec

    def __call__(self, progress: float) -> Dict[str, float]:
        out = {}
        for k, v in self.spec.items():
            out[k] = linear(v[0], v[1], progress) if isinstance(v, (list, tuple)) else float(v)
        return out


def warmup_decay(step: int, warmup: int, total: int, kind: str = "cosine", min_ratio: float = 0.0) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    p = min(max(p, 0.0), 1.0)
    if kind == "linear":
        return max(min_ratio, 1.0 - p)
    if kind == "constant":
        return 1.0
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))
