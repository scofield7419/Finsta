"""Clustering-based keyframe extraction (paper Sec. III-A, following Song et al. 2016).

Frames are sampled densely, described by a colour histogram (optionally concatenated with any
external embedding), and clustered with k-means; for each cluster the frame closest to the
centroid (ties broken by sharpness) is kept.  The number of keyframes is adapted to the video
length and clipped to ``[min_k, max_k]`` (10-50 in the paper).  Raw timestamps of the kept
frames are returned because Finsta embeds them (``tau`` in Eq. 3).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def hsv_histogram(frame: np.ndarray, bins=(8, 4, 4)) -> np.ndarray:
    import cv2

    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256]).flatten()
    return hist / max(hist.sum(), 1e-6)


def sharpness(frame: np.ndarray) -> float:
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def kmeans(x: np.ndarray, k: int, iters: int = 50, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """k-means++ initialisation + Lloyd iterations. Returns ``(assign [N], centroids [k, D])``."""
    rng = np.random.default_rng(seed)
    n = len(x)
    centers = [x[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((x[:, None] - np.stack(centers)[None]) ** 2).sum(-1), axis=1)
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        centers.append(x[rng.choice(n, p=p)])
    c = np.stack(centers)
    assign = np.zeros(n, dtype=int)
    for _ in range(iters):
        d = ((x[:, None] - c[None]) ** 2).sum(-1)
        new = d.argmin(1)
        if (new == assign).all() and _ > 0:
            break
        assign = new
        for j in range(k):
            if (assign == j).any():
                c[j] = x[assign == j].mean(0)
    return assign, c


def num_keyframes(duration: float, min_k: int = 10, max_k: int = 50, seconds_per_keyframe: float = 2.0) -> int:
    return int(np.clip(round(duration / max(seconds_per_keyframe, 1e-6)), min_k, max_k))


def extract_keyframes(frames: np.ndarray, timestamps: np.ndarray, min_k: int = 10, max_k: int = 50,
                      seconds_per_keyframe: float = 2.0, extra_features: Optional[np.ndarray] = None,
                      temporal_weight: float = 0.5, seed: int = 0) -> np.ndarray:
    """Select keyframes; returns sorted indices into ``frames``.

    ``temporal_weight`` adds the (normalised) timestamp to the descriptor so that visually
    similar but temporally distant events are kept apart.
    """
    n = len(frames)
    duration = float(timestamps[-1] - timestamps[0]) if n > 1 else 0.0
    k = min(n, num_keyframes(duration, min_k, max_k, seconds_per_keyframe))
    if k >= n:
        return np.arange(n)
    feats = np.stack([hsv_histogram(f) for f in frames])
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-6)
    if extra_features is not None:
        ef = extra_features / (np.linalg.norm(extra_features, axis=1, keepdims=True) + 1e-6)
        feats = np.concatenate([feats, ef], axis=1)
    if temporal_weight > 0 and duration > 0:
        tn = (timestamps - timestamps[0]) / duration
        feats = np.concatenate([feats, temporal_weight * tn[:, None]], axis=1)
    assign, centers = kmeans(feats.astype(np.float64), k, seed=seed)
    sharp = np.array([sharpness(f) for f in frames])
    sharp = (sharp - sharp.mean()) / (sharp.std() + 1e-6)
    keep = []
    for j in range(k):
        members = np.where(assign == j)[0]
        if len(members) == 0:
            continue
        d = ((feats[members] - centers[j]) ** 2).sum(-1)
        d = (d - d.min()) / (d.max() - d.min() + 1e-9)
        keep.append(members[np.argmin(d - 0.1 * sharp[members])])
    return np.array(sorted(set(keep)))
