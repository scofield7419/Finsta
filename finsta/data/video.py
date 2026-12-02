"""Minimal video I/O (OpenCV first, PyAV as fallback, or a directory of frame images)."""
from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def video_meta(path: str) -> Tuple[float, int, float]:
    """Return ``(fps, num_frames, duration_sec)``."""
    if os.path.isdir(path):
        n = len(_frame_files(path))
        return 1.0, n, float(n)
    import cv2

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n <= 0:
        frames, ts = _read_all_pyav(path)
        return (len(frames) / ts[-1] if len(ts) > 1 and ts[-1] > 0 else 25.0), len(frames), (ts[-1] if ts else 0.0)
    return fps, n, n / fps


def read_frames(path: str, sample_fps: Optional[float] = 2.0, max_frames: Optional[int] = None,
                start: Optional[float] = None, end: Optional[float] = None
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Decode RGB frames at ``sample_fps`` (all frames if None).

    Returns ``(frames [T, H, W, 3] uint8, timestamps [T] in seconds)``.
    """
    if os.path.isdir(path):
        files = _frame_files(path)
        ts = np.arange(len(files), dtype=np.float32)
        idx = _subsample(ts, 1.0, sample_fps, max_frames, start, end)
        frames = np.stack([np.asarray(Image.open(files[i]).convert("RGB")) for i in idx])
        return frames, ts[idx]
    try:
        return _read_cv2(path, sample_fps, max_frames, start, end)
    except Exception:
        frames, ts = _read_all_pyav(path)
        ts = np.asarray(ts, dtype=np.float32)
        fps = 1.0 / max(np.median(np.diff(ts)), 1e-3) if len(ts) > 1 else 25.0
        idx = _subsample(ts, fps, sample_fps, max_frames, start, end)
        return np.stack([frames[i] for i in idx]), ts[idx]


def read_frames_at(path: str, timestamps: Sequence[float]) -> np.ndarray:
    """Decode the frames closest to the given timestamps (seconds)."""
    if os.path.isdir(path):
        files = _frame_files(path)
        return np.stack([np.asarray(Image.open(files[min(int(round(t)), len(files) - 1)]).convert("RGB"))
                         for t in timestamps])
    import cv2

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for t in timestamps:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n - 1, int(round(t * fps)))))
        ok, fr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(out) != len(timestamps):
        frames, ts = read_frames(path, sample_fps=None)
        idx = [int(np.argmin(np.abs(ts - t))) for t in timestamps]
        return frames[idx]
    return np.stack(out)


def _frame_files(d: str) -> List[str]:
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMG_EXTS))


def _subsample(ts: np.ndarray, fps: float, sample_fps, max_frames, start, end) -> np.ndarray:
    idx = np.arange(len(ts))
    if start is not None:
        idx = idx[ts[idx] >= start]
    if end is not None:
        idx = idx[ts[idx] <= end]
    if sample_fps is not None and sample_fps < fps and len(idx) > 1:
        step = fps / sample_fps
        idx = idx[np.unique(np.round(np.arange(0, len(idx), step)).astype(int).clip(0, len(idx) - 1))]
    if max_frames is not None and len(idx) > max_frames:
        idx = idx[np.linspace(0, len(idx) - 1, max_frames).round().astype(int)]
    return idx


def _read_cv2(path, sample_fps, max_frames, start, end):
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ts_all = np.arange(n, dtype=np.float32) / fps
    keep = set(_subsample(ts_all, fps, sample_fps, max_frames, start, end).tolist())
    frames, ts = [], []
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i in keep:
            ok, fr = cap.retrieve()
            if ok:
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                ts.append(i / fps)
        i += 1
    cap.release()
    if not frames:
        raise IOError(f"no frames decoded from {path}")
    return np.stack(frames), np.asarray(ts, dtype=np.float32)


def _read_all_pyav(path):
    import av

    frames, ts = [], []
    with av.open(path) as container:
        stream = container.streams.video[0]
        for fr in container.decode(stream):
            frames.append(fr.to_ndarray(format="rgb24"))
            ts.append(float(fr.pts * stream.time_base) if fr.pts is not None else len(ts) / 25.0)
    return frames, ts


def write_video(path: str, frames: np.ndarray, fps: float = 8.0) -> None:
    import cv2

    h, w = frames.shape[1:3]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()
