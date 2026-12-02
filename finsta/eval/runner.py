"""Zero-shot evaluation of (Finsta-enhanced) host VLMs: video-text retrieval, action recognition and
multiple-choice video QA, i.e. the zero-shot protocol of the paper's Table VII.

Annotation files are JSONL:
    retrieval:       {"video": path, "caption": str [, "start": s, "end": s]}
    classification:  {"video": path, "label": str}          (+ a label list file)
    multiple choice: {"video": path, "options": [str, ...], "answer": int}
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

from ..data.video import read_frames
from ..utils.misc import read_jsonl
from .metrics import retrieval_metrics, topk_accuracy


def load_clip(path: str, num_frames: int, start=None, end=None) -> np.ndarray:
    frames, _ = read_frames(path, sample_fps=None, max_frames=num_frames, start=start, end=end)
    return frames


@torch.no_grad()
def embed_videos(host, rows: List[Dict], num_frames: int, batch_size: int = 16) -> torch.Tensor:
    out = []
    for i in tqdm(range(0, len(rows), batch_size), desc="videos"):
        chunk = rows[i:i + batch_size]
        frames = [load_clip(r["video"], num_frames, r.get("start"), r.get("end")) for r in chunk]
        out.append(host.encode_video(frames).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def embed_texts(host, texts: Sequence[str], batch_size: int = 256) -> torch.Tensor:
    return torch.cat([host.encode_text(list(texts[i:i + batch_size])).float().cpu()
                      for i in range(0, len(texts), batch_size)])


def eval_retrieval(host, ann: str, num_frames: int = 12, limit: Optional[int] = None) -> Dict[str, Dict[str, float]]:
    rows = read_jsonl(ann)[:limit]
    v = embed_videos(host, rows, num_frames)
    t = embed_texts(host, [r["caption"] for r in rows])
    sim = host.similarity(t, v)
    return {"t2v": retrieval_metrics(sim), "v2t": retrieval_metrics(sim.T)}


def eval_classification(host, ann: str, labels: List[str], template: str = "a video of a person {}.",
                        num_frames: int = 8, limit: Optional[int] = None) -> Dict[str, float]:
    rows = read_jsonl(ann)[:limit]
    v = embed_videos(host, rows, num_frames)
    t = embed_texts(host, [template.format(l.replace("_", " ")) for l in labels])
    logits = host.similarity(v, t)
    lab = [labels.index(r["label"]) for r in rows]
    return topk_accuracy(logits, lab)


def eval_multiple_choice(host, ann: str, num_frames: int = 8, limit: Optional[int] = None) -> Dict[str, float]:
    rows = read_jsonl(ann)[:limit]
    v = embed_videos(host, rows, num_frames)
    correct = 0
    for r, ve in zip(rows, v):
        t = embed_texts(host, r["options"])
        correct += int(host.similarity(t, ve.unsqueeze(0)).squeeze(1).argmax() == int(r["answer"]))
    return {"Acc": 100.0 * correct / max(1, len(rows))}
