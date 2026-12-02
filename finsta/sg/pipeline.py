"""End-to-end scene-graph annotation of a (video, text) pair: keyframes -> DSG -> TSG -> HSG.

Output layout (one entry per sample)::

    <out_dir>/graphs/<id>.json        HSG (TSG + DSG + cross-modal edges) and metadata
    <out_dir>/features/<id>.npy       DSG node features f_i (float16, row = node.feature)
    <out_dir>/keyframes/<id>/NNN.jpg  keyframes (used as host-VLM frames during post-training)
"""
from __future__ import annotations

import json
import os
from typing import Optional, Sequence

import numpy as np
from PIL import Image

from ..data.video import read_frames
from .dsg_parser import DSGBackend
from .hsg import HSGBuilder
from .keyframes import extract_keyframes
from .structures import HolisticSceneGraph
from .tsg_parser import TSGParser


class SceneGraphPipeline:
    def __init__(self, tsg_parser: TSGParser, dsg_backend: DSGBackend, hsg_builder: HSGBuilder,
                 sample_fps: float = 2.0, min_keyframes: int = 10, max_keyframes: int = 50,
                 seconds_per_keyframe: float = 2.0, gamma_d: float = 0.6, propagate_coref: bool = True,
                 keyframe_max_side: int = 512, features_in_clip_space: bool = True):
        self.tsg_parser, self.dsg_backend, self.hsg_builder = tsg_parser, dsg_backend, hsg_builder
        self.sample_fps = sample_fps
        self.min_k, self.max_k, self.spk = min_keyframes, max_keyframes, seconds_per_keyframe
        self.gamma_d, self.propagate_coref = gamma_d, propagate_coref
        self.keyframe_max_side = keyframe_max_side
        self.features_in_clip_space = features_in_clip_space

    def keyframes(self, video: str, start: Optional[float] = None, end: Optional[float] = None):
        frames, ts = read_frames(video, sample_fps=self.sample_fps, start=start, end=end)
        idx = extract_keyframes(frames, ts, self.min_k, self.max_k, self.spk)
        return frames[idx], ts[idx]

    def annotate(self, frames: Sequence[np.ndarray], timestamps: Sequence[float], text: str):
        dsg, feats = self.dsg_backend.parse_video(frames, timestamps, self.gamma_d, self.propagate_coref)
        tsg = self.tsg_parser.parse(text)
        hsg = self.hsg_builder.build(tsg, dsg, frames=frames, features=feats,
                                     features_in_clip_space=self.features_in_clip_space)
        return hsg, feats

    def process(self, sample_id: str, video: str, text: str, out_dir: str,
                start: Optional[float] = None, end: Optional[float] = None) -> dict:
        frames, ts = self.keyframes(video, start, end)
        hsg, feats = self.annotate(frames, ts, text)
        return save_sample(out_dir, sample_id, hsg, feats, frames, ts, video=video, caption=text,
                           max_side=self.keyframe_max_side)


def save_sample(out_dir: str, sample_id: str, hsg: HolisticSceneGraph, feats: np.ndarray,
                frames: Sequence[np.ndarray], timestamps: Sequence[float], video: str = "", caption: str = "",
                max_side: int = 512) -> dict:
    for sub in ("graphs", "features", f"keyframes/{sample_id}"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    kf = []
    for k, fr in enumerate(frames):
        im = Image.fromarray(fr)
        if max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BICUBIC)
        rel = f"keyframes/{sample_id}/{k:03d}.jpg"
        im.save(os.path.join(out_dir, rel), quality=92)
        kf.append(rel)
    feat_rel = None
    if feats is not None and feats.size:
        feat_rel = f"features/{sample_id}.npy"
        np.save(os.path.join(out_dir, feat_rel), feats.astype(np.float16))
    rec = {
        "id": sample_id,
        "video": video,
        "caption": caption,
        "keyframes": kf,
        "keyframe_times": [float(t) for t in timestamps],
        "features": feat_rel,
        "hsg": hsg.to_dict(),
    }
    with open(os.path.join(out_dir, "graphs", f"{sample_id}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f)
    return rec
