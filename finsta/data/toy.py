"""Synthetic moving-shapes video-text pairs with oracle scene graphs.

Used by the unit tests and the smoke-test configuration: it exercises the complete post-training
pipeline (keyframes on disk, TSG parsing, DSG with tracks and motion, HSG, host VLM) in minutes on
a laptop, without downloading any dataset or detector.
"""
from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np

from ..sg.structures import DynamicSceneGraph, SceneGraph
from ..sg.tracking import build_temporal_coreference

COLORS = {"red": (220, 40, 40), "blue": (40, 80, 220), "green": (40, 170, 60), "yellow": (230, 200, 40),
          "purple": (140, 60, 180), "orange": (240, 140, 30)}
SHAPES = {"ball": "circle", "box": "square", "kite": "triangle"}
DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
SPEEDS = {"slowly": 0.012, "quickly": 0.035}


def _draw(img, shape, color, box):
    import cv2

    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    if shape == "circle":
        cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), max(2, (x2 - x1) // 2), color, -1)
    elif shape == "square":
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    else:
        pts = np.array([[(x1 + x2) // 2, y1], [x1, y2], [x2, y2]], np.int32)
        cv2.fillPoly(img, [pts], color)


def make_toy_sample(rng: np.random.Generator, num_frames: int = 12, size: int = 160, feat_dim: int = 32,
                    proto: dict = None) -> Tuple[np.ndarray, np.ndarray, str, DynamicSceneGraph, np.ndarray]:
    n_obj = int(rng.integers(2, 4))
    names = rng.choice(list(SHAPES), n_obj, replace=False)
    cols = rng.choice(list(COLORS), n_obj, replace=False)
    s = 0.18
    pos = rng.uniform(0.15, 0.85 - s, size=(n_obj, 2))
    mover = 0
    dname = rng.choice(list(DIRECTIONS))
    speed_name = rng.choice(list(SPEEDS))
    vel = np.array(DIRECTIONS[dname], float) * SPEEDS[speed_name]
    frames, graphs, feats = [], [], []
    proto = proto if proto is not None else {}
    for t in range(num_frames):
        img = np.full((size, size, 3), 245, np.uint8)
        g = SceneGraph(timestamp=float(t) * 0.5)
        ids, boxes = [], []
        for k in range(n_obj):
            p = pos[k] + (vel * t if k == mover else 0)
            p = np.clip(p, 0.0, 1.0 - s)
            box = [float(p[0]), float(p[1]), float(p[0] + s), float(p[1] + s)]
            _draw(img, SHAPES[names[k]], COLORS[cols[k]], box)
            key = (names[k], cols[k])
            if key not in proto:
                proto[key] = rng.normal(size=feat_dim).astype(np.float32)
            nid = g.add_node("object", names[k], box=box, feature=len(feats))
            feats.append(proto[key] + 0.1 * rng.normal(size=feat_dim).astype(np.float32))
            aid = g.add_node("attribute", cols[k], box=box)
            g.add_edge(nid, aid, "attr")
            ids.append(nid)
            boxes.append(box)
        for a in range(n_obj):
            for b in range(n_obj):
                if a == b:
                    continue
                ca = np.array([(boxes[a][0] + boxes[a][2]) / 2, (boxes[a][1] + boxes[a][3]) / 2])
                cb = np.array([(boxes[b][0] + boxes[b][2]) / 2, (boxes[b][1] + boxes[b][3]) / 2])
                if np.linalg.norm(ca - cb) < 0.35:
                    lab = "above" if ca[1] < cb[1] - 0.1 else ("under" if ca[1] > cb[1] + 0.1 else "near")
                    rid = g.add_node("relation", lab, box=[min(boxes[a][0], boxes[b][0]), min(boxes[a][1], boxes[b][1]),
                                                           max(boxes[a][2], boxes[b][2]), max(boxes[a][3], boxes[b][3])])
                    g.add_edge(ids[a], rid, "subj")
                    g.add_edge(rid, ids[b], "obj")
        frames.append(img)
        graphs.append(g)
    other = 1 if n_obj > 1 else 0
    art = lambda w: "an" if w[0] in "aeiou" else "a"  # noqa: E731
    caption = (f"{art(cols[mover])} {cols[mover]} {names[mover]} {speed_name} moves {dname} "
               f"while {art(cols[other])} {cols[other]} {names[other]} stays still")
    dsg = DynamicSceneGraph(frames=graphs, temporal_edges=build_temporal_coreference(graphs, 0.3),
                            image_size=(size, size), feature_dim=feat_dim)
    ts = np.array([g.timestamp for g in graphs], np.float32)
    return np.stack(frames), ts, caption, dsg, np.stack(feats)


def write_toy_dataset(out_dir: str, n: int = 64, num_frames: int = 12, seed: int = 0, feat_dim: int = 32,
                      write_videos: bool = True, tsg_parser=None) -> List[dict]:
    """Write a toy post-training set in the same layout as ``SceneGraphPipeline``."""
    from ..sg.hsg import HSGBuilder
    from ..sg.pipeline import save_sample
    from ..sg.tsg_parser import TSGParser
    from ..utils.misc import write_jsonl
    from .video import write_video

    rng = np.random.default_rng(seed)
    parser = tsg_parser or TSGParser()
    hsg_builder = HSGBuilder(clip=None, gamma_c=0.5)
    proto: dict = {}
    rows = []
    os.makedirs(os.path.join(out_dir, "videos"), exist_ok=True)
    for i in range(n):
        frames, ts, cap, dsg, feats = make_toy_sample(rng, num_frames, feat_dim=feat_dim, proto=proto)
        sid = f"toy_{i:05d}"
        video = os.path.join(out_dir, "videos", f"{sid}.mp4")
        if write_videos:
            write_video(video, frames, fps=2.0)
        hsg = hsg_builder.build(parser.parse(cap), dsg)
        save_sample(out_dir, sid, hsg, feats, frames, ts, video=video, caption=cap)
        rows.append({"id": sid, "video": video, "caption": cap})
    write_jsonl(os.path.join(out_dir, "annotations.jsonl"), rows)
    return rows
