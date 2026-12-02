"""Post-training dataset: pre-computed scene graphs + keyframes (see ``finsta.sg.pipeline``)."""
from __future__ import annotations

import glob
import json
import os
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..hosts.base import sample_frame_indices
from ..sg.structures import HolisticSceneGraph, SceneGraph
from ..sg.vocab import LabelVocab
from .graph_batch import AlignConfig, build_sample, collate_samples


class PostTrainDataset(Dataset):
    """Each item: scene graphs (tensorisable), ``num_host_frames`` keyframes for the host, caption.

    Ablation switches mirror Table VIII / App. D of the paper: ``use_temporal_coref`` (DSG temporal
    coreference edges), ``use_cross_coref`` (HSG cross-modal edges), ``align_cfg.drop_adverbs``
    (TSG adverbial-modifier nodes) and ``node_drop_rate`` (incomplete SG annotations, Table XII).
    """

    def __init__(self, root: str, vocab: LabelVocab, ids: Optional[Sequence[str]] = None,
                 align_cfg: Optional[AlignConfig] = None, num_host_frames: int = 8, load_frames: bool = True,
                 use_temporal_coref: bool = True, use_cross_coref: bool = True, node_drop_rate: float = 0.0,
                 max_dsg_frames: Optional[int] = None, seed: int = 0):
        self.root = root
        files = sorted(glob.glob(os.path.join(root, "graphs", "*.json")))
        if ids is not None:
            keep = set(ids)
            files = [f for f in files if os.path.splitext(os.path.basename(f))[0] in keep]
        if not files:
            raise FileNotFoundError(f"no scene graphs under {root}/graphs")
        self.files = files
        self.vocab = vocab
        self.align_cfg = align_cfg or AlignConfig()
        self.num_host_frames, self.load_frames = num_host_frames, load_frames
        self.use_temporal_coref, self.use_cross_coref = use_temporal_coref, use_cross_coref
        self.node_drop_rate, self.max_dsg_frames = node_drop_rate, max_dsg_frames
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.files)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, i: int) -> Dict:
        with open(self.files[i], "r", encoding="utf-8") as f:
            rec = json.load(f)
        hsg = HolisticSceneGraph.from_dict(rec["hsg"])
        times = np.asarray(rec["keyframe_times"], dtype=np.float32)
        if self.max_dsg_frames and hsg.dsg.num_frames > self.max_dsg_frames:
            keep = sample_frame_indices(hsg.dsg.num_frames, self.max_dsg_frames)
            hsg = subsample_frames(hsg, keep)
        if self.node_drop_rate > 0:
            rng = np.random.default_rng(self.seed * 1000003 + self.epoch * 7919 + i)
            hsg = drop_nodes(hsg, self.node_drop_rate, rng)
        feats = np.load(os.path.join(self.root, rec["features"])).astype(np.float32) if rec.get("features") else None
        sample = build_sample(hsg, self.vocab, feats, self.align_cfg, self.use_temporal_coref, self.use_cross_coref)
        item = {"id": rec["id"], "caption": rec["caption"], "graphs": sample}
        sel = sample_frame_indices(len(rec["keyframes"]), self.num_host_frames)
        item["host_times"] = times[sel]
        if self.load_frames:
            item["frames"] = np.stack([np.asarray(Image.open(os.path.join(self.root, rec["keyframes"][k])).convert("RGB"))
                                       for k in sel])
        return item


class Collator:
    def __init__(self, feat_dim: int, host_preprocess: Optional[Callable] = None):
        self.feat_dim, self.host_preprocess = feat_dim, host_preprocess

    def __call__(self, items: List[Dict]) -> Dict:
        out = {
            "ids": [it["id"] for it in items],
            "captions": [it["caption"] for it in items],
            "graphs": collate_samples([it["graphs"] for it in items], self.feat_dim),
            "host_times": torch.from_numpy(_pad_times([it["host_times"] for it in items])),
        }
        if self.host_preprocess is not None and "frames" in items[0]:
            out["host_inputs"] = self.host_preprocess([it["frames"] for it in items], out["captions"])
        return out


def _pad_times(ts: List[np.ndarray]) -> np.ndarray:
    k = max(len(t) for t in ts)
    out = np.full((len(ts), k), 1e9, dtype=np.float32)
    for b, t in enumerate(ts):
        out[b, : len(t)] = t
    return out


def move_batch(batch: Dict, device) -> Dict:
    out = dict(batch)
    out["graphs"] = batch["graphs"].to(device)
    out["host_times"] = batch["host_times"].to(device)
    if "host_inputs" in batch:
        out["host_inputs"] = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch["host_inputs"].items()}
    return out


# --------------------------------------------------------------------------- graph surgery
def _subgraph(g: SceneGraph, keep: set):
    new = SceneGraph(timestamp=g.timestamp)
    remap = {}
    for n in g.nodes:
        if n.id in keep:
            remap[n.id] = len(new.nodes)
            d = dict(n.__dict__)
            d["id"] = remap[n.id]
            new.nodes.append(type(n)(**d))
    for e in g.edges:
        if e.src in remap and e.dst in remap:
            new.add_edge(remap[e.src], remap[e.dst], e.type)
    return new, remap


def drop_nodes(hsg: HolisticSceneGraph, rate: float, rng: np.random.Generator) -> HolisticSceneGraph:
    """Randomly discard nodes of the TSG and DSG (simulates incomplete annotations, App. D-D1)."""
    from ..sg.structures import DynamicSceneGraph, TextualSceneGraph

    tg = hsg.tsg.graph
    tkeep = {n.id for n in tg.nodes if rng.random() >= rate}
    new_t, tmap = _subgraph(tg, tkeep)
    frames, fmaps = [], []
    for g in hsg.dsg.frames:
        nk = {n.id for n in g.nodes if rng.random() >= rate}
        ng, m = _subgraph(g, nk)
        frames.append(ng)
        fmaps.append(m)
    tedges = [(t1, fmaps[t1][i], t2, fmaps[t2][j]) for t1, i, t2, j in hsg.dsg.temporal_edges
              if i in fmaps[t1] and j in fmaps[t2]]
    cross = [(tmap[a], t, fmaps[t][j], s) for a, t, j, s in hsg.cross_edges if a in tmap and j in fmaps[t]]
    dsg = DynamicSceneGraph(frames, tedges, hsg.dsg.image_size, hsg.dsg.feature_dim)
    return HolisticSceneGraph(TextualSceneGraph(hsg.tsg.text, new_t), dsg, cross)


def subsample_frames(hsg: HolisticSceneGraph, keep: Sequence[int]) -> HolisticSceneGraph:
    """Keep a subset of DSG frames; tracks are re-linked between the kept consecutive frames."""
    from ..sg.structures import DynamicSceneGraph
    from ..sg.tracking import tracks

    keep = list(dict.fromkeys(int(k) for k in keep))
    pos = {t: i for i, t in enumerate(keep)}
    tedges = []
    for tr in tracks(hsg.dsg.num_frames, hsg.dsg.temporal_edges):
        kept = [(pos[t], n) for t, n in tr if t in pos]
        for (a, i), (b, j) in zip(kept, kept[1:]):
            if b == a + 1:
                tedges.append((a, i, b, j))
    frames = [hsg.dsg.frames[t] for t in keep]
    pred = {(t2, j) for _, _, t2, j in tedges}
    cross = []
    first = {}
    for tr in tracks(hsg.dsg.num_frames, hsg.dsg.temporal_edges):
        kept = [(pos[t], n) for t, n in tr if t in pos]
        if kept:
            first[tr[0]] = kept[0]
    for a, t, j, s in hsg.cross_edges:
        if (t, j) in first:
            if first[(t, j)] not in pred:
                cross.append((a, first[(t, j)][0], first[(t, j)][1], s))
        elif t in pos:
            cross.append((a, pos[t], j, s))
    return HolisticSceneGraph(hsg.tsg, DynamicSceneGraph(frames, tedges, hsg.dsg.image_size, hsg.dsg.feature_dim), cross)
