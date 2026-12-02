"""Dynamic scene-graph (DSG) construction (paper Sec. III-A).

Per-keyframe visual scene graphs are produced by a *backend*; frames are then linked by temporal
coreference edges (``finsta.sg.tracking``).  Three backends are provided:

``OpenVocabDSGParser`` (default, runs anywhere)
    An open-vocabulary detector (OWL-ViT / OWLv2) over the VG-150 object vocabulary, CLIP-based
    attribute classification on object crops, and a relation classifier that combines
    geometric/semantic proposal rules (a frequency-style prior, in the spirit of MOTIFS) with CLIP
    re-ranking on the union crop over the VG-50 predicates.  Object (and relation) neural
    representations ``f_i`` are CLIP crop embeddings.

``SGBenchmarkDSGParser`` (paper setting)
    Imports per-keyframe predictions of FasterRCNN + MOTIFS produced by
    Scene-Graph-Benchmark.pytorch (``custom_prediction.json`` / ``custom_data_info.json``).

``OracleDSGParser``
    Wraps ground-truth per-frame graphs (synthetic data, Action Genome annotations, ...).
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .structures import DynamicSceneGraph, SceneGraph, box_iou, union_box
from .tracking import build_temporal_coreference
from .vg_vocab import (BODY_PARTS, CLOTHING, EDIBLE, HOLDABLE, PERSON_LIKE, RIDEABLE, SITTABLE,
                       VG50_PREDICATES, VG150_OBJECTS, VG_ATTRIBUTES)


class DSGBackend:
    """Interface: parse a list of RGB keyframes into per-frame scene graphs + node features."""

    feature_dim: int = 0

    def parse_frames(self, frames: Sequence[np.ndarray]) -> Tuple[List[SceneGraph], np.ndarray]:
        raise NotImplementedError

    def parse_video(self, frames: Sequence[np.ndarray], timestamps: Sequence[float], gamma_d: float = 0.6,
                    propagate_coref: bool = True) -> Tuple[DynamicSceneGraph, np.ndarray]:
        graphs, feats = self.parse_frames(frames)
        for g, ts in zip(graphs, timestamps):
            g.timestamp = float(ts)
        dsg = DynamicSceneGraph(
            frames=graphs,
            temporal_edges=build_temporal_coreference(graphs, gamma_d, propagate_coref),
            image_size=(int(frames[0].shape[0]), int(frames[0].shape[1])) if len(frames) else None,
            feature_dim=int(feats.shape[1]) if feats.ndim == 2 else 0,
        )
        return dsg, feats


# --------------------------------------------------------------------------- open vocabulary
class OpenVocabDSGParser(DSGBackend):
    def __init__(self, detector: str = "google/owlvit-base-patch32",
                 clip: "str | object" = "openai/clip-vit-base-patch32", device: Optional[str] = None,
                 object_vocab: Sequence[str] = VG150_OBJECTS, predicate_vocab: Sequence[str] = VG50_PREDICATES,
                 attribute_vocab: Sequence[str] = VG_ATTRIBUTES, det_threshold: float = 0.1,
                 nms_iou: float = 0.5, cross_class_iou: float = 0.8, max_objects: int = 10,
                 max_relations: int = 12, max_attributes: int = 1, attr_min_prob: float = 0.2,
                 batch_size: int = 8):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        from ..utils.misc import auto_device
        from .clip_scorer import ClipScorer

        self.device = torch.device(device) if device else auto_device()
        self.processor = AutoProcessor.from_pretrained(detector)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(detector).to(self.device).eval()
        self.is_owlv2 = "owlv2" in self.detector.config.model_type
        self.clip = clip if hasattr(clip, "text_embed") else ClipScorer(clip, device=str(self.device))
        self.objects = list(object_vocab)
        self.predicates = list(predicate_vocab)
        self.attributes = list(attribute_vocab)
        self.det_threshold, self.nms_iou, self.cross_class_iou = det_threshold, nms_iou, cross_class_iou
        self.max_objects, self.max_relations = max_objects, max_relations
        self.max_attributes, self.attr_min_prob = max_attributes, attr_min_prob
        self.batch_size = batch_size
        self.feature_dim = self.clip.dim
        self._query = [f"a photo of a {o}" for o in self.objects]

    @torch.no_grad()
    def detect(self, frames: Sequence[np.ndarray]) -> List[List[Tuple[str, List[float], float]]]:
        from torchvision.ops import batched_nms, nms

        out = []
        for i in range(0, len(frames), self.batch_size):
            chunk = list(frames[i:i + self.batch_size])
            inputs = self.processor(text=[self._query] * len(chunk), images=chunk, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            res = self.detector(**inputs)
            logits = res.logits.sigmoid().float().cpu()
            boxes = res.pred_boxes.float().cpu()
            for b, fr in enumerate(chunk):
                h, w = fr.shape[:2]
                score, label = logits[b].max(-1)
                keep = score > self.det_threshold
                bx = _cxcywh_to_xyxy(boxes[b][keep])
                if self.is_owlv2:  # OWLv2 pads to a square canvas
                    s = max(h, w)
                    bx = bx * torch.tensor([s / w, s / h, s / w, s / h])
                bx = bx.clamp(0, 1)
                sc, lb = score[keep], label[keep]
                k = batched_nms(bx, sc, lb, self.nms_iou)
                bx, sc, lb = bx[k], sc[k], lb[k]
                k = nms(bx, sc, self.cross_class_iou)[: self.max_objects]
                out.append([(self.objects[int(lb[j])], bx[j].tolist(), float(sc[j])) for j in k])
        return out

    @torch.no_grad()
    def parse_frames(self, frames: Sequence[np.ndarray]) -> Tuple[List[SceneGraph], np.ndarray]:
        dets = self.detect(frames)
        graphs, feats = [], []
        for fr, det in zip(frames, dets):
            g = SceneGraph()
            obj_ids, obj_boxes, obj_labels = [], [], []
            obj_emb = self.clip.crop_embed(fr, [d[1] for d in det])
            for (lab, box, sc), emb in zip(det, obj_emb):
                nid = g.add_node("object", lab, box=box, score=sc, feature=len(feats))
                feats.append(emb.numpy())
                obj_ids.append(nid)
                obj_boxes.append(box)
                obj_labels.append(lab)
            self._attributes(g, obj_ids, obj_labels, obj_emb)
            self._relations(g, fr, obj_ids, obj_labels, obj_boxes, feats)
            graphs.append(g)
        arr = np.stack(feats).astype(np.float32) if feats else np.zeros((0, self.feature_dim), np.float32)
        return graphs, arr

    def _attributes(self, g: SceneGraph, obj_ids, labels, emb) -> None:
        if not obj_ids or self.max_attributes <= 0:
            return
        for nid, lab, e in zip(obj_ids, labels, emb):
            txt = self.clip.text_embed([f"a photo of a {a} {lab}" for a in self.attributes])
            prob = (self.clip.logit_scale * txt @ e).softmax(-1)
            top = prob.topk(self.max_attributes)
            for p, j in zip(top.values.tolist(), top.indices.tolist()):
                if p >= self.attr_min_prob:
                    aid = g.add_node("attribute", self.attributes[j], box=g.nodes[nid].box, score=p)
                    g.add_edge(nid, aid, "attr")

    def _relations(self, g: SceneGraph, frame, obj_ids, labels, boxes, feats: list) -> None:
        pairs = []
        for a in range(len(obj_ids)):
            for b in range(len(obj_ids)):
                if a == b:
                    continue
                cands, prior = propose_predicates(labels[a], boxes[a], labels[b], boxes[b])
                if cands:
                    pairs.append((prior, a, b, cands))
        pairs.sort(key=lambda x: -x[0])
        pairs = pairs[: self.max_relations]
        if not pairs:
            return
        ubox = [union_box(boxes[a], boxes[b]) for _, a, b, _ in pairs]
        uemb = self.clip.crop_embed(frame, ubox, pad=0.0)
        for (prior, a, b, cands), box, e in zip(pairs, ubox, uemb):
            txt = self.clip.text_embed([f"a photo of a {labels[a]} {p} a {labels[b]}" for p in cands])
            prob = (self.clip.logit_scale * txt @ e).softmax(-1)
            j = int(prob.argmax())
            rid = g.add_node("relation", cands[j], box=box, score=float(prob[j]) * prior, feature=len(feats))
            feats.append(e.numpy())
            g.add_edge(obj_ids[a], rid, "subj")
            g.add_edge(rid, obj_ids[b], "obj")


def _cxcywh_to_xyxy(b: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def propose_predicates(s_lab: str, s: Sequence[float], o_lab: str, o: Sequence[float]) -> Tuple[List[str], float]:
    """Rule-based predicate proposals with a proximity prior (frequency-bias style, as in MOTIFS)."""
    ix = max(0.0, min(s[2], o[2]) - max(s[0], o[0]))
    iy = max(0.0, min(s[3], o[3]) - max(s[1], o[1]))
    inter = ix * iy
    area_o = max(1e-6, (o[2] - o[0]) * (o[3] - o[1]))
    o_in_s = inter / area_o
    gap = max(0.0, max(s[0], o[0]) - min(s[2], o[2])) + max(0.0, max(s[1], o[1]) - min(s[3], o[3]))
    if gap > 0.15:
        return [], 0.0
    prior = 1.0 / (1.0 + 5 * gap) + 0.5 * box_iou(s, o)
    person = s_lab in PERSON_LIKE
    scy, ocy = (s[1] + s[3]) / 2, (o[1] + o[3]) / 2
    hover = ix > 0
    c: List[str] = []
    if o_lab in BODY_PARTS and o_in_s > 0.6:
        c += ["has"]
    if person and o_lab in CLOTHING and o_in_s > 0.5:
        c += ["wearing", "has"]
    if person and o_lab in RIDEABLE and hover:
        c += ["riding", "sitting on", "standing on", "on", "near"]
    if person and o_lab in HOLDABLE and inter > 0:
        c += ["holding", "carrying", "using", "looking at"] + (["eating"] if o_lab in EDIBLE else [])
    if person and o_lab in SITTABLE and hover:
        c += ["sitting on", "standing on", "near", "in front of"]
    if person and (o_lab in PERSON_LIKE or o_lab in {"dog", "cat", "horse", "animal"}):
        c += ["looking at", "watching", "near", "with", "behind"]
    if not c and not person and o_lab in BODY_PARTS:
        return [], 0.0
    if not c:
        if hover and s[3] <= o[1] + 0.05 * (o[3] - o[1]) and scy < ocy:
            c += ["on", "above"]
        elif hover and scy > o[3]:
            c += ["under"]
        elif o_in_s < 0.2 and inter / max(1e-6, (s[2] - s[0]) * (s[3] - s[1])) > 0.7:
            c += ["in", "on"]
        else:
            c += ["near", "behind", "in front of"]
    return list(dict.fromkeys(c))[:5], prior


# --------------------------------------------------------------------------- SG-Benchmark import
class SGBenchmarkDSGParser(DSGBackend):
    """Read FasterRCNN + MOTIFS predictions dumped by Scene-Graph-Benchmark.pytorch.

    Run SGB in SGDet mode on the extracted keyframes (``TEST.CUSTUM_EVAL True`` with
    ``TEST.CUSTUM_PATH`` pointing to the keyframe folder), then pass the two produced json files.
    ``box_mode='abs'`` treats boxes as pixels of the original image (normalised with the image size
    read from ``frames``); ``'resized'`` additionally rescales from SGB's resized resolution.
    """

    def __init__(self, prediction_json: str, info_json: str, box_mode: str = "abs",
                 resized_long_side: int = 1000, box_thresh: float = 0.3, rel_thresh: float = 0.1,
                 max_objects: int = 10, max_relations: int = 12):
        with open(prediction_json) as f:
            self.pred = json.load(f)
        with open(info_json) as f:
            info = json.load(f)
        self.files = info["idx_to_files"]
        self.classes = info["ind_to_classes"]
        self.predicates = info["ind_to_predicates"]
        self.file_to_idx = {f: str(i) for i, f in enumerate(self.files)}
        self.box_mode, self.long_side = box_mode, resized_long_side
        self.box_thresh, self.rel_thresh = box_thresh, rel_thresh
        self.max_objects, self.max_relations = max_objects, max_relations
        self.feature_dim = 0

    def parse_files(self, files: Sequence[str], sizes: Sequence[Tuple[int, int]]) -> List[SceneGraph]:
        graphs = []
        for path, (h, w) in zip(files, sizes):
            p = self.pred[self.file_to_idx[path]]
            scale = 1.0
            if self.box_mode == "resized":
                scale = max(h, w) / float(self.long_side)
            g = SceneGraph()
            keep = [i for i, s in enumerate(p["bbox_scores"]) if s >= self.box_thresh][: self.max_objects]
            remap = {}
            for i in keep:
                x1, y1, x2, y2 = [v * scale for v in p["bbox"][i]]
                lab = self.classes[int(p["bbox_labels"][i])]
                remap[i] = g.add_node("object", lab, box=[x1 / w, y1 / h, x2 / w, y2 / h], score=float(p["bbox_scores"][i]))
            n_rel = 0
            for (a, b), lab, sc in zip(p["rel_pairs"], p["rel_labels"], p["rel_scores"]):
                if n_rel >= self.max_relations or sc < self.rel_thresh or a not in remap or b not in remap:
                    continue
                box = union_box(g.nodes[remap[a]].box, g.nodes[remap[b]].box)
                rid = g.add_node("relation", self.predicates[int(lab)], box=box, score=float(sc))
                g.add_edge(remap[a], rid, "subj")
                g.add_edge(rid, remap[b], "obj")
                n_rel += 1
            graphs.append(g)
        return graphs


class OracleDSGParser(DSGBackend):
    """Use externally provided per-frame scene graphs (e.g. synthetic or Action Genome labels)."""

    def __init__(self, graphs: Dict[int, SceneGraph], features: Optional[np.ndarray] = None):
        self.graphs, self.features = graphs, features
        self.feature_dim = 0 if features is None else features.shape[1]

    def parse_frames(self, frames):
        gs = [self.graphs[i] for i in range(len(frames))]
        feats = self.features if self.features is not None else np.zeros((0, 0), np.float32)
        return gs, feats


def attach_clip_features(graphs: Sequence[SceneGraph], frames: Sequence[np.ndarray], clip) -> np.ndarray:
    """Give object / relation nodes a CLIP crop embedding as neural representation f_i (used when a
    backend such as SGB does not export region features)."""
    feats = []
    for g, fr in zip(graphs, frames):
        nodes = [n for n in g.nodes if n.type in ("object", "relation") and n.box is not None]
        if not nodes:
            continue
        emb = clip.crop_embed(fr, [n.box for n in nodes])
        for n, e in zip(nodes, emb):
            n.feature = len(feats)
            feats.append(e.numpy())
    return np.stack(feats).astype(np.float32) if feats else np.zeros((0, clip.dim), np.float32)
