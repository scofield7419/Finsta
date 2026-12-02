"""Tensorisation of TSG / DSG / HSG into flattened sparse graph batches.

Every graph view is stored as a *temporal graph* whose nodes are flattened over frames and over
the batch (PyG style).  Each frame receives a virtual ``[CLS]`` node connected to all nodes of
the frame; its output is the instance-level representation used by the transfer loss (Eq. 41).

Per node:   label, ntype, feat (DSG f_i), box (normalised xyxy), time (tau), frame, sample,
            pred (index of the temporal / cross-modal predecessor, -1 if none), dynamic, span.
Per edge:   (src -> dst) intra-frame edges with a type id (both directions + self loops).

``pred`` encodes the DSG temporal coreference edges (Eq. 4); frame-level ``[CLS]`` nodes are
chained as well so that they carry a recurrent frame summary.  The HSG (Eq. 8-9) is obtained by
concatenating the TSG batch (frame 0) and the DSG batch (frames 1..T) and adding the cross-modal
coreference edges as predecessors of the linked DSG track heads (``merge_hsg``).

The module also pre-computes the n-order neighbourhoods ("high-order regions", App. A) used by
OSC (objects) and PTC (predicates + temporal tubes ``t:t+m``, Fig. 5).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..sg.structures import (EDGE_TYPE_TO_ID, NODE_TYPE_TO_ID, HolisticSceneGraph, SceneGraph,
                             union_box)
from ..sg.vocab import LabelVocab


@dataclass
class AlignConfig:
    osc_order: int = 3
    ptc_order: int = 4
    ptc_intervals: Tuple[int, ...] = (1, 2, 4)
    ptc_dynamic_only: bool = True
    max_osc_anchors: int = 32
    max_ptc_anchors: int = 32
    max_osc_candidates: int = 400
    max_ptc_candidates: int = 400
    drop_adverbs: bool = False
    link_cls: bool = True


# =========================================================================== per-sample
@dataclass
class SampleGraph:
    label: np.ndarray
    ntype: np.ndarray
    feat_row: np.ndarray
    box: np.ndarray
    has_box: np.ndarray
    time: np.ndarray
    has_time: np.ndarray
    frame: np.ndarray
    pred: np.ndarray
    dynamic: np.ndarray
    span: np.ndarray
    edges: np.ndarray
    etype: np.ndarray
    cls_local: np.ndarray
    frame_times: np.ndarray
    local: Dict[Tuple[int, int], int] = field(default_factory=dict)
    adj: Dict[int, List[int]] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.label)


def build_temporal_graph(frames: Sequence[SceneGraph], vocab: LabelVocab,
                         pred_links: Optional[Dict[Tuple[int, int], Tuple[int, int]]] = None,
                         link_cls: bool = True, with_time: bool = True, drop_adverbs: bool = False) -> SampleGraph:
    pred_links = pred_links or {}
    lab, nt, fr, frm, box, hb, tm, ht, dyn, span = ([] for _ in range(10))
    local: Dict[Tuple[int, int], int] = {}
    edges: List[Tuple[int, int, int]] = []
    adj: Dict[int, List[int]] = {}
    cls_local, frame_times = [], []
    for t, g in enumerate(frames):
        ts = g.timestamp if g.timestamp is not None else float(t)
        frame_times.append(ts)
        c = len(lab)
        cls_local.append(c)
        local[(t, -1)] = c
        lab.append(vocab.cls_id); nt.append(NODE_TYPE_TO_ID["cls"]); fr.append(-1); frm.append(t)
        box.append([0, 0, 0, 0]); hb.append(False); tm.append(ts); ht.append(with_time); dyn.append(False)
        span.append([-1, -1])
        keep = [n for n in g.nodes if not (drop_adverbs and n.type == "adverb")]
        boxes = _resolve_boxes(g)
        for n in keep:
            idx = len(lab)
            local[(t, n.id)] = idx
            lab.append(vocab[n.label]); nt.append(NODE_TYPE_TO_ID[n.type])
            fr.append(-1 if n.feature is None else int(n.feature)); frm.append(t)
            b = boxes.get(n.id)
            box.append(b if b is not None else [0, 0, 0, 0]); hb.append(b is not None)
            tm.append(ts); ht.append(with_time); dyn.append(bool(n.dynamic))
            span.append(list(n.span) if n.span is not None else [-1, -1])
            edges.append((idx, idx, EDGE_TYPE_TO_ID["self"]))
            edges.append((idx, c, EDGE_TYPE_TO_ID["cls"]))
            edges.append((c, idx, EDGE_TYPE_TO_ID["cls_rev"]))
        edges.append((c, c, EDGE_TYPE_TO_ID["self"]))
        for e in g.edges:
            if (t, e.src) not in local or (t, e.dst) not in local:
                continue
            s, d = local[(t, e.src)], local[(t, e.dst)]
            edges.append((s, d, EDGE_TYPE_TO_ID[e.type]))
            edges.append((d, s, EDGE_TYPE_TO_ID[e.type + "_rev"]))
            adj.setdefault(s, []).append(d)
            adj.setdefault(d, []).append(s)
    pred = np.full(len(lab), -1, dtype=np.int64)
    for (t2, j), (t1, i) in pred_links.items():
        if (t2, j) in local and (t1, i) in local:
            pred[local[(t2, j)]] = local[(t1, i)]
    if link_cls:
        for t in range(1, len(frames)):
            pred[cls_local[t]] = cls_local[t - 1]
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 3)
    return SampleGraph(
        label=np.asarray(lab, np.int64), ntype=np.asarray(nt, np.int64), feat_row=np.asarray(fr, np.int64),
        box=np.asarray(box, np.float32).reshape(-1, 4), has_box=np.asarray(hb, bool),
        time=np.asarray(tm, np.float32), has_time=np.asarray(ht, bool), frame=np.asarray(frm, np.int64),
        pred=pred, dynamic=np.asarray(dyn, bool), span=np.asarray(span, np.int64).reshape(-1, 2),
        edges=e[:, :2].T.copy(), etype=e[:, 2].copy(), cls_local=np.asarray(cls_local, np.int64),
        frame_times=np.asarray(frame_times, np.float32), local=local, adj=adj,
    )


def _resolve_boxes(g: SceneGraph) -> Dict[int, List[float]]:
    out = {n.id: list(n.box) for n in g.nodes if n.box is not None}
    for n in g.nodes:
        if n.id in out:
            continue
        if n.type == "attribute":
            o = g.attribute_owner(n.id)
            if o is not None and o in out:
                out[n.id] = out[o]
    for n in g.nodes:
        if n.id in out or n.type != "relation":
            continue
        s, o = g.relation_args(n.id)
        if s in out and o in out:
            out[n.id] = union_box(out[s], out[o])
        elif s in out:
            out[n.id] = out[s]
    for n in g.nodes:
        if n.id not in out and n.type == "adverb":
            r = g.attribute_owner(n.id)
            if r is not None and r in out:
                out[n.id] = out[r]
    return out


def khop(adj: Dict[int, List[int]], start: int, n: int) -> List[int]:
    seen = {start}
    q = deque([(start, 0)])
    while q:
        u, d = q.popleft()
        if d == n:
            continue
        for v in adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                q.append((v, d + 1))
    return sorted(seen)


@dataclass
class SampleAlign:
    osc_anchor: List[List[int]]
    ptc_anchor: List[List[int]]
    osc_cand: List[List[int]]
    osc_cand_group: List[int]
    ptc_cand: List[List[int]]
    ptc_cand_group: List[int]
    n_groups: int


def build_alignment_index(tsg: SampleGraph, dsg: SampleGraph, cfg: AlignConfig) -> SampleAlign:
    obj, rel = NODE_TYPE_TO_ID["object"], NODE_TYPE_TO_ID["relation"]
    t_obj = np.where(tsg.ntype == obj)[0]
    t_rel = np.where(tsg.ntype == rel)[0]
    if cfg.ptc_dynamic_only and tsg.dynamic[t_rel].any():
        t_rel = t_rel[tsg.dynamic[t_rel]]
    osc_anchor = [khop(tsg.adj, int(i), cfg.osc_order) for i in _stride(t_obj, cfg.max_osc_anchors)]
    ptc_anchor = [khop(tsg.adj, int(i), cfg.ptc_order) for i in _stride(t_rel, cfg.max_ptc_anchors)]

    T = len(dsg.cls_local)
    d_obj = _stride(np.where(dsg.ntype == obj)[0], cfg.max_osc_candidates)
    osc_cand = [khop(dsg.adj, int(j), cfg.osc_order) for j in d_obj]
    osc_group = [int(dsg.frame[j]) for j in d_obj]

    succ = np.full(dsg.num_nodes, -1, dtype=np.int64)
    has = dsg.pred >= 0
    succ[dsg.pred[has]] = np.where(has)[0]
    ptc_cand, ptc_group = [], []
    intervals = sorted(set(int(m) for m in cfg.ptc_intervals))
    d_rel = np.where(dsg.ntype == rel)[0]
    tubes = [(int(j), m) for j in d_rel for m in intervals if int(dsg.frame[j]) + m <= T - 1]
    for j, m in _stride_list(tubes, cfg.max_ptc_candidates):
        region = khop(dsg.adj, j, cfg.ptc_order)
        members, cur = set(region), list(region)
        for _ in range(m):
            cur = [int(succ[u]) for u in cur if succ[u] >= 0]
            members.update(cur)
        ptc_cand.append(sorted(members))
        ptc_group.append(int(dsg.frame[j]) * (len(intervals)) + intervals.index(m))
    return SampleAlign(osc_anchor, ptc_anchor, osc_cand, osc_group, ptc_cand, ptc_group,
                       n_groups=max(T, T * len(intervals)))


def _stride(idx: np.ndarray, cap: int) -> np.ndarray:
    if cap is None or len(idx) <= cap:
        return idx
    return idx[np.linspace(0, len(idx) - 1, cap).round().astype(int)]


def _stride_list(xs: list, cap: int) -> list:
    if cap is None or len(xs) <= cap:
        return xs
    return [xs[i] for i in np.linspace(0, len(xs) - 1, cap).round().astype(int)]


@dataclass
class SampleGraphs:
    tsg: SampleGraph
    dsg: SampleGraph
    cross_pred: np.ndarray
    feats: Optional[np.ndarray]
    align: Optional[SampleAlign]


def build_sample(hsg: HolisticSceneGraph, vocab: LabelVocab, feats: Optional[np.ndarray] = None,
                 cfg: Optional[AlignConfig] = None, use_temporal_coref: bool = True,
                 use_cross_coref: bool = True) -> SampleGraphs:
    cfg = cfg or AlignConfig()
    tsg = build_temporal_graph([hsg.tsg.graph], vocab, link_cls=False, with_time=False,
                               drop_adverbs=cfg.drop_adverbs)
    links = hsg.dsg.predecessor_map() if use_temporal_coref else {}
    dsg = build_temporal_graph(hsg.dsg.frames, vocab, links, link_cls=cfg.link_cls, with_time=True)
    cross = np.full(dsg.num_nodes, -1, dtype=np.int64)
    if use_cross_coref:
        for ti, t, j, _ in hsg.cross_edges:
            if (0, ti) in tsg.local and (t, j) in dsg.local:
                k = dsg.local[(t, j)]
                if dsg.pred[k] < 0:
                    cross[k] = tsg.local[(0, ti)]
    return SampleGraphs(tsg, dsg, cross, feats, build_alignment_index(tsg, dsg, cfg))


# =========================================================================== batching
@dataclass
class GraphTensors:
    label: torch.Tensor
    ntype: torch.Tensor
    feat: torch.Tensor
    has_feat: torch.Tensor
    box: torch.Tensor
    has_box: torch.Tensor
    time: torch.Tensor
    has_time: torch.Tensor
    frame: torch.Tensor
    sample: torch.Tensor
    pred: torch.Tensor
    dynamic: torch.Tensor
    span: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    cls_index: torch.Tensor
    frame_time: torch.Tensor
    num_frames: torch.Tensor

    @property
    def num_nodes(self) -> int:
        return int(self.label.shape[0])

    @property
    def batch_size(self) -> int:
        return int(self.cls_index.shape[0])

    def to(self, device) -> "GraphTensors":
        return GraphTensors(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


@dataclass
class AlignTensors:
    osc_anchor: Tuple[torch.Tensor, torch.Tensor]
    osc_anchor_sample: torch.Tensor
    osc_cand: Tuple[torch.Tensor, torch.Tensor]
    osc_cand_sample: torch.Tensor
    osc_cand_group: torch.Tensor
    ptc_anchor: Tuple[torch.Tensor, torch.Tensor]
    ptc_anchor_sample: torch.Tensor
    ptc_cand: Tuple[torch.Tensor, torch.Tensor]
    ptc_cand_sample: torch.Tensor
    ptc_cand_group: torch.Tensor

    def to(self, device) -> "AlignTensors":
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f.name] = tuple(x.to(device) for x in v) if isinstance(v, tuple) else v.to(device)
        return AlignTensors(**out)


@dataclass
class GraphBatch:
    tsg: GraphTensors
    dsg: GraphTensors
    cross_pred: torch.Tensor
    align: Optional[AlignTensors]

    def to(self, device) -> "GraphBatch":
        return GraphBatch(self.tsg.to(device), self.dsg.to(device), self.cross_pred.to(device),
                          self.align.to(device) if self.align is not None else None)


def _collate_graphs(graphs: Sequence[SampleGraph], feats: Sequence[Optional[np.ndarray]],
                    feat_dim: int) -> Tuple[GraphTensors, List[int]]:
    offsets, off = [], 0
    for g in graphs:
        offsets.append(off)
        off += g.num_nodes
    K = max(len(g.cls_local) for g in graphs)
    cls_index = torch.full((len(graphs), K), -1, dtype=torch.long)
    frame_time = torch.zeros(len(graphs), K)
    feat_rows = []
    for b, (g, o) in enumerate(zip(graphs, offsets)):
        cls_index[b, : len(g.cls_local)] = torch.from_numpy(g.cls_local + o)
        frame_time[b, : len(g.frame_times)] = torch.from_numpy(g.frame_times)
        f = feats[b]
        rows = np.zeros((g.num_nodes, feat_dim), np.float32)
        if f is not None and feat_dim > 0 and len(f):
            m = g.feat_row >= 0
            rows[m] = np.asarray(f, np.float32)[g.feat_row[m]]
        feat_rows.append(rows)
    cat = lambda name: torch.from_numpy(np.concatenate([getattr(g, name) for g in graphs]))  # noqa: E731
    pred = torch.from_numpy(np.concatenate([np.where(g.pred >= 0, g.pred + o, -1) for g, o in zip(graphs, offsets)]))
    edge_index = torch.from_numpy(np.concatenate([g.edges + o for g, o in zip(graphs, offsets)], axis=1))
    has_feat = torch.from_numpy(np.concatenate([g.feat_row >= 0 for g in graphs]))
    if feat_dim == 0:
        has_feat = torch.zeros_like(has_feat)
    gt = GraphTensors(
        label=cat("label"), ntype=cat("ntype"), feat=torch.from_numpy(np.concatenate(feat_rows)),
        has_feat=has_feat, box=cat("box"), has_box=cat("has_box"), time=cat("time"), has_time=cat("has_time"),
        frame=cat("frame"),
        sample=torch.cat([torch.full((g.num_nodes,), b, dtype=torch.long) for b, g in enumerate(graphs)]),
        pred=pred, dynamic=cat("dynamic"), span=cat("span"), edge_index=edge_index, edge_type=cat("etype"),
        cls_index=cls_index, frame_time=frame_time,
        num_frames=torch.tensor([len(g.cls_local) for g in graphs]),
    )
    return gt, offsets


def _members(regions_per_sample: Sequence[List[List[int]]], offsets: Sequence[int]):
    rid, nid, samp = [], [], []
    r = 0
    for b, (regions, o) in enumerate(zip(regions_per_sample, offsets)):
        for reg in regions:
            rid.extend([r] * len(reg))
            nid.extend(int(u) + o for u in reg)
            samp.append(b)
            r += 1
    return (torch.tensor(rid, dtype=torch.long), torch.tensor(nid, dtype=torch.long)), torch.tensor(samp, dtype=torch.long)


def collate_samples(samples: Sequence[SampleGraphs], feat_dim: int) -> GraphBatch:
    tsg, t_off = _collate_graphs([s.tsg for s in samples], [None] * len(samples), 0)
    dsg, d_off = _collate_graphs([s.dsg for s in samples], [s.feats for s in samples], feat_dim)
    cross = torch.from_numpy(np.concatenate([np.where(s.cross_pred >= 0, s.cross_pred + o, -1)
                                             for s, o in zip(samples, t_off)]))
    align = None
    if all(s.align is not None for s in samples):
        a = [s.align for s in samples]
        g_off = np.cumsum([0] + [x.n_groups for x in a[:-1]])
        osc_a, osc_as = _members([x.osc_anchor for x in a], t_off)
        osc_c, osc_cs = _members([x.osc_cand for x in a], d_off)
        ptc_a, ptc_as = _members([x.ptc_anchor for x in a], t_off)
        ptc_c, ptc_cs = _members([x.ptc_cand for x in a], d_off)
        align = AlignTensors(
            osc_anchor=osc_a, osc_anchor_sample=osc_as, osc_cand=osc_c, osc_cand_sample=osc_cs,
            osc_cand_group=torch.tensor([g + int(go) for x, go in zip(a, g_off) for g in x.osc_cand_group], dtype=torch.long),
            ptc_anchor=ptc_a, ptc_anchor_sample=ptc_as, ptc_cand=ptc_c, ptc_cand_sample=ptc_cs,
            ptc_cand_group=torch.tensor([g + int(go) for x, go in zip(a, g_off) for g in x.ptc_cand_group], dtype=torch.long),
        )
    return GraphBatch(tsg, dsg, cross, align)


def merge_hsg(tsg: GraphTensors, dsg: GraphTensors, cross_pred: torch.Tensor) -> GraphTensors:
    """Build the HSG batch: TSG nodes (frame 0) followed by DSG nodes (frames 1..T)."""
    n_t = tsg.num_nodes
    dpred = torch.where(dsg.pred >= 0, dsg.pred + n_t, torch.where(cross_pred >= 0, cross_pred, -1))
    tcls = tsg.cls_index[:, :1]
    dcls = torch.where(dsg.cls_index >= 0, dsg.cls_index + n_t, -1)
    first_d = dsg.cls_index[:, 0]
    dpred = dpred.clone()
    valid = first_d >= 0
    dpred[first_d[valid]] = tcls[valid, 0]
    pad = lambda x, y: torch.cat([x, y], 0)  # noqa: E731
    feat_dim = dsg.feat.shape[1]
    return GraphTensors(
        label=pad(tsg.label, dsg.label), ntype=pad(tsg.ntype, dsg.ntype),
        feat=pad(tsg.feat.new_zeros(n_t, feat_dim), dsg.feat),
        has_feat=pad(torch.zeros_like(tsg.has_feat), dsg.has_feat), box=pad(tsg.box, dsg.box),
        has_box=pad(tsg.has_box, dsg.has_box), time=pad(tsg.time, dsg.time),
        has_time=pad(tsg.has_time, dsg.has_time), frame=pad(tsg.frame, dsg.frame + 1),
        sample=pad(tsg.sample, dsg.sample), pred=pad(tsg.pred, dpred), dynamic=pad(tsg.dynamic, dsg.dynamic),
        span=pad(tsg.span, dsg.span), edge_index=pad(tsg.edge_index.T, dsg.edge_index.T + n_t).T.contiguous(),
        edge_type=pad(tsg.edge_type, dsg.edge_type), cls_index=torch.cat([tcls, dcls], 1),
        frame_time=torch.cat([dsg.frame_time.new_zeros(dsg.batch_size, 1), dsg.frame_time], 1),
        num_frames=dsg.num_frames + 1,
    )
