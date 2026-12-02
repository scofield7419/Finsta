"""Scene-graph data structures used throughout Finsta (paper Sec. III).

Three graph views are supported:

* ``TextualSceneGraph`` (TSG, Eq. 5-6): a single graph frame parsed from text.  Following the
  paper we *retrofit* the classic TSG with an ``adverb`` node type, i.e. a dynamic attribute
  attached to predicate (relation) nodes (e.g. "quickly" -> "drink").
* ``DynamicSceneGraph`` (DSG, Eq. 2-4): a sequence of visual scene graphs, one per keyframe,
  connected by temporal coreference edges between tracked nodes of consecutive frames.
* ``HolisticSceneGraph`` (HSG, Eq. 8-10): the TSG is prepended to the DSG as frame 0 and
  cross-modal coreference edges link TSG objects to the first occurrence of their DSG
  counterparts.

Relations are *nodes* (as in Johnson et al. 2015 and Fig. 2 of the paper); edges are typed and
directed: ``subj`` (subject -> relation), ``obj`` (relation -> object), ``attr`` (object ->
attribute) and ``adv`` (relation -> adverb).  Message passing uses both directions, so reverse
edge types are added at tensorisation time (see ``finsta.data.graph_batch``).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

NODE_TYPES: Tuple[str, ...] = ("cls", "object", "attribute", "relation", "adverb")
NODE_TYPE_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(NODE_TYPES)}

BASE_EDGE_TYPES: Tuple[str, ...] = ("subj", "obj", "attr", "adv")
EDGE_TYPES: Tuple[str, ...] = (
    "self",
    "cls",
    "cls_rev",
    *BASE_EDGE_TYPES,
    *(f"{t}_rev" for t in BASE_EDGE_TYPES),
)
EDGE_TYPE_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(EDGE_TYPES)}


@dataclass
class SGNode:
    id: int
    type: str
    label: str
    span: Optional[Tuple[int, int]] = None
    box: Optional[List[float]] = None
    score: Optional[float] = None
    feature: Optional[int] = None
    dynamic: bool = False

    def __post_init__(self) -> None:
        if self.type not in NODE_TYPE_TO_ID or self.type == "cls":
            raise ValueError(f"invalid node type {self.type!r}")
        if self.span is not None:
            self.span = (int(self.span[0]), int(self.span[1]))


@dataclass
class SGEdge:
    src: int
    dst: int
    type: str

    def __post_init__(self) -> None:
        if self.type not in BASE_EDGE_TYPES:
            raise ValueError(f"invalid edge type {self.type!r}")


@dataclass
class SceneGraph:
    """A single scene-graph frame (one TSG, or one keyframe of a DSG)."""

    nodes: List[SGNode] = field(default_factory=list)
    edges: List[SGEdge] = field(default_factory=list)
    timestamp: Optional[float] = None

    def add_node(self, type: str, label: str, **kw) -> int:
        nid = len(self.nodes)
        self.nodes.append(SGNode(id=nid, type=type, label=label, **kw))
        return nid

    def add_edge(self, src: int, dst: int, type: str) -> None:
        if not any(e.src == src and e.dst == dst and e.type == type for e in self.edges):
            self.edges.append(SGEdge(src, dst, type))

    def nodes_of(self, type: str) -> List[SGNode]:
        return [n for n in self.nodes if n.type == type]

    def neighbors(self, nid: int) -> List[int]:
        out = []
        for e in self.edges:
            if e.src == nid:
                out.append(e.dst)
            elif e.dst == nid:
                out.append(e.src)
        return out

    def relation_args(self, rid: int) -> Tuple[Optional[int], Optional[int]]:
        subj = next((e.src for e in self.edges if e.dst == rid and e.type == "subj"), None)
        obj = next((e.dst for e in self.edges if e.src == rid and e.type == "obj"), None)
        return subj, obj

    def attribute_owner(self, aid: int) -> Optional[int]:
        node = self.nodes[aid]
        etype = "attr" if node.type == "attribute" else "adv"
        return next((e.src for e in self.edges if e.dst == aid and e.type == etype), None)

    def triplets(self) -> List[Tuple[str, str, str]]:
        out = []
        for n in self.nodes:
            if n.type == "relation":
                s, o = self.relation_args(n.id)
                out.append((self.nodes[s].label if s is not None else "", n.label,
                            self.nodes[o].label if o is not None else ""))
        return out

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "nodes": [{k: v for k, v in asdict(n).items() if v is not None and v is not False}
                      for n in self.nodes],
            "edges": [[e.src, e.dst, e.type] for e in self.edges],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SceneGraph":
        nodes = [SGNode(**{**n, "span": tuple(n["span"]) if n.get("span") is not None else None})
                 for n in d["nodes"]]
        edges = [SGEdge(int(s), int(t), ty) for s, t, ty in d["edges"]]
        return cls(nodes=nodes, edges=edges, timestamp=d.get("timestamp"))


@dataclass
class TextualSceneGraph:
    text: str
    graph: SceneGraph

    def to_dict(self) -> dict:
        return {"text": self.text, "graph": self.graph.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> "TextualSceneGraph":
        return cls(text=d["text"], graph=SceneGraph.from_dict(d["graph"]))


@dataclass
class DynamicSceneGraph:
    """DSG: keyframe graphs plus temporal coreference edges ``(t, i) -> (t + 1, j)``."""

    frames: List[SceneGraph]
    temporal_edges: List[Tuple[int, int, int, int]] = field(default_factory=list)
    image_size: Optional[Tuple[int, int]] = None
    feature_dim: int = 0

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    def timestamps(self) -> List[float]:
        return [f.timestamp if f.timestamp is not None else float(i) for i, f in enumerate(self.frames)]

    def predecessor_map(self) -> Dict[Tuple[int, int], Tuple[int, int]]:
        return {(t2, j): (t1, i) for t1, i, t2, j in self.temporal_edges}

    def successor_map(self) -> Dict[Tuple[int, int], Tuple[int, int]]:
        return {(t1, i): (t2, j) for t1, i, t2, j in self.temporal_edges}

    def to_dict(self) -> dict:
        return {
            "frames": [f.to_dict() for f in self.frames],
            "temporal_edges": [list(e) for e in self.temporal_edges],
            "image_size": list(self.image_size) if self.image_size else None,
            "feature_dim": self.feature_dim,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DynamicSceneGraph":
        return cls(
            frames=[SceneGraph.from_dict(f) for f in d["frames"]],
            temporal_edges=[tuple(int(x) for x in e) for e in d.get("temporal_edges", [])],
            image_size=tuple(d["image_size"]) if d.get("image_size") else None,
            feature_dim=int(d.get("feature_dim", 0)),
        )


@dataclass
class HolisticSceneGraph:
    """HSG = TSG (frame 0) + DSG (frames 1..T) + cross-modal coreference edges.

    ``cross_edges`` holds ``(tsg_node, dsg_frame, dsg_node, score)``; only the *first*
    occurrence of a DSG track is linked (paper Sec. III-C).
    """

    tsg: TextualSceneGraph
    dsg: DynamicSceneGraph
    cross_edges: List[Tuple[int, int, int, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "tsg": self.tsg.to_dict(),
            "dsg": self.dsg.to_dict(),
            "cross_edges": [list(e) for e in self.cross_edges],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HolisticSceneGraph":
        return cls(
            tsg=TextualSceneGraph.from_dict(d["tsg"]),
            dsg=DynamicSceneGraph.from_dict(d["dsg"]),
            cross_edges=[(int(a), int(b), int(c), float(s)) for a, b, c, s in d.get("cross_edges", [])],
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path: str) -> "HolisticSceneGraph":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def union_box(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
