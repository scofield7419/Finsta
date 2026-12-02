"""Temporal coreference edges of the DSG (paper Eq. 1).

Two object nodes of consecutive keyframes are co-referred if they share the category label and
the IoU of their boxes exceeds ``gamma_d`` (0.6 in the paper).  We resolve conflicts with a
greedy one-to-one assignment (highest IoU first) so that every node has at most one temporal
predecessor, which is what the recurrent query fusion of R-GTrm (Eq. 23) consumes.

Optionally the object tracks are *propagated* to attribute and relation nodes: an attribute is
co-referred with the same-label attribute of the co-referred object, and a relation with the
same-label relation whose subject and object are both co-referred.  This lets R-GTrm carry the
recurrent state of every node type along the video (``propagate=True``, our default).
"""
from __future__ import annotations

from typing import List, Tuple

from .structures import SceneGraph, box_iou


def match_objects(a: SceneGraph, b: SceneGraph, gamma_d: float = 0.6) -> List[Tuple[int, int, float]]:
    cands = []
    for na in a.nodes:
        if na.type != "object" or na.box is None:
            continue
        for nb in b.nodes:
            if nb.type != "object" or nb.box is None or nb.label != na.label:
                continue
            iou = box_iou(na.box, nb.box)
            if iou > gamma_d:
                cands.append((iou, na.id, nb.id))
    cands.sort(reverse=True)
    used_a, used_b, out = set(), set(), []
    for iou, i, j in cands:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((i, j, iou))
    return out


def build_temporal_coreference(frames: List[SceneGraph], gamma_d: float = 0.6,
                               propagate: bool = True) -> List[Tuple[int, int, int, int]]:
    edges: List[Tuple[int, int, int, int]] = []
    for t in range(len(frames) - 1):
        a, b = frames[t], frames[t + 1]
        omap = {i: j for i, j, _ in match_objects(a, b, gamma_d)}
        edges.extend((t, i, t + 1, j) for i, j in omap.items())
        if not propagate:
            continue
        used_b = set(omap.values())
        for na in a.nodes:
            if na.type == "attribute":
                owner = a.attribute_owner(na.id)
                if owner not in omap:
                    continue
                for nb in b.nodes:
                    if (nb.type == "attribute" and nb.label == na.label and nb.id not in used_b
                            and b.attribute_owner(nb.id) == omap[owner]):
                        edges.append((t, na.id, t + 1, nb.id))
                        used_b.add(nb.id)
                        break
            elif na.type == "relation":
                s, o = a.relation_args(na.id)
                if s not in omap or (o is not None and o not in omap):
                    continue
                target = (omap[s], omap[o] if o is not None else None)
                for nb in b.nodes:
                    if (nb.type == "relation" and nb.label == na.label and nb.id not in used_b
                            and b.relation_args(nb.id) == target):
                        edges.append((t, na.id, t + 1, nb.id))
                        used_b.add(nb.id)
                        break
    return edges


def tracks(num_frames: int, temporal_edges) -> List[List[Tuple[int, int]]]:
    """Group temporally co-referred nodes into tracks ``[(t, node), ...]``."""
    succ = {(t1, i): (t2, j) for t1, i, t2, j in temporal_edges}
    has_pred = {(t2, j) for _, _, t2, j in temporal_edges}
    out = []
    for (t, i) in sorted(set(succ) - has_pred):
        tr = [(t, i)]
        while tr[-1] in succ:
            tr.append(succ[tr[-1]])
        out.append(tr)
    return out
