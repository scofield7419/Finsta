"""Holistic scene graph (HSG) construction via cross-modal coreference edges (paper Eq. 7-10).

For a TSG object ``v_i^T`` and the *first occurrence* ``v_j^D`` of a DSG object track we compute

    a^C(v_i^T, v_j^D) = 1/2 * ( CLIP(c_i^T, c_j^D) + CLIP(c_i^T, f_j^D) )

and create an edge when ``a^C > gamma_c`` (0.9 in the paper).  Raw CLIP cosine similarities of
text-image pairs live in a narrow band (~0.2-0.35), so a 0.9 threshold is only meaningful on a
calibrated scale.  ``score_mode='softmax'`` (default) therefore turns each CLIP term into a
zero-shot matching probability: the text-text term is a softmax over the DSG labels of the video
(plus a "no match" option) and the text-image term a softmax over the TSG labels of the caption
(plus a "no match" option).  ``score_mode='clipscore'`` rescales the text-image cosine as in
CLIPScore (2.5 * cos) and ``score_mode='cosine'`` uses raw cosine similarities.

The visual evidence of a DSG object is pooled over its whole track (``track_pooling``), while the
edge itself is attached to the first occurrence, as in the paper.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from .structures import DynamicSceneGraph, HolisticSceneGraph, TextualSceneGraph
from .tracking import tracks as _tracks


class HSGBuilder:
    def __init__(self, clip=None, gamma_c: float = 0.9, score_mode: str = "softmax",
                 null_text_sim: float = 0.85, null_image_sim: float = 0.2, prompt: str = "a photo of a {}",
                 track_pooling: bool = True, max_track_crops: int = 4):
        self.clip = clip
        self.gamma_c = gamma_c
        self.score_mode = score_mode
        self.null_text_sim, self.null_image_sim = null_text_sim, null_image_sim
        self.prompt = prompt
        self.track_pooling, self.max_track_crops = track_pooling, max_track_crops

    def build(self, tsg: TextualSceneGraph, dsg: DynamicSceneGraph, frames: Optional[Sequence[np.ndarray]] = None,
              features: Optional[np.ndarray] = None, features_in_clip_space: bool = True) -> HolisticSceneGraph:
        t_objs = [n for n in tsg.graph.nodes if n.type == "object"]
        has_pred = {(t2, j) for _, _, t2, j in dsg.temporal_edges}
        heads: List[Tuple[int, int]] = [(t, n.id) for t, g in enumerate(dsg.frames) for n in g.nodes
                                        if n.type == "object" and (t, n.id) not in has_pred]
        if not t_objs or not heads:
            return HolisticSceneGraph(tsg, dsg, [])
        score = self.scores([n.label for n in t_objs], heads, dsg, frames, features, features_in_clip_space)
        edges = []
        for h, (t, j) in enumerate(heads):
            i = int(score[:, h].argmax())
            s = float(score[i, h])
            if s > self.gamma_c:
                edges.append((t_objs[i].id, t, j, s))
        return HolisticSceneGraph(tsg, dsg, edges)

    def scores(self, t_labels: List[str], heads, dsg: DynamicSceneGraph, frames, features, in_clip: bool) -> torch.Tensor:
        d_labels = [dsg.frames[t].nodes[j].label for t, j in heads]
        if self.clip is None:  # string matching fallback
            return torch.tensor([[1.0 if a == b else 0.0 for b in d_labels] for a in t_labels])
        et = self.clip.text_embed([self.prompt.format(x) for x in t_labels])
        uniq = sorted(set(d_labels))
        eu = self.clip.text_embed([self.prompt.format(x) for x in uniq])
        img = self._visual(heads, dsg, frames, features, in_clip)
        s = self.clip.logit_scale
        tt_cos = et @ eu.T
        if self.score_mode == "softmax":
            null = torch.full((len(t_labels), 1), self.null_text_sim)
            tt_u = (s * torch.cat([tt_cos, null], 1)).softmax(-1)[:, :-1]
        else:
            tt_u = tt_cos
        tt = tt_u[:, [uniq.index(lab) for lab in d_labels]]
        if img is None:
            return tt
        ti_cos = et @ img.T  # [n_text, n_heads]
        if self.score_mode == "softmax":
            null = torch.full((1, len(heads)), self.null_image_sim)
            ti = (s * torch.cat([ti_cos, null], 0)).softmax(0)[:-1]
        elif self.score_mode == "clipscore":
            ti = 2.5 * ti_cos.clamp_min(0)
        else:
            ti = ti_cos
        return 0.5 * (tt + ti)

    def _visual(self, heads, dsg, frames, features, in_clip):
        members = {h: [h] for h in heads}
        if self.track_pooling:
            for tr in _tracks(dsg.num_frames, dsg.temporal_edges):
                if tr[0] in members:
                    members[tr[0]] = tr
        if features is not None and in_clip and len(features):
            idx = [[dsg.frames[t].nodes[j].feature for t, j in members[h]] for h in heads]
            if all(i is not None for row in idx for i in row):
                feats = torch.nn.functional.normalize(torch.as_tensor(np.asarray(features), dtype=torch.float32), dim=-1)
                pooled = torch.stack([feats[row].mean(0) for row in idx])
                return torch.nn.functional.normalize(pooled, dim=-1)
        if frames is not None:
            embs = []
            for h in heads:
                tr = members[h]
                sel = [tr[k] for k in np.linspace(0, len(tr) - 1, min(len(tr), self.max_track_crops)).round().astype(int)]
                e = torch.stack([self.clip.crop_embed(frames[t], [dsg.frames[t].nodes[j].box])[0] for t, j in sel])
                embs.append(torch.nn.functional.normalize(e.mean(0), dim=-1))
            return torch.stack(embs)
        return None
