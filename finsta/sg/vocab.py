"""Label vocabulary shared by TSG / DSG / HSG nodes.

The paper filters TSG labels occurring fewer than 5 times (7,021 objects / 2,256 relations /
4,895 attributes) and DSG labels occurring fewer than 500 times (776 / 95 / 187).  A single
shared table is used so that the same word in text and video maps to the same embedding,
which eases the cross-modal alignment of OSC / PTC.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Dict, Iterable, List, Optional

from .structures import SceneGraph

PAD, UNK, CLS = "[PAD]", "[UNK]", "[CLS]"
SPECIALS = (PAD, UNK, CLS)


class LabelVocab:
    def __init__(self, labels: Iterable[str] = ()):
        self.itos: List[str] = list(SPECIALS)
        self.stoi: Dict[str, int] = {s: i for i, s in enumerate(self.itos)}
        for lab in labels:
            self.add(lab)

    def add(self, label: str) -> int:
        label = normalize_label(label)
        if label not in self.stoi:
            self.stoi[label] = len(self.itos)
            self.itos.append(label)
        return self.stoi[label]

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, label: str) -> bool:
        return normalize_label(label) in self.stoi

    def __getitem__(self, label: str) -> int:
        return self.stoi.get(normalize_label(label), self.stoi[UNK])

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK]

    @property
    def cls_id(self) -> int:
        return self.stoi[CLS]

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos}, f, ensure_ascii=False, indent=0)

    @classmethod
    def load(cls, path: str) -> "LabelVocab":
        with open(path, "r", encoding="utf-8") as f:
            itos = json.load(f)["itos"]
        v = cls()
        for s in itos:
            if s not in SPECIALS:
                v.add(s)
        return v


def normalize_label(label: str) -> str:
    return " ".join(label.strip().lower().split())


class VocabBuilder:
    """Counts node labels per (modality, node type) and applies frequency filtering."""

    def __init__(self) -> None:
        self.counts: Dict[str, Counter] = {}

    def update(self, graph: SceneGraph, modality: str) -> None:
        for n in graph.nodes:
            self.counts.setdefault(f"{modality}/{n.type}", Counter())[normalize_label(n.label)] += 1

    def build(self, tsg_min_freq: int = 5, dsg_min_freq: int = 500,
              max_size: Optional[int] = None) -> LabelVocab:
        merged: Counter = Counter()
        for key, cnt in self.counts.items():
            thr = tsg_min_freq if key.startswith("tsg/") else dsg_min_freq
            for lab, c in cnt.items():
                if c >= thr:
                    merged[lab] += c
        labels = [lab for lab, _ in merged.most_common(max_size)]
        return LabelVocab(sorted(labels))

    def stats(self, tsg_min_freq: int = 5, dsg_min_freq: int = 500) -> Dict[str, int]:
        out = {}
        for key, cnt in sorted(self.counts.items()):
            thr = tsg_min_freq if key.startswith("tsg/") else dsg_min_freq
            out[key] = sum(1 for c in cnt.values() if c >= thr)
        return out


def build_vocab_from_dir(sg_root: str, tsg_min_freq: int = 5, dsg_min_freq: int = 500,
                         max_size: Optional[int] = None) -> "tuple[LabelVocab, Dict[str, int]]":
    """Scan ``<sg_root>/graphs/*.json`` (pipeline output) and build the filtered label vocabulary."""
    import glob
    import os

    from .structures import HolisticSceneGraph

    vb = VocabBuilder()
    for path in sorted(glob.glob(os.path.join(sg_root, "graphs", "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            hsg = HolisticSceneGraph.from_dict(json.load(f)["hsg"])
        vb.update(hsg.tsg.graph, "tsg")
        for g in hsg.dsg.frames:
            vb.update(g, "dsg")
    return vb.build(tsg_min_freq, dsg_min_freq, max_size), vb.stats(tsg_min_freq, dsg_min_freq)
