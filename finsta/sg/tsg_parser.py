"""Textual scene-graph (TSG) parser with adverbial-modifier support (paper Sec. III-B).

The parser follows the rule-based recipe of Schuster et al. (2015): the sentence is first
converted into a dependency tree, from which objects (nominal heads), attributes (adjectival /
numeric modifiers and predicative adjectives) and relations (verbal predicates and
prepositional attachments) are read off.  As in Finsta, the classic definition is retrofitted
with a *predicate attribute* node type (``adverb``) that keeps the adverbial modifiers of
dynamic predicates, e.g. "quickly" for "drink" and "hastily" for "sit down on".

spaCy is used as the dependency parser (``pip install spacy && python -m spacy download
en_core_web_sm``).  Any spaCy pipeline with a dependency parser can be plugged in.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .structures import SceneGraph, TextualSceneGraph

try:  # better lemmas than the spaCy lookup tables (e.g. "riding" -> "ride", not "rid")
    import lemminflect  # noqa: F401

    def _lemma(tok) -> str:
        return (tok._.lemma() or tok.lemma_).lower()
except ImportError:  # pragma: no cover
    def _lemma(tok) -> str:
        return tok.lemma_.lower()

QUANTIFIER_NOUNS = {
    "group", "bunch", "lot", "couple", "number", "crowd", "herd", "flock", "pair", "team",
    "variety", "kind", "sort", "type", "set", "pack", "swarm", "row", "line", "pile", "stack",
}
PART_NOUNS = {"front", "top", "side", "middle", "back", "edge", "center", "centre", "corner",
              "bottom", "end", "rest", "inside", "outside", "part"}
PARTICLE_ADVERBS = {"down", "up", "away", "back", "out", "off", "over", "around", "along",
                    "in", "on", "through", "aside", "forward", "apart", "together", "about"}
DISCOURSE_ADVERBS = {
    "then", "also", "just", "there", "here", "now", "still", "even", "again", "too", "so",
    "very", "really", "already", "yet", "else", "ever", "only", "first", "later", "finally",
    "as", "when", "where", "how", "why", "while", "not", "n't", "never", "always", "soon",
    "afterwards", "next", "once", "almost", "maybe", "perhaps", "today", "currently",
}
COLOR_WORDS = {"red", "blue", "green", "yellow", "orange", "purple", "pink", "black", "white", "gray",
               "grey", "brown", "silver", "gold", "golden", "beige", "tan", "violet", "dark", "light"}
PREP_ADVERBS = {"next", "close", "away", "out", "ahead", "together", "along", "up", "down", "back"}
PRONOUN_MAP = {
    "he": "man", "him": "man", "himself": "man",
    "she": "woman", "her": "woman", "herself": "woman",
    "i": "person", "me": "person", "you": "person", "we": "people", "us": "people",
    "they": "people", "them": "people", "someone": "person", "somebody": "person",
    "everyone": "people", "everybody": "people", "anyone": "person",
}
SUBJ_DEPS = {"nsubj", "csubj"}
PASS_SUBJ_DEPS = {"nsubjpass", "csubjpass"}
OBJ_DEPS = {"dobj", "obj", "attr", "oprd", "dative"}
NOUN_POS = {"NOUN", "PROPN"}


class TSGParser:
    """Rule-based TSG parser.

    Args:
        spacy_model: name of an installed spaCy pipeline, or an already-loaded ``Language``.
        keep_adverbs: add ``adverb`` nodes for adverbial modifiers of predicates (Finsta's
            retrofit).  Setting it to False gives the original TSG definition (paper ablation
            "w/o adverbial modifier node", Table VIII).
        merge_same_label: merge object mentions that share a label (light-weight coreference,
            useful for paragraph-level text such as LF-VILA).
    """

    def __init__(self, spacy_model="en_core_web_sm", keep_adverbs: bool = True,
                 merge_same_label: bool = True, map_pronouns: bool = True):
        if isinstance(spacy_model, str):
            import spacy

            self.nlp = spacy.load(spacy_model, disable=["ner"])
        else:
            self.nlp = spacy_model
        self.keep_adverbs = keep_adverbs
        self.merge_same_label = merge_same_label
        self.map_pronouns = map_pronouns

    def __call__(self, text: str) -> TextualSceneGraph:
        return self.parse(text)

    def parse(self, text: str) -> TextualSceneGraph:
        return self._build(text, self.nlp(text))

    def parse_batch(self, texts: Sequence[str], batch_size: int = 256) -> List[TextualSceneGraph]:
        return [self._build(t, doc) for t, doc in zip(texts, self.nlp.pipe(texts, batch_size=batch_size))]

    # ------------------------------------------------------------------ helpers
    def _build(self, text: str, doc) -> TextualSceneGraph:
        b = _GraphBuilder(text, self)
        for tok in doc:
            if self._is_entity_head(tok):
                b.entity(tok)
        for tok in doc:
            if tok.pos_ == "VERB" or (tok.pos_ == "AUX" and tok.dep_ in ("ROOT", "conj", "relcl", "advcl")):
                b.predicate(tok)
        for tok in doc:
            if tok.dep_ == "prep" and tok.head.i in b.tok2obj:
                for obj_tok, label, toks in _prep_objects(tok):
                    tgt = b.entity(obj_tok)
                    if tgt is not None:
                        b.relation(b.tok2obj[tok.head.i], label, tgt, toks, dynamic=False)
        return TextualSceneGraph(text=text, graph=b.graph)

    def _is_entity_head(self, tok) -> bool:
        if tok.dep_ == "compound":
            return False
        if tok.pos_ in NOUN_POS:
            if _lemma(tok) in QUANTIFIER_NOUNS and _of_object(tok) is not None:
                return False
            if _lemma(tok) in PART_NOUNS and tok.head.dep_ == "prep" and _of_object(tok) is not None:
                return False
            return True
        if tok.pos_ == "PRON" and self.map_pronouns and tok.lower_ in PRONOUN_MAP:
            return True
        return False


class _GraphBuilder:
    def __init__(self, text: str, parser: TSGParser):
        self.text = text
        self.p = parser
        self.graph = SceneGraph()
        self.tok2obj: Dict[int, int] = {}
        self.label2obj: Dict[str, int] = {}
        self.rel_keys: Dict[Tuple[int, str, Optional[int]], int] = {}
        self.adv_nodes: Dict[Tuple[int, ...], int] = {}

    def entity(self, tok) -> Optional[int]:
        tok = _resolve_entity(tok)
        if tok is None:
            return None
        if tok.i in self.tok2obj:
            return self.tok2obj[tok.i]
        if tok.pos_ == "PRON":
            if not self.p.map_pronouns or tok.lower_ not in PRONOUN_MAP:
                return None
            label, toks = PRONOUN_MAP[tok.lower_], [tok]
        elif tok.pos_ in NOUN_POS:
            comps = _compounds(tok)
            toks = comps + [tok]
            label = " ".join([t.lower_ for t in comps] + [_lemma(tok)])
        else:
            return None
        if self.p.merge_same_label and label in self.label2obj:
            nid = self.label2obj[label]
        else:
            nid = self.graph.add_node("object", label, span=_span(toks))
            self.label2obj[label] = nid
        self.tok2obj[tok.i] = nid
        for amod_toks in _attribute_tokens(tok):
            lab = " ".join(t.lower_ for t in amod_toks)
            aid = self.graph.add_node("attribute", lab, span=_span(amod_toks))
            self.graph.add_edge(nid, aid, "attr")
        return nid

    def relation(self, subj: Optional[int], label: str, obj: Optional[int], toks, dynamic: bool,
                 adverbs: Sequence[Sequence] = ()) -> Optional[int]:
        if subj is None and obj is None:
            return None
        key = (subj, label, obj)
        if key in self.rel_keys:
            rid = self.rel_keys[key]
        else:
            rid = self.graph.add_node("relation", label, span=_span(toks), dynamic=dynamic)
            self.rel_keys[key] = rid
            if subj is not None:
                self.graph.add_edge(subj, rid, "subj")
            if obj is not None:
                self.graph.add_edge(rid, obj, "obj")
        if self.p.keep_adverbs:
            for adv_toks in adverbs:
                key = tuple(t.i for t in adv_toks)
                if key not in self.adv_nodes:
                    lab = " ".join(t.lower_ for t in adv_toks)
                    self.adv_nodes[key] = self.graph.add_node("adverb", lab, span=_span(adv_toks))
                self.graph.add_edge(rid, self.adv_nodes[key], "adv")
        return rid

    def predicate(self, verb) -> None:
        subjects, objects = self._subjects(verb), []
        passive_subj = [c for c in verb.children if c.dep_ in PASS_SUBJ_DEPS]
        for c in verb.children:
            if c.dep_ in OBJ_DEPS and verb.pos_ == "VERB":
                objects.extend(_conjuncts(c))
        if passive_subj:
            agents = [gc for c in verb.children if c.dep_ == "agent" for gc in c.children if gc.dep_ == "pobj"]
            objects = [t for s in passive_subj for t in _conjuncts(s)]
            subjects = [t for a in agents for t in _conjuncts(a)]
        particles = [c for c in verb.children if c.dep_ == "prt" or
                     (c.dep_ == "advmod" and c.lower_ in PARTICLE_ADVERBS)]
        adverbs = _adverb_phrases(verb)
        base_label = " ".join([_lemma(verb)] + [p.lower_ for p in sorted(particles, key=lambda t: t.i)])
        base_toks = [verb] + particles
        subj_ids = [s for s in (self.entity(t) for t in subjects) if s is not None] or [None]
        dynamic = verb.pos_ == "VERB"
        made = False
        if verb.pos_ == "VERB":
            for o in objects:
                oid = self.entity(o)
                if oid is None:
                    continue
                for sid in subj_ids:
                    if sid is not None and sid != oid:
                        self.relation(sid, base_label, oid, base_toks, dynamic, adverbs)
                        made = True
        for prep, prefix in _verb_preps(verb):
            for pobj, plabel, ptoks in _prep_objects(prep):
                if prefix is not None:
                    plabel, ptoks = f"{prefix.lower_} {plabel}", [prefix] + ptoks
                oid = self.entity(pobj)
                if oid is None:
                    continue
                label = f"{base_label} {plabel}" if verb.pos_ == "VERB" else plabel
                for sid in subj_ids:
                    if sid is not None and sid != oid:
                        self.relation(sid, label, oid, base_toks + ptoks, dynamic, adverbs)
                        made = True
        if not made and verb.pos_ == "VERB":
            for sid in subj_ids:
                if sid is not None:
                    self.relation(sid, base_label, None, base_toks, dynamic, adverbs)
        if verb.pos_ == "AUX":
            for c in verb.children:
                if c.dep_ in ("acomp",):
                    for sid in subj_ids:
                        if sid is not None:
                            for a in _conjuncts(c):
                                aid = self.graph.add_node("attribute", a.lower_, span=_span([a]))
                                self.graph.add_edge(sid, aid, "attr")

    def _subjects(self, verb) -> List:
        subj = [t for c in verb.children if c.dep_ in SUBJ_DEPS for t in _conjuncts(c)]
        subj = [s for s in subj if s.pos_ != "PRON" or s.lower_ in PRONOUN_MAP]
        if subj:
            return subj
        if verb.dep_ in ("acl", "relcl") and verb.head.pos_ in NOUN_POS | {"PRON"}:
            return [verb.head]
        if verb.dep_ in ("conj", "xcomp", "advcl", "ccomp") and verb.head is not verb:
            if verb.head.pos_ in ("VERB", "AUX"):
                return self._subjects(verb.head)
        if verb.dep_ == "pcomp" and verb.head.head is not None and verb.head.head.pos_ in ("VERB", "AUX"):
            return self._subjects(verb.head.head)
        return []


# --------------------------------------------------------------------------- utils
def _span(toks) -> Tuple[int, int]:
    return (min(t.idx for t in toks), max(t.idx + len(t.text) for t in toks))


def _conjuncts(tok) -> List:
    out = [tok]
    for c in tok.children:
        if c.dep_ == "conj":
            out.extend(_conjuncts(c))
    return out


def _compounds(tok) -> List:
    comps = []
    for c in tok.children:
        if (c.dep_ == "compound" and c.i < tok.i and c.pos_ in NOUN_POS
                and c.lower_ not in COLOR_WORDS):
            comps.extend(_compounds(c) + [c])
    return sorted(comps, key=lambda t: t.i)


def _of_object(tok):
    for c in tok.children:
        if c.dep_ == "prep" and c.lower_ == "of":
            for gc in c.children:
                if gc.dep_ == "pobj":
                    return gc
    return None


def _resolve_entity(tok):
    seen = 0
    while tok is not None and seen < 4:
        seen += 1
        low = _lemma(tok)
        if tok.pos_ in NOUN_POS and low in QUANTIFIER_NOUNS:
            nxt = _of_object(tok)
            if nxt is None:
                return tok
            tok = nxt
            continue
        return tok
    return tok


def _attribute_tokens(tok) -> List[List]:
    out = []
    for c in tok.children:
        if c.dep_ in ("amod", "nummod") or (c.dep_ == "compound" and c.i < tok.i and
                                             (c.pos_ == "ADJ" or c.lower_ in COLOR_WORDS)):
            for a in _conjuncts(c):
                mods = [g for g in a.children if g.dep_ == "advmod" and g.lower_ not in DISCOURSE_ADVERBS]
                out.append(sorted(mods + [a], key=lambda t: t.i))
    return out


def _verb_preps(verb):
    """Prepositions attached to a verb, also through an adverb ("next to", "fast across")."""
    for c in verb.children:
        if c.dep_ == "prep":
            yield c, None
        elif c.dep_ == "advmod":
            for gc in c.children:
                if gc.dep_ == "prep":
                    yield gc, (c if c.lower_ in PREP_ADVERBS else None)


def _adverb_phrases(verb) -> List[List]:
    out = []
    for c in verb.children:
        if c.dep_ in ("advmod", "npadvmod") and c.tag_ != "WRB":
            low = c.lower_
            if low in PARTICLE_ADVERBS or low in DISCOURSE_ADVERBS or low in PREP_ADVERBS:
                continue
            if c.pos_ not in ("ADV", "ADJ"):
                continue
            mods = [g for g in c.children if g.dep_ == "advmod" and g.lower_ not in ("not", "n't")]
            out.append(sorted(mods + [c], key=lambda t: t.i))
    return out


def _prep_objects(prep) -> Iterable[Tuple[object, str, List]]:
    """Yield ``(object_token, preposition_label, tokens)`` for a ``prep`` token.

    Handles multi-word prepositions such as "next to", "in front of" and "on top of".
    """
    label_toks = [prep]
    for c in prep.children:
        if c.dep_ == "pobj":
            if _lemma(c) in PART_NOUNS and _of_object(c) is not None:
                inner = _of_object(c)
                toks = label_toks + [c] + [t for t in c.children if t.dep_ == "prep" and t.lower_ == "of"]
                lab = " ".join(t.lower_ for t in sorted(toks, key=lambda t: t.i))
                for o in _conjuncts(inner):
                    yield o, lab, toks
            else:
                for o in _conjuncts(c):
                    yield o, prep.lower_, label_toks
        elif c.dep_ == "prep":
            for o, lab, toks in _prep_objects(c):
                yield o, f"{prep.lower_} {lab}", label_toks + toks
        elif c.dep_ == "pcomp" and c.pos_ == "ADP":
            for o, lab, toks in _prep_objects(c):
                yield o, f"{prep.lower_} {lab}", label_toks + toks
