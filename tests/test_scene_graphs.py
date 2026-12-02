import numpy as np

from finsta.sg.keyframes import extract_keyframes, kmeans
from finsta.sg.structures import DynamicSceneGraph, HolisticSceneGraph, SceneGraph, box_iou
from finsta.sg.tracking import build_temporal_coreference, tracks


def test_tsg_adverb_nodes(tsg_parser):
    g = tsg_parser.parse("A young man quickly drinks coffee and hastily sits down on a wooden bench.").graph
    trip = g.triplets()
    assert ("man", "drink", "coffee") in trip
    assert ("man", "sit down on", "bench") in trip
    adv = {g.nodes[g.attribute_owner(n.id)].label: n.label for n in g.nodes if n.type == "adverb"}
    assert adv == {"drink": "quickly", "sit down on": "hastily"}
    attrs = {n.label for n in g.nodes if n.type == "attribute"}
    assert {"young", "wooden"} <= attrs
    assert all(n.dynamic for n in g.nodes if n.type == "relation")


def test_tsg_without_adverbs():
    from finsta.sg.tsg_parser import TSGParser

    g = TSGParser(keep_adverbs=False).parse("a dog runs fast across the field").graph
    assert not [n for n in g.nodes if n.type == "adverb"]
    assert ("dog", "run across", "field") in g.triplets()


def test_tsg_multiword_preposition_and_passive(tsg_parser):
    g = tsg_parser.parse("A group of people are dancing happily next to a red car.").graph
    assert ("people", "dance next to", "car") in g.triplets()
    g = tsg_parser.parse("The cake was cut by a woman.").graph
    assert ("woman", "cut", "cake") in g.triplets()
    g = tsg_parser.parse("an orange ball slowly moves to the left").graph
    assert [n.label for n in g.nodes if n.type == "object"] == ["ball"]


def test_tsg_spans_point_to_text(tsg_parser):
    text = "a man is slowly riding a horse"
    tsg = tsg_parser.parse(text)
    for n in tsg.graph.nodes:
        s, e = n.span
        assert text[s:e]
    lab = {n.label for n in tsg.graph.nodes}
    assert "ride" in lab and "slowly" in lab


def _frame(boxes, labels):
    g = SceneGraph()
    for b, lab in zip(boxes, labels):
        o = g.add_node("object", lab, box=b)
        a = g.add_node("attribute", "red", box=b)
        g.add_edge(o, a, "attr")
    return g


def test_temporal_coreference_iou_and_propagation():
    f0 = _frame([[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9]], ["man", "dog"])
    f1 = _frame([[0.12, 0.1, 0.42, 0.4], [0.0, 0.0, 0.1, 0.1]], ["man", "dog"])
    r0 = f0.add_node("relation", "near")
    f0.add_edge(0, r0, "subj"); f0.add_edge(r0, 2, "obj")
    edges = build_temporal_coreference([f0, f1], gamma_d=0.6)
    assert (0, 0, 1, 0) in edges          # man tracked
    assert (0, 2, 1, 2) not in edges      # dog moved too far
    assert (0, 1, 1, 1) in edges          # attribute propagated along the man track
    assert box_iou([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0
    assert tracks(2, edges)[0][0] == (0, 0)


def test_greedy_one_to_one_matching():
    f0 = _frame([[0.1, 0.1, 0.5, 0.5]], ["man"])
    f1 = _frame([[0.1, 0.1, 0.5, 0.5], [0.11, 0.1, 0.51, 0.5]], ["man", "man"])
    edges = [e for e in build_temporal_coreference([f0, f1], 0.6, propagate=False)]
    assert len(edges) == 1


def test_keyframes_and_kmeans():
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, size=(60, 32, 32, 3), dtype=np.uint8)
    ts = np.arange(60) * 0.5
    idx = extract_keyframes(frames, ts, min_k=10, max_k=50, seconds_per_keyframe=2.0)
    assert 10 <= len(idx) <= 15 and np.all(np.diff(idx) > 0)
    x = np.concatenate([rng.normal(0, 0.1, (20, 2)), rng.normal(5, 0.1, (20, 2))])
    a, _ = kmeans(x, 2)
    assert len(set(a[:20])) == 1 and len(set(a[20:])) == 1 and a[0] != a[-1]


def test_hsg_roundtrip_and_label_fallback(tsg_parser):
    from finsta.sg.hsg import HSGBuilder

    tsg = tsg_parser.parse("a man rides a horse")
    f = _frame([[0.1, 0.1, 0.4, 0.9], [0.3, 0.4, 0.9, 0.9]], ["man", "horse"])
    f.timestamp = 0.0
    dsg = DynamicSceneGraph([f, _frame([[0.1, 0.1, 0.4, 0.9]], ["man"])])
    dsg.temporal_edges = build_temporal_coreference(dsg.frames)
    hsg = HSGBuilder(clip=None, gamma_c=0.5).build(tsg, dsg)
    linked = {(tsg.graph.nodes[a].label, dsg.frames[t].nodes[j].label) for a, t, j, _ in hsg.cross_edges}
    assert linked == {("man", "man"), ("horse", "horse")}
    assert all(t == 0 for _, t, _, _ in hsg.cross_edges)    # first occurrence only
    again = HolisticSceneGraph.from_dict(hsg.to_dict())
    assert again.to_dict() == hsg.to_dict()
