"""Knowledge base: parsing of the real rules file, chunking, citations, index cache, retrieval (fake + real embedder)."""

import numpy as np
import pytest

from genai import rag
from genai.rag import KnowledgeBase, parse_rules, default_rules_path

TEXT = open(default_rules_path(), encoding="utf-8").read()


def fake_embed(texts):
    """Bag-of-words hashing: deterministic, shares-words = similar. Enough to test plumbing, not model quality."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, hash(w.strip(".,;:()\"'")) % 64] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def test_one_chunk_per_rule_with_metadata():
    rules, sources = parse_rules(TEXT)
    assert [r.id for r in rules] == [f"R{i:02d}" for i in range(1, 21)] + ["R22"]   # R21 lives in the system prompt
    assert len(sources) == 13 and set(sources) == {f"S{i}" for i in range(1, 14)}
    r01 = rules[0]
    assert (r01.category, r01.applies_to, r01.zones, r01.leans) == ("concealment", "customer", ["shelf"], "theft")
    assert r01.rule.startswith("A customer takes an unpaid item") and r01.source_keys == ["S3", "S4", "S5"]
    assert all(r.rule and r.category and r.applies_to and r.sources for r in rules)


def test_source_keys_all_resolve():
    rules, sources = parse_rules(TEXT)
    assert {k for r in rules for k in r.source_keys} <= set(sources)


def test_retrieve_returns_citations_and_ranking(tmp_path):
    kb = KnowledgeBase(embed=fake_embed, index_path=tmp_path / "i.npz")
    hit = kb.retrieve("customer opens a product box or blister pack and removes the contents", k=3)[0]
    assert hit["id"] == "R03" and hit["score"] > 0.3
    assert set(hit["citations"]) == {"S3"} and "Clarke" in hit["citations"]["S3"]
    assert len(kb.retrieve("x", k=5)) == 5 and kb.retrieve("x", k=0) == []


def test_index_is_cached_and_rebuilt_on_change(tmp_path):
    calls = []
    def counting(texts):
        calls.append(len(texts)); return fake_embed(texts)
    p, idx = tmp_path / "rules.md", tmp_path / "i.npz"
    p.write_text(TEXT, encoding="utf-8")
    KnowledgeBase(p, counting, idx); KnowledgeBase(p, counting, idx)
    assert calls == [21]                                  # second load reused the index
    p.write_text(TEXT.replace("pocket", "trouser pocket", 1), encoding="utf-8")
    KnowledgeBase(p, counting, idx)
    assert calls == [21, 21]                              # wording changed -> rebuilt


def test_real_embedder_finds_the_right_rule(tmp_path):
    pytest.importorskip("sentence_transformers")
    kb = KnowledgeBase(index_path=tmp_path / "i.npz")
    try:
        top = lambda q, k: [h["id"] for h in kb.retrieve(q, k)]
        walk, cabinet, pocket = (top("person walks out of the shop without paying", 1), top("staff opens the controlled drug cabinet", 1),
                                 top("person puts an item from the shelf into their coat pocket", 5))
    except OSError:
        pytest.skip("embedding model not downloadable here")
    assert walk == ["R02"] and cabinet == ["R15"]
    assert "R01" in pocket   # only top-5: R19 (normal, pockets) and R16 (staff) score as high; the model is small


def test_role_filter_and_payment_query(tmp_path):
    kb = KnowledgeBase(embed=fake_embed, index_path=tmp_path / "i.npz")
    assert {h["applies_to"] for h in kb.retrieve("opens the controlled drug cabinet", k=21, role="customer")} == {"customer"}
    assert len(kb.retrieve("x", k=30)) == 21                      # no role -> no filter
    ev = lambda *ks: {"person": {"role": "customer"}, "events": [{"kind": k} for k in ks]}
    assert rag.query_from_history(ev("shelf_contact", "transaction_completed")).endswith("Nothing was hidden before paying.")
    assert "after paying" in rag.query_from_history(ev("transaction_completed", "hand_to_pocket"))
    assert "hidden" not in rag.query_from_history(ev("shelf_contact", "hand_to_pocket", "transaction_completed"))
