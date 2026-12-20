import numpy as np
import pytest

from docintel.retrieval import (
    BM25, LSA, HybridRetriever, chunk_manual, mrr, ndcg_at_k, recall_at_k, rrf_fuse, tokenize,
)
from docintel.pipeline import run_rag_from_corpus


def test_tokenize_keeps_codes_and_numbers():
    toks = tokenize("Maximum operating pressure of NX-142 is 14.6 bar?")
    assert "nx-142" in toks
    assert "14.6" in toks
    assert "of" not in toks and "is" not in toks


def test_retrieval_metric_math():
    ranked = [5, 3, 1, 9, 7]
    gold = {1, 7}
    assert recall_at_k(ranked, gold, 3) == 0.5
    assert recall_at_k(ranked, gold, 5) == 1.0
    assert mrr(ranked, gold) == pytest.approx(1 / 3)
    # DCG = 1/log2(4) + 1/log2(6); IDCG = 1 + 1/log2(3)
    expected = (1 / np.log2(4) + 1 / np.log2(6)) / (1 + 1 / np.log2(3))
    assert ndcg_at_k(ranked, gold, 5) == pytest.approx(expected)


def test_bm25_scores_rank_relevant_doc_first():
    docs = [
        tokenize("maximum operating pressure nx-142 14.6 bar"),
        tokenize("bearing lubrication interval nx-142 400 hours"),
        tokenize("unrelated chapter about paint and storage"),
    ]
    bm25 = BM25(docs)
    scores = bm25.scores(tokenize("What is the maximum operating pressure of nx-142"))
    assert int(np.argmax(scores)) == 0


def test_lsa_dimensions_and_shapes():
    docs = [tokenize(f"pump model nx-{i} pressure {i} bar seal flush {i} l/min") for i in range(1, 9)]
    lsa = LSA(docs, dim=4)
    assert lsa.doc_vecs.shape == (8, 4)
    s = lsa.scores(tokenize("seal flush flow rate l/min"))
    assert s.shape == (8,)
    assert np.linalg.norm(lsa.doc_vecs, axis=1).max() == pytest.approx(1.0)


def test_rrf_prefers_agreement_between_rankers():
    a = [0, 1, 2, 3]
    b = [1, 0, 3, 2]
    order, _ = rrf_fuse([a, b], k=60)
    assert set(order[:2]) == {0, 1}
    weighted, _ = rrf_fuse([a, [3, 2, 1, 0]], k=60, weights=[1.0, 0.25])
    assert weighted[0] == 0


def test_chunker_emits_heading_chunks(small_corpus):
    chunks = chunk_manual(small_corpus / "technical_manual.pdf")
    assert len(chunks) > 0
    assert all(c.id.startswith("technical_manual#") for c in chunks)
    assert any("Model Specifications" in c.heading for c in chunks)
    assert all(c.tokens for c in chunks)


def test_rag_eval_on_small_corpus(small_corpus, qa_items):
    res = run_rag_from_corpus(small_corpus, lsa_dim=16)
    assert res["qa"]["evaluated"] == len(qa_items)
    assert res["qa"]["missing_gold"] == 0
    for name in res["configs"]:
        block = res["results"][name]
        assert 0.0 <= block["recall@5"] <= 1.0
        assert 0.0 <= block["ndcg@10"] <= 1.0
        assert block["latency_ms_mean"] >= 0.0
