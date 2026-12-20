"""Hybrid retrieval benchmark: BM25, LSA dense, RRF fusion and a lexical reranker."""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .pdf import fast_text_lines

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*")
_CODE_RE = re.compile(r"\b[a-z]{1,4}-\d{2,4}\b")
_STOPWORDS = {
    "the", "a", "an", "of", "for", "to", "in", "on", "and", "or", "is", "are", "was", "were",
    "what", "which", "who", "whom", "how", "does", "do", "did", "must", "should", "be", "been",
    "at", "by", "with", "from", "that", "this", "these", "those", "as", "it", "its", "their",
    "have", "has", "had", "many", "much", "between", "above", "below", "under", "per", "than",
    "then", "into", "there", "here", "any", "all", "can", "could", "would", "will", "may", "might",
    "about", "over", "each", "more", "most", "other", "such", "no", "not", "only", "same", "so",
    "too", "very", "just", "also", "if", "but", "we", "you", "they", "he", "she", "i", "my", "our",
}
_FOOTER_RE = re.compile(r"^Northwind NX Series Technical Manual - MAN-NX-2026 Rev 4\.2 Page \d+$")
_SECTION_HEADING_RE = re.compile(r"^\d+\.\d+ Model Specifications - NX-\d+ / NX-\d+$")
_CHAPTER_HEADING_RE = re.compile(r"^Chapter \d+ - .+$")


@dataclass
class Chunk:
    id: str
    doc_id: str
    heading: str
    text: str
    page_start: int
    page_end: int
    tokens: list[str] = field(default_factory=list)


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        toks = [t for t in toks if t not in _STOPWORDS]
    return toks


def _split_long_section(heading: str, lines: list[tuple[int, str]], doc_id: str, start_idx: int, max_words: int = 260, overlap: int = 30) -> list[Chunk]:
    words_n = sum(len(ln.split()) for _, ln in lines)
    if words_n <= max_words:
        text = heading + "\n" + "\n".join(ln for _, ln in lines)
        return [Chunk(id=f"{doc_id}#c{start_idx:04d}", doc_id=doc_id, heading=heading, text=text,
                      page_start=lines[0][0] if lines else 0, page_end=lines[-1][0] if lines else 0)]
    # split on word boundaries with overlap
    flat: list[tuple[str, int]] = []
    for pg, ln in lines:
        for w in ln.split():
            flat.append((w, pg))
    chunks: list[Chunk] = []
    step = max(1, max_words - overlap)
    pos = 0
    k = start_idx
    while pos < len(flat):
        window = flat[pos:pos + max_words]
        text = heading + "\n" + " ".join(w for w, _ in window)
        chunks.append(Chunk(id=f"{doc_id}#c{k:04d}", doc_id=doc_id, heading=heading, text=text,
                            page_start=window[0][1], page_end=window[-1][1]))
        k += 1
        if pos + max_words >= len(flat):
            break
        pos += step
    return chunks


def chunk_manual(path: str | Path, doc_id: str = "technical_manual") -> list[Chunk]:
    """Section-aware chunker over the fast text extraction of the long manual."""
    lines = [(pg, ln) for pg, ln in fast_text_lines(path) if not _FOOTER_RE.match(ln)]
    chunks: list[Chunk] = []
    heading = "Front Matter"
    buf: list[tuple[int, str]] = []
    counter = 0

    def flush() -> None:
        nonlocal buf, counter
        body = [(pg, ln) for pg, ln in buf if ln.strip()]
        if body:
            new = _split_long_section(heading, body, doc_id, counter)
            chunks.extend(new)
            counter += len(new)
        buf = []

    for pg, ln in lines:
        if _SECTION_HEADING_RE.match(ln) or _CHAPTER_HEADING_RE.match(ln):
            flush()
            heading = ln
            continue
        buf.append((pg, ln))
    flush()
    for ch in chunks:
        ch.tokens = tokenize(ch.text)
    return chunks


# --------------------------------------------------------------------------- #
# Retrieval models
# --------------------------------------------------------------------------- #
class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = len(docs_tokens)
        self.doc_freqs = [Counter(toks) for toks in docs_tokens]
        self.doc_len = [len(toks) for toks in docs_tokens]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0
        df: Counter = Counter()
        for toks in docs_tokens:
            df.update(set(toks))
        self.idf = {t: math.log(1.0 + (self.n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.default_idf = math.log(1.0 + (self.n + 0.5) / 0.5)

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float64)
        q = Counter(query_tokens)
        for i in range(self.n):
            freqs = self.doc_freqs[i]
            dl = self.doc_len[i]
            s = 0.0
            for t, qf in q.items():
                f = freqs.get(t, 0)
                if not f:
                    continue
                idf = self.idf.get(t, self.default_idf)
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / (self.avgdl or 1.0))
                s += idf * (f * (self.k1 + 1.0) / denom) * qf
            out[i] = s
        return out


class LSA:
    """TF-IDF followed by truncated SVD (LSA dense vectors). Deterministic, numpy only."""

    def __init__(self, docs_tokens: list[list[str]], dim: int = 64):
        self.n = len(docs_tokens)
        df: Counter = Counter()
        for toks in docs_tokens:
            df.update(set(toks))
        self.vocab = {t: i for i, (t, c) in enumerate(sorted(df.items())) if c >= 1}
        self.idf = np.zeros(len(self.vocab), dtype=np.float64)
        for t, i in self.vocab.items():
            self.idf[i] = math.log((1.0 + self.n) / (1.0 + df[t])) + 1.0
        self.dim = min(dim, max(1, min(self.n, len(self.vocab)) - 1)) if self.n > 1 else 1
        X = np.zeros((self.n, len(self.vocab)), dtype=np.float64)
        for i, toks in enumerate(docs_tokens):
            tf = Counter(toks)
            for t, c in tf.items():
                j = self.vocab.get(t)
                if j is not None:
                    X[i, j] = (1.0 + math.log(c)) * self.idf[j]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        Xn = X / norms
        if self.n >= 2 and Xn.shape[1] >= 2:
            U, S, Vt = np.linalg.svd(Xn, full_matrices=False)
            d = self.dim
            self.doc_vecs = U[:, :d] * S[:d]
            self.Vt = Vt[:d]
        else:
            self.doc_vecs = Xn
            self.Vt = np.eye(Xn.shape[1])
        # normalise doc vectors for cosine similarity
        vn = np.linalg.norm(self.doc_vecs, axis=1, keepdims=True)
        vn[vn == 0] = 1.0
        self.doc_vecs = self.doc_vecs / vn

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        q = np.zeros(len(self.vocab), dtype=np.float64)
        tf = Counter(query_tokens)
        for t, c in tf.items():
            j = self.vocab.get(t)
            if j is not None:
                q[j] = (1.0 + math.log(c)) * self.idf[j]
        qv = q @ self.Vt.T
        qn = np.linalg.norm(qv)
        if qn == 0:
            return np.zeros(self.n, dtype=np.float64)
        return self.doc_vecs @ (qv / qn)


def rank_from_scores(scores: np.ndarray) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))


def rrf_fuse(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> tuple[list[int], list[float]]:
    n = len(rankings[0]) if rankings else 0
    acc = [0.0] * n
    if weights is None:
        weights = [1.0] * len(rankings)
    for ranking, w in zip(rankings, weights):
        for r, idx in enumerate(ranking, start=1):
            acc[idx] += w / (k + r)
    order = sorted(range(n), key=lambda i: (-acc[i], i))
    return order, acc


class Reranker:
    """Lightweight lexical reranker over fused candidates.

    Signals: IDF-weighted query coverage, heading match, exact entity/code match,
    bigram overlap and term proximity (tight spans of matched query terms).
    """

    def __init__(self, chunks: list[Chunk], idf: dict[str, float], default_idf: float):
        self.chunks = chunks
        self.idf = idf
        self.default_idf = default_idf
        self.heading_tokens = [set(t for t in tokenize(ch.heading) if not any(c.isdigit() for c in t)) for ch in chunks]
        self.bigrams = []
        for ch in chunks:
            toks = ch.tokens
            self.bigrams.append(Counter(zip(toks, toks[1:])))

    def _idf(self, t: str) -> float:
        return self.idf.get(t, self.default_idf)

    def score(self, query: str, query_tokens: list[str], idx: int) -> float:
        ch = self.chunks[idx]
        toks = ch.tokens
        if not query_tokens:
            return 0.0
        q = list(dict.fromkeys(query_tokens))
        tok_set = set(toks)
        matched = [t for t in q if t in tok_set]
        total_w = sum(self._idf(t) for t in q) or 1.0
        coverage = sum(self._idf(t) for t in matched) / total_w
        head = self.heading_tokens[idx]
        head_cov = sum(self._idf(t) for t in q if t in head and not any(c.isdigit() for c in t)) / total_w
        q_lower = query.lower()
        codes = _CODE_RE.findall(q_lower)
        text_lower = ch.text.lower()
        code_hits = sum(1 for c in codes if c in text_lower)
        code_pen = 0.0
        if codes:
            code_pen = code_hits / len(codes) - (0.0 if code_hits == len(codes) else 0.45)
        q_bigrams = list(zip(q, q[1:]))
        bigram_cov = 0.0
        if q_bigrams:
            bg = self.bigrams[idx]
            bigram_cov = sum(1 for a, b in q_bigrams if bg.get((a, b), 0) > 0) / len(q_bigrams)
        # proximity: shortest window containing the most distinct matched query terms
        positions = []
        pos_map = {}
        for pos, t in enumerate(toks):
            if t in matched:
                positions.append((pos, t))
                pos_map.setdefault(t, []).append(pos)
        prox = 0.0
        if positions:
            need = len(set(matched))
            best_span = None
            left = 0
            seen: Counter = Counter()
            have = 0
            for right in range(len(positions)):
                t = positions[right][1]
                if seen[t] == 0:
                    have += 1
                seen[t] += 1
                while have == need:
                    span = positions[right][0] - positions[left][0] + 1
                    if best_span is None or span < best_span:
                        best_span = span
                    lt = positions[left][1]
                    seen[lt] -= 1
                    if seen[lt] == 0:
                        have -= 1
                    left += 1
            if best_span:
                prox = min(1.0, need / (need + math.log1p(best_span / max(1, need)) - 1.0 + 1e-9) * 0.9 + 0.1)
        return 0.46 * coverage + 0.18 * head_cov + 0.14 * bigram_cov + 0.22 * prox + 0.55 * code_pen


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], lsa_dim: int = 64, rrf_k: int = 60, dense_weight: float = 0.5):
        self.chunks = chunks
        self.docs_tokens = [ch.tokens for ch in chunks]
        self.bm25 = BM25(self.docs_tokens)
        self.lsa = LSA(self.docs_tokens, dim=lsa_dim)
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.reranker = Reranker(chunks, self.bm25.idf, self.bm25.default_idf)
        self.n = len(chunks)

    def bm25_ranking(self, query: str) -> list[int]:
        return rank_from_scores(self.bm25.scores(tokenize(query)))

    def dense_ranking(self, query: str) -> list[int]:
        return rank_from_scores(self.lsa.scores(tokenize(query)))

    def hybrid_rrf(self, query: str) -> list[int]:
        order, _ = rrf_fuse(
            [self.bm25_ranking(query), self.dense_ranking(query)],
            k=self.rrf_k, weights=[1.0, self.dense_weight],
        )
        return order

    def hybrid_rerank(self, query: str, cand_k: int = 30) -> list[int]:
        rrf = self.hybrid_rrf(query)
        candidates = rrf[:cand_k]
        q_tokens = tokenize(query)
        scored = [(self.reranker.score(query, q_tokens, idx), idx) for idx in candidates]
        scored.sort(key=lambda x: (-x[0], x[1]))
        reranked = [idx for _, idx in scored]
        rest = [idx for idx in rrf[cand_k:]]
        return reranked + rest


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def recall_at_k(ranked: list[int], gold: set[int], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ranked[:k]) & gold) / len(gold)


def mrr(ranked: list[int], gold: set[int]) -> float:
    for r, idx in enumerate(ranked, start=1):
        if idx in gold:
            return 1.0 / r
    return 0.0


def ndcg_at_k(ranked: list[int], gold: set[int], k: int) -> float:
    if not gold:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 2) for r, idx in enumerate(ranked[:k]) if idx in gold)
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(k, len(gold))))
    return dcg / idcg if idcg else 0.0


CONFIGS = ("bm25", "dense_lsa", "hybrid_rrf", "hybrid_rerank")


def run_rag_eval(
    manual_path: str | Path,
    qa: list[dict[str, Any]],
    doc_id: str = "technical_manual",
    lsa_dim: int = 64,
    cand_k: int = 30,
) -> dict[str, Any]:
    t_chunk = time.perf_counter()
    chunks = chunk_manual(manual_path, doc_id=doc_id)
    chunk_time = (time.perf_counter() - t_chunk) * 1000.0
    t_build = time.perf_counter()
    retr = HybridRetriever(chunks, lsa_dim=lsa_dim)
    build_time = (time.perf_counter() - t_build) * 1000.0
    by_heading: dict[str, list[int]] = {}
    for i, ch in enumerate(chunks):
        by_heading.setdefault(ch.heading, []).append(i)

    per_query: list[dict[str, Any]] = []
    missing_gold = 0
    for item in qa:
        gold_idx: set[int] = set()
        for h in item.get("gold_sections", []):
            for idx in by_heading.get(h, []):
                gold_idx.add(idx)
        if not gold_idx:
            missing_gold += 1
            continue
        q = item["question"]
        timings = {}
        t0 = time.perf_counter()
        bm = retr.bm25_ranking(q)
        t1 = time.perf_counter()
        dn = retr.dense_ranking(q)
        t2 = time.perf_counter()
        hy = retr.hybrid_rrf(q)
        t3 = time.perf_counter()
        rr = retr.hybrid_rerank(q, cand_k=cand_k)
        t4 = time.perf_counter()
        timings = {
            "bm25": (t1 - t0) * 1000.0,
            "dense_lsa": (t2 - t1) * 1000.0,
            "hybrid_rrf": (t2 - t0) * 1000.0 + (t3 - t2) * 0.0,
            "hybrid_rerank": (t4 - t0) * 1000.0,
        }
        rankings = {"bm25": bm, "dense_lsa": dn, "hybrid_rrf": hy, "hybrid_rerank": rr}
        row = {"id": item["id"], "kind": item.get("kind", "fact"), "n_gold": len(gold_idx), "configs": {}}
        for name, ranked in rankings.items():
            row["configs"][name] = {
                "recall@5": round(recall_at_k(ranked, gold_idx, 5), 4),
                "recall@10": round(recall_at_k(ranked, gold_idx, 10), 4),
                "mrr": round(mrr(ranked, gold_idx), 4),
                "ndcg@10": round(ndcg_at_k(ranked, gold_idx, 10), 4),
                "first_gold_rank": next((r for r, idx in enumerate(ranked, start=1) if idx in gold_idx), None),
                "top_ids": [chunks[i].id for i in ranked[:5]],
            }
            row["configs"][name]["times_ms"] = timings[name]
        per_query.append(row)

    def agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in CONFIGS:
            n = len(rows)
            if not n:
                out[name] = {}
                continue
            block = {}
            for m in ("recall@5", "recall@10", "mrr", "ndcg@10"):
                block[m] = round(sum(r["configs"][name][m] for r in rows) / n, 4)
            block["latency_ms_mean"] = round(sum(r["configs"][name]["times_ms"] for r in rows) / n, 2)
            out[name] = block
        return out

    kinds = sorted({r["kind"] for r in per_query})
    result = {
        "corpus": {
            "manual": str(Path(manual_path).name),
            "chunks": len(chunks),
            "vocab": len(retr.lsa.vocab),
            "lsa_dim": retr.lsa.dim,
            "rrf_dense_weight": retr.dense_weight,
            "chunk_build_ms": round(chunk_time, 1),
            "index_build_ms": round(build_time, 1),
        },
        "qa": {"total": len(qa), "evaluated": len(per_query), "missing_gold": missing_gold,
               "by_kind": {k: sum(1 for r in per_query if r["kind"] == k) for k in kinds}},
        "configs": CONFIGS,
        "results": agg(per_query),
        "by_kind": {k: agg([r for r in per_query if r["kind"] == k]) for k in kinds},
        "per_query": per_query,
    }
    return result
