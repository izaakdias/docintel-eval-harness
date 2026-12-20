"""Optional LLM answer + judge evaluation over any OpenAI-compatible chat endpoint.

Works with a hosted API or a local llama.cpp server (``llama-server --port 8080``).
Logs prompt/completion tokens, latency and estimated cost for every call.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from .retrieval import HybridRetriever, chunk_manual


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key: str = "local"
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    temperature: float = 0.0
    max_tokens: int = 160
    timeout_s: float = 180.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        base_url = os.environ.get("DOCINTEL_LLM_BASE_URL", "").rstrip("/")
        model = os.environ.get("DOCINTEL_LLM_MODEL", "")
        if not base_url or not model:
            raise RuntimeError(
                "Set DOCINTEL_LLM_BASE_URL (e.g. http://127.0.0.1:8080/v1) and DOCINTEL_LLM_MODEL "
                "to run the LLM judge evaluation."
            )
        return cls(
            base_url=base_url,
            model=model,
            api_key=os.environ.get("DOCINTEL_LLM_API_KEY", "local"),
            price_in_per_m=float(os.environ.get("DOCINTEL_PRICE_IN_PER_M", "0") or 0),
            price_out_per_m=float(os.environ.get("DOCINTEL_PRICE_OUT_PER_M", "0") or 0),
            temperature=float(os.environ.get("DOCINTEL_LLM_TEMPERATURE", "0") or 0),
            max_tokens=int(os.environ.get("DOCINTEL_LLM_MAX_TOKENS", "160") or 160),
        )


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model: str

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        local = any(host in cfg.base_url for host in ("127.0.0.1", "localhost", "[::1]"))
        self.http = httpx.Client(
            base_url=cfg.base_url, timeout=cfg.timeout_s,
            headers={"Authorization": f"Bearer {cfg.api_key}"}, trust_env=not local,
        )
        self.calls: list[dict[str, Any]] = []

    def close(self) -> None:
        self.http.close()

    def chat(self, system: str, user: str, max_tokens: int | None = None, tag: str = "") -> LLMResponse:
        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "stream": False,
        }
        t0 = time.perf_counter()
        resp = self.http.post("/chat/completions", json=payload)
        latency = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        data = resp.json()
        text = (data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
        usage = data.get("usage", {}) or {}
        out = LLMResponse(
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            latency_ms=round(latency, 2),
            model=str(data.get("model", self.cfg.model)),
        )
        cost = (out.prompt_tokens * self.cfg.price_in_per_m + out.completion_tokens * self.cfg.price_out_per_m) / 1_000_000.0
        self.calls.append({"tag": tag, **asdict(out), "cost_usd": cost})
        return out


ANSWER_SYSTEM = (
    "You answer questions about a technical manual using ONLY the provided context. "
    "Reply with the shortest exact answer, including units or model codes when asked. "
    "If the context does not contain the answer, reply exactly: INSUFFICIENT_CONTEXT"
)

JUDGE_SYSTEM = (
    "You grade an answer against a reference answer for a question. "
    "Return ONLY a JSON object with keys verdict (\"correct\" or \"incorrect\"), score (1 or 0) and "
    "reason (one short sentence). Treat equivalent units or formatting as correct; an answer that "
    "contradicts the reference or omits a required model code is incorrect."
)


def parse_judge_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {"verdict": "incorrect", "score": 0, "reason": "judge did not return JSON"}
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"verdict": "incorrect", "score": 0, "reason": "judge JSON parse error"}
    verdict = str(obj.get("verdict", "incorrect")).lower()
    score = 1 if (verdict == "correct" or obj.get("score") == 1) else 0
    return {"verdict": "correct" if score else "incorrect", "score": score, "reason": str(obj.get("reason", ""))[:300]}


def build_context(chunks, top_ids: list[str], max_chars: int = 7800) -> str:
    by_id = {c.id: c for c in chunks}
    parts: list[str] = []
    used = 0
    for cid in top_ids:
        ch = by_id.get(cid)
        if ch is None:
            continue
        block = f"[{ch.id}] {ch.heading}\n{ch.text}\n"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts)


def _norm_answer(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", " ", text.lower()).strip()


def _answer_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", text.lower()) if t not in ("and", "or", "the", "is", "are")]


def deterministic_score(kind: str, gold: str, predicted: str) -> dict[str, Any]:
    """Deterministic grading against the synthetic gold answer (independent of the LLM judge)."""
    pred = predicted.strip()
    g_norm, p_norm = _norm_answer(gold), _norm_answer(pred)
    if kind in ("collision", "chapter_threshold"):
        g_codes = set(re.findall(r"nx-\d+", gold.lower()))
        p_codes = set(re.findall(r"nx-\d+", pred.lower()))
        correct = bool(g_codes) and p_codes == g_codes
        return {"correct": correct, "method": "model_code_set", "token_f1": None}
    g_toks, p_toks = _answer_tokens(gold), _answer_tokens(pred)
    if not g_toks or not p_toks:
        return {"correct": False, "method": "token_f1", "token_f1": 0.0}
    common = Counter(g_toks) & Counter(p_toks)
    overlap = sum(common.values())
    prec = overlap / len(p_toks)
    rec = overlap / len(g_toks)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    correct = f1 >= 0.9 or g_norm == p_norm or (g_norm in p_norm and len(g_toks) >= 2)
    return {"correct": bool(correct), "method": "token_f1", "token_f1": round(f1, 4)}


def run_llm_eval(
    manual_path: str,
    qa: list[dict[str, Any]],
    cfg: LLMConfig,
    limit: int = 20,
    top_k: int = 5,
    by_kind: dict[str, int] | None = None,
) -> dict[str, Any]:
    chunks = chunk_manual(manual_path)
    retr = HybridRetriever(chunks)
    by_id = {c.id: c for c in chunks}
    client = LLMClient(cfg)
    # Balanced subset across question kinds
    selected: list[dict[str, Any]] = []
    if by_kind:
        for kind, n in by_kind.items():
            selected.extend([q for q in qa if q.get("kind") == kind][:n])
    else:
        selected = qa[:limit]
    items: list[dict[str, Any]] = []
    try:
        for item in selected:
            q = item["question"]
            ranked_idx = retr.hybrid_rerank(q)[:top_k]
            top_ids = [chunks[i].id for i in ranked_idx]
            context = build_context(chunks, top_ids)
            ans = client.chat(ANSWER_SYSTEM, f"Context:\n{context}\n\nQuestion: {q}", max_tokens=cfg.max_tokens, tag=f"answer:{item['id']}")
            predicted = ans.text.strip()
            abstained = predicted.strip() == "INSUFFICIENT_CONTEXT" or not predicted
            judge = client.chat(
                JUDGE_SYSTEM,
                f"Question: {q}\nReference answer: {item['answer']}\nAnswer to grade: {predicted}",
                max_tokens=120,
                tag=f"judge:{item['id']}",
            )
            verdict = parse_judge_json(judge.text)
            det = deterministic_score(item.get("kind", "fact"), item["answer"], predicted)
            gold_ids = [i for i, ch in enumerate(chunks) if ch.heading in set(item.get("gold_sections", []))]
            retrieved_gold = bool(set(ranked_idx) & set(gold_ids))
            items.append({
                "id": item["id"], "kind": item.get("kind", "fact"), "question": q, "gold_answer": item["answer"],
                "predicted": predicted, "abstained": abstained, "retrieved_gold": retrieved_gold,
                "judge": verdict, "deterministic": det,
                "answer_call": {"prompt_tokens": ans.prompt_tokens, "completion_tokens": ans.completion_tokens, "latency_ms": ans.latency_ms},
                "judge_call": {"prompt_tokens": judge.prompt_tokens, "completion_tokens": judge.completion_tokens, "latency_ms": judge.latency_ms},
                "context_chunk_ids": top_ids,
            })
    finally:
        client.close()

    n = len(items)
    prompt_tokens = sum(i["answer_call"]["prompt_tokens"] + i["judge_call"]["prompt_tokens"] for i in items)
    completion_tokens = sum(i["answer_call"]["completion_tokens"] + i["judge_call"]["completion_tokens"] for i in items)
    answer_lat = [i["answer_call"]["latency_ms"] for i in items]
    judge_lat = [i["judge_call"]["latency_ms"] for i in items]
    total_cost = sum(c["cost_usd"] for c in client.calls)
    kinds = sorted({i["kind"] for i in items})

    def block(rows: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(rows)
        if not m:
            return {}
        det_ok = sum(1 for r in rows if r["deterministic"]["correct"])
        judge_ok = sum(1 for r in rows if r["judge"]["score"] == 1)
        fp = sum(1 for r in rows if r["judge"]["score"] == 1 and not r["deterministic"]["correct"])
        fn = sum(1 for r in rows if r["judge"]["score"] == 0 and r["deterministic"]["correct"])
        return {
            "n": m,
            "answer_accuracy": round(det_ok / m, 4),
            "judge_accuracy": round(judge_ok / m, 4),
            "judge_false_positives": fp,
            "judge_false_negatives": fn,
            "abstention_rate": round(sum(1 for r in rows if r["abstained"]) / m, 4),
            "retrieval_gold_rate": round(sum(1 for r in rows if r["retrieved_gold"]) / m, 4),
            "mean_answer_latency_ms": round(sum(r["answer_call"]["latency_ms"] for r in rows) / m, 1),
            "mean_judge_latency_ms": round(sum(r["judge_call"]["latency_ms"] for r in rows) / m, 1),
            "prompt_tokens": sum(r["answer_call"]["prompt_tokens"] + r["judge_call"]["prompt_tokens"] for r in rows),
            "completion_tokens": sum(r["answer_call"]["completion_tokens"] + r["judge_call"]["completion_tokens"] for r in rows),
        }

    det_ok = sum(1 for i in items if i["deterministic"]["correct"])
    judge_ok = sum(1 for i in items if i["judge"]["score"] == 1)
    fp = sum(1 for i in items if i["judge"]["score"] == 1 and not i["deterministic"]["correct"])
    fn = sum(1 for i in items if i["judge"]["score"] == 0 and i["deterministic"]["correct"])

    return {
        "endpoint": cfg.base_url,
        "model": cfg.model,
        "pricing_per_million_tokens": {"input_usd": cfg.price_in_per_m, "output_usd": cfg.price_out_per_m},
        "config": {"top_k": top_k, "temperature": cfg.temperature, "max_tokens": cfg.max_tokens, "retrieval": "hybrid_rerank"},
        "summary": {
            "n": n,
            "answer_accuracy": round(det_ok / n, 4) if n else 0.0,
            "judge_accuracy": round(judge_ok / n, 4) if n else 0.0,
            "judge_false_positives": fp,
            "judge_false_negatives": fn,
            "abstention_rate": round(sum(1 for i in items if i["abstained"]) / n, 4) if n else 0.0,
            "retrieval_gold_rate": round(sum(1 for i in items if i["retrieved_gold"]) / n, 4) if n else 0.0,
            "tokens": {"prompt": prompt_tokens, "completion": completion_tokens, "total": prompt_tokens + completion_tokens},
            "mean_prompt_tokens_per_question": round(prompt_tokens / n, 1) if n else 0.0,
            "mean_completion_tokens_per_question": round(completion_tokens / n, 1) if n else 0.0,
            "latency_ms": {
                "answer_mean": round(sum(answer_lat) / n, 1) if n else 0.0,
                "judge_mean": round(sum(judge_lat) / n, 1) if n else 0.0,
                "total_mean": round((sum(answer_lat) + sum(judge_lat)) / n, 1) if n else 0.0,
            },
            "cost_usd_total": round(total_cost, 6),
            "cost_usd_per_question": round(total_cost / n, 6) if n else 0.0,
        },
        "by_kind": {k: block([i for i in items if i["kind"] == k]) for k in kinds},
        "items": items,
    }
