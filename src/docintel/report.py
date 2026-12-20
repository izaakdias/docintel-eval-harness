"""Render Markdown summary tables and a self-contained HTML report from result JSON files."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

FAILURE_DESCRIPTIONS = {
    "missed_field": "field absent from the extraction",
    "wrong_value_stale": "picked a superseded value (e.g. pre-amendment term)",
    "wrong_value": "incorrect value (e.g. OCR misread, wrong entity)",
    "missed_evidence": "value correct but no page/section evidence",
    "citation_not_in_source": "cited snippet could not be verified on the cited page",
    "wrong_locator": "valid snippet but wrong page and/or section",
    "missed_table": "table not found",
    "missed_row": "gold table row missing (e.g. continuation page lost)",
    "wrong_table_cell": "cell value differs from gold",
    "spurious_row": "extra row not present in gold",
    "table_row_unverified": "row cells could not be verified on the cited page",
    "table_row_wrong_locator": "row cited on wrong page/section",
}

METRIC_LABELS = {
    "field_value_accuracy": "Field value accuracy",
    "field_grounded_accuracy": "Field grounded accuracy (value + verified evidence + right page/section)",
    "table_row_f1": "Table row F1 (exact rows)",
    "table_row_precision": "Table row precision",
    "table_row_recall": "Table row recall",
    "table_cell_accuracy": "Table cell accuracy",
    "table_grounded_row_accuracy": "Table grounded row accuracy",
}


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def _signed_pct(x: float) -> str:
    sign = "+" if x >= 0 else "-"
    return f"{sign}{abs(100.0 * x):.1f} pp"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def build_markdown(results: dict[str, Any]) -> str:
    v1 = results.get("eval_v1")
    v0 = results.get("eval_v0")
    comp = results.get("comparison")
    rag = results.get("rag")
    llm = results.get("llm_judge")
    gate = results.get("gate")
    parts: list[str] = []

    if v1 and v0 and comp:
        rows = []
        for key, label in METRIC_LABELS.items():
            d = comp["deltas"].get(key)
            if not d:
                continue
            rows.append([label, _pct(d["baseline"]), _pct(d["candidate"]), _signed_pct(d["delta"])])
        parts.append("### Extraction: naive baseline vs grounded pipeline\n")
        parts.append(_md_table(["Metric", "v0_naive", "v1_grounded", "Delta"], rows))
        parts.append("")
        dtypes = sorted(v1["by_doc_type"])
        rows = []
        for dt in dtypes:
            b = v1["by_doc_type"][dt]
            rows.append([
                dt, str(b["docs"]),
                _pct(b["fields"]["value_accuracy"]), _pct(b["fields"]["grounded_accuracy"]),
                _pct(b["tables"]["row_f1"]), _pct(b["tables"]["cell_accuracy"]),
                f"{b['latency_ms_mean']:.0f}",
            ])
        parts.append("### v1_grounded by document type\n")
        parts.append(_md_table(["Doc type", "Docs", "Field acc.", "Grounded acc.", "Table row F1", "Table cell acc.", "ms/doc"], rows))
        parts.append("")
        rows = []
        for label, d in comp["failures"].items():
            rows.append([f"`{label}`", str(d["baseline"]), str(d["candidate"]), d["status"]])
        parts.append("### Failure taxonomy (event counts)\n")
        parts.append(_md_table(["Failure label", "v0_naive", "v1_grounded", "Status"], rows))
        parts.append("")
    if gate:
        parts.append("### Regression gate\n")
        parts.append(f"**{'PASS' if gate['passed'] else 'FAIL'}** — " + ("; ".join(gate["reasons"]) if gate["reasons"] else "all floors and no-regression checks satisfied"))
        parts.append("")
    if rag:
        rows = []
        for name in rag["configs"]:
            b = rag["results"][name]
            rows.append([
                f"`{name}`", _pct(b["recall@5"]), _pct(b["recall@10"]), f"{b['mrr']:.3f}",
                f"{b['ndcg@10']:.3f}", f"{b['latency_ms_mean']:.2f}",
            ])
        parts.append(f"### Hybrid retrieval benchmark ({rag['corpus']['chunks']} chunks, {rag['qa']['evaluated']} questions over {rag['corpus']['pages']} pages)\n")
        parts.append(_md_table(["Retriever", "Recall@5", "Recall@10", "MRR", "nDCG@10", "ms/query"], rows))
        parts.append("")
        rows = []
        for kind in rag["by_kind"]:
            for name in rag["configs"]:
                b = rag["by_kind"][kind][name]
                if not b:
                    continue
                rows.append([kind, f"`{name}`", _pct(b["recall@5"]), f"{b['mrr']:.3f}", f"{b['ndcg@10']:.3f}"])
        parts.append("### Retrieval by question type\n")
        parts.append(_md_table(["Question type", "Retriever", "Recall@5", "MRR", "nDCG@10"], rows))
        parts.append("")
    if llm:
        s = llm["summary"]
        parts.append(f"### LLM answer + judge eval ({html.escape(llm['model'])}, n={s['n']})\n")
        parts.append(_md_table(
            ["Answer acc. (deterministic)", "Judge acc.", "Judge false positives", "Gold retrieved", "Tokens / question", "Latency / question (ms)", "Cost / question (USD)"],
            [[_pct(s["answer_accuracy"]), _pct(s["judge_accuracy"]), str(s["judge_false_positives"]), _pct(s["retrieval_gold_rate"]),
              str(s["mean_prompt_tokens_per_question"] + s["mean_completion_tokens_per_question"]),
              f"{s['latency_ms']['total_mean']:.0f}", f"{s['cost_usd_per_question']:.6f}"]],
        ))
        parts.append("")
        if llm.get("by_kind"):
            rows = []
            for kind, b in llm["by_kind"].items():
                if not b:
                    continue
                rows.append([kind, str(b["n"]), _pct(b["answer_accuracy"]), _pct(b["judge_accuracy"]),
                             str(b["judge_false_positives"]), _pct(b["retrieval_gold_rate"]),
                             f"{b['mean_answer_latency_ms'] + b['mean_judge_latency_ms']:.0f}"])
            parts.append(_md_table(["Question type", "n", "Answer acc.", "Judge acc.", "Judge FP", "Gold retrieved", "ms/q"], rows))
            parts.append("")
    return "\n".join(parts)


def build_html(results: dict[str, Any]) -> str:
    v1 = results.get("eval_v1")
    v0 = results.get("eval_v0")
    comp = results.get("comparison")
    rag = results.get("rag")
    llm = results.get("llm_judge")
    gate = results.get("gate")

    def esc(x: Any) -> str:
        return html.escape(str(x))

    css = """
    :root { --ink:#14181f; --muted:#5b6675; --line:#dfe4ea; --bg:#f5f6f8; --card:#ffffff; --accent:#1f4fd8; --good:#0f7b52; --bad:#b3261e; --warn:#9a6200; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color:var(--ink); background:var(--bg); line-height:1.45; }
    header { background:#101827; color:#fff; padding:36px 40px 28px; }
    header h1 { margin:0 0 6px; font-size:26px; letter-spacing:-0.02em; }
    header p { margin:0; color:#b8c2d6; font-size:14px; max-width:900px; }
    main { max-width:1180px; margin:0 auto; padding:26px 22px 60px; }
    section { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:22px 24px; margin:0 0 20px; }
    h2 { margin:0 0 4px; font-size:17px; letter-spacing:-0.01em; }
    h2 + .sub { color:var(--muted); font-size:13px; margin:0 0 16px; }
    .cards { display:grid; grid-template-columns:repeat(4, 1fr); gap:14px; }
    .card { border:1px solid var(--line); border-radius:10px; padding:14px 16px; background:#fbfcfe; }
    .card .big { font-size:26px; font-weight:650; letter-spacing:-0.02em; }
    .card .lbl { font-size:12px; color:var(--muted); margin-top:2px; }
    .card .note { font-size:12px; color:var(--good); margin-top:6px; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th { text-align:left; color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:0.03em; border-bottom:1px solid var(--line); padding:8px 8px; }
    td { border-bottom:1px solid #eef1f4; padding:8px 8px; vertical-align:top; }
    tr:last-child td { border-bottom:0; }
    td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; background:#eef1f5; border-radius:4px; padding:1px 5px; }
    .delta-pos { color:var(--good); font-weight:600; } .delta-neg { color:var(--bad); font-weight:600; } .delta-zero { color:var(--muted); }
    .pill { display:inline-block; font-size:11px; font-weight:600; padding:2px 8px; border-radius:99px; }
    .pill.resolved { background:#e3f4ec; color:var(--good); } .pill.reduced { background:#eaf1ff; color:var(--accent); }
    .pill.remaining, .pill.unchanged { background:#fff2d9; color:var(--warn); } .pill.new, .pill.worsened { background:#fde8e6; color:var(--bad); }
    .pass { background:#e3f4ec; color:var(--good); border-color:#b9e2cf; } .fail { background:#fde8e6; color:var(--bad); border-color:#f3c1bc; }
    .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
    .bar-row { display:grid; grid-template-columns:190px 1fr 130px; gap:10px; align-items:center; margin:7px 0; font-size:13px; }
    .bar { height:12px; background:#eef1f5; border-radius:6px; overflow:hidden; }
    .bar > span { display:block; height:100%; background:var(--accent); border-radius:6px; }
    .bar.v0 > span { background:#9aa6b8; }
    .ev td { font-size:12.5px; }
    .ok { color:var(--good); font-weight:700; }
    footer { color:var(--muted); font-size:12px; text-align:center; margin-top:24px; }
    @media (max-width: 820px) { .cards { grid-template-columns:repeat(2, 1fr); } .grid2 { grid-template-columns:1fr; } }
    """

    out: list[str] = []
    out.append("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>")
    out.append("<title>docintel-eval-harness — evaluation report</title>")
    out.append(f"<style>{css}</style></head><body>")
    out.append("<header><h1>docintel-eval-harness — evaluation report</h1>")
    out.append("<p>Offline, deterministic evaluation of evidence-grounded document extraction and hybrid retrieval on synthetic messy PDFs. "
               "Every number below is measured by running the code in this repository; no manual edits.</p></header><main>")

    if v1 and v0 and comp:
        m1, m0 = v1["metrics"], v0["metrics"]
        out.append("<section><h2>Extraction scorecard</h2><p class='sub'>"
                   f"{v1['corpus']['docs']} synthetic documents · {v1['corpus']['gold_fields']} gold fields · "
                   f"{v1['corpus']['gold_table_rows']} gold table rows · OCR backend: {esc(', '.join(v1['run'].get('ocr_backends', [])))}</p>")
        out.append("<div class='cards'>")
        out.append(f"<div class='card'><div class='big'>{_pct(m1['field_value_accuracy'])}</div><div class='lbl'>Field value accuracy · v1_grounded</div><div class='note'>v0_naive: {_pct(m0['field_value_accuracy'])}</div></div>")
        out.append(f"<div class='card'><div class='big'>{_pct(m1['field_grounded_accuracy'])}</div><div class='lbl'>Grounded accuracy · value + verified evidence + right page/section</div><div class='note'>v0_naive: {_pct(m0['field_grounded_accuracy'])}</div></div>")
        out.append(f"<div class='card'><div class='big'>{_pct(m1['table_row_f1'])}</div><div class='lbl'>Table row F1 (exact rows)</div><div class='note'>v0_naive: {_pct(m0['table_row_f1'])}</div></div>")
        out.append(f"<div class='card'><div class='big'>{_pct(m1['table_cell_accuracy'])}</div><div class='lbl'>Table cell accuracy</div><div class='note'>v0_naive: {_pct(m0['table_cell_accuracy'])}</div></div>")
        out.append("</div></section>")

        # Metric deltas
        out.append("<section><h2>Naive baseline vs grounded pipeline</h2><p class='sub'>v0_naive: flat regex, first match wins, no amendments, no OCR, per-page table heuristic. v1_grounded: layout, table stitching, amendment resolution, OCR, evidence gate.</p><table><thead><tr><th>Metric</th><th class='num'>v0_naive</th><th class='num'>v1_grounded</th><th class='num'>Delta</th></tr></thead><tbody>")
        for key, label in METRIC_LABELS.items():
            d = comp["deltas"].get(key)
            if not d:
                continue
            cls = "delta-pos" if d["delta"] > 0 else ("delta-neg" if d["delta"] < 0 else "delta-zero")
            out.append(f"<tr><td>{esc(label)}</td><td class='num'>{_pct(d['baseline'])}</td><td class='num'>{_pct(d['candidate'])}</td><td class='num {cls}'>{_signed_pct(d['delta'])}</td></tr>")
        out.append("</tbody></table></section>")

        # Bars
        out.append("<section><h2>Metric comparison at a glance</h2><p class='sub'>Grey = v0_naive, blue = v1_grounded.</p>")
        for key in ("field_value_accuracy", "field_grounded_accuracy", "table_row_f1", "table_cell_accuracy"):
            d = comp["deltas"][key]
            out.append("<div class='bar-row'><div>" + esc(METRIC_LABELS[key].split(" (")[0]) + "</div>"
                       f"<div><div class='bar v0'><span style='width:{100*d['baseline']:.1f}%'></span></div>"
                       f"<div class='bar' style='margin-top:4px'><span style='width:{100*d['candidate']:.1f}%'></span></div></div>"
                       f"<div style='text-align:right'>{_pct(d['baseline'])} → <b>{_pct(d['candidate'])}</b></div></div>")
        out.append("</section>")

        # By doc type
        out.append("<section><h2>v1_grounded by document type</h2><p class='sub'>Latency is end-to-end per document (PDF load + OCR when needed + extraction), excluding one-off OCR engine warm-up.</p><table><thead><tr><th>Doc type</th><th class='num'>Docs</th><th class='num'>Field acc.</th><th class='num'>Grounded acc.</th><th class='num'>Table row F1</th><th class='num'>Table cell acc.</th><th class='num'>ms/doc</th></tr></thead><tbody>")
        for dt in sorted(v1["by_doc_type"]):
            b = v1["by_doc_type"][dt]
            out.append(f"<tr><td><code>{esc(dt)}</code></td><td class='num'>{b['docs']}</td><td class='num'>{_pct(b['fields']['value_accuracy'])}</td><td class='num'>{_pct(b['fields']['grounded_accuracy'])}</td><td class='num'>{_pct(b['tables']['row_f1'])}</td><td class='num'>{_pct(b['tables']['cell_accuracy'])}</td><td class='num'>{b['latency_ms_mean']:.0f}</td></tr>")
        out.append("</tbody></table></section>")

        # Failure taxonomy
        out.append("<section><h2>Failure taxonomy</h2><p class='sub'>Every wrong or ungrounded event is classified automatically against the golden labels.</p><table><thead><tr><th>Failure label</th><th>What it means</th><th class='num'>v0_naive</th><th class='num'>v1_grounded</th><th>Status</th></tr></thead><tbody>")
        for label, d in comp["failures"].items():
            out.append(f"<tr><td><code>{esc(label)}</code></td><td>{esc(FAILURE_DESCRIPTIONS.get(label, ''))}</td><td class='num'>{d['baseline']}</td><td class='num'>{d['candidate']}</td><td><span class='pill {esc(d['status'])}'>{esc(d['status'])}</span></td></tr>")
        out.append("</tbody></table></section>")

        # Evidence sample
        sample_doc = None
        for doc in v1.get("docs", []):
            if doc["doc_type"] == "contract":
                sample_doc = doc
                break
        if sample_doc:
            out.append(f"<section><h2>Evidence mapping example — <code>{esc(sample_doc['doc_id'])}</code></h2><p class='sub'>Each field carries the page, section and verification of its supporting snippet. Rows with <code>amendment</code> are terms overridden later in the contract.</p><table class='ev'><thead><tr><th>Field</th><th>Value</th><th>Source</th><th class='num'>Page</th><th>Section</th><th>Gate</th></tr></thead><tbody>")
            for fd in sample_doc["field_details"]:
                gate_mark = "<span class='ok'>✓ verified</span>" if fd["evidence_verified"] else "<span style='color:var(--bad)'>unverified</span>"
                origin = " (amendment)" if fd.get("source_kind") == "amendment" else ""
                out.append(f"<tr><td><code>{esc(fd['field'])}</code></td><td>{esc(fd['got'])}</td><td>{esc(fd.get('source_kind') or '')}{origin}</td><td class='num'>{fd['evidence_page']}</td><td>{esc(fd['evidence_section'])}</td><td>{gate_mark}</td></tr>")
            out.append("</tbody></table></section>")

    if gate:
        out.append("<section><h2>Regression gate</h2>")
        cls = "pass" if gate["passed"] else "fail"
        verdict = "PASS" if gate["passed"] else "FAIL"
        reasons = "; ".join(gate.get("reasons", [])) or "all floors and no-regression checks satisfied"
        floors = gate.get("floors", {})
        out.append(f"<p><span class='pill {cls}' style='font-size:13px;padding:6px 12px'>{verdict}</span> &nbsp; {esc(reasons)}</p>")
        out.append("<p class='sub'>Floors: " + esc(", ".join(f"{k} ≥ {v}" for k, v in floors.items())) + "</p></section>")

    if rag:
        out.append(f"<section><h2>Hybrid retrieval benchmark</h2><p class='sub'>{rag['corpus']['chunks']} section chunks · {rag['corpus']['pages']} pages · {rag['qa']['evaluated']} questions · "
                   f"LSA dim {rag['corpus']['lsa_dim']} · dense weight in RRF {rag['corpus'].get('rrf_dense_weight')} · chunking {rag['corpus']['chunk_build_ms']} ms · index build {rag['corpus']['index_build_ms']} ms</p>")
        out.append("<table><thead><tr><th>Retriever</th><th class='num'>Recall@5</th><th class='num'>Recall@10</th><th class='num'>MRR</th><th class='num'>nDCG@10</th><th class='num'>ms/query</th></tr></thead><tbody>")
        for name in rag["configs"]:
            b = rag["results"][name]
            out.append(f"<tr><td><code>{esc(name)}</code></td><td class='num'>{_pct(b['recall@5'])}</td><td class='num'>{_pct(b['recall@10'])}</td><td class='num'>{b['mrr']:.3f}</td><td class='num'>{b['ndcg@10']:.3f}</td><td class='num'>{b['latency_ms_mean']:.2f}</td></tr>")
        out.append("</tbody></table><div class='grid2' style='margin-top:18px'>")
        for kind in rag["by_kind"]:
            out.append(f"<div><table><thead><tr><th colspan='5'>{esc(kind)} ({rag['qa']['by_kind'].get(kind, 0)} questions)</th></tr><tr><th>Retriever</th><th class='num'>R@5</th><th class='num'>R@10</th><th class='num'>MRR</th><th class='num'>nDCG@10</th></tr></thead><tbody>")
            for name in rag["configs"]:
                b = rag["by_kind"][kind].get(name)
                if not b:
                    continue
                out.append(f"<tr><td><code>{esc(name)}</code></td><td class='num'>{_pct(b['recall@5'])}</td><td class='num'>{_pct(b['recall@10'])}</td><td class='num'>{b['mrr']:.3f}</td><td class='num'>{b['ndcg@10']:.3f}</td></tr>")
            out.append("</tbody></table></div>")
        out.append("</div></section>")

    if llm:
        s = llm["summary"]
        out.append(f"<section><h2>LLM answer + judge eval</h2><p class='sub'>Model <code>{esc(llm['model'])}</code> at <code>{esc(llm['endpoint'])}</code> · {s['n']} questions · top-{llm['config']['top_k']} chunks from hybrid_rerank · answers are graded twice: deterministically against the synthetic gold string and by the same model acting as judge.</p>")
        out.append("<div class='cards'>")
        out.append(f"<div class='card'><div class='big'>{_pct(s['answer_accuracy'])}</div><div class='lbl'>Answer accuracy (deterministic grading)</div></div>")
        out.append(f"<div class='card'><div class='big'>{_pct(s['judge_accuracy'])}</div><div class='lbl'>LLM-judge accuracy</div><div class='note' style='color:var(--bad)'>false positives: {s['judge_false_positives']} · false negatives: {s['judge_false_negatives']}</div></div>")
        out.append(f"<div class='card'><div class='big'>{s['mean_prompt_tokens_per_question'] + s['mean_completion_tokens_per_question']:.0f}</div><div class='lbl'>Mean tokens per question (answer + judge)</div></div>")
        out.append(f"<div class='card'><div class='big'>{s['latency_ms']['total_mean']:.0f} ms</div><div class='lbl'>Mean latency per question · ${s['cost_usd_per_question']:.6f} at configured prices</div><div class='note'>total {s['tokens']['total']} tokens · ${s['cost_usd_total']:.4f}</div></div>")
        out.append("</div>")
        if llm.get("by_kind"):
            out.append("<table style='margin-top:16px'><thead><tr><th>Question type</th><th class='num'>n</th><th class='num'>Answer acc.</th><th class='num'>Judge acc.</th><th class='num'>Judge FP</th><th class='num'>Gold retrieved</th><th class='num'>ms/q</th></tr></thead><tbody>")
            for kind, b in llm["by_kind"].items():
                if not b:
                    continue
                out.append(f"<tr><td>{esc(kind)}</td><td class='num'>{b['n']}</td><td class='num'>{_pct(b['answer_accuracy'])}</td><td class='num'>{_pct(b['judge_accuracy'])}</td><td class='num'>{b['judge_false_positives']}</td><td class='num'>{_pct(b['retrieval_gold_rate'])}</td><td class='num'>{b['mean_answer_latency_ms'] + b['mean_judge_latency_ms']:.0f}</td></tr>")
            out.append("</tbody></table>")
        out.append("</section>")

    out.append("<footer>docintel-eval-harness · synthetic corpus, deterministic seed · all metrics computed from measured runs</footer>")
    out.append("</main></body></html>")
    return "\n".join(out)


def load_results(results_dir: str | Path) -> dict[str, Any]:
    rd = Path(results_dir)
    return {
        "eval_v1": _load(rd / "eval_v1.json"),
        "eval_v0": _load(rd / "eval_v0.json"),
        "comparison": _load(rd / "comparison.json"),
        "rag": _load(rd / "rag.json"),
        "llm_judge": _load(rd / "llm_judge.json"),
        "gate": _load(rd / "gate.json"),
    }


def write_reports(results_dir: str | Path, html_path: str | Path, md_path: str | Path | None = None) -> dict[str, Path]:
    results = load_results(results_dir)
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(build_html(results))
    written = {"html": html_path}
    if md_path:
        md_path = Path(md_path)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(build_markdown(results) + "\n")
        written["md"] = md_path
    return written
