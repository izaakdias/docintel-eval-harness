"""Command line interface: generate, eval, compare, gate, rag-eval, llm-eval, report, extract, demo, serve."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .corpus import DEFAULT_SEED, generate_corpus, load_golden
from .extract import V0, V1, extract_v1
from .judge import LLMConfig, run_llm_eval
from .pipeline import (
    compare_files, gate_report, run_extraction_eval, run_rag_from_corpus, write_json,
)
from .report import write_reports


def _csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def _print_eval_summary(report: dict) -> None:
    m = report["metrics"]
    print(f"extractor={report['extractor']} docs={report['corpus']['docs']} fields={report['corpus']['gold_fields']} table_rows={report['corpus']['gold_table_rows']}")
    print(f"  field_value_accuracy={m['field_value_accuracy']:.4f} field_grounded_accuracy={m['field_grounded_accuracy']:.4f}")
    print(f"  table_row_f1={m['table_row_f1']:.4f} table_cell_accuracy={m['table_cell_accuracy']:.4f} grounded_row_accuracy={m['table_grounded_row_accuracy']:.4f}")
    print(f"  latency_ms_mean={m['latency_ms_mean']:.1f} ocr_docs={m['ocr_docs']} failures={report['overall']['failures']}")


def cmd_generate(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    manifest = generate_corpus(
        args.out, seed=args.seed, per_type=args.per_type,
        manual_pages=args.manual_pages, include_manual=not args.no_manual,
    )
    print(f"generated {len(manifest['docs'])} documents into {args.out} in {time.perf_counter() - t0:.1f}s (seed={args.seed})")
    for d in manifest["docs"]:
        print(f"  {d['doc_id']:24s} {d['doc_type']:18s} pages={d['pages']}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    report, _ = run_extraction_eval(
        args.corpus, extractor=args.extractor, ocr=args.ocr,
        doc_types=_csv(args.doc_types), gate=not args.no_gate,
    )
    if args.out:
        write_json(args.out, report)
    _print_eval_summary(report)
    if args.out:
        print(f"wrote {args.out}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    comp = compare_files(args.baseline, args.candidate)
    if args.out:
        write_json(args.out, comp)
    print(f"baseline={comp['baseline_extractor']} candidate={comp['candidate_extractor']}")
    for k, d in comp["deltas"].items():
        print(f"  {k:32s} {100 * d['baseline']:6.2f}% -> {100 * d['candidate']:6.2f}%  ({100 * d['delta']:+6.2f} pp)")
    print("  failures:")
    for label, d in comp["failures"].items():
        print(f"    {label:26s} {d['baseline']:4d} -> {d['candidate']:4d}  [{d['status']}]")
    if args.out:
        print(f"wrote {args.out}")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    candidate = json.loads(Path(args.candidate).read_text())
    baseline = json.loads(Path(args.baseline).read_text()) if args.baseline else None
    result = gate_report(
        candidate, baseline,
        min_field_accuracy=args.min_field_accuracy,
        min_table_f1=args.min_table_f1,
        max_drop=args.max_drop,
    )
    if args.out:
        write_json(args.out, result)
    print("GATE PASS" if result["passed"] else "GATE FAIL")
    for reason in result["reasons"]:
        print(f"  - {reason}")
    return 0 if result["passed"] else 1


def cmd_rag_eval(args: argparse.Namespace) -> int:
    res = run_rag_from_corpus(args.corpus, lsa_dim=args.lsa_dim, cand_k=args.cand_k)
    if args.out:
        write_json(args.out, res)
    c = res["corpus"]
    print(f"chunks={c['chunks']} vocab={c['vocab']} lsa_dim={c['lsa_dim']} qa={res['qa']['evaluated']} (missing_gold={res['qa']['missing_gold']})")
    for name in res["configs"]:
        b = res["results"][name]
        print(f"  {name:14s} recall@5={b['recall@5']:.4f} recall@10={b['recall@10']:.4f} mrr={b['mrr']:.4f} ndcg@10={b['ndcg@10']:.4f} ms/q={b['latency_ms_mean']:.2f}")
    if args.out:
        print(f"wrote {args.out}")
    return 0


def cmd_llm_eval(args: argparse.Namespace) -> int:
    cfg = LLMConfig.from_env()
    from .corpus import load_qa
    qa = load_qa(args.corpus)
    by_kind = None
    if args.per_kind:
        by_kind = {}
        for part in args.per_kind.split(","):
            k, v = part.split("=")
            by_kind[k.strip()] = int(v)
        by_kind = {k: v for k, v in by_kind.items() if v > 0}
    res = run_llm_eval(args.corpus + "/technical_manual.pdf", qa, cfg, limit=args.limit, top_k=args.top_k, by_kind=by_kind)
    if args.out:
        write_json(args.out, res)
    s = res["summary"]
    print(f"model={res['model']} endpoint={res['endpoint']} n={s['n']}")
    print(f"  answer_accuracy={s['answer_accuracy']:.4f} judge_accuracy={s['judge_accuracy']:.4f} judge_false_positives={s['judge_false_positives']} judge_false_negatives={s['judge_false_negatives']} abstention_rate={s['abstention_rate']:.4f} retrieval_gold_rate={s['retrieval_gold_rate']:.4f}")
    print(f"  tokens prompt={s['tokens']['prompt']} completion={s['tokens']['completion']} total={s['tokens']['total']}")
    print(f"  latency_ms answer_mean={s['latency_ms']['answer_mean']} judge_mean={s['latency_ms']['judge_mean']} total_mean={s['latency_ms']['total_mean']}")
    print(f"  cost_usd total={s['cost_usd_total']} per_question={s['cost_usd_per_question']}")
    if args.out:
        print(f"wrote {args.out}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    written = write_reports(args.results_dir, args.html, args.md)
    for kind, path in written.items():
        print(f"wrote {kind}: {path}")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    from .pdf import load_document
    doc = load_document(args.pdf, ocr=args.ocr, doc_id=Path(args.pdf).stem)
    rec = extract_v1(doc, args.doc_type, gate=not args.no_gate)
    payload = {"document": {"pages": len(doc.pages), "ocr_used": doc.ocr_used, "ocr_backend": doc.meta.get("ocr_backend")}, "record": rec.to_dict()}
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    corpus_dir = out_dir / "corpus"
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/6] generating corpus -> {corpus_dir}")
    generate_corpus(corpus_dir, seed=args.seed, per_type=args.per_type, manual_pages=args.manual_pages, include_manual=True)
    print("[2/6] evaluating v0_naive")
    r0, _ = run_extraction_eval(corpus_dir, extractor=V0, ocr="none")
    write_json(results_dir / "eval_v0.json", r0)
    print("[3/6] evaluating v1_grounded")
    r1, _ = run_extraction_eval(corpus_dir, extractor=V1, ocr=args.ocr)
    write_json(results_dir / "eval_v1.json", r1)
    print("[4/6] comparing versions")
    from .metrics import compare_reports
    comp = compare_reports(r0, r1)
    write_json(results_dir / "comparison.json", comp)
    print("[5/6] hybrid retrieval benchmark")
    rag = run_rag_from_corpus(corpus_dir)
    write_json(results_dir / "rag.json", rag)
    print("[6/6] regression gate + report")
    gate = gate_report(r1, r0, min_field_accuracy=args.min_field_accuracy, min_table_f1=args.min_table_f1, max_drop=0.02)
    write_json(results_dir / "gate.json", gate)
    write_reports(results_dir, out_dir / "report.html", results_dir / "summary.md")
    _print_eval_summary(r1)
    print("retrieval:", {k: v["ndcg@10"] for k, v in rag["results"].items()})
    print(f"gate: {'PASS' if gate['passed'] else 'FAIL ' + '; '.join(gate['reasons'])}")
    print(f"report: {out_dir / 'report.html'}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    uvicorn.run("docintel.api:app", host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="docintel", description="Document-intelligence evaluation harness (offline, deterministic).")
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="generate the synthetic messy-document corpus + golden labels + QA")
    g.add_argument("--out", default="data/corpus")
    g.add_argument("--seed", type=int, default=DEFAULT_SEED)
    g.add_argument("--per-type", type=int, default=5, help="documents per extraction family (contract/inspection/scanned)")
    g.add_argument("--manual-pages", type=int, default=400)
    g.add_argument("--no-manual", action="store_true")
    g.set_defaults(func=cmd_generate)

    e = sub.add_parser("eval", help="run an extraction evaluation and write a JSON report")
    e.add_argument("--corpus", default="data/corpus")
    e.add_argument("--extractor", default=V1, choices=[V1, V0])
    e.add_argument("--ocr", default="auto", choices=["auto", "apple_vision", "tesseract", "none"])
    e.add_argument("--doc-types", default=None, help="comma-separated subset: contract,inspection_report,scanned_form")
    e.add_argument("--no-gate", action="store_true", help="disable the evidence grounding gate")
    e.add_argument("--out", default=None)
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("compare", help="compare two evaluation JSON reports")
    c.add_argument("--baseline", required=True)
    c.add_argument("--candidate", required=True)
    c.add_argument("--out", default=None)
    c.set_defaults(func=cmd_compare)

    gt = sub.add_parser("gate", help="regression gate over an evaluation report (exit 1 on failure)")
    gt.add_argument("--candidate", required=True)
    gt.add_argument("--baseline", default=None)
    gt.add_argument("--min-field-accuracy", type=float, default=0.95)
    gt.add_argument("--min-table-f1", type=float, default=0.90)
    gt.add_argument("--max-drop", type=float, default=0.02)
    gt.add_argument("--out", default=None)
    gt.set_defaults(func=cmd_gate)

    r = sub.add_parser("rag-eval", help="run the hybrid retrieval benchmark")
    r.add_argument("--corpus", default="data/corpus")
    r.add_argument("--lsa-dim", type=int, default=64)
    r.add_argument("--cand-k", type=int, default=30)
    r.add_argument("--out", default=None)
    r.set_defaults(func=cmd_rag_eval)

    l = sub.add_parser("llm-eval", help="optional LLM answer + judge evaluation (needs DOCINTEL_LLM_BASE_URL/MODEL)")
    l.add_argument("--corpus", default="data/corpus")
    l.add_argument("--limit", type=int, default=20)
    l.add_argument("--top-k", type=int, default=5)
    l.add_argument("--per-kind", default=None, help="e.g. fact=6,collision=6,chapter_threshold=4")
    l.add_argument("--out", default=None)
    l.set_defaults(func=cmd_llm_eval)

    rp = sub.add_parser("report", help="render results/summary.md and docs/report.html")
    rp.add_argument("--results-dir", default="results")
    rp.add_argument("--html", default="docs/report.html")
    rp.add_argument("--md", default="results/summary.md")
    rp.set_defaults(func=cmd_report)

    x = sub.add_parser("extract", help="extract one PDF and print the JSON record")
    x.add_argument("pdf")
    x.add_argument("--doc-type", required=True, choices=["contract", "inspection_report", "scanned_form"])
    x.add_argument("--ocr", default="auto", choices=["auto", "apple_vision", "tesseract", "none"])
    x.add_argument("--no-gate", action="store_true")
    x.add_argument("--out", default=None)
    x.set_defaults(func=cmd_extract)

    d = sub.add_parser("demo", help="generate corpus, run all evals, gate and write an HTML report")
    d.add_argument("--out-dir", default="demo_out")
    d.add_argument("--seed", type=int, default=DEFAULT_SEED)
    d.add_argument("--per-type", type=int, default=5)
    d.add_argument("--manual-pages", type=int, default=400)
    d.add_argument("--ocr", default="auto", choices=["auto", "apple_vision", "tesseract", "none"])
    d.add_argument("--min-field-accuracy", type=float, default=0.95)
    d.add_argument("--min-table-f1", type=float, default=0.90)
    d.set_defaults(func=cmd_demo)

    s = sub.add_parser("serve", help="run the FastAPI service")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
