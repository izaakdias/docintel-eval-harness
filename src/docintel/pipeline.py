"""High-level evaluation runners used by the CLI, API and tests."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .corpus import load_golden, load_qa
from .extract import V0, V1, extract_with
from .metrics import check_gate, compare_reports, summarize_records
from .ocr import ocr_warmup
from .pdf import load_document
from .retrieval import run_rag_eval

EVAL_DOC_TYPES = ("contract", "inspection_report", "scanned_form")
ALL_DOC_TYPES = ("contract", "inspection_report", "scanned_form", "technical_manual")


def run_extraction_eval(
    corpus_dir: str | Path,
    extractor: str = V1,
    ocr: str = "auto",
    doc_types: list[str] | None = None,
    gate: bool = True,
    include_records: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    corpus_dir = Path(corpus_dir)
    goldens = [g for g in load_golden(corpus_dir) if g.doc_type in EVAL_DOC_TYPES]
    if doc_types:
        wanted = {d.strip() for d in doc_types if d.strip()}
        unknown = wanted - set(EVAL_DOC_TYPES)
        if unknown:
            raise ValueError(f"unknown doc types for extraction eval: {sorted(unknown)}")
        goldens = [g for g in goldens if g.doc_type in wanted]
    records = {}
    ocr_backends: set[str] = set()
    warmup_ms, warmup_backend = (0.0, "none")
    needs_ocr = extractor != V0 and any(g.doc_type == "scanned_form" for g in goldens)
    if needs_ocr:
        warmup_ms, warmup_backend = ocr_warmup(ocr)
    for g in goldens:
        # The naive baseline never calls OCR: it only sees embedded text layers.
        use_ocr = "none" if extractor == V0 else ocr
        t0 = time.perf_counter()
        doc = load_document(corpus_dir / g.path, ocr=use_ocr, doc_id=g.doc_id)
        load_ms = (time.perf_counter() - t0) * 1000.0
        rec = extract_with(extractor, doc, g.doc_type, gate=gate)
        extract_ms = rec.latency_ms
        rec.meta["load_ms"] = round(load_ms, 2)
        rec.meta["extract_ms"] = round(extract_ms, 2)
        rec.latency_ms = round(load_ms + extract_ms, 1)
        ocr_backends.add(str(rec.meta.get("ocr_backend")))
        records[g.doc_id] = rec
    report = summarize_records([g for g in goldens if g.doc_id in records], records, extractor)
    report["run"] = {
        "ocr_requested": ocr if extractor != V0 else "none",
        "ocr_backends": sorted(ocr_backends),
        "ocr_warmup_ms": warmup_ms,
        "gate": bool(gate) if extractor == V1 else False,
        "doc_types": sorted({g.doc_type for g in goldens}),
    }
    payload: dict[str, Any] = {"report": report}
    if include_records:
        payload["records"] = {did: rec.to_dict() for did, rec in records.items()}
    return report, payload


def run_rag_from_corpus(corpus_dir: str | Path, lsa_dim: int = 64, cand_k: int = 30) -> dict[str, Any]:
    corpus_dir = Path(corpus_dir)
    golden = [g for g in load_golden(corpus_dir) if g.doc_type == "technical_manual"]
    if not golden:
        raise ValueError("corpus has no technical_manual document (generate with --manual-pages > 0)")
    g = golden[0]
    qa = load_qa(corpus_dir)
    result = run_rag_eval(corpus_dir / g.path, qa, doc_id=g.doc_id, lsa_dim=lsa_dim, cand_k=cand_k)
    result["corpus"]["pages"] = g.pages
    return result


def compare_files(baseline_path: str | Path, candidate_path: str | Path) -> dict[str, Any]:
    baseline = json.loads(Path(baseline_path).read_text())
    candidate = json.loads(Path(candidate_path).read_text())
    return compare_reports(baseline, candidate)


def gate_report(
    candidate: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    min_field_accuracy: float = 0.95,
    min_table_f1: float = 0.90,
    max_drop: float = 0.02,
) -> dict[str, Any]:
    return check_gate(
        candidate, baseline, min_field_accuracy=min_field_accuracy,
        min_table_f1=min_table_f1, max_drop=max_drop,
    )


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False))
