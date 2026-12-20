"""Aggregate evaluation metrics, failure taxonomy summaries and version comparison."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .schema import ExtractionRecord, GoldenRecord
from .schemas import SCHEMAS
from .taxonomy import (
    SCALAR_LABELS, TABLE_LABELS, FieldOutcome, TableOutcome, evaluate_document,
)


def _ratio(num: float, den: float) -> float:
    return round(num / den, 4) if den else 0.0


def _field_block(outcomes: list[FieldOutcome]) -> dict[str, Any]:
    n = len(outcomes)
    correct = sum(1 for o in outcomes if o.correct)
    grounded = sum(1 for o in outcomes if o.grounded)
    failures: Counter = Counter()
    for o in outcomes:
        failures.update(o.failures)
    failures = Counter({k: v for k, v in failures.items() if v})
    return {
        "gold_fields": n,
        "correct_fields": correct,
        "grounded_fields": grounded,
        "value_accuracy": _ratio(correct, n),
        "grounded_accuracy": _ratio(grounded, n),
        "failures": dict(sorted(failures.items())),
    }


def _table_block(outcomes: list[TableOutcome]) -> dict[str, Any]:
    gold_rows = sum(o.gold_rows for o in outcomes)
    extracted_rows = sum(o.extracted_rows for o in outcomes)
    exact_rows = sum(o.exact_rows for o in outcomes)
    grounded_exact = sum(o.grounded_exact_rows for o in outcomes)
    correct_cells = sum(o.correct_cells for o in outcomes)
    total_cells = sum(o.total_cells for o in outcomes)
    failures: Counter = Counter()
    for o in outcomes:
        failures.update(o.failures)
    failures = Counter({k: v for k, v in failures.items() if v})
    precision = _ratio(exact_rows, extracted_rows)
    recall = _ratio(exact_rows, gold_rows)
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0
    return {
        "gold_rows": gold_rows,
        "extracted_rows": extracted_rows,
        "exact_rows": exact_rows,
        "row_precision": precision,
        "row_recall": recall,
        "row_f1": f1,
        "cell_accuracy": _ratio(correct_cells, total_cells),
        "grounded_row_accuracy": _ratio(grounded_exact, gold_rows),
        "failures": dict(sorted(failures.items())),
    }


def _merge_counts(items: list[Any]) -> dict[str, int]:
    c: Counter = Counter()
    for d in items:
        cc = Counter(d)
        c.update({k: v for k, v in cc.items() if v})
    return dict(sorted(c.items()))


def summarize_records(
    golden_records: list[GoldenRecord],
    extraction_records: dict[str, ExtractionRecord],
    extractor_name: str,
) -> dict[str, Any]:
    """Evaluate a set of extraction records against golden labels and aggregate metrics."""
    docs: list[dict[str, Any]] = []
    all_fields: list[FieldOutcome] = []
    all_tables: list[TableOutcome] = []
    latencies: list[float] = []
    ocr_used_docs = 0
    for golden in golden_records:
        rec = extraction_records.get(golden.doc_id)
        if rec is None:
            continue
        schema = SCHEMAS.get(golden.doc_type)
        if schema is None:
            continue
        f_out, t_out = evaluate_document(rec, golden, schema)
        all_fields.extend(f_out)
        all_tables.extend(t_out)
        latencies.append(rec.latency_ms)
        if rec.meta.get("ocr_used"):
            ocr_used_docs += 1
        doc_failures: Counter = Counter()
        for o in f_out:
            doc_failures.update(o.failures)
        for o in t_out:
            doc_failures.update(o.failures)
        docs.append({
            "doc_id": golden.doc_id,
            "doc_type": golden.doc_type,
            "pages": golden.pages,
            "extractor": rec.extractor,
            "latency_ms": rec.latency_ms,
            "ocr_used": bool(rec.meta.get("ocr_used")),
            "fields": {
                "gold": len(f_out),
                "correct": sum(1 for o in f_out if o.correct),
                "grounded": sum(1 for o in f_out if o.grounded),
            },
            "tables": {
                "gold_rows": sum(o.gold_rows for o in t_out),
                "extracted_rows": sum(o.extracted_rows for o in t_out),
                "exact_rows": sum(o.exact_rows for o in t_out),
                "correct_cells": sum(o.correct_cells for o in t_out),
                "total_cells": sum(o.total_cells for o in t_out),
            },
            "failures": {k: v for k, v in sorted(doc_failures.items()) if v},
            "field_details": [
                {
                    "field": o.field, "correct": o.correct, "grounded": o.grounded,
                    "got": o.got_value, "gold": o.gold_value, "failures": o.failures,
                    "evidence_page": o.evidence_page, "evidence_section": o.evidence_section,
                    "evidence_verified": o.evidence_verified, "gold_page": o.gold_page,
                    "gold_section": o.gold_section, "status": o.status, "source_kind": o.source_kind,
                }
                for o in f_out
            ],
            "table_details": [
                {
                    "table": o.table, "gold_rows": o.gold_rows, "extracted_rows": o.extracted_rows,
                    "exact_rows": o.exact_rows, "cell_accuracy": _ratio(o.correct_cells, o.total_cells),
                    "failures": {k: v for k, v in sorted(o.failures.items()) if v},
                }
                for o in t_out
            ],
        })

    overall_fields = _field_block(all_fields)
    overall_tables = _table_block(all_tables)

    # by doc type
    by_doc_type: dict[str, Any] = {}
    for dt in sorted({o.doc_type for o in all_fields} | {o.doc_type for o in all_tables}):
        fo = [o for o in all_fields if o.doc_type == dt]
        to = [o for o in all_tables if o.doc_type == dt]
        block = {"fields": _field_block(fo), "tables": _table_block(to)}
        doc_lat = [d["latency_ms"] for d in docs if d["doc_type"] == dt]
        block["docs"] = len(doc_lat)
        block["latency_ms_mean"] = round(sum(doc_lat) / len(doc_lat), 2) if doc_lat else 0.0
        by_doc_type[dt] = block

    # by field
    by_field: dict[str, dict[str, Any]] = {}
    for dt in sorted({o.doc_type for o in all_fields}):
        by_field[dt] = {}
        for fname in sorted({o.field for o in all_fields if o.doc_type == dt}):
            sub = [o for o in all_fields if o.doc_type == dt and o.field == fname]
            by_field[dt][fname] = {
                "n": len(sub),
                "correct": sum(1 for o in sub if o.correct),
                "grounded": sum(1 for o in sub if o.grounded),
                "accuracy": _ratio(sum(1 for o in sub if o.correct), len(sub)),
                "failures": dict(sorted(Counter(f for o in sub for f in o.failures).items())),
            }

    failures = _merge_counts([o.failures for o in all_fields] + [dict(o.failures) for o in all_tables])
    failures_by_type: dict[str, dict[str, int]] = defaultdict(dict)
    for dt in sorted(by_doc_type):
        c: Counter = Counter()
        for o in all_fields:
            if o.doc_type == dt:
                c.update(o.failures)
        for o in all_tables:
            if o.doc_type == dt:
                c.update(o.failures)
        failures_by_type[dt] = dict(sorted(c.items()))

    total_events = len(all_fields) + overall_tables["gold_rows"]
    failure_events = sum(failures.values())
    mean_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    return {
        "extractor": extractor_name,
        "corpus": {"docs": len(docs), "gold_fields": overall_fields["gold_fields"], "gold_table_rows": overall_tables["gold_rows"]},
        "metrics": {
            "field_value_accuracy": overall_fields["value_accuracy"],
            "field_grounded_accuracy": overall_fields["grounded_accuracy"],
            "table_row_f1": overall_tables["row_f1"],
            "table_row_precision": overall_tables["row_precision"],
            "table_row_recall": overall_tables["row_recall"],
            "table_cell_accuracy": overall_tables["cell_accuracy"],
            "table_grounded_row_accuracy": overall_tables["grounded_row_accuracy"],
            "event_error_rate": _ratio(failure_events, total_events),
            "latency_ms_mean": mean_latency,
            "ocr_docs": ocr_used_docs,
        },
        "overall": {"fields": overall_fields, "tables": overall_tables, "failures": failures},
        "by_doc_type": by_doc_type,
        "by_field": by_field,
        "failures_by_doc_type": failures_by_type,
        "docs": docs,
    }


_METRIC_KEYS = [
    "field_value_accuracy", "field_grounded_accuracy", "table_row_f1",
    "table_row_precision", "table_row_recall", "table_cell_accuracy", "table_grounded_row_accuracy",
]


def compare_reports(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Delta between two evaluation reports, per metric, per doc type, per field and failure label."""
    bm, cm = baseline["metrics"], candidate["metrics"]
    deltas: dict[str, Any] = {}
    for k in _METRIC_KEYS:
        b = bm.get(k, 0.0)
        c = cm.get(k, 0.0)
        deltas[k] = {"baseline": b, "candidate": c, "delta": round(c - b, 4)}

    by_doc_type: dict[str, Any] = {}
    for dt in sorted(set(baseline["by_doc_type"]) | set(candidate["by_doc_type"])):
        b = baseline["by_doc_type"].get(dt)
        c = candidate["by_doc_type"].get(dt)
        if not b or not c:
            continue
        entry = {}
        for k in ("value_accuracy", "grounded_accuracy"):
            entry["field_" + k] = {
                "baseline": b["fields"][k],
                "candidate": c["fields"][k],
                "delta": round(c["fields"][k] - b["fields"][k], 4),
            }
        for k in ("row_f1", "row_recall", "row_precision", "cell_accuracy", "grounded_row_accuracy"):
            entry["table_" + k] = {
                "baseline": b["tables"][k],
                "candidate": c["tables"][k],
                "delta": round(c["tables"][k] - b["tables"][k], 4),
            }
        by_doc_type[dt] = entry

    by_field: dict[str, Any] = {}
    for dt in sorted(set(baseline["by_field"]) | set(candidate["by_field"])):
        by_field[dt] = {}
        bf = baseline["by_field"].get(dt, {})
        cf = candidate["by_field"].get(dt, {})
        for fname in sorted(set(bf) | set(cf)):
            b = bf.get(fname, {}).get("accuracy", 0.0)
            c = cf.get(fname, {}).get("accuracy", 0.0)
            bg = bf.get(fname, {}).get("grounded", 0)
            cg = cf.get(fname, {}).get("grounded", 0)
            n = cf.get(fname, {}).get("n", bf.get(fname, {}).get("n", 0))
            by_field[dt][fname] = {
                "n": n, "baseline_accuracy": b, "candidate_accuracy": c,
                "delta": round(c - b, 4), "baseline_grounded": bg, "candidate_grounded": cg,
            }

    bf = baseline["overall"]["failures"]
    cf = candidate["overall"]["failures"]
    failures: dict[str, Any] = {}
    for label in sorted(set(bf) | set(cf)):
        b = int(bf.get(label, 0))
        c = int(cf.get(label, 0))
        status = "resolved" if b > 0 and c == 0 else ("new" if b == 0 and c > 0 else ("reduced" if c < b else ("worsened" if c > b else "unchanged")))
        failures[label] = {"baseline": b, "candidate": c, "delta": c - b, "status": status}

    return {
        "baseline_extractor": baseline["extractor"],
        "candidate_extractor": candidate["extractor"],
        "corpus": candidate["corpus"],
        "deltas": deltas,
        "by_doc_type": by_doc_type,
        "by_field": by_field,
        "failures": failures,
        "docs": candidate.get("docs", []),
        "baseline_docs": baseline.get("docs", []),
    }


def check_gate(
    candidate: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    min_field_accuracy: float = 0.95,
    min_table_f1: float = 0.90,
    max_drop: float = 0.02,
) -> dict[str, Any]:
    """Regression gate: absolute floors plus a no-regression check against a baseline."""
    reasons: list[str] = []
    cm = candidate["metrics"]
    if cm["field_value_accuracy"] < min_field_accuracy:
        reasons.append(f"field_value_accuracy {cm['field_value_accuracy']} < floor {min_field_accuracy}")
    if cm["table_row_f1"] < min_table_f1:
        reasons.append(f"table_row_f1 {cm['table_row_f1']} < floor {min_table_f1}")
    if baseline is not None:
        bm = baseline["metrics"]
        for k in _METRIC_KEYS:
            drop = bm.get(k, 0.0) - cm.get(k, 0.0)
            if drop > max_drop + 1e-9:
                reasons.append(f"{k} dropped {drop:.4f} vs baseline (max allowed drop {max_drop})")
        # New failure labels that did not exist in the baseline are regressions.
        for label, count in candidate["overall"]["failures"].items():
            if count > 0 and baseline["overall"]["failures"].get(label, 0) == 0:
                reasons.append(f"new failure label in candidate: {label} ({count} events)")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "floors": {"field_value_accuracy": min_field_accuracy, "table_row_f1": min_table_f1, "max_drop_vs_baseline": max_drop},
        "baseline_extractor": baseline["extractor"] if baseline else None,
        "candidate_extractor": candidate["extractor"],
    }
