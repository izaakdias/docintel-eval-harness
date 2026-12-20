from docintel.metrics import check_gate, compare_reports
from docintel.schema import (
    Evidence, ExtractionRecord, FieldResult, GoldenField, GoldenTable, GoldenTableRow, TableResult, TableRow,
)
from docintel.schemas import CONTRACT, INSPECTION
from docintel.taxonomy import evaluate_field, evaluate_table

GOLD = GoldenField(value="45", source_page=3, source_section="7. Amendments", obsolete_values=["90"])


def _field(value, page=3, section="7. Amendments", verified=True, snippet="Termination Notice is changed to 45 days", status="extracted"):
    ev = Evidence(page=page, section=section, snippet=snippet, verified=verified) if page is not None else None
    return FieldResult(value=value, evidence=ev, status=status)


def test_field_taxonomy_labels():
    assert evaluate_field(_field("45"), GOLD, "int").grounded
    missed = evaluate_field(FieldResult(status="missing"), GOLD, "int")
    assert missed.failures == ["missed_field"]
    stale = evaluate_field(_field("90", page=1, section="1. Key Terms"), GOLD, "int")
    assert stale.failures == ["wrong_value_stale"] and not stale.grounded
    wrong = evaluate_field(_field("54"), GOLD, "int")
    assert wrong.failures == ["wrong_value"]
    no_gate = evaluate_field(_field("45", verified=None), GOLD, "int")
    assert "citation_not_in_source" in no_gate.failures and not no_gate.grounded
    bad_loc = evaluate_field(_field("45", page=1, section="7. Amendments"), GOLD, "int")
    assert bad_loc.failures == ["wrong_locator"]
    bad_sec = evaluate_field(_field("45", section="6. Governing Law"), GOLD, "int")
    assert bad_sec.failures == ["wrong_locator"]
    no_ev = evaluate_field(FieldResult(value="45", evidence=None, status="extracted"), GOLD, "int")
    assert no_ev.failures == ["missed_evidence"]


GOLD_TABLE = GoldenTable(
    columns=["code", "component", "severity", "measured", "tolerance", "status"],
    rows=[
        GoldenTableRow(cells=["F-01", "Shaft sleeve", "Medium", "2.07", "2", "Fail"], page=2, section="4. Findings"),
        GoldenTableRow(cells=["F-02", "Seal face", "Low", "0.17", "0.35", "Pass"], page=3, section="4. Findings"),
    ],
)
SPEC = INSPECTION.tables[0]


def _table(rows, found=True):
    return TableResult(found=found, columns=list(SPEC.columns), rows=rows)


def test_table_taxonomy_exact_match():
    rows = [
        TableRow(cells=["F-01", "Shaft sleeve", "Medium", "2.07", "2", "Fail"], page=2, section="4. Findings", verified=True),
        TableRow(cells=["F-02", "Seal face", "Low", "0.17", "0.35", "Pass"], page=3, section="4. Findings", verified=True),
    ]
    out = evaluate_table(_table(rows), GOLD_TABLE, SPEC)
    assert out.exact_rows == 2 and out.f1 == 1.0 and out.correct_cells == 12 and not out.failures


def test_table_taxonomy_missed_wrong_cell_and_spurious():
    rows = [
        TableRow(cells=["F-01", "Shaft sleeve", "High", "2.07", "2", "Fail"], page=2, section="4. Findings", verified=True),
        TableRow(cells=["F-02", "Seal face", "Low", "0.17", "0.35", "Pass"], page=2, section="4. Findings", verified=False),
        TableRow(cells=["F-99", "Ghost row", "Low", "0.10", "0.20", "Pass"], page=3, section="4. Findings", verified=True),
    ]
    out = evaluate_table(_table(rows), GOLD_TABLE, SPEC)
    assert out.exact_rows == 1  # F-02 matches on values even though its evidence is wrong
    assert out.failures["wrong_table_cell"] == 1
    assert out.failures["table_row_wrong_locator"] == 1  # second row cites page 2 instead of 3
    assert out.failures["table_row_unverified"] == 1
    assert out.failures["spurious_row"] == 1
    assert out.grounded_exact_rows == 0


def test_table_taxonomy_missed_table_and_rows():
    out = evaluate_table(TableResult(found=False), GOLD_TABLE, SPEC)
    assert out.failures["missed_table"] == 1
    assert out.failures["missed_row"] == 2
    assert out.f1 == 0.0


def _report(extractor, field_acc, grounded, table_f1, failures):
    base = {
        "extractor": extractor,
        "corpus": {"docs": 2, "gold_fields": 10, "gold_table_rows": 10},
        "metrics": {
            "field_value_accuracy": field_acc, "field_grounded_accuracy": grounded,
            "table_row_f1": table_f1, "table_row_precision": table_f1, "table_row_recall": table_f1,
            "table_cell_accuracy": table_f1, "table_grounded_row_accuracy": grounded,
            "event_error_rate": 0.0, "latency_ms_mean": 1.0, "ocr_docs": 0,
        },
        "overall": {"failures": failures},
        "by_doc_type": {
            "contract": {
                "fields": {"value_accuracy": field_acc, "grounded_accuracy": grounded},
                "tables": {"row_f1": table_f1, "row_recall": table_f1, "row_precision": table_f1, "cell_accuracy": table_f1, "grounded_row_accuracy": grounded},
                "docs": 1, "latency_ms_mean": 1.0,
            }
        },
        "by_field": {"contract": {"contract_value": {"n": 1, "correct": int(field_acc >= 1.0), "grounded": int(grounded >= 1.0), "accuracy": field_acc, "failures": {}}}},
        "docs": [],
    }
    return base


def test_compare_reports_and_gate():
    base = _report("v0", 0.6, 0.0, 0.6, {"wrong_value_stale": 2, "missed_field": 4})
    cand = _report("v1", 1.0, 1.0, 0.95, {"wrong_value_stale": 0, "missed_field": 0, "missed_row": 1})
    comp = compare_reports(base, cand)
    assert comp["deltas"]["field_value_accuracy"]["delta"] == 0.4
    assert comp["failures"]["wrong_value_stale"]["status"] == "resolved"
    assert comp["failures"]["missed_row"]["status"] == "new"
    gate = check_gate(cand, base, min_field_accuracy=0.95, min_table_f1=0.90)
    assert gate["passed"] is False
    assert any("new failure label" in r for r in gate["reasons"])

    # candidate that regresses vs a stronger baseline must fail the no-regression check
    strong = _report("v1", 1.0, 1.0, 0.95, {"missed_field": 0})
    worse = _report("v1b", 1.0, 1.0, 0.85, {"missed_field": 0})
    gate2 = check_gate(worse, strong, min_field_accuracy=0.95, min_table_f1=0.80)
    assert gate2["passed"] is False
    assert any("table_row_f1 dropped" in r for r in gate2["reasons"])

    clean = _report("v1c", 1.0, 1.0, 0.95, {"wrong_value_stale": 0, "missed_field": 0})
    gate3 = check_gate(clean, base, min_field_accuracy=0.95, min_table_f1=0.90)
    assert gate3["passed"] is True
