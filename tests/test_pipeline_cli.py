import json
from pathlib import Path

from docintel.cli import main
from docintel.metrics import compare_reports
from docintel.pipeline import gate_report, run_extraction_eval


def test_text_layer_docs_pass_gate(small_corpus, tmp_path):
    v0, _ = run_extraction_eval(small_corpus, extractor="v0_naive", ocr="none", doc_types=["contract", "inspection_report"])
    v1, _ = run_extraction_eval(small_corpus, extractor="v1_grounded", ocr="none", doc_types=["contract", "inspection_report"])
    assert v1["metrics"]["field_value_accuracy"] == 1.0
    assert v1["metrics"]["table_row_f1"] == 1.0
    assert v0["metrics"]["field_value_accuracy"] < 1.0
    comp = compare_reports(v0, v1)
    assert comp["deltas"]["field_grounded_accuracy"]["delta"] > 0.5
    gate = gate_report(v1, v0, min_field_accuracy=0.99, min_table_f1=0.97)
    assert gate["passed"] is True
    gate_fail = gate_report(v0, None, min_field_accuracy=0.99, min_table_f1=0.97)
    assert gate_fail["passed"] is False


def test_cli_generate_eval_compare_gate_exit_codes(small_corpus, tmp_path, capsys):
    out0 = tmp_path / "v0.json"
    out1 = tmp_path / "v1.json"
    comp = tmp_path / "cmp.json"
    gate = tmp_path / "gate.json"
    assert main(["eval", "--corpus", str(small_corpus), "--extractor", "v0_naive", "--ocr", "none", "--doc-types", "contract,inspection_report", "--out", str(out0)]) == 0
    assert main(["eval", "--corpus", str(small_corpus), "--extractor", "v1_grounded", "--ocr", "none", "--doc-types", "contract,inspection_report", "--out", str(out1)]) == 0
    assert main(["compare", "--baseline", str(out0), "--candidate", str(out1), "--out", str(comp)]) == 0
    data = json.loads(comp.read_text())
    assert data["candidate_extractor"] == "v1_grounded"
    assert data["deltas"]["field_value_accuracy"]["delta"] > 0
    assert main(["gate", "--candidate", str(out1), "--baseline", str(out0), "--min-field-accuracy", "0.99", "--min-table-f1", "0.97", "--out", str(gate)]) == 0
    assert json.loads(gate.read_text())["passed"] is True
    assert main(["gate", "--candidate", str(out0), "--min-field-accuracy", "0.99", "--min-table-f1", "0.97"]) == 1
    out = capsys.readouterr().out
    assert "GATE PASS" in out and "GATE FAIL" in out


def test_cli_extract_single_pdf(small_corpus, tmp_path, capsys):
    out = tmp_path / "contract.json"
    rc = main(["extract", str(small_corpus / "contract_01.pdf"), "--doc-type", "contract", "--ocr", "none", "--out", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["record"]["fields"]["contract_id"]["status"] == "extracted"
    assert data["record"]["fields"]["contract_id"]["evidence"]["verified"] is True
    assert data["document"]["pages"] == 4
