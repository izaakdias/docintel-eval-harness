import pytest

from docintel.extract import V0, V1, extract_v0, extract_v1
from docintel.layout import parse_table, prepare_document
from docintel.ocr import resolve_backend
from docintel.pdf import load_document
from docintel.schemas import CONTRACT, INSPECTION, SCANNED_FORM
from docintel.taxonomy import evaluate_document


def _doc(small_corpus, doc_id, ocr="none"):
    return load_document(small_corpus / f"{doc_id}.pdf", ocr=ocr, doc_id=doc_id)


def test_v1_contract_amendment_and_table_stitching(small_corpus, golden_map):
    g = golden_map["contract_01"]
    doc = _doc(small_corpus, "contract_01")
    rec = extract_v1(doc, "contract")
    assert rec.fields["termination_notice_days"].value == "45"
    assert rec.fields["contract_value"].value == g.fields["contract_value"].value
    assert rec.fields["contract_value"].source_kind == "amendment"
    assert rec.fields["contract_value"].evidence.section == "7. Amendments"
    assert rec.fields["contract_value"].evidence.verified is True
    assert rec.fields["vendor_name"].value == "Northwind Systems Ltd"
    rows = rec.tables["line_items"].rows
    assert [r.cells for r in rows] == [r.cells for r in g.tables["line_items"].rows]
    assert len({r.page for r in rows}) == 2  # continued on the next page
    assert all(r.verified for r in rows)
    f_out, t_out = evaluate_document(rec, g, CONTRACT)
    assert all(o.grounded for o in f_out)
    assert t_out[0].exact_rows == t_out[0].gold_rows == 4


def test_v0_uses_stale_values_and_misses_continuation(small_corpus, golden_map):
    g = golden_map["contract_01"]
    doc = _doc(small_corpus, "contract_01")
    rec = extract_v0(doc, "contract")
    assert rec.fields["termination_notice_days"].value == "90"  # stale, pre-amendment
    assert rec.fields["contract_value"].value != g.fields["contract_value"].value
    assert rec.fields["termination_notice_days"].evidence.section is None
    assert len(rec.tables["line_items"].rows) == 3  # misses rows after the page break
    f_out, t_out = evaluate_document(rec, g, CONTRACT)
    assert not any(o.grounded for o in f_out)
    labels = {label for o in f_out for label in o.failures}
    assert "wrong_value_stale" in labels
    assert "wrong_locator" in labels
    assert "citation_not_in_source" in labels
    assert "missed_row" in t_out[0].failures


def test_v1_inspection_wrapped_cells_and_split_table(small_corpus, golden_map):
    g = golden_map["inspection_report_01"]
    doc = _doc(small_corpus, "inspection_report_01")
    rec = extract_v1(doc, "inspection_report")
    rows = rec.tables["findings"].rows
    assert [r.cells for r in rows] == [r.cells for r in g.tables["findings"].rows]
    assert len({r.page for r in rows}) == 2
    f_out, t_out = evaluate_document(rec, g, INSPECTION)
    assert all(o.grounded for o in f_out)
    assert t_out[0].failures.get("wrong_table_cell", 0) == 0
    assert t_out[0].exact_rows == t_out[0].gold_rows


def test_v1_vendor_with_trailing_period(small_corpus, golden_map):
    # contract index 2 uses "Blue Harbor Analytics Inc." (period inside the canonical value)
    from docintel.corpus import _generate_contract
    import random
    from pathlib import Path
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        rec_g, _ = _generate_contract(Path(td), 2, random.Random(20261220 + 101 + 2 * 13))
        doc = load_document(Path(td) / rec_g.path, ocr="none", doc_id=rec_g.doc_id)
        rec = extract_v1(doc, "contract")
        assert rec.fields["vendor_name"].value == rec_g.fields["vendor_name"].value == "Blue Harbor Analytics Inc."
        assert rec.fields["customer_name"].value == rec_g.fields["customer_name"].value


def test_gate_rejects_unverifiable_evidence(small_corpus, golden_map):
    g = golden_map["contract_01"]
    doc = _doc(small_corpus, "contract_01")
    rec = extract_v1(doc, "contract", gate=False)
    assert rec.fields["contract_id"].evidence.verified is None
    # Corrupt the snippet and run the gate manually
    from docintel.extract import _gate_field, _page_token_index
    from docintel.layout import prepare_document
    doc2 = _doc(small_corpus, "contract_01")
    prepare_document(doc2)
    rec2 = extract_v1(doc2, "contract", gate=False)
    rec2.fields["contract_id"].evidence.snippet = "Contract ID: MSA-9999-0000"
    _gate_field(rec2.fields["contract_id"], _page_token_index(doc2))
    assert rec2.fields["contract_id"].status == "unverified"
    assert rec2.fields["contract_id"].evidence.verified is False
    f_out, _ = evaluate_document(rec2, g, CONTRACT)
    cid = [o for o in f_out if o.field == "contract_id"][0]
    assert not cid.grounded
    assert "citation_not_in_source" in cid.failures


def test_parse_table_anchors_only_requested_table(small_corpus):
    doc = _doc(small_corpus, "inspection_report_01")
    prepare_document(doc)
    findings = parse_table(doc, INSPECTION.tables[0])
    assert findings.found and len(findings.rows) >= 7
    # the appendix measurement-log table must not leak into findings
    assert all(r.cells[0].startswith("F-") for r in findings.rows)


@pytest.mark.skipif(resolve_backend("auto") == "none", reason="no OCR backend available")
def test_v1_scanned_form_uses_ocr_and_verifies_evidence(small_corpus, golden_map):
    g = golden_map["scanned_form_01"]
    doc = load_document(small_corpus / "scanned_form_01.pdf", ocr="auto", doc_id="scanned_form_01")
    assert doc.ocr_used is True
    assert doc.meta["ocr_backend"] in ("apple_vision", "tesseract")
    rec = extract_v1(doc, "scanned_form")
    assert rec.meta["ocr_used"] is True
    for name in ("form_number", "applicant_name", "submission_date", "amount_requested", "currency"):
        assert rec.fields[name].value == g.fields[name].value
        assert rec.fields[name].evidence.verified is True
    assert rec.tables["expenses"].found
    assert [r.cells for r in rec.tables["expenses"].rows] == [r.cells for r in g.tables["expenses"].rows]


def test_v0_has_no_ocr_path(small_corpus, golden_map):
    g = golden_map["scanned_form_01"]
    doc = load_document(small_corpus / "scanned_form_01.pdf", ocr="none", doc_id="scanned_form_01")
    rec = extract_v0(doc, "scanned_form")
    assert all(r.status == "missing" for r in rec.fields.values())
    assert rec.tables["expenses"].found is False
    f_out, t_out = evaluate_document(rec, g, SCANNED_FORM)
    assert all("missed_field" in o.failures for o in f_out)
    assert "missed_table" in t_out[0].failures
