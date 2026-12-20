import json

from docintel.corpus import generate_corpus, load_golden, load_qa
from docintel.pdf import load_document


def test_generation_is_deterministic(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    generate_corpus(a, seed=7, per_type=1, manual_pages=8, include_manual=True)
    generate_corpus(b, seed=7, per_type=1, manual_pages=8, include_manual=True)
    assert (a / "golden.json").read_text() == (b / "golden.json").read_text()
    assert (a / "qa.json").read_text() == (b / "qa.json").read_text()
    # PDF bytes are deterministic too (fixed metadata, no timestamps)
    for name in ("contract_01.pdf", "inspection_report_01.pdf", "scanned_form_01.pdf"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_corpus_layout(small_corpus):
    goldens = load_golden(small_corpus)
    types = sorted(g.doc_type for g in goldens)
    assert types == ["contract", "inspection_report", "scanned_form", "technical_manual"]
    assert len(load_qa(small_corpus)) > 0


def test_contract_amendment_overrides_base_terms(golden_map):
    g = golden_map["contract_01"]
    # index 0 has an amendment changing notice days and contract value
    assert g.fields["termination_notice_days"].source_section == "7. Amendments"
    assert g.fields["contract_value"].source_section == "7. Amendments"
    assert g.fields["termination_notice_days"].value == "45"
    assert "90" in g.fields["termination_notice_days"].obsolete_values
    assert g.fields["vendor_name"].source_section == "1. Key Terms"
    assert g.fields["vendor_name"].value == "Northwind Systems Ltd"
    # line items table must split across pages for index 0 (split_after=3, 4 rows)
    rows = g.tables["line_items"].rows
    assert len(rows) == 4
    assert len({r.page for r in rows}) == 2


def test_inspection_table_splits_across_pages(golden_map):
    g = golden_map["inspection_report_01"]
    rows = g.tables["findings"].rows
    assert len(rows) >= 7
    assert len({r.page for r in rows}) == 2
    assert all(len(r.cells) == 6 for r in rows)


def test_scanned_form_has_no_text_layer(small_corpus):
    doc = load_document(small_corpus / "scanned_form_01.pdf", ocr="none")
    assert len(doc.pages) == 1
    assert doc.pages[0].lines == []
    assert not doc.ocr_used


def test_manual_qa_points_to_existing_sections(small_corpus, qa_items):
    from docintel.retrieval import chunk_manual
    chunks = chunk_manual(small_corpus / "technical_manual.pdf")
    headings = {c.heading for c in chunks}
    assert any(h.startswith("Chapter ") for h in headings)
    assert any("Model Specifications" in h for h in headings)
    for q in qa_items:
        assert all(h in headings for h in q["gold_sections"]), q["id"]
    kinds = {q["kind"] for q in qa_items}
    assert "fact" in kinds
