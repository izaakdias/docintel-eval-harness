import json
import os

from fastapi.testclient import TestClient

from docintel.api import app


def test_health_and_landing():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["ocr_backend"] in ("apple_vision", "tesseract", "none")
    assert "docintel-eval-harness" in client.get("/").text


def test_extract_contract_pdf(small_corpus, golden_map, monkeypatch):
    monkeypatch.setenv("DOCINTEL_RESULTS", str(small_corpus / "_no_results"))
    client = TestClient(app)
    pdf = (small_corpus / "contract_01.pdf").read_bytes()
    r = client.post("/extract?doc_type=contract&ocr=none", content=pdf, headers={"Content-Type": "application/pdf"})
    assert r.status_code == 200, r.text
    data = r.json()
    g = golden_map["contract_01"]
    fields = data["record"]["fields"]
    assert fields["contract_value"]["value"] == g.fields["contract_value"].value
    assert fields["termination_notice_days"]["value"] == "45"
    assert fields["contract_value"]["evidence"]["verified"] is True
    assert fields["contract_value"]["evidence"]["section"] == "7. Amendments"
    rows = data["record"]["tables"]["line_items"]["rows"]
    assert len(rows) == 4
    assert data["document"]["pages"] == 4


def test_extract_rejects_bad_input(small_corpus):
    client = TestClient(app)
    r1 = client.post("/extract?doc_type=nope", content=b"%PDF-1.4", headers={"Content-Type": "application/pdf"})
    assert r1.status_code == 400
    r2 = client.post("/extract?doc_type=contract", content=b"not a pdf", headers={"Content-Type": "application/pdf"})
    assert r2.status_code == 400
    r3 = client.post("/extract?doc_type=contract", content=b"", headers={"Content-Type": "application/pdf"})
    assert r3.status_code == 400


def test_metrics_and_report_endpoints(repo_results_dir, monkeypatch):
    assert (repo_results_dir / "eval_v1.json").exists(), "run `docintel demo` or the eval pipeline before tests"
    monkeypatch.setenv("DOCINTEL_RESULTS", str(repo_results_dir))
    monkeypatch.setenv("DOCINTEL_DOCS", str(repo_results_dir.parent / "docs"))
    client = TestClient(app)
    r = client.get("/metrics")
    assert r.status_code == 200
    data = r.json()
    assert data["extraction"]["metrics"]["field_value_accuracy"] >= 0.9
    assert "retrieval" in data
    assert data["retrieval"]["results"]["hybrid_rerank"]["ndcg@10"] > 0
    rep = client.get("/report")
    assert rep.status_code == 200
    assert "Extraction scorecard" in rep.text
