"""FastAPI service: health, latest metrics, uploaded-PDF extraction and the HTML report."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from . import __version__
from .extract import V1, extract_v1
from .ocr import resolve_backend
from .pdf import load_document
from .schemas import SCHEMAS

app = FastAPI(
    title="docintel-eval-harness",
    version=__version__,
    description=(
        "Offline document-intelligence evaluation harness. POST a PDF to /extract to get "
        "evidence-grounded structured fields and tables; read /metrics for the latest measured evaluation."
    ),
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _results_dir() -> Path:
    return Path(os.environ.get("DOCINTEL_RESULTS", "results"))


def _docs_dir() -> Path:
    return Path(os.environ.get("DOCINTEL_DOCS", "docs"))


def _read_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


LANDING = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>docintel-eval-harness</title>
<style>body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;max-width:760px;margin:48px auto;padding:0 20px;color:#14181f;line-height:1.5}
code{background:#eef1f5;padding:1px 5px;border-radius:4px}a{color:#1f4fd8}li{margin:6px 0}</style></head><body>
<h1>docintel-eval-harness</h1>
<p>Evidence-grounded document extraction + failure taxonomy + hybrid retrieval evaluation. Runs fully offline.</p>
<ul>
<li><a href="/docs">Interactive API docs</a> (Swagger UI)</li>
<li><a href="/metrics">Latest measured metrics</a> (JSON)</li>
<li><a href="/report">Evaluation report</a> (HTML)</li>
<li><a href="/health">Health</a></li>
</ul>
<h3>Extract a PDF</h3>
<pre>curl -X POST "http://127.0.0.1:8000/extract?doc_type=contract" \\
  -H "Content-Type: application/pdf" --data-binary @contract_01.pdf</pre>
<p><code>doc_type</code>: <code>contract</code>, <code>inspection_report</code>, <code>scanned_form</code>.</p>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
def landing() -> str:
    return LANDING


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "ocr_backend": resolve_backend("auto"),
        "results_dir": str(_results_dir()),
        "results_found": (_results_dir() / "eval_v1.json").exists(),
    }


@app.get("/metrics")
def metrics() -> JSONResponse:
    rd = _results_dir()
    v1 = _read_json(rd / "eval_v1.json")
    v0 = _read_json(rd / "eval_v0.json")
    comp = _read_json(rd / "comparison.json")
    rag = _read_json(rd / "rag.json")
    llm = _read_json(rd / "llm_judge.json")
    gate = _read_json(rd / "gate.json")
    if not v1 and not rag:
        raise HTTPException(status_code=404, detail="No evaluation results found. Run `docintel demo` or `docintel eval` first.")
    payload: dict = {"extractor": v1.get("extractor") if v1 else None}
    if v1:
        payload["extraction"] = {
            "run": v1.get("run"),
            "corpus": v1.get("corpus"),
            "metrics": v1.get("metrics"),
            "by_doc_type": {dt: {"fields": b["fields"], "tables": b["tables"], "latency_ms_mean": b["latency_ms_mean"]} for dt, b in v1.get("by_doc_type", {}).items()},
            "failures": v1.get("overall", {}).get("failures", {}),
        }
    if v0:
        payload["baseline_v0_metrics"] = v0.get("metrics")
    if comp:
        payload["deltas_vs_baseline"] = comp.get("deltas")
        payload["failure_changes"] = comp.get("failures")
    if gate:
        payload["gate"] = gate
    if rag:
        payload["retrieval"] = {"corpus": rag.get("corpus"), "qa": rag.get("qa"), "results": rag.get("results"), "by_kind": rag.get("by_kind")}
    if llm:
        payload["llm_judge"] = {"model": llm.get("model"), "summary": llm.get("summary"), "by_kind": llm.get("by_kind")}
    return JSONResponse(payload)


@app.get("/report", response_class=HTMLResponse)
def report() -> str:
    for candidate in (_docs_dir() / "report.html", _results_dir() / "report.html"):
        if candidate.exists():
            return candidate.read_text()
    raise HTTPException(status_code=404, detail="No report found. Run `docintel report` first.")


@app.post("/extract")
async def extract(
    request: Request,
    doc_type: str = Query(..., description="contract | inspection_report | scanned_form"),
    ocr: str = Query("auto", description="auto | apple_vision | tesseract | none"),
    gate: bool = Query(True, description="run the evidence grounding gate"),
) -> JSONResponse:
    if doc_type not in SCHEMAS:
        raise HTTPException(status_code=400, detail=f"unknown doc_type {doc_type!r}; expected one of {sorted(SCHEMAS)}")
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="empty body; send the PDF bytes with Content-Type: application/pdf")
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF too large (max 25 MB)")
    if not body.lstrip().startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="body is not a PDF")
    if ocr not in ("auto", "apple_vision", "tesseract", "none"):
        raise HTTPException(status_code=400, detail="ocr must be one of auto, apple_vision, tesseract, none")
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(body)
            tmp_name = tmp.name
        doc = load_document(tmp_name, ocr=ocr, doc_id="upload")
        record = extract_v1(doc, doc_type, gate=gate)
        return JSONResponse({
            "record": record.to_dict(),
            "document": {"pages": len(doc.pages), "ocr_used": doc.ocr_used, "ocr_backend": doc.meta.get("ocr_backend")},
        })
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
