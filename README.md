# docintel-eval-harness

**Offline, deterministic evaluation harness for document intelligence.** It generates messy synthetic documents (contracts with amendments, technical reports with dense tables, scanned image-only forms, a 400-page manual), extracts structured fields and tables **with page/section evidence**, classifies every failure, and gates regressions. It also benchmarks hybrid retrieval (BM25 + LSA dense + reranking) with recall@k, MRR and nDCG, plus an optional LLM answer/judge evaluation that logs tokens, latency and cost.

Everything runs locally with no API keys and no real data. The numbers below are measured by running this repository's code (seed `20261220`, macOS / Apple M1 Pro / Python 3.14.7, OCR backend Apple Vision); the full report is in [`docs/report.html`](docs/report.html) and the raw runs are in [`results/`](results/).

![Evaluation report preview](docs/report_preview.png)

[![ci](https://github.com/izaakdias/docintel-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/izaakdias/docintel-eval-harness/actions/workflows/ci.yml) ![Extraction scorecard](https://img.shields.io/badge/field%20value%20accuracy-60.0%25%20%E2%86%92%20100.0%25-1f4fd8) ![Grounded accuracy](https://img.shields.io/badge/grounded%20accuracy-0.0%25%20%E2%86%92%20100.0%25-0f7b52) ![Table row F1](https://img.shields.io/badge/table%20row%20F1-66.7%25%20%E2%86%92%2094.7%25-1f4fd8) ![Tests](https://img.shields.io/badge/tests-40%20passing-0f7b52)

## The problem

Real document extraction fails in ways a single accuracy number hides: a value is pulled from a superseded amendment, a table silently loses the rows that continued on the next page, a scanned form was never OCR'd, or a citation points at the wrong page. Teams need to know **which** failure occurred, **where** the evidence is, and whether a change made things worse.

This harness makes those failures first-class:

- **Messy synthetic corpus** with golden labels, generated from a seed and byte-for-byte reproducible.
- **Evidence mapping** — every field and table row carries `{page, section, snippet, bbox, verified}`.
- **Grounding gate** — a field whose snippet cannot be found on its cited page is marked `unverified` instead of trusted.
- **Failure taxonomy** with 12 labels, automatically applied per field and per table row.
- **Version comparison + regression gate** (`compare`, `gate`) used in CI.
- **Hybrid retrieval benchmark** on a 401-page manual with three question types.
- **Optional LLM answer + judge eval** against any OpenAI-compatible endpoint (a local llama.cpp server in the measured run).

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

docintel demo --out-dir demo_out         # generate corpus → evaluate v0/v1 → compare → RAG eval → gate → HTML report
open demo_out/report.html
```

Measured run in this repository (about 15 s end-to-end on an M1 Pro, excluding a one-off OCR engine warm-up):

```bash
docintel generate --out data/corpus --per-type 5 --manual-pages 400
docintel eval --corpus data/corpus --extractor v0_naive --ocr none --out results/eval_v0.json
docintel eval --corpus data/corpus --extractor v1_grounded --ocr auto --out results/eval_v1.json
docintel compare --baseline results/eval_v0.json --candidate results/eval_v1.json --out results/comparison.json
docintel rag-eval --corpus data/corpus --out results/rag.json
docintel gate --candidate results/eval_v1.json --baseline results/eval_v0.json --out results/gate.json
docintel report --results-dir results --html docs/report.html --md results/summary.md
```

## Corpus

`docintel generate` creates **15 extraction documents** (115 gold fields, 80 gold table rows) plus a **401-page manual** (960 pump models, 521 section chunks, 77 QA pairs):

| Family | Count | What makes it messy |
|---|---|---|
| `contract` | 5 | Multi-page PDF, key-terms block, cover date distractor, line-item table that **splits across pages**, amendments that override earlier terms (`Amendment No. 1` changes notice period / contract value / governing law; one contract has two amendments). |
| `inspection_report` | 5 | Technical report with **wrapped table cells**, a findings table forced to continue on the next page with a repeated header, and a distractor appendix table with different columns. |
| `scanned_form` | 5 | **Image-only PDF** (no text layer): rendered with PIL then rotated, blurred, noised, JPEG-compressed and resampled, with a semi-transparent stamp. 2 of 5 are a harder profile (1.5–2.4° rotation, 0.8× resample, stamp over the last expense rows). |
| `technical_manual` | 1 (401 pages) | 40 chapters, 960 model spec cards, comparison tables, repeated boilerplate; used for the retrieval and LLM benchmarks. |

All names, companies, values and scans are synthetic. PDFs are deterministic (`reportlab` invariant mode): regenerating with the same seed gives identical bytes for all 15 extraction documents.

## Results: extraction

**v0_naive** is a flat-regex baseline: first match wins, no amendment handling, no OCR, per-page table extraction without continuation stitching and no evidence. **v1_grounded** adds layout analysis, geometry-based table reconstruction across pages, amendment resolution, OCR fallback and the grounding gate.

| Metric | v0_naive | v1_grounded | Delta |
|---|---:|---:|---:|
| Field value accuracy | 60.0% | **100.0%** | +40.0 pp |
| Field grounded accuracy (value + verified snippet + right page & section) | 0.0% | **100.0%** | +100.0 pp |
| Table row F1 (exact rows) | 66.7% | **94.7%** | +28.1 pp |
| Table row precision | 100.0% | 100.0% | +0.0 pp |
| Table row recall | 50.0% | **90.0%** | +40.0 pp |
| Table cell accuracy | 53.2% | **93.6%** | +40.4 pp |
| Table grounded row accuracy | 0.0% | **90.0%** | +90.0 pp |

By document family (v1_grounded; latency is end-to-end per document including OCR, excluding the 271 ms one-off OCR warm-up):

| Doc type | Docs | Field acc. | Grounded acc. | Table row F1 | Table cell acc. | ms/doc |
|---|---:|---:|---:|---:|---:|---:|
| `contract` | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 83 |
| `inspection_report` | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 73 |
| `scanned_form` | 5 | 100.0% | 100.0% | 75.0% | 60.0% | 389 |
| **overall** | **15** | **100.0%** | **100.0%** | **94.7%** | **93.6%** | **181** |

### Why it failed → what changed → number

| Failure mode observed in v0_naive | Change in v1_grounded | Measured effect |
|---|---|---|
| **Stale pre-amendment values** (`wrong_value_stale`: 6 events; all 4 amended contracts picked the original notice period / value / law) | Detect the amendments section, parse override clauses, let the latest amendment win, cite the clause line | `wrong_value_stale` 6 → **0**; contract field accuracy 85.0% → **100%** |
| **Lost table context** (`missed_row` 40, `missed_table` 5; recall 50.0%). Page-scoped extraction dropped continuation pages and wrapped rows | Column bounds from vertical whitespace gutters across header + rows; follow repeated-header continuation pages; merge wrapped single-column lines | Table row recall 50.0% → **90.0%**; `missed_table` 5 → **2**, `missed_row` 40 → **8** |
| **No OCR path** (`missed_field` 40; scanned-form field accuracy 0.0%) | Rasterise image-only pages (pdfium), OCR with word boxes (Apple Vision on macOS, Tesseract elsewhere), then run the same layout parser | `missed_field` 40 → **0**; scanned-form fields **100%**; 3 normal scans table F1 **100%** |
| **No evidence / wrong citations** (`citation_not_in_source` 69, `wrong_locator` 69; grounded accuracy 0.0%) | Attach `{page, section, snippet, bbox}` to every value and row; verify snippets back against the cited page (fail-closed) | Grounded accuracy 0.0% → **100.0%**; `citation_not_in_source` 69 → **0**; `wrong_locator` 69 → **0** |

Example of an evidence-gated record with an amendment override (`docs/example_extraction.json`):

```json
"contract_value": {
  "value": "136446.36",
  "evidence": {
    "page": 3,
    "section": "7. Amendments",
    "snippet": "- The Contract Value is revised from USD 127,466.68 to USD 136,446.36.",
    "verified": true,
    "gate_note": "snippet found on cited page"
  },
  "status": "extracted",
  "source_kind": "amendment",
  "note": "amendment overrides earlier value '127466.68' -> '136446.36'"
}
```

### What still fails in v1 (and why that is useful)

The 2 hard-profile scans (`scanned_form_03`, `scanned_form_05`) still produce **missed_table 2, missed_row 8**: the stronger rotation + stamp over the last rows makes the OCR lines merge across table columns, so the geometry parser correctly refuses to guess. Their key/value fields are still 100% accurate. The taxonomy points straight at the defect instead of hiding it in an aggregate; next step is deskew / line-level re-OCR at higher DPI before parsing.

## Results: hybrid retrieval

Benchmark on the 401-page manual: 521 section-aware chunks, 77 questions, 0 missing gold sections. Four retrievers over the same chunks:

| Retriever | Recall@5 | Recall@10 | MRR | nDCG@10 | ms/query |
|---|---:|---:|---:|---:|---:|
| `bm25` | 84.7% | 85.5% | 0.829 | 0.830 | 0.76 |
| `dense_lsa` (TF-IDF + 64-dim SVD) | 71.4% | 77.9% | 0.736 | 0.716 | 0.16 |
| `hybrid_rrf` (weighted RRF, dense weight 0.5) | 81.8% | 84.0% | 0.808 | 0.799 | 0.92 |
| `hybrid_rerank` (RRF top-30 + lexical reranker) | **84.9%** | **85.5%** | **0.844** | **0.842** | 3.61 |

**Where the differences come from** (recall@5 / nDCG@10):

| Question type | n | bm25 | dense_lsa | hybrid_rrf | hybrid_rerank |
|---|---:|---|---|---|---|
| `fact` — one model code + paraphrased attribute | 45 | 100% / 1.000 | 97.8% / 0.968 | 100% / 0.992 | 100% / 1.000 |
| `collision` — "which models have max pressure X?" (exactly 2 gold sections each) | 20 | 100% / 0.919 | 55.0% / 0.580 | 90.0% / 0.841 | **100% / 0.965** |
| `chapter_threshold` — "which models in Chapter N are above X bar?" (3–6 gold sections) | 12 | 1.7% / 0.042 | 0% / 0.000 | 0% / 0.009 | 3.1% / 0.045 |

Takeaways:

- **Identifier questions saturate every retriever** — when a unique model code is in the query, lexical and dense both hit 100%.
- **The collision set is where retrieval quality shows up.** Dense LSA alone drops to 55% recall@5; unweighted fusion dilutes BM25 with that noisy leg (81.8%); the reranker's exact-value proximity and heading signals recover to 100% recall@5 and lift MRR from 0.900 (BM25) to 0.950.
- **Aggregation questions are a retrieval wall, not a ranking problem.** Every single-shot chunk retriever is near 0% on chapter-threshold queries because the answer requires comparing many spec cards; it needs query decomposition or a filtered scan, not better ranking.

## Results: LLM answer + judge (optional)

Measured locally with `llama-server` and **Qwen2.5-1.5B-Instruct Q4_K_M** (temperature 0, top-5 chunks from `hybrid_rerank`, 18 balanced questions: 8 fact / 6 collision / 4 chapter_threshold):

| Metric | Value |
|---|---:|
| Deterministic answer accuracy (model-code set or token F1 ≥ 0.90) | **38.9%** |
| LLM-judge accuracy (same 1.5B model as judge) | 77.8% |
| Judge false positives / false negatives | **7** / 0 |
| Gold chunk retrieved | 77.8% |
| Tokens (answer + judge) | 37,824 total · 2,101 per question |
| Latency (answer + judge) | 814 ms per question (237 ms answer, 576 ms judge) |
| Cost at configured local prices ($0/M) | $0.000000 / question |

| Question type | n | Answer acc. | Judge acc. | Judge FP | Gold retrieved |
|---|---:|---:|---:|---:|---:|
| `fact` | 8 | 87.5% | 87.5% | 0 | 100% |
| `collision` | 6 | 0.0% | 83.3% | 5 | 100% |
| `chapter_threshold` | 4 | 0.0% | 50.0% | 2 | 0% |

What this shows:

- **The 1.5B model can copy a single fact** (7/8, e.g. `1500 operating hours`), missed one lubrication interval (`675` instead of `225 hours`).
- **It fails on multi-chunk answers**: even when the gold section is retrieved (collision: 100%), it answers from the wrong spec card or names the sibling model (`NX-593 and NX-594` instead of `NX-593 and NX-636`).
- **An LLM judge alone is not ground truth**: the same small model over-graded near-miss model codes, reporting 77.8% accuracy against 38.9% deterministic. Pairing deterministic checks with the judge exposes the 7 false positives instead of hiding them. With a hosted model, pass `DOCINTEL_LLM_BASE_URL`, `DOCINTEL_LLM_MODEL`, `DOCINTEL_LLM_API_KEY` and optional `DOCINTEL_PRICE_IN_PER_M` / `DOCINTEL_PRICE_OUT_PER_M` to get priced cost per question.

## Architecture

```
 synthetic generator (seeded, deterministic)
   ├─ contracts / inspection reports / scanned forms (PDF + golden.json)
   └─ 401-page manual (+ qa.json)
            │
            ▼
 pdf loader ── text layer (pdfplumber words + boxes) ──┐
            └─ image-only pages → rasterise → OCR ─────┤ (Apple Vision | Tesseract)
                                                       ▼
 layout: noise filter → headings → sections → tables from word geometry
   (vertical whitespace gutters, wrapped-row merge, repeated-header continuation)
                                                       │
            ┌──────────────────────────────────────────┴─────────────────────────┐
            ▼                                                                    ▼
 extract_v0 (flat regex, first match, no OCR)          extract_v1 (labels → normalized values,
                                                         amendment overrides, evidence + grounding gate)
            │                                                                    │
            └──────────────────────────┬─────────────────────────────────────────┘
                                       ▼
 taxonomy (12 labels) → metrics → compare reports → regression gate
                                                       │
        hybrid retrieval: chunker → BM25 + LSA → RRF → reranker → recall@k / MRR / nDCG
        optional: LLM answer + judge (OpenAI-compatible) → tokens, latency, cost
                                       │
                                       ▼
              CLI · FastAPI (/extract, /metrics, /report) · self-contained HTML report
```

| Module | Responsibility |
|---|---|
| `corpus.py` | Deterministic PDF layout engine, scanned-form renderer with degradations, manual generator, golden labels and QA. |
| `normalize.py` | Date / money / numeric / code normalization shared by generator and extractors. |
| `ocr.py` | OCR backends: Apple Vision (pyobjc, macOS), Tesseract CLI (TSV parser), `none`; warm-up helper. |
| `pdf.py` | Text-layer word extraction (pdfplumber) and OCR fallback (pypdfium2 raster), line clustering. |
| `layout.py` | Headers/footers, headings, sections, geometry-based table parsing. |
| `extract.py` | `v1_grounded` (labels, amendments, tables, evidence gate) and `v0_naive` baseline. |
| `taxonomy.py` | Compares extraction vs golden and classifies failures. |
| `metrics.py` | Aggregation, comparison, regression gate. |
| `retrieval.py` | Section chunker, BM25, LSA, weighted RRF, reranker, IR metrics. |
| `judge.py` | Optional OpenAI-compatible answer + judge client with token/latency/cost logging. |
| `report.py`, `api.py`, `cli.py` | Markdown/HTML reports, FastAPI service, CLI. |

### Failure taxonomy

| Label | Meaning |
|---|---|
| `missed_field` | Gold field absent from the extraction |
| `wrong_value_stale` | Extracted a superseded value (e.g. pre-amendment term) |
| `wrong_value` | Any other incorrect value (e.g. OCR misread) |
| `missed_evidence` | Value correct but no evidence attached |
| `citation_not_in_source` | Cited snippet not verifiable on the cited page (gate fails closed) |
| `wrong_locator` | Valid snippet but wrong page and/or section |
| `missed_table` | Table not found |
| `missed_row` | Gold row missing (e.g. lost continuation page) |
| `wrong_table_cell` | Cell value differs |
| `spurious_row` | Extra row not in gold |
| `table_row_unverified` | Row cells not verifiable on the cited page |
| `table_row_wrong_locator` | Row cited on wrong page/section |

## API

```bash
docintel serve --host 127.0.0.1 --port 8000
# or: uvicorn docintel.api:app --port 8000
```

- `POST /extract?doc_type=contract` with the PDF as the raw body → evidence-gated extraction JSON. `doc_type` ∈ `contract`, `inspection_report`, `scanned_form`.
- `GET /metrics` → latest committed results (extraction metrics, deltas, failure changes, gate, retrieval, LLM judge).
- `GET /report` → HTML report; `GET /docs` → Swagger UI; `GET /health`.

```bash
# generate a contract and extract it through the API
docintel generate --out demo_corpus --per-type 1 --no-manual
docintel serve --port 8000 &
curl -s -X POST "http://127.0.0.1:8000/extract?doc_type=contract&ocr=none" \
  -H "Content-Type: application/pdf" --data-binary @demo_corpus/contract_01.pdf | head -c 600
```

## Docker

```bash
docker build -t docintel-eval .
docker run --rm docintel-eval                                  # runs the full demo in /tmp/docintel-out
docker run --rm -p 8000:8000 docintel-eval docintel serve --host 0.0.0.0
```

The image installs Tesseract (`tesseract-ocr`, `fonts-dejavu-core`) as the portable OCR backend; Apple Vision is used automatically on macOS when pyobjc is installed (`pip install -e ".[macos]"`). The Docker image was not built during the measured macOS run; the Tesseract TSV parser is covered by unit tests.

## Tests and CI

```bash
pytest -q        # 40 tests: generator determinism, normalization, layout/tables, extractors, gate, taxonomy, metrics, retrieval, API, CLI
```

`.github/workflows/ci.yml` runs the tests, generates the corpus, evaluates both extractors on the text-layer families, runs the comparison + regression gate, and runs the retrieval benchmark. Extraction and retrieval are deterministic; OCR-dependent scanned forms are evaluated locally (Apple Vision) or in the Docker image (Tesseract).

## Using it on your own documents

The schemas and label patterns live in `src/docintel/schemas.py`; the generalization to real documents comes from the mechanics, not the synthetic vocabulary:

1. **Evidence-first records** — every value and table row carries page, section, snippet, bounding box and a verification flag.
2. **Fail-closed grounding gate** — `_snippet_in_page` verifies snippets against the cited page; anything that fails is `unverified` and excluded from grounded accuracy.
3. **Geometry-based tables that survive layout changes** — column boundaries come from whitespace gutters across all table lines, not fixed offsets; continuation pages and wrapped cells are merged.
4. **Amendments and supersession** — later clauses override earlier values and must cite the overriding clause, not the original.
5. **A taxonomy wired to the regression gate** — `gate` fails on floor drops or on any failure label that did not exist in the baseline.

## Limitations

- Synthetic documents are easier than real scans for OCR; the hard-profile scans deliberately break table line grouping (2/5) and are reported, not hidden.
- The extraction is schema- and label-driven (regex + layout), not open-ended VLM extraction; it is the deterministic baseline any LLM extractor should beat and be compared against.
- The LSA dense retriever is a small-corpus linear model, not a neural embedding model; replace `LSA` with a real encoder and keep the benchmark harness.
- The measured LLM judge is a 1.5B local model; the 7 false positives show why the judge must be calibrated against deterministic checks.
- Latency numbers are from one Apple M1 Pro run and exclude one-off OCR engine warm-up (271 ms in the measured run; the first Vision call on macOS can occasionally take tens of seconds while the OS loads assets).

## License

MIT — see [LICENSE](LICENSE).
