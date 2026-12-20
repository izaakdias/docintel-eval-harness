### Extraction: naive baseline vs grounded pipeline

| Metric | v0_naive | v1_grounded | Delta |
|---|---|---|---|
| Field value accuracy | 60.0% | 100.0% | +40.0 pp |
| Field grounded accuracy (value + verified evidence + right page/section) | 0.0% | 100.0% | +100.0 pp |
| Table row F1 (exact rows) | 66.7% | 94.7% | +28.1 pp |
| Table row precision | 100.0% | 100.0% | +0.0 pp |
| Table row recall | 50.0% | 90.0% | +40.0 pp |
| Table cell accuracy | 53.2% | 93.6% | +40.4 pp |
| Table grounded row accuracy | 0.0% | 90.0% | +90.0 pp |

### v1_grounded by document type

| Doc type | Docs | Field acc. | Grounded acc. | Table row F1 | Table cell acc. | ms/doc |
|---|---|---|---|---|---|---|
| contract | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 83 |
| inspection_report | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 73 |
| scanned_form | 5 | 100.0% | 100.0% | 75.0% | 60.0% | 389 |

### Failure taxonomy (event counts)

| Failure label | v0_naive | v1_grounded | Status |
|---|---|---|---|
| `citation_not_in_source` | 69 | 0 | resolved |
| `missed_field` | 40 | 0 | resolved |
| `missed_row` | 40 | 8 | reduced |
| `missed_table` | 5 | 2 | reduced |
| `table_row_unverified` | 40 | 0 | resolved |
| `table_row_wrong_locator` | 40 | 0 | resolved |
| `wrong_locator` | 69 | 0 | resolved |
| `wrong_value_stale` | 6 | 0 | resolved |

### Regression gate

**PASS** — all floors and no-regression checks satisfied

### Hybrid retrieval benchmark (521 chunks, 77 questions over 401 pages)

| Retriever | Recall@5 | Recall@10 | MRR | nDCG@10 | ms/query |
|---|---|---|---|---|---|
| `bm25` | 84.7% | 85.5% | 0.829 | 0.830 | 0.76 |
| `dense_lsa` | 71.4% | 77.9% | 0.736 | 0.716 | 0.16 |
| `hybrid_rrf` | 81.8% | 84.0% | 0.808 | 0.799 | 0.92 |
| `hybrid_rerank` | 84.9% | 85.5% | 0.844 | 0.842 | 3.61 |

### Retrieval by question type

| Question type | Retriever | Recall@5 | MRR | nDCG@10 |
|---|---|---|---|---|
| chapter_threshold | `bm25` | 1.7% | 0.070 | 0.042 |
| chapter_threshold | `dense_lsa` | 0.0% | 0.015 | 0.000 |
| chapter_threshold | `hybrid_rrf` | 0.0% | 0.041 | 0.009 |
| chapter_threshold | `hybrid_rerank` | 3.1% | 0.080 | 0.045 |
| collision | `bm25` | 100.0% | 0.900 | 0.919 |
| collision | `dense_lsa` | 55.0% | 0.671 | 0.580 |
| collision | `hybrid_rrf` | 90.0% | 0.863 | 0.841 |
| collision | `hybrid_rerank` | 100.0% | 0.950 | 0.965 |
| fact | `bm25` | 100.0% | 1.000 | 1.000 |
| fact | `dense_lsa` | 97.8% | 0.958 | 0.968 |
| fact | `hybrid_rrf` | 100.0% | 0.989 | 0.992 |
| fact | `hybrid_rerank` | 100.0% | 1.000 | 1.000 |

### LLM answer + judge eval (qwen2.5-1.5b-instruct-q4_k_m, n=18)

| Answer acc. (deterministic) | Judge acc. | Judge false positives | Gold retrieved | Tokens / question | Latency / question (ms) | Cost / question (USD) |
|---|---|---|---|---|---|---|
| 38.9% | 77.8% | 7 | 77.8% | 2101.3 | 814 | 0.000000 |

| Question type | n | Answer acc. | Judge acc. | Judge FP | Gold retrieved | ms/q |
|---|---|---|---|---|---|---|
| chapter_threshold | 4 | 0.0% | 50.0% | 2 | 0.0% | 921 |
| collision | 6 | 0.0% | 83.3% | 5 | 100.0% | 903 |
| fact | 8 | 87.5% | 87.5% | 0 | 100.0% | 693 |

