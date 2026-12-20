"""Extractors: grounded layout-aware pipeline (v1) and flat-regex naive baseline (v0)."""
from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass

from .layout import parse_table, prepare_document
from .normalize import collapse_ws, norm_cell, parse_value
from .schema import Document, Evidence, ExtractionRecord, FieldResult, Line, TableResult, TableRow
from .schemas import SCHEMAS, FieldSpec, TableSpec

V1 = "v1_grounded"
V0 = "v0_naive"

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_AMENDMENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("termination_notice_days", re.compile(r"Termination\s+Notice\s+is\s+changed\s+from\s+(\d+)\s+days?\s+to\s+(\d+)\s+days?", re.I)),
    ("contract_value", re.compile(r"Contract\s+Value\s+is\s+revised\s+from\s+USD\s+([\d,]+\.\d{2})\s+to\s+USD\s+([\d,]+\.\d{2})", re.I)),
    ("vendor_name", re.compile(r"Vendor\s+name\s+is\s+changed\s+from\s+(.+?)\s+to\s+(.+?)\.?\s*$", re.I)),
    ("governing_law", re.compile(r"Governing\s+Law\s+is\s+changed\s+from\s+(.+?)\s+to\s+(.+?)\.?\s*$", re.I)),
]


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _page_token_index(doc: Document) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for page in doc.pages:
        toks: list[str] = []
        for ln in page.lines:
            if ln.is_noise:
                continue
            toks.extend(_tokens(ln.text))
        out[page.number] = toks
    return out


def _contains_contiguous(haystack: list[str], needle: list[str]) -> bool:
    if not needle:
        return True
    n = len(needle)
    first = needle[0]
    for i in range(0, len(haystack) - n + 1):
        if haystack[i] == first and haystack[i:i + n] == needle:
            return True
    return False


def _snippet_in_page(snippet: str, page_tokens: list[str]) -> bool:
    needle = _tokens(snippet)
    if not needle:
        return False
    if _contains_contiguous(page_tokens, needle):
        return True
    # Fallback: token recall for snippets whose words were re-ordered by layout.
    have = Counter(page_tokens)
    hits = sum(min(c, have.get(tok, 0)) for tok, c in Counter(needle).items())
    return hits / len(needle) >= 0.95


def _evidence(line: Line) -> Evidence:
    return Evidence(
        page=line.page,
        section=line.section,
        snippet=collapse_ws(line.text),
        bbox=[round(line.x0, 1), round(line.y0, 1), round(line.x1, 1), round(line.y1, 1)],
        verified=None,
    )


@dataclass
class _Candidate:
    value: str
    line: Line


def _label_regex(spec: FieldSpec) -> re.Pattern[str]:
    labels = "|".join(spec.labels)
    return re.compile(rf"^\s*(?:{labels})\b\s*[:=]\s*(.+?)\s*$", re.I)


def _ocr_label_regex(spec: FieldSpec) -> re.Pattern[str]:
    """Slightly looser pattern used on OCR lines (labels can lose the colon)."""
    labels = "|".join(spec.labels)
    return re.compile(rf"^\s*(?:{labels})\b\s*[:=]?\s+(.+?)\s*$", re.I)


def _find_field_candidates(doc: Document, spec: FieldSpec) -> list[_Candidate]:
    strict = _label_regex(spec)
    loose = _ocr_label_regex(spec)
    out: list[_Candidate] = []
    for page in doc.pages:
        for ln in page.lines:
            if ln.is_noise:
                continue
            rx = loose if ln.source == "ocr" else strict
            m = rx.match(ln.text)
            if not m:
                continue
            raw = m.group(1).strip()
            # Guard against prose lines that merely start with the label word.
            if ln.source == "ocr" and ":" not in ln.text and len(raw.split()) > 6:
                continue
            parsed = parse_value(spec.value_type, raw)
            if parsed is None:
                continue
            out.append(_Candidate(value=parsed, line=ln))
    return out


def _extract_field_v1(doc: Document, spec: FieldSpec) -> FieldResult:
    cands = _find_field_candidates(doc, spec)
    if not cands:
        return FieldResult(status="missing")
    chosen = cands[0]
    return FieldResult(
        value=chosen.value,
        evidence=_evidence(chosen.line),
        status="extracted",
        source_kind="kv",
    )


def _apply_amendments_v1(doc: Document, fields: dict[str, FieldResult]) -> None:
    for page in doc.pages:
        for ln in page.lines:
            if ln.is_noise:
                continue
            sec = (ln.section or "").lower()
            if "amendment" not in sec:
                continue
            for field_name, rx in _AMENDMENT_PATTERNS:
                m = rx.search(ln.text)
                if not m:
                    continue
                spec_type = {s.name: s for s in SCHEMAS["contract"].fields}[field_name].value_type
                new_raw = m.group(2)
                new_val = parse_value(spec_type, new_raw)
                if new_val is None:
                    continue
                prev = fields.get(field_name)
                note = None
                if prev is not None and prev.value is not None:
                    note = f"amendment overrides earlier value {prev.value!r} -> {new_val!r}"
                fields[field_name] = FieldResult(
                    value=new_val,
                    evidence=_evidence(ln),
                    status="extracted",
                    source_kind="amendment",
                    note=note,
                )


def _gate_field(res: FieldResult, page_tokens: dict[int, list[str]]) -> None:
    if res.value is None or res.evidence is None:
        res.status = "missing"
        return
    ok = _snippet_in_page(res.evidence.snippet, page_tokens.get(res.evidence.page, []))
    res.evidence.verified = ok
    if ok:
        res.status = "extracted"
        res.evidence.gate_note = "snippet found on cited page"
    else:
        res.status = "unverified"
        res.evidence.gate_note = "snippet not found on cited page"


def _row_verified(cells: list[str], page_tokens: list[str]) -> bool:
    need = Counter()
    for cell in cells:
        need.update(_tokens(cell))
    total = sum(need.values())
    if total == 0:
        return False
    have = Counter(page_tokens)
    hits = sum(min(c, have.get(tok, 0)) for tok, c in need.items())
    return hits / total >= 0.95


def extract_v1(doc: Document, doc_type: str, gate: bool = True) -> ExtractionRecord:
    """Layout-aware extraction with evidence mapping and an evidence grounding gate."""
    t0 = time.perf_counter()
    schema = SCHEMAS[doc_type]
    prepare_document(doc)
    page_tokens = _page_token_index(doc)

    fields: dict[str, FieldResult] = {}
    for spec in schema.fields:
        fields[spec.name] = _extract_field_v1(doc, spec)
    if doc_type == "contract":
        _apply_amendments_v1(doc, fields)
    for res in fields.values():
        if gate:
            _gate_field(res, page_tokens)
        elif res.value is not None and res.evidence is not None:
            res.evidence.verified = None
            res.status = "extracted"

    tables: dict[str, TableResult] = {}
    for tspec in schema.tables:
        parsed = parse_table(doc, tspec)
        rows: list[TableRow] = []
        for prow in parsed.rows:
            cells = [norm_cell(c, t) for c, t in zip(prow.cells, tspec.column_types)]
            verified: bool | None = None
            if gate:
                verified = _row_verified([c for c in prow.cells if c], page_tokens.get(prow.page, []))
            rows.append(TableRow(cells=cells, page=prow.page, section=prow.section, verified=verified))
        tables[tspec.name] = TableResult(found=parsed.found, columns=list(tspec.columns), rows=rows)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ExtractionRecord(
        doc_id=doc.doc_id,
        doc_type=doc_type,
        extractor=V1,
        fields=fields,
        tables=tables,
        latency_ms=round(latency_ms, 3),
        meta={
            "pages": len(doc.pages),
            "ocr_used": doc.ocr_used,
            "ocr_backend": doc.meta.get("ocr_backend"),
            "gate": gate,
        },
    )


# --------------------------------------------------------------------------- #
# v0: flat-regex naive baseline (no layout, no amendments, no OCR, no evidence)
# --------------------------------------------------------------------------- #
@dataclass
class _FlatText:
    text: str
    page_starts: list[tuple[int, int]]  # (char offset, page number)
    pages_layout: list[tuple[int, str]]


def _flat_text(doc: Document) -> _FlatText:
    parts: list[str] = []
    starts: list[tuple[int, int]] = []
    pages_layout: list[tuple[int, str]] = []
    offset = 0
    for page in doc.pages:
        layout = page.layout_text or ""
        starts.append((offset, page.number))
        pages_layout.append((page.number, layout))
        parts.append(layout)
        offset += len(layout) + 1
    return _FlatText(text="\n".join(parts), page_starts=starts, pages_layout=pages_layout)


def _offset_to_page(flat: _FlatText, offset: int) -> int:
    page = flat.page_starts[0][1] if flat.page_starts else 1
    for start, number in flat.page_starts:
        if offset >= start:
            page = number
        else:
            break
    return page


def _extract_field_v0(flat: _FlatText, spec: FieldSpec) -> FieldResult:
    labels = "|".join(spec.labels)
    rx = re.compile(rf"^[ \t]*(?:{labels})\b[ \t]*[:=][ \t]*(.+?)[ \t]*$", re.I | re.M)
    m = rx.search(flat.text)
    if not m:
        return FieldResult(status="missing")
    raw = m.group(1).strip()
    parsed = parse_value(spec.value_type, raw)
    if parsed is None:
        return FieldResult(status="missing")
    page = _offset_to_page(flat, m.start())
    return FieldResult(
        value=parsed,
        evidence=Evidence(page=page, section=None, snippet=collapse_ws(raw), bbox=None, verified=None),
        status="extracted",
        source_kind="flat_regex",
    )


def _split_layout_cells(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped:
        return []
    return [c.strip() for c in re.split(r"\s{2,}", stripped) if c.strip()]


def _header_matches_cells(cells: list[str], tspec: TableSpec) -> bool:
    if len(cells) != len(tspec.columns):
        return False
    for i, pat in enumerate(tspec.header_patterns):
        if not re.search(pat, cells[i], re.I):
            return False
    return True


def _extract_table_v0(doc: Document, tspec: TableSpec) -> TableResult:
    """Naive: first ruled table on the first page that has one; no continuation pages, no OCR."""
    result = TableResult(found=False, columns=list(tspec.columns), rows=[])
    for page in doc.pages:
        for tbl in page.naive_tables:
            if not tbl:
                continue
            header = [collapse_ws(c) for c in tbl[0]]
            if not _header_matches_cells(header, tspec):
                continue
            result.found = True
            for raw_row in tbl[1:]:
                rcells = [collapse_ws(c) for c in raw_row]
                if not any(rcells):
                    continue
                first = re.sub(r"[^a-z]", "", rcells[0].lower())
                if first in ("total", "subtotal"):
                    return result
                if len(rcells) < len(tspec.columns):
                    rcells = rcells + [""] * (len(tspec.columns) - len(rcells))
                rcells = rcells[: len(tspec.columns)]
                norm = [norm_cell(c, t) for c, t in zip(rcells, tspec.column_types)]
                result.rows.append(TableRow(cells=norm, page=page.number, section=None, verified=None))
            return result  # naive: first matching table only, never stitched across pages
    return result


def extract_v0(doc: Document, doc_type: str, gate: bool = True) -> ExtractionRecord:
    """Naive flat-regex baseline: first match wins, no amendment/OCR/evidence handling."""
    t0 = time.perf_counter()
    schema = SCHEMAS[doc_type]
    flat = _flat_text(doc)
    fields = {spec.name: _extract_field_v0(flat, spec) for spec in schema.fields}
    tables = {tspec.name: _extract_table_v0(doc, tspec) for tspec in schema.tables}
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ExtractionRecord(
        doc_id=doc.doc_id,
        doc_type=doc_type,
        extractor=V0,
        fields=fields,
        tables=tables,
        latency_ms=round(latency_ms, 3),
        meta={"pages": len(doc.pages), "ocr_used": False, "ocr_backend": "none", "gate": False},
    )


def extract_with(name: str, doc: Document, doc_type: str, gate: bool = True) -> ExtractionRecord:
    if name == V1:
        return extract_v1(doc, doc_type, gate=gate)
    if name == V0:
        return extract_v0(doc, doc_type, gate=gate)
    raise ValueError(f"unknown extractor: {name!r}")
