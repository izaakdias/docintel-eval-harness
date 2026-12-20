"""Layout analysis: headers/footers, headings, sections and geometry-based tables."""
from __future__ import annotations

import bisect
import re
import statistics
from dataclasses import dataclass, field

from .schema import Document, Line, Word
from .schemas import TableSpec

_NUMBERED_HEADING = re.compile(r"^(Chapter\s+\d+|\d+(?:\.\d+)*\.\s+[A-Z]|Appendix\s+[A-Z]\b|Amendment\s+No\.)")
_PAGE_MARK = re.compile(r"\bpage\s+\d+\b", re.I)
_BOLD_NUMBERED = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z]")


def _strip_non_alpha(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def prepare_document(doc: Document) -> Document:
    """Annotate lines in place with is_noise, is_heading and section."""
    for page in doc.pages:
        page.lines.sort(key=lambda ln: (round(ln.y0, 1), ln.x0))

    # ---- repeated header/footer detection ---------------------------------
    zone_counts: dict[str, int] = {}
    n_pages = max(1, len(doc.pages))
    for page in doc.pages:
        h = page.height
        for ln in page.lines:
            if ln.y0 > h * 0.92 or ln.y1 < h * 0.075:
                key = re.sub(r"\d+", "#", ln.text).strip().lower()
                zone_counts[key] = zone_counts.get(key, 0) + 1
    for page in doc.pages:
        h = page.height
        for ln in page.lines:
            in_zone = ln.y0 > h * 0.92 or ln.y1 < h * 0.075
            ln.is_noise = False
            if in_zone:
                if _PAGE_MARK.search(ln.text):
                    ln.is_noise = True
                elif n_pages >= 2:
                    key = re.sub(r"\d+", "#", ln.text).strip().lower()
                    if zone_counts.get(key, 0) >= max(2, int(0.5 * n_pages)):
                        ln.is_noise = True

    # ---- body typography ---------------------------------------------------
    text_lines = [ln for page in doc.pages for ln in page.lines if not ln.is_noise and ln.source == "text"]
    sizes = [ln.size for ln in text_lines if ln.size]
    body_size = statistics.median(sizes) if sizes else 10.5
    ocr_lines = [ln for page in doc.pages for ln in page.lines if not ln.is_noise and ln.source == "ocr"]
    heights = [ln.height for ln in ocr_lines]
    median_h = statistics.median(heights) if heights else 1.0

    # ---- heading detection -------------------------------------------------
    for page in doc.pages:
        for ln in page.lines:
            ln.is_heading = False
            ln.section = None
            if ln.is_noise:
                continue
            text = ln.text.strip()
            if not text:
                continue
            if ln.source == "text" and ln.size is not None:
                if ln.size >= body_size * 1.18 and len(text) <= 95:
                    ln.is_heading = True
            else:
                words = text.split()
                if (
                    len(words) <= 10
                    and ":" not in text
                    and ln.height >= median_h * 1.25
                ):
                    ln.is_heading = True
                elif _BOLD_NUMBERED.match(text) and len(words) <= 9 and not text.endswith("."):
                    ln.is_heading = True

    # ---- section assignment ------------------------------------------------
    current: str | None = None
    for page in doc.pages:
        for ln in page.lines:
            if ln.is_noise:
                ln.section = None
                continue
            if ln.is_heading:
                current = ln.text.strip()
                ln.section = current
            else:
                ln.section = current
    return doc


# --------------------------------------------------------------------------- #
# Tables from word geometry
# --------------------------------------------------------------------------- #
@dataclass
class ParsedRow:
    cells: list[str]
    page: int
    section: str | None
    line: Line


@dataclass
class TableParse:
    found: bool = False
    columns: list[str] = field(default_factory=list)
    rows: list[ParsedRow] = field(default_factory=list)


def _cluster_cells(line: Line) -> list[tuple[str, float, float]]:
    words = sorted(line.words, key=lambda w: w.x0)
    if not words:
        return []
    thresh = max(6.5, 0.62 * line.height)
    groups: list[list[Word]] = [[words[0]]]
    for w in words[1:]:
        gap = w.x0 - groups[-1][-1].x1
        if gap > thresh:
            groups.append([w])
        else:
            groups[-1].append(w)
    return [
        (" ".join(x.text for x in grp).strip(), min(x.x0 for x in grp), max(x.x1 for x in grp))
        for grp in groups
    ]


def _match_header(line: Line, spec: TableSpec) -> list[int] | None:
    cells = _cluster_cells(line)
    if len(cells) != len(spec.columns):
        return None
    used: set[int] = set()
    mapping: list[int] = []
    for pattern in spec.header_patterns:
        found = None
        for i, (text, _, _) in enumerate(cells):
            if i in used:
                continue
            if re.search(pattern, text, re.I):
                found = i
                break
        if found is None:
            return None
        used.add(found)
        mapping.append(found)
    if mapping != sorted(mapping):
        return None
    return mapping


def _column_bounds(header: Line, spec: TableSpec, page_width: float) -> list[float]:
    cells = _cluster_cells(header)
    n = len(spec.columns)
    if n == 1:
        return [0.0, page_width]
    bounds = [0.0]
    for i in range(n - 1):
        bounds.append((cells[i][2] + cells[i + 1][1]) / 2.0)
    bounds.append(page_width)
    return bounds


def _assign_words(line: Line, bounds: list[float]) -> list[list[Word]]:
    n = len(bounds) - 1
    cols: list[list[Word]] = [[] for _ in range(n)]
    for w in sorted(line.words, key=lambda x: x.x0):
        center = (w.x0 + w.x1) / 2.0
        idx = bisect.bisect_right(bounds, center) - 1
        idx = max(0, min(n - 1, idx))
        cols[idx].append(w)
    return cols


def _is_prose_like(line: Line, cols: list[list[Word]]) -> bool:
    words = line.words
    if len(words) > 14:
        return True
    populated = [c for c in cols if c]
    if len(populated) < 2:
        return False
    max_cell_words = max(len(c) for c in populated)
    stripped = line.text.rstrip()
    if stripped.endswith((".", ";", ",")) and len(words) >= 8 and max_cell_words >= 4:
        return True
    if stripped.endswith(".") and max_cell_words >= 5:
        return True
    return False


def _join_cell(words: list[Word]) -> str:
    return re.sub(r"\s+", " ", " ".join(w.text for w in sorted(words, key=lambda x: x.x0))).strip()


def _looks_like_continuation(
    ln: Line, cols: list[list[Word]], populated: list[int], prev_was_multi: bool,
    prev_cont_col: int | None, row_gaps: list[float], last_line: Line, has_rows: bool,
) -> bool:
    if len(populated) != 1 or not has_rows:
        return False
    if not (prev_was_multi or prev_cont_col == populated[0]):
        return False
    dy = ln.y0 - last_line.y0
    base = statistics.median(row_gaps) if len(row_gaps) >= 2 else None
    if base:
        return dy < base * 0.82
    return dy < max(11.0, 0.78 * last_line.height * 1.45)


def _gutter_bounds(lines: list[Line], ncols: int, page_width: float, min_gap: float = 6.8) -> list[float] | None:
    """Find vertical whitespace gutters across header + all physical table lines."""
    intervals = sorted((w.x0, w.x1) for ln in lines for w in ln.words)
    if not intervals or ncols <= 1:
        return [0.0, page_width] if ncols == 1 else None
    merged: list[list[float]] = []
    for a, b in intervals:
        if merged and a <= merged[-1][1] + 0.4:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    gaps: list[tuple[float, float]] = []
    for k in range(len(merged) - 1):
        g0, g1 = merged[k][1], merged[k + 1][0]
        width = g1 - g0
        if width >= min_gap:
            gaps.append((width, (g0 + g1) / 2.0))
    if len(gaps) < ncols - 1:
        return None
    chosen = sorted(gaps, key=lambda x: -x[0])[: ncols - 1]
    xs = sorted(center for _, center in chosen)
    return [0.0] + xs + [page_width]


def _rows_from_block(block: list[Line], bounds: list[float], page, summary_stop: bool = True) -> list[ParsedRow]:
    """Re-assemble physical lines into logical rows using the final column bounds."""
    rows: list[ParsedRow] = []
    if not block:
        return rows
    row_gaps: list[float] = []
    last_line = block[0]
    prev_was_multi = True
    prev_cont_col: int | None = None
    for ln in block:
        cols = _assign_words(ln, bounds)
        populated = [idx for idx, c in enumerate(cols) if c]
        if not populated:
            continue
        if _looks_like_continuation(ln, cols, populated, prev_was_multi, prev_cont_col, row_gaps, last_line, bool(rows)):
            idx = populated[0]
            extra = _join_cell(cols[idx])
            if extra:
                prev_row = rows[-1]
                prev_row.cells[idx] = (prev_row.cells[idx] + " " + extra).strip()
            last_line = ln
            prev_was_multi = False
            prev_cont_col = idx
            continue
        if len(populated) < 2:
            break
        if _is_prose_like(ln, cols):
            break
        cells = [_join_cell(c) for c in cols]
        first_key = _strip_non_alpha(cells[0]) if cells else ""
        if summary_stop and first_key in ("total", "subtotal"):
            break
        if prev_was_multi:
            row_gaps.append(ln.y0 - last_line.y0)
        rows.append(ParsedRow(cells=cells, page=page.number, section=ln.section, line=ln))
        last_line = ln
        prev_was_multi = True
        prev_cont_col = None
    return rows


def parse_table(doc: Document, spec: TableSpec) -> TableParse:
    result = TableParse(columns=list(spec.columns))
    ncols_spec = len(spec.columns)
    for page in doc.pages:
        lines = page.lines
        i = 0
        while i < len(lines):
            line = lines[i]
            if line.is_noise or not line.words:
                i += 1
                continue
            mapping = _match_header(line, spec)
            if mapping is None:
                i += 1
                continue
            result.found = True
            init_bounds = _column_bounds(line, spec, page.width)
            block: list[Line] = []
            last_line = line
            row_gaps: list[float] = []
            prev_was_multi = True
            prev_cont_col: int | None = None
            has_rows = False
            j = i + 1
            while j < len(lines):
                ln = lines[j]
                if ln.is_noise or not ln.words:
                    j += 1
                    continue
                if ln.is_heading:
                    break
                cols = _assign_words(ln, init_bounds)
                populated = [idx for idx, c in enumerate(cols) if c]
                if not populated:
                    j += 1
                    continue
                if len(populated) == 1:
                    if _looks_like_continuation(ln, cols, populated, prev_was_multi, prev_cont_col, row_gaps, last_line, has_rows):
                        block.append(ln)
                        last_line = ln
                        prev_was_multi = False
                        prev_cont_col = populated[0]
                        j += 1
                        continue
                    break
                if len(populated) < 2:
                    break
                if _is_prose_like(ln, cols):
                    break
                cells = [_join_cell(c) for c in cols]
                first_key = _strip_non_alpha(cells[0]) if cells else ""
                if first_key in ("total", "subtotal"):
                    j += 1
                    break
                if prev_was_multi:
                    row_gaps.append(ln.y0 - last_line.y0)
                block.append(ln)
                has_rows = True
                last_line = ln
                prev_was_multi = True
                prev_cont_col = None
                j += 1
            if block:
                final_bounds = _gutter_bounds([line] + block, ncols_spec, page.width) or init_bounds
                result.rows.extend(_rows_from_block(block, final_bounds, page))
            i = j if j > i else i + 1
    return result
