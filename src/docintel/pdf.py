"""PDF loading: text layer (pdfplumber) + OCR fallback (pypdfium2 raster + Vision/Tesseract)."""
from __future__ import annotations

import statistics
from pathlib import Path

import pdfplumber
import pypdfium2 as pdfium
from PIL import Image

from .ocr import ocr_image
from .schema import Document, Line, Page, Word

OCR_DPI = 200


def _group_words(
    entries: list[tuple[Word, float | None, bool]],
    page_no: int,
    source: str,
) -> list[Line]:
    """Cluster word boxes into physical lines by vertical centre, then order by x."""
    if not entries:
        return []
    heights = [max(1.0, w.y1 - w.y0) for w, _, _ in entries]
    median_h = statistics.median(heights)
    # OCR boxes for text on the same visual line can jitter vertically by a few points.
    tol = max(1.8, (0.42 if source == "text" else 0.58) * median_h)
    ordered = sorted(entries, key=lambda e: ((e[0].y0 + e[0].y1) / 2.0, e[0].x0))
    clusters: list[list[tuple[Word, float | None, bool]]] = []
    centres: list[float] = []
    for entry in ordered:
        w = entry[0]
        cy = (w.y0 + w.y1) / 2.0
        if clusters and abs(cy - centres[-1]) <= tol:
            clusters[-1].append(entry)
            centres[-1] = sum((e[0].y0 + e[0].y1) / 2.0 for e in clusters[-1]) / len(clusters[-1])
        else:
            clusters.append([entry])
            centres.append(cy)
    lines: list[Line] = []
    for cluster in clusters:
        cluster.sort(key=lambda e: e[0].x0)
        words = [e[0] for e in cluster]
        text = " ".join(w.text for w in words).strip()
        if not text:
            continue
        sizes = [e[1] for e in cluster if e[1] is not None]
        size = round(statistics.median(sizes), 1) if sizes else None
        bold = sum(1 for e in cluster if e[2]) > len(cluster) / 2
        x0 = min(w.x0 for w in words)
        y0 = min(w.y0 for w in words)
        x1 = max(w.x1 for w in words)
        y1 = max(w.y1 for w in words)
        lines.append(
            Line(
                text=text, words=words, page=page_no, x0=x0, y0=y0, x1=x1, y1=y1,
                size=size, bold=bold, source=source,
            )
        )
    return lines


def _text_layer_lines(page, page_no: int) -> list[Line]:
    raw = page.extract_words(use_text_flow=False, keep_blank_chars=False, extra_attrs=["size", "fontname"])
    entries: list[tuple[Word, float | None, bool]] = []
    for item in raw:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        word = Word(
            text=text,
            x0=float(item["x0"]), y0=float(item["top"]), x1=float(item["x1"]), y1=float(item["bottom"]),
        )
        size = item.get("size")
        fontname = str(item.get("fontname", ""))
        entries.append((word, float(size) if size is not None else None, "bold" in fontname.lower()))
    return _group_words(entries, page_no, "text")


def _ocr_page_lines(path: Path, page_index: int, page_no: int, ocr_backend: str, pdf_doc) -> tuple[list[Line], str]:
    page = pdf_doc[page_index]
    bitmap = page.render(scale=OCR_DPI / 72.0)
    img: Image.Image = bitmap.to_pil()
    ocr_lines, used = ocr_image(img, backend=ocr_backend)
    if not ocr_lines or used == "none":
        return [], used
    factor = 72.0 / OCR_DPI
    entries: list[tuple[Word, float | None, bool]] = []
    for ol in ocr_lines:
        if not ol.words:
            continue
        for w in ol.words:
            entries.append((
                Word(
                    text=w.text, x0=w.x0 * factor, y0=w.y0 * factor, x1=w.x1 * factor, y1=w.y1 * factor, conf=w.conf,
                ),
                None,
                False,
            ))
    return _group_words(entries, page_no, "ocr"), used


def load_document(
    path: str | Path,
    ocr: str = "auto",
    doc_id: str | None = None,
    include_layout_text: bool = True,
) -> Document:
    """Load a PDF into pages of physical lines.

    Pages with an embedded text layer are read with pdfplumber. Image-only pages are
    rasterised with pypdfium2 and sent to the OCR backend (``auto`` picks Apple Vision
    on macOS, then Tesseract, else ``none`` which leaves image pages empty).
    """
    path = Path(path)
    pages: list[Page] = []
    ocr_used = False
    backend_used = "none"
    pdf_doc = None
    try:
        with pdfplumber.open(str(path)) as pdf:
            for idx, page in enumerate(pdf.pages):
                page_no = idx + 1
                lines = _text_layer_lines(page, page_no)
                source = "text"
                naive_tables: list[list[list[str]]] = []
                if len(lines) >= 2:
                    layout_text = ""
                    if include_layout_text:
                        try:
                            layout_text = page.extract_text(layout=True) or ""
                        except Exception:
                            layout_text = ""
                        try:
                            naive_tables = [
                                [[("" if c is None else str(c)) for c in row] for row in tbl]
                                for tbl in (page.extract_tables() or [])
                            ]
                        except Exception:
                            naive_tables = []
                else:
                    if pdf_doc is None:
                        pdf_doc = pdfium.PdfDocument(str(path))
                    lines, backend_used = _ocr_page_lines(path, idx, page_no, ocr, pdf_doc)
                    source = "ocr" if lines else "text"
                    if lines:
                        ocr_used = True
                    layout_text = ""
                p = Page(
                    number=page_no, width=float(page.width), height=float(page.height),
                    lines=lines, source=source, layout_text=layout_text, naive_tables=naive_tables,
                )
                pages.append(p)
    finally:
        if pdf_doc is not None:
            pdf_doc.close()
    return Document(
        doc_id=doc_id or path.stem,
        path=str(path),
        pages=pages,
        ocr_used=ocr_used,
        total_pages=len(pages),
        meta={"ocr_backend": backend_used},
    )


def fast_text_lines(path: str | Path) -> list[tuple[int, str]]:
    """Fast line extraction (pdfium) for very long documents such as the 400-page manual.

    Returns [(page_number_1_based, line_text)].
    """
    out: list[tuple[int, str]] = []
    pdf = pdfium.PdfDocument(str(path))
    try:
        for idx in range(len(pdf)):
            page = pdf[idx]
            tp = page.get_textpage()
            text = tp.get_text_range() or ""
            for raw in text.splitlines():
                line = raw.strip()
                if line:
                    out.append((idx + 1, line))
    finally:
        pdf.close()
    return out
