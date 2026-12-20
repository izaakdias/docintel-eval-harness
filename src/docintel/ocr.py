"""Pluggable OCR backends (Apple Vision on macOS, Tesseract CLI anywhere else)."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageFont

from .schema import Word


class OcrUnavailable(RuntimeError):
    pass


@dataclass
class OcrLine:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float | None = None
    words: list[Word] = field(default_factory=list)

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)

    @property
    def width(self) -> float:
        return max(1.0, self.x1 - self.x0)


def _word_font(px: float) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=max(8, int(px)))
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def _split_into_words(text: str, x0: float, y0: float, x1: float, y1: float, conf: float | None) -> list[Word]:
    """Approximate word boxes inside an OCR line box using proportional font metrics."""
    tokens = text.split()
    if not tokens:
        return []
    font = _word_font((y1 - y0) * 0.82)
    try:
        widths = [max(1.0, float(font.getlength(tok))) for tok in tokens]
        space_w = max(1.0, float(font.getlength(" ")))
    except Exception:
        widths = [float(len(tok)) for tok in tokens]
        space_w = 1.0
    total = sum(widths) + space_w * (len(tokens) - 1)
    scale = (x1 - x0) / total if total > 0 else 1.0
    out: list[Word] = []
    x = x0
    for tok, w in zip(tokens, widths):
        ww = w * scale
        out.append(Word(text=tok, x0=x, y0=y0, x1=min(x1, x + ww), y1=y1, conf=conf))
        x += ww + space_w * scale
    return out


# --------------------------------------------------------------------------- #
# Apple Vision (macOS) – accurate, offline, free
# --------------------------------------------------------------------------- #
def _apple_vision_available() -> bool:
    try:
        import Vision  # noqa: F401
        import Quartz  # noqa: F401
    except Exception:
        return False
    return True


def _ocr_apple_vision(img: Image.Image) -> list[OcrLine]:
    if not _apple_vision_available():
        raise OcrUnavailable("pyobjc Vision/Quartz not installed")
    import Quartz
    import Vision
    from Foundation import NSURL

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.close()
    try:
        img.convert("RGB").save(tmp.name, format="PNG")
        url = NSURL.fileURLWithPath_(tmp.name)
        src = Quartz.CIImage.imageWithContentsOfURL_(url)
        handler = Vision.VNImageRequestHandler.alloc().initWithCIImage_options_(src, None)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(0)  # accurate
        req.setUsesLanguageCorrection_(True)
        try:
            req.setRecognitionLanguages_(["en-US"])
        except Exception:
            pass
        handler.performRequests_error_([req], None)
        observations = req.results() or []
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass

    W, H = img.size
    lines: list[OcrLine] = []
    for obs in observations:
        cands = obs.topCandidates_(1)
        if not cands:
            continue
        text = str(cands[0].string()).strip()
        if not text:
            continue
        conf = float(cands[0].confidence())
        bb = obs.boundingBox()
        x0 = float(bb.origin.x) * W
        x1 = float(bb.origin.x + bb.size.width) * W
        y0 = (1.0 - float(bb.origin.y + bb.size.height)) * H
        y1 = (1.0 - float(bb.origin.y)) * H
        words = _split_into_words(text, x0, y0, x1, y1, conf)
        lines.append(OcrLine(text=text, x0=x0, y0=y0, x1=x1, y1=y1, conf=conf, words=words))
    return lines


# --------------------------------------------------------------------------- #
# Tesseract CLI – portable backend (installed in the Docker image / CI)
# --------------------------------------------------------------------------- #
def _tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def _ocr_tesseract(img: Image.Image) -> list[OcrLine]:
    binary = shutil.which("tesseract")
    if binary is None:
        raise OcrUnavailable("tesseract binary not found")
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.close()
    try:
        img.convert("RGB").save(tmp.name, format="PNG")
        proc = subprocess.run(
            [binary, tmp.name, "stdout", "--psm", "3", "-l", "eng", "tsv"],
            capture_output=True, text=True, timeout=120,
        )
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    if proc.returncode != 0:
        raise OcrUnavailable(f"tesseract failed: {proc.stderr[:200]}")
    return _parse_tesseract_tsv(proc.stdout)


def _parse_tesseract_tsv(tsv: str) -> list[OcrLine]:
    """Group tesseract TSV word rows (level 5) into lines by (page, block, paragraph, line)."""
    rows = tsv.splitlines()
    if not rows:
        return []
    grouped: dict[tuple[str, str, str], list[Word]] = {}
    order: list[tuple[str, str, str]] = []
    for row in rows[1:]:
        parts = row.split("\t")
        if len(parts) < 12 or parts[0] != "5":
            continue
        text = parts[11].strip()
        if not text:
            continue
        try:
            left, top, width, height = (float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9]))
            conf = float(parts[10])
        except ValueError:
            continue
        key = (parts[2], parts[3], parts[4])
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(Word(text=text, x0=left, y0=top, x1=left + width, y1=top + height, conf=conf / 100.0))
    lines: list[OcrLine] = []
    for key in order:
        ws = sorted(grouped[key], key=lambda w: w.x0)
        x0 = min(w.x0 for w in ws)
        y0 = min(w.y0 for w in ws)
        x1 = max(w.x1 for w in ws)
        y1 = max(w.y1 for w in ws)
        confs = [w.conf for w in ws if w.conf is not None]
        lines.append(
            OcrLine(
                text=" ".join(w.text for w in ws), x0=x0, y0=y0, x1=x1, y1=y1,
                conf=(sum(confs) / len(confs)) if confs else None, words=ws,
            )
        )
    return lines


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def resolve_backend(backend: str | None = None) -> str:
    """Pick an OCR backend: explicit name, DOCINTEL_OCR env var, or auto-detect."""
    name = (backend or os.environ.get("DOCINTEL_OCR") or "auto").strip().lower()
    if name not in ("auto", "apple_vision", "tesseract", "none"):
        raise ValueError(f"unknown OCR backend: {name!r}")
    if name != "auto":
        return name
    if _apple_vision_available() and _apple_vision_supported():
        return "apple_vision"
    if _tesseract_available():
        return "tesseract"
    return "none"


def _apple_vision_supported() -> bool:
    import sys
    return sys.platform == "darwin"


def ocr_warmup(backend: str = "auto") -> tuple[float, str]:
    """Initialise the OCR engine once (macOS may spend tens of seconds loading Vision
    assets on the very first call) so per-document latencies are steady-state numbers."""
    chosen = resolve_backend(backend)
    if chosen == "none":
        return 0.0, "none"
    t0 = time.perf_counter()
    img = Image.new("RGB", (480, 120), "white")
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    d.text((16, 40), "WARMUP 1234", fill="black")
    _, used = ocr_image(img, backend=chosen)
    return round((time.perf_counter() - t0) * 1000.0, 1), used


def ocr_image(img: Image.Image, backend: str = "auto") -> tuple[list[OcrLine], str]:
    """Run OCR on a PIL image. Returns (lines, backend_used)."""
    chosen = resolve_backend(backend)
    if chosen == "none":
        return [], "none"
    if chosen == "apple_vision":
        if not _apple_vision_available():
            if backend == "auto":
                if _tesseract_available():
                    return _ocr_tesseract(img), "tesseract"
                return [], "none"
            raise OcrUnavailable("apple_vision backend requested but pyobjc Vision/Quartz is not available")
        return _ocr_apple_vision(img), "apple_vision"
    if chosen == "tesseract":
        if not _tesseract_available():
            if backend == "auto":
                return [], "none"
            raise OcrUnavailable("tesseract binary not found (install tesseract-ocr)")
        return _ocr_tesseract(img), "tesseract"
    raise ValueError(f"unknown OCR backend: {backend!r}")
