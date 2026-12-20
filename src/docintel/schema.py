"""Core data model shared by the generator, extractors, evaluator and API."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Word:
    text: str
    x0: float
    y0: float  # top-origin, PDF points
    x1: float
    y1: float
    conf: float | None = None


@dataclass
class Line:
    text: str
    words: list[Word]
    page: int  # 1-based
    x0: float
    y0: float
    x1: float
    y1: float
    size: float | None = None
    bold: bool = False
    source: str = "text"  # "text" | "ocr"
    section: str | None = None
    is_noise: bool = False
    is_heading: bool = False

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


@dataclass
class Page:
    number: int  # 1-based
    width: float
    height: float
    lines: list[Line] = field(default_factory=list)
    source: str = "text"  # "text" | "ocr"
    layout_text: str = ""  # raw layout-preserving text, used by the naive baseline
    naive_tables: list[list[list[str]]] = field(default_factory=list)  # pdfplumber per-page tables for v0

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines if not line.is_noise)


@dataclass
class Document:
    doc_id: str
    path: str
    pages: list[Page]
    ocr_used: bool = False
    total_pages: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def lines(self) -> list[Line]:
        return [line for page in self.pages for line in page.lines]


@dataclass
class Evidence:
    page: int
    section: str | None
    snippet: str
    bbox: list[float] | None = None
    verified: bool | None = None  # None: gate not run
    gate_note: str | None = None


@dataclass
class FieldResult:
    value: str | None = None
    evidence: Evidence | None = None
    status: str = "missing"  # "extracted" | "unverified" | "missing"
    source_kind: str | None = None  # "kv" | "amendment" | "ocr_kv" | ...
    note: str | None = None


@dataclass
class TableRow:
    cells: list[str]
    page: int
    section: str | None = None
    verified: bool | None = None


@dataclass
class TableResult:
    found: bool = False
    columns: list[str] = field(default_factory=list)
    rows: list[TableRow] = field(default_factory=list)


@dataclass
class ExtractionRecord:
    doc_id: str
    doc_type: str
    extractor: str
    fields: dict[str, FieldResult] = field(default_factory=dict)
    tables: dict[str, TableResult] = field(default_factory=dict)
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GoldenField:
    value: str
    source_page: int
    source_section: str
    obsolete_values: list[str] = field(default_factory=list)


@dataclass
class GoldenTableRow:
    cells: list[str]
    page: int
    section: str


@dataclass
class GoldenTable:
    columns: list[str]
    rows: list[GoldenTableRow] = field(default_factory=list)


@dataclass
class GoldenRecord:
    doc_id: str
    doc_type: str
    path: str
    pages: int
    fields: dict[str, GoldenField] = field(default_factory=dict)
    tables: dict[str, GoldenTable] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GoldenRecord":
        fields = {
            name: GoldenField(**spec) for name, spec in data.get("fields", {}).items()
        }
        tables: dict[str, GoldenTable] = {}
        for name, table in data.get("tables", {}).items():
            tables[name] = GoldenTable(
                columns=table["columns"],
                rows=[GoldenTableRow(**row) for row in table.get("rows", [])],
            )
        return cls(
            doc_id=data["doc_id"],
            doc_type=data["doc_type"],
            path=data["path"],
            pages=data.get("pages", 0),
            fields=fields,
            tables=tables,
            meta=data.get("meta", {}),
        )


@dataclass
class QAItem:
    id: str
    question: str
    answer: str
    gold_chunk_ids: list[str]
    doc_id: str
    kind: str = "fact"
