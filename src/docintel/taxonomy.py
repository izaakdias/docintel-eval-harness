"""Failure taxonomy: compare an extraction against golden labels and classify every error."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .normalize import canon, cells_equal, collapse_ws, values_equal
from .schema import ExtractionRecord, FieldResult, GoldenField, GoldenRecord, GoldenTable, TableResult
from .schemas import DocTypeSchema, TableSpec

# Scalar-field failure labels
MISSED_FIELD = "missed_field"
WRONG_VALUE_STALE = "wrong_value_stale"  # picked a superseded value (e.g. pre-amendment term)
WRONG_VALUE = "wrong_value"  # any other incorrect value (e.g. OCR misread, wrong entity)
MISSED_EVIDENCE = "missed_evidence"
CITATION_NOT_IN_SOURCE = "citation_not_in_source"  # cited snippet not verifiable on cited page
WRONG_LOCATOR = "wrong_locator"  # valid snippet but wrong page and/or section

# Table failure labels
MISSED_TABLE = "missed_table"
MISSED_ROW = "missed_row"
WRONG_TABLE_CELL = "wrong_table_cell"
SPURIOUS_ROW = "spurious_row"
TABLE_ROW_UNVERIFIED = "table_row_unverified"
TABLE_ROW_WRONG_LOCATOR = "table_row_wrong_locator"

SCALAR_LABELS = [
    MISSED_FIELD, WRONG_VALUE_STALE, WRONG_VALUE, MISSED_EVIDENCE,
    CITATION_NOT_IN_SOURCE, WRONG_LOCATOR,
]
TABLE_LABELS = [
    MISSED_TABLE, MISSED_ROW, WRONG_TABLE_CELL, SPURIOUS_ROW,
    TABLE_ROW_UNVERIFIED, TABLE_ROW_WRONG_LOCATOR,
]


@dataclass
class FieldOutcome:
    doc_id: str
    doc_type: str
    field: str
    value_type: str
    gold_value: str
    got_value: str | None
    correct: bool
    grounded: bool
    failures: list[str] = field(default_factory=list)
    evidence_page: int | None = None
    evidence_section: str | None = None
    evidence_verified: bool | None = None
    gold_page: int = 0
    gold_section: str = ""
    source_kind: str | None = None
    status: str = "missing"


@dataclass
class TableOutcome:
    doc_id: str
    doc_type: str
    table: str
    gold_rows: int
    extracted_rows: int
    exact_rows: int
    matched_rows: int
    correct_cells: int
    total_cells: int
    grounded_exact_rows: int
    failures: Counter = field(default_factory=Counter)

    @property
    def precision(self) -> float:
        return self.exact_rows / self.extracted_rows if self.extracted_rows else 0.0

    @property
    def recall(self) -> float:
        return self.exact_rows / self.gold_rows if self.gold_rows else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0


def _locator_ok(page: int | None, section: str | None, gold: GoldenField) -> bool:
    if page != gold.source_page:
        return False
    return collapse_ws(section or "").casefold() == collapse_ws(gold.source_section).casefold()


def evaluate_field(
    res: FieldResult | None, gold: GoldenField, value_type: str,
    doc_id: str = "", doc_type: str = "", field_name: str = "",
) -> FieldOutcome:
    out = FieldOutcome(
        doc_id=doc_id, doc_type=doc_type, field=field_name, value_type=value_type,
        gold_value=gold.value, got_value=res.value if res else None, correct=False, grounded=False,
        gold_page=gold.source_page, gold_section=gold.source_section,
    )
    if res is None or res.value is None:
        out.failures.append(MISSED_FIELD)
        return out
    out.status = res.status
    out.source_kind = res.source_kind
    out.correct = values_equal(res.value, gold.value, value_type)
    failed = False
    if not out.correct:
        if any(values_equal(res.value, old, value_type) for old in gold.obsolete_values):
            out.failures.append(WRONG_VALUE_STALE)
        else:
            out.failures.append(WRONG_VALUE)
        failed = True
    ev = res.evidence
    if ev is not None:
        out.evidence_page = ev.page
        out.evidence_section = ev.section
        out.evidence_verified = ev.verified
    if out.correct:
        if ev is None or not ev.snippet:
            out.failures.append(MISSED_EVIDENCE)
            failed = True
        else:
            if ev.verified is not True:
                out.failures.append(CITATION_NOT_IN_SOURCE)
                failed = True
            if not _locator_ok(ev.page, ev.section, gold):
                out.failures.append(WRONG_LOCATOR)
                failed = True
    out.grounded = out.correct and not failed
    return out


def _canon_row(cells: list[str], types: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(canon(c, t) or "" for c, t in zip(cells, types))


def evaluate_table(
    res: TableResult | None, gold: GoldenTable, tspec: TableSpec,
    doc_id: str = "", doc_type: str = "",
) -> TableOutcome:
    types = tuple(tspec.column_types)
    ncols = len(tspec.columns)
    gold_cells_total = len(gold.rows) * ncols
    outcome = TableOutcome(
        doc_id=doc_id, doc_type=doc_type, table=tspec.name,
        gold_rows=len(gold.rows), extracted_rows=len(res.rows) if res else 0,
        exact_rows=0, matched_rows=0, correct_cells=0, total_cells=gold_cells_total,
        grounded_exact_rows=0,
    )
    if res is None or not res.found or not res.rows:
        outcome.failures[MISSED_TABLE] += 1
        outcome.failures[MISSED_ROW] += len(gold.rows)
        return outcome

    ext_rows = res.rows
    used_ext: set[int] = set()
    gold_match: dict[int, int] = {}
    gold_canon = [_canon_row(g.cells, types) for g in gold.rows]
    ext_canon = [_canon_row(r.cells, types) for r in ext_rows]

    # Pass 1: exact row matches
    for gi, gcan in enumerate(gold_canon):
        for ei, ecan in enumerate(ext_canon):
            if ei in used_ext:
                continue
            if ecan == gcan:
                used_ext.add(ei)
                gold_match[gi] = ei
                outcome.exact_rows += 1
                outcome.grounded_exact_rows += 1 if (ext_rows[ei].verified is True and _row_locator_ok(ext_rows[ei].page, ext_rows[ei].section, gold.rows[gi])) else 0
                break

    # Pass 2: align remaining gold rows to remaining extracted rows with similar cells
    for gi, grow in enumerate(gold.rows):
        if gi in gold_match:
            continue
        best_ei = None
        best_score = 0
        for ei, erow in enumerate(ext_rows):
            if ei in used_ext:
                continue
            equal = sum(1 for c1, c2, t in zip(grow.cells, erow.cells, types) if cells_equal(c1, c2, t))
            key_equal = cells_equal(grow.cells[0], erow.cells[0], types[0]) if grow.cells and erow.cells else False
            score = equal + (1 if key_equal else 0)
            if score > best_score:
                best_score = score
                best_ei = ei
        if best_ei is not None and best_score >= 1:
            used_ext.add(best_ei)
            gold_match[gi] = best_ei
            outcome.matched_rows += 1
            erow = ext_rows[best_ei]
            for c1, c2, t in zip(grow.cells, erow.cells, types):
                if cells_equal(c1, c2, t):
                    outcome.correct_cells += 1
                else:
                    outcome.failures[WRONG_TABLE_CELL] += 1
            if erow.verified is not True:
                outcome.failures[TABLE_ROW_UNVERIFIED] += 1
            if not _row_locator_ok(erow.page, erow.section, grow):
                outcome.failures[TABLE_ROW_WRONG_LOCATOR] += 1
        else:
            outcome.failures[MISSED_ROW] += 1

    # Exact matches: evidence checks + cell counts
    for gi, ei in gold_match.items():
        if gold_canon[gi] == ext_canon[ei]:
            outcome.correct_cells += ncols
        erow = ext_rows[ei]
        grow = gold.rows[gi]
        if gold_canon[gi] != ext_canon[ei]:
            continue
        if erow.verified is not True:
            outcome.failures[TABLE_ROW_UNVERIFIED] += 1
        if not _row_locator_ok(erow.page, erow.section, grow):
            outcome.failures[TABLE_ROW_WRONG_LOCATOR] += 1

    outcome.failures[SPURIOUS_ROW] += len(ext_rows) - len(used_ext)
    outcome.failures = Counter({k: v for k, v in outcome.failures.items() if v})
    return outcome


def _row_locator_ok(page: int, section: str | None, gold_row) -> bool:
    return page == gold_row.page and collapse_ws(section or "").casefold() == collapse_ws(gold_row.section).casefold()


def evaluate_document(rec: ExtractionRecord, golden: GoldenRecord, schema: DocTypeSchema) -> tuple[list[FieldOutcome], list[TableOutcome]]:
    field_outcomes: list[FieldOutcome] = []
    for fspec in schema.fields:
        g = golden.fields.get(fspec.name)
        if g is None:
            continue
        r = rec.fields.get(fspec.name)
        field_outcomes.append(
            evaluate_field(r, g, fspec.value_type, doc_id=golden.doc_id, doc_type=golden.doc_type, field_name=fspec.name)
        )
    table_outcomes: list[TableOutcome] = []
    for tspec in schema.tables:
        g = golden.tables.get(tspec.name)
        if g is None:
            continue
        r = rec.tables.get(tspec.name)
        table_outcomes.append(evaluate_table(r, g, tspec, doc_id=golden.doc_id, doc_type=golden.doc_type))
    return field_outcomes, table_outcomes
