"""Schemas (labels, types, table headers) per synthetic document family."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    name: str
    labels: tuple[str, ...]  # regex alternatives for the label at the start of a key/value line
    value_type: str


@dataclass(frozen=True)
class TableSpec:
    name: str
    columns: tuple[str, ...]
    header_patterns: tuple[str, ...]  # regex (case-insensitive) matching the header cell for each column
    column_types: tuple[str, ...]  # normalisation type per column
    summary_first_cells: tuple[str, ...] = ("total", "subtotal", "total:")


@dataclass(frozen=True)
class DocTypeSchema:
    doc_type: str
    fields: tuple[FieldSpec, ...]
    tables: tuple[TableSpec, ...]


CONTRACT = DocTypeSchema(
    doc_type="contract",
    fields=(
        FieldSpec("contract_id", (r"Contract\s+ID", r"Agreement\s+ID"), "code"),
        FieldSpec("vendor_name", (r"Vendor(?:\s+Name)?", r"Supplier(?:\s+Name)?"), "text"),
        FieldSpec("customer_name", (r"Customer(?:\s+Name)?", r"Client(?:\s+Name)?"), "text"),
        FieldSpec("effective_date", (r"Effective\s+Date", r"Commencement\s+Date"), "date"),
        FieldSpec("governing_law", (r"Governing\s+Law", r"Jurisdiction"), "text"),
        FieldSpec("termination_notice_days", (r"Termination\s+Notice(?:\s+Period)?",), "int"),
        FieldSpec("contract_value", (r"Contract\s+Value", r"Total\s+Contract\s+Value", r"Agreement\s+Value"), "money"),
        FieldSpec("currency", (r"Currency",), "currency"),
    ),
    tables=(
        TableSpec(
            name="line_items",
            columns=("description", "qty", "unit_price", "amount"),
            header_patterns=(r"\bdescription\b", r"\b(qty|quantity)\b", r"\bunit\s+price\b", r"\bamount\b"),
            column_types=("text", "int", "money", "money"),
        ),
    ),
)

INSPECTION = DocTypeSchema(
    doc_type="inspection_report",
    fields=(
        FieldSpec("report_id", (r"Report\s+ID", r"Report\s+No\.?"), "code"),
        FieldSpec("asset_id", (r"Asset\s+ID", r"Equipment\s+ID"), "code"),
        FieldSpec("asset_type", (r"Asset\s+Type", r"Equipment\s+Type"), "text"),
        FieldSpec("inspection_date", (r"Inspection\s+Date", r"Date\s+of\s+Inspection"), "date"),
        FieldSpec("inspector", (r"Inspector(?:\s+Name)?", r"Inspected\s+By"), "text"),
        FieldSpec("overall_grade", (r"Overall\s+Grade", r"Overall\s+Condition(?:\s+Grade)?"), "token"),
        FieldSpec("next_inspection_due", (r"Next\s+Inspection\s+Due", r"Next\s+Inspection\s+Date"), "date"),
    ),
    tables=(
        TableSpec(
            name="findings",
            columns=("code", "component", "severity", "measured", "tolerance", "status"),
            header_patterns=(r"\bcode\b", r"\bcomponent\b", r"\bseverity\b", r"\bmeasured\b", r"\btolerance\b", r"\bstatus\b"),
            column_types=("text", "text", "text", "decimal", "decimal", "text"),
        ),
    ),
)

SCANNED_FORM = DocTypeSchema(
    doc_type="scanned_form",
    fields=(
        FieldSpec("form_number", (r"Form\s+Number", r"Form\s+No\.?"), "code"),
        FieldSpec("applicant_name", (r"Applicant\s+Name", r"Employee\s+Name", r"Claimant(?:\s+Name)?"), "text"),
        FieldSpec("department", (r"Department", r"Cost\s+Cent(?:re|er)"), "text"),
        FieldSpec("submission_date", (r"Submission\s+Date", r"Submitted\s+On", r"Date\s+Submitted"), "date"),
        FieldSpec("category", (r"Category", r"Expense\s+Type"), "text"),
        FieldSpec("amount_requested", (r"Amount\s+Requested", r"Total\s+Claimed", r"Claim\s+Amount"), "money"),
        FieldSpec("currency", (r"Currency",), "currency"),
        FieldSpec("reference_code", (r"Reference\s+Code", r"Ref(?:erence)?\s+No\.?"), "code"),
    ),
    tables=(
        TableSpec(
            name="expenses",
            columns=("item", "date", "amount"),
            header_patterns=(r"\bitem\b", r"\bdate\b", r"\bamount\b"),
            column_types=("text", "date", "money"),
        ),
    ),
)

SCHEMAS: dict[str, DocTypeSchema] = {
    "contract": CONTRACT,
    "inspection_report": INSPECTION,
    "scanned_form": SCANNED_FORM,
}

# Characteristic label -> canonical table column mapping hints used by the LLM prompt builder.
TABLE_COLUMN_TYPES = {
    schema.doc_type: {t.name: dict(zip(t.columns, t.column_types)) for t in schema.tables}
    for schema in SCHEMAS.values()
}
