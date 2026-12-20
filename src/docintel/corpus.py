"""Deterministic generator of messy synthetic documents + golden labels.

Everything here is synthetic: company names, people, values and scans are invented
from a seed. No real or client data is involved.

Families
--------
* contract            – multi-page PDF with a key-terms block, dense line-item table,
                        distractor cover date and (sometimes) amendments that override
                        earlier terms and must win.
* inspection_report   – multi-page technical report with a findings table that wraps
                        cells and splits across pages, plus a distractor appendix table.
* scanned_form        – image-only PDF rendered with PIL (rotation, blur, noise, JPEG
                        artefacts, stamp overlay); requires OCR, has no text layer.
* technical_manual    – long (~400 page) pump manual with model spec cards; used for
                        the hybrid-RAG benchmark and LLM-as-a-judge evaluation.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas

from .normalize import MONTH_NAMES, norm_cell
from .schemas import CONTRACT, INSPECTION, SCANNED_FORM, DocTypeSchema
from .schema import GoldenField, GoldenRecord, GoldenTable, GoldenTableRow

PAGE_W, PAGE_H = 612.0, 792.0
M = 60.0
BOTTOM = 62.0
USABLE_W = PAGE_W - 2 * M
ASCII_OK = True


# --------------------------------------------------------------------------- #
# Dates and formatting helpers
# --------------------------------------------------------------------------- #
def long_date(d: dt.date) -> str:
    return f"{d.day} {MONTH_NAMES[d.month - 1]} {d.year}"


def slash_date(d: dt.date) -> str:
    return f"{d.day:02d}/{d.month:02d}/{d.year}"


def iso_date(d: dt.date) -> str:
    return d.isoformat()


def fmt_money(value: float) -> str:
    return f"{value:,.2f}"


# --------------------------------------------------------------------------- #
# Low-level PDF layout engine (explicit pagination -> golden pages are exact)
# --------------------------------------------------------------------------- #
class PdfBuilder:
    def __init__(self, path: Path, footer_left: str = ""):
        self.path = Path(path)
        self.c = canvas.Canvas(str(path), pagesize=(PAGE_W, PAGE_H), invariant=1)
        self.c.setTitle(self.path.stem)
        self.page = 0
        self.y = 0.0
        self.footer_left = footer_left
        self._open_page()

    def _open_page(self) -> None:
        if self.page > 0:
            self.c.showPage()
        self.page += 1
        self.y = PAGE_H - M
        self._draw_footer()

    def _draw_footer(self) -> None:
        self.c.setFont("Helvetica", 7.5)
        self.c.setFillGray(0.42)
        if self.footer_left:
            self.c.drawString(M, 34, self.footer_left)
        self.c.drawRightString(PAGE_W - M, 34, f"Page {self.page}")
        self.c.setFillGray(0.0)

    def new_page(self) -> None:
        self._open_page()

    def ensure(self, h: float) -> None:
        if self.y - h < BOTTOM:
            self._open_page()

    @staticmethod
    def wrap(text: str, font: str, size: float, width: float) -> list[str]:
        words = text.split()
        if not words:
            return [""]
        lines: list[str] = []
        cur = words[0]
        for word in words[1:]:
            trial = cur + " " + word
            if pdfmetrics.stringWidth(trial, font, size) <= width:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
        return lines

    def title(self, text: str, size: float = 21.0, gap: float = 12.0) -> int:
        self.ensure(size * 2 + 8)
        self.c.setFont("Helvetica-Bold", size)
        self.y -= size
        self.c.drawCentredString(PAGE_W / 2, self.y, text)
        self.y -= gap
        return self.page

    def centered(self, text: str, size: float = 11.0, bold: bool = False, gap: float = 8.0) -> int:
        self.ensure(size + 10)
        self.c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        self.y -= size
        self.c.drawCentredString(PAGE_W / 2, self.y, text)
        self.y -= gap
        return self.page

    def para(self, text: str, size: float = 10.5, leading: float = 14.4, gap: float = 9.0, indent: float = 0.0) -> tuple[int, int]:
        """Wrapped paragraph; returns (first_page, last_page)."""
        first = self.page
        for ln in self.wrap(text, "Helvetica", size, USABLE_W - indent):
            if self.y - leading < BOTTOM:
                self._open_page()
            self.y -= leading
            self.c.setFont("Helvetica", size)
            self.c.drawString(M + indent, self.y, ln)
        self.y -= gap
        return first, self.page

    def line(self, text: str, bold: bool = False, size: float = 10.5, indent: float = 0.0, gap_after: float = 4.0) -> int:
        """Single physical line (asserts it fits)."""
        font = "Helvetica-Bold" if bold else "Helvetica"
        if pdfmetrics.stringWidth(text, font, size) > USABLE_W - indent - 2:
            raise ValueError(f"line too long for single-line draw ({len(text)} chars): {text!r}")
        self.ensure(size + 10)
        self.y -= size + 4
        self.c.setFont(font, size)
        self.c.drawString(M + indent, self.y, text)
        self.y -= gap_after
        return self.page

    def heading(self, text: str, size: float = 13.5) -> int:
        self.ensure(size + 46)
        self.y -= size + 16
        self.c.setFont("Helvetica-Bold", size)
        self.c.drawString(M, self.y, text)
        self.y -= 18
        return self.page

    def kv(self, label: str, value: str, col: float = 215.0, size: float = 10.5) -> int:
        self.ensure(22)
        self.y -= 18.0
        self.c.setFont("Helvetica-Bold", size)
        self.c.drawString(M, self.y, label + ":")
        self.c.setFont("Helvetica", size)
        self.c.drawString(M + col, self.y, value)
        return self.page

    def table(
        self,
        caption: str,
        headers: list[str],
        rows: list[list[str]],
        col_widths: list[float],
        aligns: list[str],
        wrap_cols: tuple[int, ...] = (0,),
        split_after: int | None = None,
        body_size: float = 9.1,
        leading: float = 11.4,
    ) -> list[tuple[list[str], int]]:
        """Draw a ruled table that flows across pages, repeats its header and wraps cells.

        Returns [(cells, page)] for each body row drawn (including summary rows).
        """
        assert sum(col_widths) <= USABLE_W + 0.5, (caption, sum(col_widths))
        header_size = 8.8
        while header_size > 6.4 and any(
            pdfmetrics.stringWidth(h, "Helvetica-Bold", header_size) > col_widths[i] - 7 for i, h in enumerate(headers)
        ):
            header_size -= 0.2
        if any(pdfmetrics.stringWidth(h, "Helvetica-Bold", header_size) > col_widths[i] - 7 for i, h in enumerate(headers)):
            raise ValueError(f"header does not fit: {headers}")
        if len(headers) != len(col_widths) or len(aligns) != len(headers):
            raise ValueError("table column metadata mismatch")
        x0 = M
        total_w = sum(col_widths)
        x_starts = [x0 + sum(col_widths[:i]) for i in range(len(col_widths))]
        drawn: list[tuple[list[str], int]] = []
        header_lh = 10.6
        pad = 3.0

        def cell_lines(text: str, w: float, idx: int, is_header: bool) -> list[str]:
            if is_header:
                return [str(text)]
            if idx in wrap_cols:
                return self.wrap(str(text), "Helvetica", body_size, w - 7) or [""]
            if pdfmetrics.stringWidth(str(text), "Helvetica", body_size) > w - 7:
                raise ValueError(f"cell does not fit in col {idx}: {text!r}")
            return [str(text)]

        def measure(cells: list[str], is_header: bool) -> tuple[list[list[str]], float]:
            wrapped = [cell_lines(t, col_widths[j], j, is_header) for j, t in enumerate(cells)]
            nl = max(len(w) for w in wrapped)
            lh = header_lh if is_header else leading
            return wrapped, nl * lh + 2 * pad

        def draw_row(cells: list[str], is_header: bool) -> None:
            wrapped, row_h = measure(cells, is_header)
            lh = header_lh if is_header else leading
            if is_header:
                self.c.setFillGray(0.88)
                self.c.rect(x0, self.y - row_h, total_w, row_h, stroke=0, fill=1)
                self.c.setFillGray(0.0)
            size = header_size if is_header else body_size
            font = "Helvetica-Bold" if is_header else "Helvetica"
            self.c.setFont(font, size)
            for j, lines in enumerate(wrapped):
                for k, ln in enumerate(lines):
                    baseline = self.y - pad - lh * (k + 1) + (lh - size) * 0.5 + size * 0.08
                    if aligns[j] == "r":
                        self.c.drawRightString(x_starts[j] + col_widths[j] - 4, baseline, ln)
                    elif aligns[j] == "c":
                        self.c.drawCentredString(x_starts[j] + col_widths[j] / 2, baseline, ln)
                    else:
                        self.c.drawString(x_starts[j] + 4, baseline, ln)
            self.c.setLineWidth(0.4)
            self.c.setStrokeGray(0.55)
            self.c.rect(x0, self.y - row_h, total_w, row_h, stroke=1, fill=0)
            xx = x0
            for w in col_widths[:-1]:
                xx += w
                self.c.line(xx, self.y, xx, self.y - row_h)
            self.y -= row_h

        def draw_caption(continued: bool) -> None:
            self.ensure(26 + header_lh + 10)
            self.c.setFont("Helvetica-Bold", 9.3)
            self.y -= 12
            self.c.drawString(x0, self.y, caption + (" (continued)" if continued else ""))
            self.y -= 5

        draw_caption(False)
        draw_row(headers, True)
        data_drawn = 0
        for idx, row in enumerate(rows):
            if split_after is not None and data_drawn == split_after:
                self._open_page()
                draw_caption(True)
                draw_row(headers, True)
                split_after = None
            _, row_h = measure(row, False)
            if self.y - row_h < BOTTOM:
                self._open_page()
                draw_caption(True)
                draw_row(headers, True)
            draw_row(row, False)
            drawn.append(([str(v) for v in row], self.page))
            data_drawn += 1
        self.y -= 12
        return drawn


# --------------------------------------------------------------------------- #
# Contracts
# --------------------------------------------------------------------------- #
_VENDORS = [
    "Northwind Systems Ltd", "Meridian Controls GmbH", "Blue Harbor Analytics Inc.",
    "Calder Facilities Group Ltd", "Helix Field Services LLC",
]
_CUSTOMERS = [
    "Harborline Logistics S.A.", "Tidewater Freight Ltd", "Cascade Ports Corporation",
    "Lumen Rail Holdings", "Kestrel Cold Chain Pty Ltd",
]
_LAWS = ["England and Wales", "Singapore", "State of Delaware", "Ontario", "Portugal"]
_ITEM_DESCRIPTIONS = [
    "Monthly platform licence and hosting", "Integration engineering sprint",
    "On-site commissioning and training", "Priority support retainer",
    "Data migration and validation package", "Quarterly security review",
    "Field hardware maintenance kit", "Telemetry gateway configuration",
]
_AMEND_CLAUSES = {
    "notice": "The Termination Notice is changed from {old} days to {new} days.",
    "value": "The Contract Value is revised from USD {old} to USD {new}.",
    "vendor": "The Vendor name is changed from {old} to {new}.",
    "law": "The Governing Law is changed from {old} to {new}.",
}


def _generate_contract(out_dir: Path, index: int, rng: random.Random) -> tuple[GoldenRecord, int]:
    doc_id = f"contract_{index + 1:02d}"
    path = out_dir / f"{doc_id}.pdf"
    contract_id = f"MSA-2026-{1000 + index * 173 + rng.randint(11, 97)}"
    vendor = _VENDORS[index % len(_VENDORS)]
    customer = _CUSTOMERS[(index + 2) % len(_CUSTOMERS)]
    law = _LAWS[index % len(_LAWS)]
    effective = dt.date(2026, 1 + (index * 2) % 8, rng.randint(3, 24))
    prep = effective - dt.timedelta(days=2)
    notice = rng.choice([30, 60, 90])
    n_items = rng.randint(4, 5)
    items: list[dict[str, Any]] = []
    descs = rng.sample(_ITEM_DESCRIPTIONS, n_items)
    for j, desc in enumerate(descs):
        qty = rng.randint(1, 9)
        rate = round(rng.uniform(1200, 9800), 2)
        items.append({"description": desc, "qty": qty, "unit_price": round(rate, 2), "amount": round(qty * rate, 2)})
    base_value = round(sum(it["amount"] for it in items), 2)

    # Amendment plan varies by document so not every doc has amendments.
    plan: list[list[tuple[str, str, str]]] = []  # list of amendments, each a list of (field, old, new)
    if index % 5 == 0:
        new_notice = rng.choice([x for x in (45, 90, 120) if x != notice])
        new_value = round(base_value + rng.uniform(3500, 9000), 2)
        plan.append([("notice", str(notice), str(new_notice)), ("value", fmt_money(base_value), fmt_money(new_value))])
    elif index % 5 == 2:
        new_value = round(base_value + rng.uniform(2000, 6000), 2)
        new_notice = rng.choice([x for x in (45, 120, 180) if x != notice])
        plan.append([("value", fmt_money(base_value), fmt_money(new_value))])
        plan.append([("notice", str(notice), str(new_notice))])
    elif index % 5 == 3:
        new_law = _LAWS[(index + 1) % len(_LAWS)]
        new_value = round(base_value + rng.uniform(1500, 7500), 2)
        plan.append([("law", law, new_law), ("value", fmt_money(base_value), fmt_money(new_value))])
    split_after = 3 if index % 5 in (0, 4) else None

    builder = PdfBuilder(path, footer_left=f"Confidential - {contract_id}")
    builder.title("MASTER SERVICES AGREEMENT", size=21)
    builder.centered("Contract Summary and Standard Terms", size=11.5)
    builder.centered(f"Prepared on {long_date(prep)}  |  Version 3.2", size=9.5)
    builder.y -= 8

    golden_fields: dict[str, GoldenField] = {}
    builder.heading("1. Key Terms")
    base_fields: dict[str, str] = {
        "contract_id": contract_id,
        "vendor_name": vendor,
        "customer_name": customer,
        "effective_date": iso_date(effective),
        "governing_law": law,
        "termination_notice_days": str(notice),
        "contract_value": f"{base_value:.2f}",
        "currency": "USD",
    }
    kv_display = [
        ("Contract ID", contract_id),
        ("Vendor", vendor),
        ("Customer", customer),
        ("Effective Date", long_date(effective)),
        ("Governing Law", law),
        ("Initial Term", "24 months"),
        ("Termination Notice", f"{notice} days"),
        ("Payment Terms", "Net 30"),
        ("Contract Value", f"USD {fmt_money(base_value)}"),
        ("Currency", "USD"),
    ]
    labels = {
        "Contract ID": "contract_id", "Vendor": "vendor_name", "Customer": "customer_name",
        "Effective Date": "effective_date", "Governing Law": "governing_law",
        "Termination Notice": "termination_notice_days", "Contract Value": "contract_value",
        "Currency": "currency",
    }
    for label, value in kv_display:
        page = builder.kv(label, value)
        key = labels.get(label)
        if key:
            golden_fields[key] = GoldenField(
                value=base_fields[key], source_page=page, source_section="1. Key Terms"
            )

    builder.heading("2. Parties")
    builder.para(
        f'This Master Services Agreement (the "Agreement") is entered into as of {long_date(effective)} '
        f'(the "Effective Date") between {vendor} (the "Vendor") and {customer} (the "Customer"). '
        "The parties agree that the terms set out in this Agreement govern all statements of work "
        "executed under it unless a statement of work expressly states otherwise."
    )
    builder.para(
        f"The Vendor is a company registered in its jurisdiction of incorporation and the Customer is a "
        f"company operating port and freight infrastructure. Notices under this Agreement shall be sent to "
        f"the registered offices of the parties or to such other address as a party may notify in writing."
    )

    builder.heading("3. Scope of Services")
    builder.para(
        "The Vendor shall provide the services described in the applicable statement of work, including the "
        "configuration, integration and operation of the Vendor's software platform and related support. "
        "The Customer shall provide timely access to its facilities, systems and personnel as reasonably "
        "required for the Vendor to perform the services."
    )
    builder.para(
        "The Vendor shall perform the services with reasonable care and skill and in accordance with good "
        "industry practice. Any change to the scope of services must be agreed in writing by both parties "
        "before it takes effect. This Agreement does not authorise either party to act as agent for the other."
    )
    builder.para(
        "Each party shall comply with all laws applicable to its performance under this Agreement, including "
        "applicable data protection and anti-bribery laws. The Vendor shall maintain appropriate technical "
        "and organisational measures to protect Customer data processed in connection with the services."
    )

    builder.heading("4. Fees and Invoicing")
    builder.para(
        "The Customer shall pay the fees set out in Table 1 in accordance with the payment terms. All amounts "
        "are stated in United States dollars and exclude applicable taxes, which shall be added where required "
        "by law. The Vendor shall issue invoices in accordance with the payment terms."
    )
    rows = [
        [it["description"], str(it["qty"]), fmt_money(it["unit_price"]), fmt_money(it["amount"])]
        for it in items
    ] + [["Total", "", "", fmt_money(base_value)]]
    drawn = builder.table(
        caption="Table 1 - Line Items",
        headers=["Description", "Qty", "Unit Price (USD)", "Amount (USD)"],
        rows=rows,
        col_widths=[212, 52, 114, 114],
        aligns=["l", "r", "r", "r"],
        wrap_cols=(0,),
        split_after=split_after,
    )
    section = "4. Fees and Invoicing"
    golden_rows: list[GoldenTableRow] = []
    for (cells, page), src in zip(drawn, items):
        if cells[0].strip().lower().startswith("total"):
            continue
        golden_rows.append(
            GoldenTableRow(
                cells=[norm_cell(c, t) for c, t in zip(cells, ("text", "int", "money", "money"))],
                page=page,
                section=section,
            )
        )
    assert len(golden_rows) == len(items)
    builder.para(
        "Invoices are payable within thirty days of receipt unless otherwise stated in the applicable statement "
        "of work. Late payment may attract interest at the rate specified by law."
    )

    builder.heading("5. Term and Termination")
    builder.para(
        f"Either party may terminate this Agreement for convenience upon {notice} days' prior written notice. "
        "Either party may terminate this Agreement immediately if the other party commits a material breach "
        "that is not remedied within thirty days of written notice."
    )
    builder.para(
        "On termination, the Customer shall pay for all services performed and all authorised expenses incurred "
        "up to the effective date of termination. Clauses which by their nature survive termination shall "
        "remain in full force and effect."
    )

    builder.heading("6. Governing Law")
    builder.para(
        f"This Agreement and any dispute or claim arising out of or in connection with it shall be governed by "
        f"and construed in accordance with the laws of {law}. The parties submit to the exclusive jurisdiction "
        f"of the courts of that jurisdiction."
    )
    builder.para(
        "Nothing in this Agreement limits either party's right to seek interim relief from a court of competent "
        "jurisdiction. The parties shall first attempt in good faith to resolve any dispute by negotiation."
    )

    golden_values: dict[str, str] = dict(base_fields)
    obsolete: dict[str, list[str]] = {k: [] for k in base_fields}
    source_override: dict[str, tuple[int, str]] = {}
    if plan:
        amend_section = "7. Amendments"
        builder.heading(amend_section)
        builder.para(
            f"The parties have agreed the following amendments, each effective on the date stated. In the event "
            f"of conflict between this section and earlier sections, this section prevails."
        )
        for n, clauses in enumerate(plan, start=1):
            amend_date = effective + dt.timedelta(days=90 * n)
            builder.line(f"Amendment No. {n} (dated {long_date(amend_date)})", bold=True, gap_after=2.0)
            for fkey, old, new in clauses:
                clause = _AMEND_CLAUSES[fkey].format(old=old, new=new)
                page = builder.line("- " + clause)
                field_name = {"notice": "termination_notice_days", "value": "contract_value", "vendor": "vendor_name", "law": "governing_law"}[fkey]
                new_canon = new.replace(",", "") if fkey == "value" else new
                if golden_values[field_name] != new_canon:
                    obsolete[field_name].append(golden_values[field_name])
                golden_values[field_name] = new_canon
                source_override[field_name] = (page, amend_section)
            builder.y -= 4
    else:
        builder.y -= 4

    builder.heading("Appendix A - Service Levels")
    builder.para(
        "The Vendor shall use commercially reasonable efforts to meet the following service levels: platform "
        "availability of 99.9 percent measured monthly, initial response to Priority 1 incidents within one "
        "hour, and monthly service reviews with the Customer's operations team."
    )
    builder.para(
        "Service credits are the Customer's sole and exclusive remedy for failure to meet the service levels "
        "set out in this Appendix. Service credits are calculated as a percentage of the monthly fees for the "
        "affected service and are applied against the next invoice."
    )
    builder.para(
        "The parties shall review the service levels at least annually and may agree revisions in writing. "
        "Excluded from availability calculations are scheduled maintenance windows notified at least five "
        "business days in advance and events beyond the Vendor's reasonable control."
    )

    for fname, (pg, sec) in source_override.items():
        golden_fields[fname].value = golden_values[fname]
        golden_fields[fname].source_page = pg
        golden_fields[fname].source_section = sec
        golden_fields[fname].obsolete_values = obsolete[fname]

    record = GoldenRecord(
        doc_id=doc_id,
        doc_type="contract",
        path=path.name,
        pages=builder.page,
        fields=golden_fields,
        tables={"line_items": GoldenTable(columns=["description", "qty", "unit_price", "amount"], rows=golden_rows)},
        meta={"contract_id": contract_id, "amendments": len(plan), "split_after": split_after},
    )
    builder.c.save()
    return record, builder.page


# --------------------------------------------------------------------------- #
# Inspection reports
# --------------------------------------------------------------------------- #
_ASSET_TYPES = ["Centrifugal Pump", "Pressure Vessel", "Storage Tank", "Boiler Feed Pump", "Cooling Water Pump"]
_INSPECTORS = ["M. Okafor", "Dana Whitfield, P.E.", "L. Ferreira", "S. Nakamura", "A. Haddad"]
_COMPONENTS = [
    "Discharge bearing housing (drive end)", "Mechanical seal face", "Impeller wear ring",
    "Suction flange gasket", "Shaft sleeve", "Coupling alignment",
    "Volute casing wall", "Motor drive-end bearing", "Baseplate anchor bolts",
    "Discharge flange bolts", "Seal flush orifice",
]


def _generate_inspection(out_dir: Path, index: int, rng: random.Random) -> tuple[GoldenRecord, int]:
    doc_id = f"inspection_report_{index + 1:02d}"
    path = out_dir / f"{doc_id}.pdf"
    report_id = f"IR-2026-{1000 + index * 211 + rng.randint(13, 89)}"
    asset_type = _ASSET_TYPES[index % len(_ASSET_TYPES)]
    prefix = {"Centrifugal Pump": "P", "Pressure Vessel": "V", "Storage Tank": "T", "Boiler Feed Pump": "P", "Cooling Water Pump": "C"}[asset_type]
    asset_id = f"{prefix}-{100 + index * 17 + rng.randint(10, 90)}"
    insp_date = dt.date(2026, 2 + (index * 2) % 8, rng.randint(4, 25))
    due = dt.date(insp_date.year + (1 if insp_date.month > 6 else 0), ((insp_date.month + 5) % 12) + 1, insp_date.day)
    inspector = _INSPECTORS[index % len(_INSPECTORS)]
    grade = rng.choice(["A", "B", "B", "C"])

    findings: list[list[str]] = []
    n_findings = 7 if index % 2 else 8
    comps = rng.sample(_COMPONENTS, n_findings)
    for j, comp in enumerate(comps):
        tolerance = rng.choice([0.35, 0.50, 0.80, 1.00, 1.50, 2.00])
        measured = round(rng.uniform(0.08, 2.60), 2)
        failed = measured > tolerance
        if failed:
            severity = "High" if measured > 1.5 * tolerance else "Medium"
            status = "Fail"
        else:
            severity = "Low"
            status = "Pass"
        findings.append([f"F-{j + 1:02d}", comp, severity, f"{measured:.2f}", f"{tolerance:.2f}", status])

    builder = PdfBuilder(path, footer_left=f"Internal - {report_id}")
    builder.title("ASSET INSPECTION REPORT", size=19)
    builder.centered("Condition Monitoring and Reliability Group", size=11)
    builder.y -= 8
    builder.heading("1. Report Summary")
    summary_fields = {
        "Report ID": ("report_id", report_id, "code"),
        "Asset ID": ("asset_id", asset_id, "code"),
        "Asset Type": ("asset_type", asset_type, "text"),
        "Inspection Date": ("inspection_date", iso_date(insp_date), "date"),
        "Inspector": ("inspector", inspector, "text"),
        "Overall Grade": ("overall_grade", grade, "token"),
        "Next Inspection Due": ("next_inspection_due", iso_date(due), "date"),
    }
    display = {
        "Inspection Date": long_date(insp_date) if index % 2 == 0 else slash_date(insp_date),
        "Next Inspection Due": long_date(due),
    }
    golden_fields: dict[str, GoldenField] = {}
    order = ["Report ID", "Asset ID", "Asset Type", "Inspection Date", "Inspector", "Overall Grade", "Next Inspection Due"]
    extras = [("Work Order", f"WO-2026-{rng.randint(1000, 9999)}"), ("Site", rng.choice(["North Quay Terminal", "East Basin Plant", "Riverhead Depot"]))]
    for label in order:
        key, canonical, vtype = summary_fields[label]
        page = builder.kv(label, display.get(label, canonical))
        golden_fields[key] = GoldenField(value=canonical, source_page=page, source_section="1. Report Summary")
    for label, value in extras:
        builder.kv(label, value)
    builder.para(
        f"Grading legend: Grade A = compliant, no action required; Grade B = minor findings, monitor at next "
        f"inspection; Grade C = major findings, corrective action required. This report covers the condition "
        f"assessment of {asset_id} performed on {long_date(insp_date)}.",
        gap=8,
    )

    builder.heading("2. Scope")
    builder.para(
        f"The scope of this inspection covered the {asset_type.lower()} identified as {asset_id}, including its "
        "bearing assemblies, sealing arrangement, casing and baseplate. The assessment was performed while the "
        "asset was in a planned shutdown window and is based on the measurements recorded in the appendix."
    )
    builder.para(
        "Equipment history, previous inspection reports and maintenance records were reviewed before the "
        "physical examination. Any deviation from the tolerances stated by the manufacturer is recorded as a "
        "finding in this report."
    )

    builder.heading("3. Method")
    builder.para(
        "Visual inspection was performed in accordance with the site condition monitoring procedure. Clearance "
        "measurements were taken with calibrated feeler gauges and a dial indicator, and each reading was "
        "repeated twice. Vibration readings were captured during a short test run after reassembly."
    )
    builder.para(
        "Tolerances quoted in this report are the manufacturer's acceptance limits for the installed "
        "configuration. Measurements are reported in millimetres unless stated otherwise."
    )

    builder.heading("4. Findings")
    builder.para(
        "The measurements recorded during the inspection are summarised in Table 2. A finding is rated Fail "
        "when the measured value exceeds the stated tolerance."
    )
    drawn = builder.table(
        caption="Table 2 - Findings",
        headers=["Code", "Component", "Severity", "Measured (mm)", "Tolerance (mm)", "Status"],
        rows=findings,
        col_widths=[48, 168, 58, 74, 76, 48],
        aligns=["l", "l", "c", "r", "r", "c"],
        wrap_cols=(1,),
        split_after=4,
    )
    table_section = "4. Findings"
    types = ("text", "text", "text", "decimal", "decimal", "text")
    golden_rows = [
        GoldenTableRow(cells=[norm_cell(c, t) for c, t in zip(cells, types)], page=page, section=table_section)
        for cells, page in drawn
    ]
    fails = sum(1 for row in findings if row[5] == "Fail")
    builder.para(
        f"A total of {len(findings)} findings were recorded for {asset_id}; {fails} were rated Fail and "
        f"{len(findings) - fails} were rated Pass. The failed findings require corrective action before the "
        "asset returns to continuous duty."
    )

    builder.heading("5. Analysis")
    worst = max(findings, key=lambda r: float(r[3]))
    builder.para(
        f"The most severe deviation was recorded on the {worst[1]} with a measured value of {worst[3]} mm "
        f"against a tolerance of {worst[4]} mm. The measured clearance exceeds the acceptance limit and is "
        "consistent with wear observed during the previous operating cycle."
    )
    builder.para(
        "Overall degradation is moderate and broadly in line with the expected wear pattern for this service. "
        "No cracks, leakage paths or loose fasteners were observed on the primary pressure boundary."
    )

    builder.heading("6. Recommendations")
    builder.para(
        "Replace or re-machine the components recorded as Fail and re-measure all affected clearances before "
        "restart. Re-torque the casing and flange bolts to the values stated in the manufacturer's manual."
    )
    builder.para(
        "Continue condition monitoring at the frequency set out in the maintenance plan. Review the next "
        "inspection interval if two or more findings are rated High at the same inspection."
    )

    builder.heading("7. Appendix A - Measurement Log")
    builder.para("Raw readings collected during the inspection are listed in Table 3 for traceability.")
    log_rows = []
    for k in range(4):
        log_rows.append([f"MP-{k + 1}", f"{rng.uniform(0.05, 2.40):.2f}", f"09:{rng.randint(10, 58)}"])
    builder.table(
        caption="Table 3 - Measurement Log",
        headers=["Point", "Reading (mm)", "Timestamp"],
        rows=log_rows,
        col_widths=[150, 150, 150],
        aligns=["l", "r", "c"],
        wrap_cols=(),
    )

    record = GoldenRecord(
        doc_id=doc_id,
        doc_type="inspection_report",
        path=path.name,
        pages=builder.page,
        fields=golden_fields,
        tables={"findings": GoldenTable(columns=["code", "component", "severity", "measured", "tolerance", "status"], rows=golden_rows)},
        meta={"report_id": report_id, "asset_id": asset_id, "fails": fails},
    )
    builder.c.save()
    return record, builder.page


# --------------------------------------------------------------------------- #
# Scanned forms (image-only PDFs, rendered with PIL then degraded)
# --------------------------------------------------------------------------- #
_APPLICANTS = ["Priya Nair", "Tomas Oliveira", "Elena Vasquez", "Marcus Chen", "Aisha Bello"]
_DEPARTMENTS = ["Field Operations", "Maintenance", "Logistics", "Training", "Procurement"]
_CATEGORIES = ["Travel", "Equipment", "Training", "Supplies", "Accommodation"]
_EXPENSE_ITEMS = [
    "Airport transfer", "Hotel - 2 nights", "Regional train ticket", "Client working dinner",
    "Taxi to site", "Parking - 3 days", "Tool replacement set", "Safety boots",
]

_FONT_REGULAR = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "DejaVuSans.ttf",
]
_FONT_BOLD = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
]


def _pil_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for candidate in (_FONT_BOLD if bold else _FONT_REGULAR):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _make_stamp(text_lines: list[str], angle: float) -> Image.Image:
    width, height = 430, 190
    stamp = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    blue = (28, 74, 158, 150)
    d.rounded_rectangle((6, 6, width - 6, height - 6), radius=16, outline=blue, width=7)
    d.rounded_rectangle((18, 18, width - 18, height - 18), radius=10, outline=blue, width=2)
    y = 26
    sizes = [42, 26, 24]
    for i, txt in enumerate(text_lines[:3]):
        f = _pil_font(sizes[i], bold=(i == 0))
        tw = d.textlength(txt, font=f)
        d.text(((width - tw) / 2, y), txt, font=f, fill=blue)
        y += sizes[i] + 10
    return stamp.rotate(angle, resample=Image.BICUBIC, expand=True)


def _render_scanned_form(fields: list[tuple[str, str]], table_headers: list[str], table_rows: list[list[str]], stamp_lines: list[str], seed: int, hard: bool = False) -> Image.Image:
    """Render a synthetic expense form to a degraded RGB scan (150 dpi, 1275 x 1650)."""
    rng = random.Random(seed)
    W, H = 1275, 1650
    page = Image.new("RGB", (W, H), (250, 249, 243))
    d = ImageDraw.Draw(page)
    ink = (24, 24, 28)
    grey = (110, 110, 112)
    f_title = _pil_font(42, bold=True)
    f_sub = _pil_font(21)
    f_head = _pil_font(27, bold=True)
    f_label = _pil_font(24, bold=True)
    f_val = _pil_font(25)
    f_cell = _pil_font(22)
    f_cell_b = _pil_font(22, bold=True)
    f_small = _pil_font(19)

    def center_text(y: int, text: str, font: ImageFont.FreeTypeFont, fill: tuple[int, int, int]) -> None:
        tw = d.textlength(text, font=font)
        d.text(((W - tw) / 2, y), text, font=font, fill=fill)

    center_text(96, "EXPENSE REIMBURSEMENT FORM", f_title, ink)
    center_text(156, "Northwind Field Services - Finance Shared Services", f_sub, grey)
    d.line((110, 206, W - 110, 206), fill=grey, width=2)

    y = 252
    for label, value in fields:
        d.text((110, y), label + ":", font=f_label, fill=ink)
        lw = d.textlength(label + ": ", font=f_label)
        vx = 110 + lw + 14
        d.text((vx, y), value, font=f_val, fill=ink)
        vw = d.textlength(value, font=f_val)
        d.line((vx - 6, y + 38, vx + vw + 26, y + 38), fill=grey, width=2)
        y += 58

    # Expense table
    ty = y + 34
    d.text((110, ty), "Expense Details", font=f_head, fill=ink)
    ty += 52
    widths = [530, 250, 275]
    x_edges = [110, 110 + widths[0], 110 + widths[0] + widths[1], 110 + sum(widths)]
    header_h, row_h = 50, 52
    d.rectangle((x_edges[0], ty, x_edges[-1], ty + header_h), fill=(218, 218, 211), outline=grey, width=2)
    for i, h in enumerate(table_headers):
        tw = d.textlength(h, font=f_cell_b)
        if i == 0:
            tx = x_edges[i] + 14
        elif i == 1:
            tx = (x_edges[i] + x_edges[i + 1] - tw) / 2
        else:
            tx = x_edges[i + 1] - 14 - tw
        d.text((tx, ty + 12), h, font=f_cell_b, fill=ink)
    ry = ty + header_h
    for r_i, row in enumerate(table_rows):
        d.rectangle((x_edges[0], ry, x_edges[-1], ry + row_h), outline=grey, width=2)
        for x in x_edges[1:-1]:
            d.line((x, ry, x, ry + row_h), fill=grey, width=2)
        d.text((x_edges[0] + 14, ry + 13), row[0], font=f_cell, fill=ink)
        tw = d.textlength(row[1], font=f_cell)
        d.text(((x_edges[1] + x_edges[2] - tw) / 2, ry + 13), row[1], font=f_cell, fill=ink)
        tw = d.textlength(row[2], font=f_cell)
        d.text((x_edges[3] - 14 - tw, ry + 13), row[2], font=f_cell, fill=ink)
        ry += row_h
    table_end_y = ry

    # Stamp overlay near the bottom of the table (covers the total row area).
    stamp = _make_stamp(stamp_lines, angle=-7 + rng.uniform(-2, 2))
    page_rgba = page.convert("RGBA")
    if hard:
        # Harder profile: the stamp lands on top of the last expense rows.
        dest = (640, table_end_y - 265)
    else:
        dest = (790, table_end_y - 120)
    page_rgba.alpha_composite(stamp, dest=dest)

    d = ImageDraw.Draw(page_rgba)
    d.text((110, table_end_y + 46), "I certify that the expenses listed above were incurred for business purposes.", font=f_small, fill=ink)
    d.text((110, table_end_y + 86), "Employee signature: ______________________     Date: ______________", font=f_small, fill=ink)
    d.rectangle((28, 28, W - 29, H - 29), outline=(170, 170, 165), width=1)

    img = page_rgba.convert("RGB")
    # Scan degradation
    if hard:
        angle = rng.choice([-1, 1]) * rng.uniform(1.5, 2.4)
        blur = rng.uniform(0.85, 1.25)
        sigma = rng.uniform(9.0, 15.0)
        contrast = rng.uniform(0.76, 0.88)
        scale = 0.8
    else:
        angle = rng.choice([-1, 1]) * rng.uniform(0.25, 1.15)
        blur = rng.uniform(0.25, 0.65)
        sigma = rng.uniform(3.0, 9.0)
        contrast = rng.uniform(0.84, 1.0)
        scale = 1.0
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(242, 241, 234))
    img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    arr = np.asarray(img).astype(np.float32)
    np_rng = np.random.default_rng(seed + 7919)
    arr = arr + np_rng.normal(0.0, sigma, arr.shape).astype(np.float32)
    arr = (arr - 128.0) * contrast + 128.0 + rng.uniform(-4.0, 3.0)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if scale != 1.0:
        small = (int(W * scale), int(H * scale))
        img = img.resize(small, Image.BILINEAR).resize((W, H), Image.BICUBIC)
    return img


def _generate_scanned_form(out_dir: Path, index: int, rng: random.Random) -> tuple[GoldenRecord, int]:
    doc_id = f"scanned_form_{index + 1:02d}"
    path = out_dir / f"{doc_id}.pdf"
    form_number = f"EXP-2026-{1000 + index * 197 + rng.randint(17, 83)}"
    applicant = _APPLICANTS[index % len(_APPLICANTS)]
    department = _DEPARTMENTS[(index + 1) % len(_DEPARTMENTS)]
    category = _CATEGORIES[index % len(_CATEGORIES)]
    submission = dt.date(2026, 3 + (index * 2) % 7, rng.randint(2, 26))
    n_rows = 4
    items = rng.sample(_EXPENSE_ITEMS, n_rows)
    amounts: list[float] = []
    for _ in range(n_rows):
        amounts.append(round(rng.uniform(28, 420), 2))
    total = round(sum(amounts), 2)
    reference = f"RF-{rng.randint(1000, 9999)}-{rng.choice(['QX', 'LM', 'TZ'])}"

    table_rows: list[list[str]] = []
    row_dates: list[dt.date] = []
    for j in range(n_rows):
        d = submission - dt.timedelta(days=rng.randint(1, 9))
        row_dates.append(d)
        table_rows.append([items[j], long_date(d), fmt_money(amounts[j])])
    table_rows.append(["Total", "", fmt_money(total)])

    fields = [
        ("Form Number", form_number),
        ("Applicant Name", applicant),
        ("Department", department),
        ("Submission Date", long_date(submission) if index % 2 == 0 else slash_date(submission)),
        ("Category", category),
        ("Amount Requested", f"USD {fmt_money(total)}"),
        ("Currency", "USD"),
        ("Reference Code", reference),
    ]
    stamp_lines = ["RECEIVED", long_date(submission + dt.timedelta(days=3)).upper(), "FINANCE DEPT"]
    hard = index in (2, 4)
    img = _render_scanned_form(fields, ["Item", "Date", "Amount (USD)"], table_rows, stamp_lines, seed=1000 + index * 37, hard=hard)

    buf = io.BytesIO()
    quality = rng.randint(22, 36) if hard else rng.randint(35, 70)
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)

    c = canvas.Canvas(str(path), pagesize=(PAGE_W, PAGE_H), invariant=1)
    c.setTitle(doc_id)
    c.drawImage(ImageReader(buf), 0, 0, width=PAGE_W, height=PAGE_H)
    c.showPage()
    c.save()

    summary = "EXPENSE REIMBURSEMENT FORM"
    golden_fields = {
        "form_number": GoldenField(value=form_number, source_page=1, source_section=summary),
        "applicant_name": GoldenField(value=applicant, source_page=1, source_section=summary),
        "department": GoldenField(value=department, source_page=1, source_section=summary),
        "submission_date": GoldenField(value=iso_date(submission), source_page=1, source_section=summary),
        "category": GoldenField(value=category, source_page=1, source_section=summary),
        "amount_requested": GoldenField(value=f"{total:.2f}", source_page=1, source_section=summary),
        "currency": GoldenField(value="USD", source_page=1, source_section=summary),
        "reference_code": GoldenField(value=reference, source_page=1, source_section=summary),
    }
    golden_rows = [
        GoldenTableRow(
            cells=[norm_cell(table_rows[j][0], "text"), iso_date(row_dates[j]), norm_cell(table_rows[j][2], "money")],
            page=1,
            section=summary,
        )
        for j in range(n_rows)
    ]
    record = GoldenRecord(
        doc_id=doc_id,
        doc_type="scanned_form",
        path=path.name,
        pages=1,
        fields=golden_fields,
        tables={"expenses": GoldenTable(columns=["item", "date", "amount"], rows=golden_rows)},
        meta={"jpeg_quality": quality, "stamp": True, "hard_scan": hard},
    )
    return record, 1


# --------------------------------------------------------------------------- #
# Long technical manual for the RAG benchmark + synthetic QA pairs
# --------------------------------------------------------------------------- #
_CHAPTER_TITLES = [
    "Hydraulic Performance", "Mechanical Seals", "Bearings and Lubrication", "Vibration Monitoring",
    "Inspection and Maintenance", "Installation", "Alignment and Coupling", "Controls and Instrumentation",
    "Materials and Corrosion", "Noise and Emissions", "Storage and Preservation", "Troubleshooting",
    "Spare Parts", "Commissioning", "Decommissioning",
]

_ATTRS = {
    "pressure": ("Maximum operating pressure", "bar"),
    "interval": ("Recommended inspection interval", "operating hours"),
    "seal_flush": ("Seal flush flow rate", "L/min"),
    "vibration": ("Vibration alarm threshold", "mm/s RMS"),
    "lube": ("Bearing lubrication interval", "hours"),
}

_FILLER = [
    "All values in this section apply to the standard cast-iron configuration at an ambient temperature of 20 degrees C and a fluid viscosity of 1.0 cSt unless a different configuration is stated.",
    "Before starting any work on the pump, isolate the motor at the local disconnect and verify that the discharge isolation valve is closed and locked out.",
    "Clearances and runout readings must be recorded on the commissioning sheet and retained with the equipment history for the life of the installation.",
    "The pump is designed for continuous duty with clean, non-abrasive liquids. Consult the factory before pumping fluids that contain suspended solids or have a pH outside the range of 6 to 9.",
    "During normal operation the mechanical seal and bearing housing temperatures should remain stable. A steady rise of more than 15 degrees C above the previous reading should be investigated.",
    "The inspection interval assumes 8 hours of operation per day at rated flow. For continuous 24-hour duty the interval should be reduced by one third.",
    "Tri-annual verification of the pressure gauge and the relief valve is required to keep the overpressure protection in compliance with the site insurance policy.",
    "The technician should check the coupling guard, the anchor bolts and the seal flush tubing for fretting, corrosion and looseness at every inspection.",
    "Operator training is required before any adjustment to the seal flush flow rate or the vibration alarm setpoints is made on the control system.",
    "All replacement gaskets, O-rings and bearings must be genuine spare parts or a stated equivalent approved by the engineering department.",
]


def _clamp_manual_line(builder: PdfBuilder, text: str, bold: bool = False) -> int:
    return builder.line(text, bold=bold)


def generate_manual(out_dir: Path, seed: int = 20261220, target_pages: int = 400) -> tuple[GoldenRecord, list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed + 4242)
    doc_id = "technical_manual"
    path = out_dir / f"{doc_id}.pdf"
    builder = PdfBuilder(path, footer_left="Northwind NX Series Technical Manual - MAN-NX-2026 Rev 4.2")

    builder.title("NX SERIES INDUSTRIAL PUMPS", size=24)
    builder.centered("Technical Manual - Installation, Operation and Maintenance", size=13, gap=16)
    builder.centered("Document MAN-NX-2026  |  Revision 4.2", size=10.5, gap=8)
    builder.centered("Northwind Systems Ltd - Rotating Equipment", size=10.5, gap=20)
    builder.heading("Document Control")
    builder.para(
        "This technical manual describes the NX series of end-suction industrial pumps. It is intended for "
        "engineers and maintenance technicians involved in the installation, operation and maintenance of the equipment. "
        "The manual is controlled by the engineering department and is revised when design changes or service "
        "experience require it. Uncontrolled printed copies must be verified against the latest revision before use."
    )

    models: list[dict[str, Any]] = []
    qa: list[dict[str, Any]] = []
    model_counter = 101
    chapter = 0
    section = 0
    next_pressure_collision: float | None = None
    collided_pairs: list[tuple[str, str, float]] = []

    while builder.page < target_pages:
        chapter += 1
        section = 0
        title = _CHAPTER_TITLES[(chapter - 1) % len(_CHAPTER_TITLES)]
        builder.new_page()
        builder.heading(f"Chapter {chapter} - {title}", size=17)
        builder.para(
            f"This chapter covers {title.lower()} for the NX series pumps. The model specifications are grouped "
            "by frame size. Values are typical values for the standard build and apply unless the sales order "
            "states otherwise. Read the safety information in the relevant section before adjustment or servicing."
        )
        for _ in range(12):
            section += 1
            # two models per section
            sec_models: list[dict[str, Any]] = []
            for _ in range(2):
                code = f"NX-{model_counter}"
                model_counter += 1
                pressure = round(rng.uniform(10.0, 29.9), 1)
                model = {
                    "model": code,
                    "chapter": chapter,
                    "section": f"{chapter}.{section}",
                    "pressure": pressure,
                    "interval": rng.choice(list(range(250, 2001, 50))),
                    "clearance_min": round(rng.uniform(0.20, 0.60), 2),
                    "seal_flush": round(rng.uniform(1.0, 4.5), 1),
                    "vibration": round(rng.uniform(2.8, 7.5), 1),
                    "lube": rng.choice(list(range(100, 801, 25))),
                }
                model["clearance_max"] = round(model["clearance_min"] + rng.uniform(0.10, 0.22), 2)
                # Inject repeated pressure values to create realistic ambiguity between models.
                if next_pressure_collision is None and rng.random() < 0.18 and sec_models:
                    next_pressure_collision = sec_models[0]["pressure"]
                elif next_pressure_collision is not None and sec_models:
                    model["pressure"] = next_pressure_collision
                    collided_pairs.append((sec_models[0]["model"], model["model"], next_pressure_collision))
                    next_pressure_collision = None
                sec_models.append(model)

            heading = f"{chapter}.{section} Model Specifications - {sec_models[0]['model']} / {sec_models[1]['model']}"
            builder.heading(heading, size=12.5)
            builder.para(
                f"This section lists the hydraulic, sealing and monitoring ratings for models {sec_models[0]['model']} "
                f"and {sec_models[1]['model']}. {rng.choice(_FILLER)}"
            )
            builder.para(rng.choice(_FILLER))
            for model in sec_models:
                model["heading"] = heading
                _clamp_manual_line(builder, f"Model {model['model']}:", bold=True)
                _clamp_manual_line(builder, f"  Maximum operating pressure: {model['pressure']:.1f} bar")
                _clamp_manual_line(builder, f"  Recommended inspection interval: {model['interval']} operating hours")
                _clamp_manual_line(builder, f"  Impeller clearance: {model['clearance_min']:.2f} mm to {model['clearance_max']:.2f} mm")
                _clamp_manual_line(builder, f"  Seal flush flow rate: {model['seal_flush']:.1f} L/min")
                _clamp_manual_line(builder, f"  Vibration alarm threshold: {model['vibration']:.1f} mm/s RMS")
                _clamp_manual_line(builder, f"  Bearing lubrication interval: {model['lube']} hours")
                builder.y -= 3
            builder.para(rng.choice(_FILLER))
            table_rows = []
            for model in sec_models:
                table_rows.append([
                    model["model"], f"{model['pressure']:.1f}", str(model["interval"]), f"{model['vibration']:.1f}",
                ])
            builder.table(
                caption=f"Table {chapter}.{section} - Model comparison",
                headers=["Model", "Max pressure (bar)", "Inspection interval (h)", "Vibration alarm (mm/s)"],
                rows=table_rows,
                col_widths=[92, 122, 134, 144],
                aligns=["l", "r", "r", "r"],
                wrap_cols=(),
            )
            models.extend(sec_models)

    builder.c.save()

    # ---------------- QA pairs ----------------
    by_heading: dict[str, list[dict[str, Any]]] = {}
    for m in models:
        by_heading.setdefault(m["heading"], []).append(m)

    def answer_for(m: dict[str, Any], attr: str) -> str:
        if attr == "pressure":
            return f"{m['pressure']:.1f} bar"
        if attr == "interval":
            return f"{m['interval']} operating hours"
        if attr == "clearance":
            return f"{m['clearance_min']:.2f} mm to {m['clearance_max']:.2f} mm"
        if attr == "seal_flush":
            return f"{m['seal_flush']:.1f} L/min"
        if attr == "vibration":
            return f"{m['vibration']:.1f} mm/s RMS"
        return f"{m['lube']} hours"

    templates = {
        "pressure": [
            "What is the maximum operating pressure of {m}?",
            "What pressure ceiling is {m} rated for?",
            "What is the highest allowable operating pressure for {m}?",
        ],
        "interval": [
            "What is the recommended inspection interval for {m}?",
            "How many operating hours between inspections are recommended for {m}?",
        ],
        "clearance": [
            "What impeller clearance range is specified for {m}?",
            "Between which values must the impeller clearance of {m} be maintained?",
        ],
        "seal_flush": [
            "What is the seal flush flow rate for {m}?",
            "What flow rate is required for the seal flush on {m}?",
        ],
        "vibration": [
            "What is the vibration alarm threshold for {m}?",
            "At what vibration level does the alarm trip for {m}?",
        ],
        "lube": [
            "What is the bearing lubrication interval for {m}?",
            "How often must the bearings on {m} be greased?",
        ],
    }
    qa_rng = random.Random(seed + 99)
    qnum = 0
    chosen_models = qa_rng.sample(models, min(45, len(models)))
    for m in chosen_models:
        attr = qa_rng.choice(list(templates))
        qnum += 1
        qa.append({
            "id": f"q{qnum:03d}", "kind": "fact", "doc_id": doc_id,
            "question": qa_rng.choice(templates[attr]).format(m=m["model"]),
            "answer": answer_for(m, attr), "gold_sections": [m["heading"]],
            "attribute": attr, "model": m["model"],
        })

    # value-collision queries: "Which models are rated for a maximum operating pressure of X bar?"
    pressure_index: dict[float, list[dict[str, Any]]] = {}
    for m in models:
        pressure_index.setdefault(m["pressure"], []).append(m)
    collision_values = [v for v, ms in sorted(pressure_index.items()) if len(ms) == 2]
    for v in collision_values[:20]:
        ms = pressure_index[v]
        qnum += 1
        qa.append({
            "id": f"q{qnum:03d}", "kind": "collision", "doc_id": doc_id,
            "question": f"Which models are rated for a maximum operating pressure of {v:.1f} bar?",
            "answer": " and ".join(m["model"] for m in ms),
            "gold_sections": sorted({m["heading"] for m in ms}),
            "attribute": "pressure", "value": v,
        })

    # chapter threshold queries (multi-chunk gold): pick a threshold value that leaves 2-4 models above it
    chapters = sorted({m["chapter"] for m in models})
    attempts = 0
    threshold_items = 0
    seen_thresholds: set[tuple[int, float]] = set()
    while threshold_items < 12 and attempts < 400:
        attempts += 1
        c = qa_rng.choice(chapters)
        cm = [m for m in models if m["chapter"] == c]
        if len(cm) < 8:
            continue
        pressures = sorted({m["pressure"] for m in cm}, reverse=True)
        options = [p for p in pressures if 3 <= sum(1 for m in cm if m["pressure"] > p) <= 8]
        if not options:
            continue
        t = qa_rng.choice(options)
        if (c, t) in seen_thresholds:
            continue
        seen_thresholds.add((c, t))
        hits = [m for m in cm if m["pressure"] > t]
        qnum += 1
        threshold_items += 1
        qa.append({
            "id": f"q{qnum:03d}", "kind": "chapter_threshold", "doc_id": doc_id,
            "question": f"Which models in Chapter {c} have a maximum operating pressure above {t:.1f} bar?",
            "answer": ", ".join(m["model"] for m in hits),
            "gold_sections": sorted({m["heading"] for m in hits}),
            "attribute": "pressure", "chapter": c, "threshold": t,
        })

    golden = GoldenRecord(
        doc_id=doc_id, doc_type="technical_manual", path=path.name, pages=builder.page, fields={}, tables={},
        meta={"seed": seed, "target_pages": target_pages, "models": len(models), "qa_items": len(qa),
              "pressure_collisions": len(collided_pairs)},
    )
    return golden, qa, [{"models": len(models), "pages": builder.page}]


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
DEFAULT_SEED = 20261220


def generate_corpus(
    out_dir: str | Path,
    seed: int = DEFAULT_SEED,
    per_type: int = 5,
    manual_pages: int = 400,
    include_manual: bool = True,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    records: list[GoldenRecord] = []
    for i in range(per_type):
        rec, _ = _generate_contract(out, i, random.Random(seed + 101 + i * 13))
        records.append(rec)
        rec, _ = _generate_inspection(out, i, random.Random(seed + 202 + i * 17))
        records.append(rec)
        rec, _ = _generate_scanned_form(out, i, random.Random(seed + 303 + i * 19))
        records.append(rec)
    qa: list[dict[str, Any]] = []
    if include_manual:
        rec, qa, _ = generate_manual(out, seed=seed, target_pages=manual_pages)
        records.append(rec)
    (out / "golden.json").write_text(json.dumps([r.to_dict() for r in records], indent=2))
    (out / "qa.json").write_text(json.dumps(qa, indent=2))
    manifest = {
        "seed": seed,
        "per_type": per_type,
        "manual_pages": manual_pages if include_manual else 0,
        "docs": [
            {"doc_id": r.doc_id, "doc_type": r.doc_type, "file": r.path, "pages": r.pages}
            for r in records
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_golden(corpus_dir: str | Path) -> list[GoldenRecord]:
    data = json.loads((Path(corpus_dir) / "golden.json").read_text())
    return [GoldenRecord.from_dict(item) for item in data]


def load_qa(corpus_dir: str | Path) -> list[dict[str, Any]]:
    p = Path(corpus_dir) / "qa.json"
    return json.loads(p.read_text()) if p.exists() else []
