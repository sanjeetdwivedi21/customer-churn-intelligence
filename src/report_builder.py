"""Build the downloadable report (Excel workbook and PDF) from the dashboard's data.

Every number in the report is computed from the data and saved model outputs passed in. The
text only restates those numbers, and the business assumptions and limitations are stated
explicitly. Nothing here trains a model or calls an API.
"""
import io
import math
from datetime import datetime
from xml.sax.saxutils import escape

import pandas as pd

MIN_GROUP = 30       # groups smaller than this are not named in the key findings

LIMITATIONS = [
    "The data shows associations, not causes.",
    "The dataset is a snapshot of one telecom company. It has no usage, complaint or "
    "price-change history.",
    "Scores and revenue at risk are in-sample for the customers the model was trained on, so "
    "they are slightly optimistic. Model performance figures are measured on customers the "
    "model never saw.",
    "Offer cost, success rate and value horizon are assumptions, not facts from the data.",
    "Recommendations are rule-based starting points. A person should review them before any "
    "customer is contacted.",
]


# ---------- Numbers and text ----------

def kpi_table(df: pd.DataFrame) -> pd.DataFrame:
    """Headline numbers for the customers in the report."""
    active = df[df["churn"] == 0]
    churned = df[df["churn"] == 1]
    rows = [
        ("Customers in this report", f"{len(df):,}"),
        ("Churned customers", f"{len(churned):,}"),
        ("Churn rate", f"{100 * df['churn'].mean():.1f}%" if len(df) else "n/a"),
        ("Active customers", f"{len(active):,}"),
        ("High-risk active customers", f"{int((active['risk_level'] == 'High').sum()):,}"),
        ("Medium-risk active customers", f"{int((active['risk_level'] == 'Medium').sum()):,}"),
        ("Monthly revenue at risk (active)", f"${active['revenue_at_risk'].sum():,.0f}"),
        ("Monthly revenue of churned customers", f"${churned['monthly_charges'].sum():,.0f}"),
    ]
    return pd.DataFrame(rows, columns=["Measure", "Value"])


def segment_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Churn and revenue at risk for each value of a column, highest churn first."""
    rows = []
    for group, part in df.groupby(column, observed=True):
        active = part[part["churn"] == 0]
        rows.append({
            "group": str(group),
            "customers": len(part),
            "churned": int(part["churn"].sum()),
            "churn_rate_pct": 100 * float(part["churn"].mean()),
            "avg_monthly_bill": float(part["monthly_charges"].mean()),
            "high_risk_active": int((active["risk_level"] == "High").sum()),
            "revenue_at_risk": float(active["revenue_at_risk"].sum()),
        })
    columns = ["group", "customers", "churned", "churn_rate_pct", "avg_monthly_bill",
               "high_risk_active", "revenue_at_risk"]
    table = pd.DataFrame(rows, columns=columns)
    return table.sort_values("churn_rate_pct", ascending=False).reset_index(drop=True)


def _highest(df: pd.DataFrame, column: str, label: str):
    table = segment_table(df, column)
    table = table[table["customers"] >= MIN_GROUP]
    if len(table) < 2:
        return None
    top, low = table.iloc[0], table.iloc[-1]
    return (f"Highest churn by {label}: {top['group']} ({top['churn_rate_pct']:.1f}%, "
            f"{top['customers']:,} customers), against {low['group']} "
            f"({low['churn_rate_pct']:.1f}%).")


def key_findings(df: pd.DataFrame) -> list[str]:
    """Plain statements that restate the numbers. Groups under MIN_GROUP customers are not named."""
    if df.empty:
        return ["No customers match the selected filters."]
    active = df[df["churn"] == 0]
    lost = float(df.loc[df["churn"] == 1, "monthly_charges"].sum())
    total = float(df["monthly_charges"].sum())
    findings = [f"{int(df['churn'].sum()):,} of {len(df):,} customers have churned "
                f"({100 * df['churn'].mean():.1f}%)."]
    working = df.assign(tenure_band=df["tenure_band"].astype(str)) if "tenure_band" in df else df
    for column, label in [("contract", "contract"), ("internet_service", "internet service"),
                          ("payment_method", "payment method"), ("tenure_band", "tenure band")]:
        if column in working.columns:
            line = _highest(working, column, label)
            if line:
                findings.append(line)
    findings.append(f"{int((active['risk_level'] == 'High').sum()):,} active customers are high risk. "
                    f"The model estimates ${active['revenue_at_risk'].sum():,.0f} of monthly revenue "
                    "is at risk across active customers.")
    if total > 0:
        findings.append(f"Churned customers held ${lost:,.0f} of monthly revenue, "
                        f"{100 * lost / total:.1f}% of the total.")
    return findings


def build_report(df: pd.DataFrame, contact: pd.DataFrame, metadata: dict, test_metrics,
                 filter_text: str) -> dict:
    """Collect everything the Excel and PDF writers need.

    df: the customers in the report (with scores). contact: recommendation rows for the contact
    list (may be empty). test_metrics: held-out model metrics, or None.
    """
    assumptions = metadata["assumptions"]
    segments = {}
    for column, title in [("contract", "By contract"), ("internet_service", "By internet service"),
                          ("payment_method", "By payment method"), ("tenure_band", "By tenure band")]:
        if column in df.columns and len(df):
            frame = df.assign(tenure_band=df["tenure_band"].astype(str)) if column == "tenure_band" else df
            segments[title] = segment_table(frame, column)
    active = df[df["churn"] == 0]
    return {
        "title": "Customer Churn Intelligence Report",
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "filter_text": filter_text,
        "model_line": (f"Model: {metadata['model_name']} | decision threshold "
                       f"{metadata['threshold']:.2f} | trained {metadata['trained_at_utc'][:10]}"),
        "kpis": kpi_table(df),
        "findings": key_findings(df),
        "segments": segments,
        "contact": contact.reset_index(drop=True),
        "test_metrics": test_metrics,
        "assumptions": [
            ("Offer cost", f"${assumptions['offer_cost']:.0f} per customer contacted"),
            ("Offer success rate", f"{assumptions['offer_success_rate']:.0%} of would-be churners stay"),
            ("Value of a saved customer", f"{assumptions['value_horizon_months']} months of their bill"),
            ("Risk tiers", f"Medium from {metadata['risk_thresholds']['medium']:.2f}, "
                           f"High from {metadata['risk_thresholds']['high']:.2f} churn probability"),
        ],
        "limitations": LIMITATIONS,
        "chart_contract": segment_table(df, "contract") if "contract" in df.columns and len(df) else None,
        "chart_risk": (active["risk_level"].value_counts()
                       .reindex(["High", "Medium", "Low"]).fillna(0).astype(int)),
    }


def _model_rows(metrics: dict) -> list[tuple[str, str]]:
    return [
        ("Customers evaluated", f"{metrics['customers']:,}"),
        ("ROC-AUC", f"{metrics['roc_auc']:.3f}"),
        ("PR-AUC", f"{metrics['pr_auc']:.3f}"),
        ("Recall at the decision threshold", f"{metrics['recall']:.1%}"),
        ("Precision at the decision threshold", f"{metrics['precision']:.1%}"),
        ("Brier score (lower is better)", f"{metrics['brier']:.3f}"),
    ]


CONTACT_COLUMNS = [
    ("customer_id", "Customer ID"), ("risk_level", "Risk level"),
    ("churn_probability", "Churn probability"), ("monthly_charges", "Monthly charge ($)"),
    ("revenue_at_risk", "Revenue at risk ($/month)"), ("main_reasons", "Main reasons (model)"),
    ("suggested_action", "Suggested action (rule-based)"),
    ("expected_objective", "Expected objective"), ("source", "Source"),
]


# ---------- Excel ----------

def to_excel(report: dict) -> bytes:
    """An .xlsx workbook: Summary, Contact list and Segments sheets."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    font = "Arial"
    header_fill = PatternFill("solid", start_color="1F2A44")

    def style_header(ws, row, count, start_col=1):
        for col in range(start_col, start_col + count):
            cell = ws.cell(row=row, column=col)
            cell.font = Font(name=font, bold=True, color="FFFFFF")
            cell.fill = header_fill
            cell.alignment = Alignment(wrap_text=True, vertical="center")

    def write(ws, row, col, value, bold=False, size=10, wrap=False, number_format=None):
        cell = ws.cell(row=row, column=col, value=value)
        cell.font = Font(name=font, size=size, bold=bold)
        cell.alignment = Alignment(wrap_text=wrap, vertical="top")
        if number_format:
            cell.number_format = number_format
        return cell

    wb = Workbook()

    # --- Summary ---
    ws = wb.active
    ws.title = "Summary"
    ws.column_dimensions["A"].width = 62
    ws.column_dimensions["B"].width = 44
    write(ws, 1, 1, report["title"], bold=True, size=14)
    write(ws, 2, 1, f"Generated {report['generated']}")
    write(ws, 3, 1, f"Customers: {report['filter_text']}", wrap=True)
    write(ws, 4, 1, report["model_line"])
    row = 6

    def section(title):
        nonlocal row
        write(ws, row, 1, title, bold=True, size=12)
        row += 1

    def pairs(items):
        nonlocal row
        for label, value in items:
            write(ws, row, 1, label)
            write(ws, row, 2, value)
            row += 1
        row += 1

    def bullets(items):
        nonlocal row
        for text in items:
            write(ws, row, 1, f"- {text}", wrap=True)
            ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=2)
            ws.row_dimensions[row].height = 15 * max(1, math.ceil(len(text) / 95))
            row += 1
        row += 1

    section("Key numbers")
    pairs(list(report["kpis"].itertuples(index=False, name=None)))
    section("Key findings")
    bullets(report["findings"])
    if report["test_metrics"]:
        section("Model performance on held-out customers")
        pairs(_model_rows(report["test_metrics"]))
    section("Business assumptions (not from the dataset)")
    pairs(report["assumptions"])
    section("Limitations")
    bullets(report["limitations"])

    # --- Contact list ---
    contact = report["contact"]
    ws = wb.create_sheet("Contact list")
    present = [(key, label) for key, label in CONTACT_COLUMNS if key in contact.columns]
    if contact.empty or not present:
        write(ws, 1, 1, "No High or Medium risk active customers in this selection.")
    else:
        for col, (_, label) in enumerate(present, start=1):
            write(ws, 1, col, label)
        style_header(ws, 1, len(present))
        formats = {"churn_probability": "0.0%", "monthly_charges": "#,##0.00",
                   "revenue_at_risk": "#,##0.00"}
        wide = {"main_reasons": 52, "suggested_action": 52, "expected_objective": 60,
                "customer_id": 14, "risk_level": 11, "churn_probability": 13,
                "monthly_charges": 13, "revenue_at_risk": 16, "source": 20}
        for r, record in enumerate(contact.itertuples(index=False), start=2):
            values = dict(zip(contact.columns, record))
            for col, (key, _) in enumerate(present, start=1):
                write(ws, r, col, values[key], wrap=key in ("main_reasons", "suggested_action",
                                                            "expected_objective"),
                      number_format=formats.get(key))
        for col, (key, _) in enumerate(present, start=1):
            ws.column_dimensions[get_column_letter(col)].width = wide.get(key, 18)
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(present))}{len(contact) + 1}"
        ws.row_dimensions[1].height = 32

    # --- Segments ---
    ws = wb.create_sheet("Segments")
    labels = ["Group", "Customers", "Churned", "Churn rate (%)", "Average monthly bill ($)",
              "High-risk active", "Revenue at risk ($/month)"]
    keys = ["group", "customers", "churned", "churn_rate_pct", "avg_monthly_bill",
            "high_risk_active", "revenue_at_risk"]
    formats = {"churn_rate_pct": "0.0", "avg_monthly_bill": "#,##0.00", "revenue_at_risk": "#,##0.00",
               "customers": "#,##0", "churned": "#,##0"}
    row = 1
    for title, table in report["segments"].items():
        write(ws, row, 1, title, bold=True, size=12)
        row += 1
        for col, label in enumerate(labels, start=1):
            write(ws, row, col, label)
        style_header(ws, row, len(labels))
        row += 1
        for record in table.itertuples(index=False):
            values = dict(zip(table.columns, record))
            for col, key in enumerate(keys, start=1):
                write(ws, row, col, values[key], number_format=formats.get(key))
            row += 1
        row += 1
    ws.column_dimensions["A"].width = 30
    for col in "BCDEFG":
        ws.column_dimensions[col].width = 20
    write(ws, row, 1, "Revenue at risk = churn probability x monthly charge, for active customers "
                      "(an estimate).")

    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


# ---------- PDF ----------

def _chart_png(report: dict):
    """Two small charts as PNG bytes, or None if there is nothing to draw."""
    from matplotlib.figure import Figure

    contract, risk = report["chart_contract"], report["chart_risk"]
    if (contract is None or contract.empty) and risk.sum() == 0:
        return None
    fig = Figure(figsize=(7.4, 2.5), dpi=150)
    left, right = fig.subplots(1, 2)
    if contract is not None and not contract.empty:
        bars = left.bar(contract["group"], contract["churn_rate_pct"], color="#c44e52")
        left.bar_label(bars, fmt="%.1f%%", fontsize=7, padding=2)
        left.set_ylim(0, max(contract["churn_rate_pct"].max() * 1.25, 5))
    left.set_title("Churn rate by contract (%)", fontsize=9)
    left.tick_params(labelsize=7)
    colors = {"High": "#c44e52", "Medium": "#dd8452", "Low": "#4c72b0"}
    bars = right.bar(risk.index.tolist(), risk.to_numpy(), color=[colors[k] for k in risk.index])
    right.bar_label(bars, fontsize=7, padding=2)
    right.set_title("Active customers by risk level", fontsize=9)
    right.tick_params(labelsize=7)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    return buffer.getvalue()


def to_pdf(report: dict) -> bytes:
    """A PDF report: key numbers, findings, charts, model performance, contact list, notes."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    navy = colors.HexColor("#1F2A44")
    styles = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=styles["Title"], fontSize=20, textColor=navy, spaceAfter=4,
                           alignment=0)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, textColor=navy,
                        spaceBefore=10, spaceAfter=4, keepWithNext=1)
    body = ParagraphStyle("b", parent=styles["Normal"], fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#6b7280"))
    cell = ParagraphStyle("c", parent=body, fontSize=7, leading=8.5)
    cell_head = ParagraphStyle("ch", parent=cell, textColor=colors.white, fontName="Helvetica-Bold")

    def p(text, style=body):
        return Paragraph(escape(str(text)), style)

    story = [p(report["title"], title), p(f"Generated {report['generated']}", small),
             p(f"Customers: {report['filter_text']}", small), p(report["model_line"], small),
             Spacer(1, 6), p("Key numbers", h2)]

    kpis = list(report["kpis"].itertuples(index=False, name=None))
    kpi_style = ParagraphStyle("k", parent=body, alignment=1, leading=12)
    cells = [Paragraph(f"<font size=6.5 color='#6b7280'>{escape(label.upper())}</font><br/>"
                       f"<font size=13><b>{escape(value)}</b></font>", kpi_style)
             for label, value in kpis]
    grid = [cells[i:i + 4] for i in range(0, len(cells), 4)]
    table = Table(grid, colWidths=[45 * mm] * 4, rowHeights=[21 * mm] * len(grid), hAlign="LEFT")
    table.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#e5e7eb")),
                               ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e5e7eb")),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f9fafb"))]))
    story += [table, p("Key findings", h2)]
    story += [Paragraph(escape(text), body, bulletText="-") for text in report["findings"]]

    png = _chart_png(report)
    if png:
        story += [Spacer(1, 8), Image(io.BytesIO(png), width=176 * mm, height=59.5 * mm)]

    if report["test_metrics"]:
        story.append(p("Model performance on held-out customers", h2))
        rows = [[p(a, cell), p(b, cell)] for a, b in _model_rows(report["test_metrics"])]
        t = Table(rows, colWidths=[80 * mm, 40 * mm], hAlign="LEFT")
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#e5e7eb"))]))
        story.append(t)

    story.append(p("Business assumptions (not from the dataset)", h2))
    story += [Paragraph(f"<b>{escape(a)}:</b> {escape(b)}", body) for a, b in report["assumptions"]]

    contact = report["contact"]
    story.append(p("Contact list: highest revenue at risk first", h2))
    wanted = [("customer_id", "Customer", 24), ("risk_level", "Risk", 13),
              ("churn_probability", "Prob.", 12), ("monthly_charges", "Bill ($)", 14),
              ("revenue_at_risk", "At risk ($)", 15), ("main_reasons", "Main reasons (model)", 48),
              ("suggested_action", "Suggested action (rule-based)", 50)]
    present = [w for w in wanted if w[0] in contact.columns]
    if contact.empty or not present:
        story.append(p("No High or Medium risk active customers in this selection.", body))
    else:
        data = [[Paragraph(escape(label), cell_head) for _, label, _ in present]]
        for record in contact.itertuples(index=False):
            values = dict(zip(contact.columns, record))
            row = []
            for key, _, _ in present:
                v = values[key]
                text = (f"{v:.0%}" if key == "churn_probability" else
                        f"{v:,.2f}" if key in ("monthly_charges", "revenue_at_risk") else str(v))
                row.append(Paragraph(escape(text), cell))
            data.append(row)
        listing = Table(data, colWidths=[w * mm for _, _, w in present], repeatRows=1)
        listing.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f4f6")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#e5e7eb")),
            ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
        story.append(listing)
        story.append(p(f"{len(contact):,} customers listed. Reasons come from a statistical model; "
                       "actions are rule-based starting points.", small))

    story.append(p("Limitations", h2))
    story += [Paragraph(escape(text), body, bulletText="-") for text in report["limitations"]]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#6b7280"))
        canvas.drawString(15 * mm, 8 * mm, "Customer Churn Intelligence | associations, not causes")
        canvas.drawRightString(195 * mm, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                            topMargin=14 * mm, bottomMargin=16 * mm, title=report["title"],
                            author="Customer Churn Intelligence")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()