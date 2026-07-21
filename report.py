"""
report.py
=========
Professional PDF report generator for the AI SOC Analyst Assistant, built
with ReportLab. Produces a company-style incident report including a
cover page, executive summary, threat score, charts (rendered via
matplotlib and embedded as images), MITRE ATT&CK mapping table,
recommendations, incident response plan, and conclusion.
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # noqa: E402 — headless rendering, must precede pyplot import
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import get_settings
from prompts import format_report_conclusion_prompt
from utils import get_logger

logger = get_logger(__name__)

PRIMARY_COLOR = colors.HexColor("#1e3a8a")
DANGER_COLOR = colors.HexColor("#b91c1c")
WARNING_COLOR = colors.HexColor("#b45309")
SUCCESS_COLOR = colors.HexColor("#15803d")
MUTED_COLOR = colors.HexColor("#6b7280")


def generate_pdf_report(
    analysis_result: dict,
    raw_df: Optional[pd.DataFrame],
    source_file_name: str,
    generated_at: Optional[datetime] = None,
) -> bytes:
    """
    Generate a complete, professional PDF incident report.

    Args:
        analysis_result: The full result dict produced by the LangGraph
            agent (see `agent.py`), containing threat_score, severity_counts,
            threat_types, mitre_mappings, suspicious_ips, suspicious_users,
            timeline_df, recommendations, executive_summary, threat_summary.
        raw_df: The original parsed log DataFrame.
        source_file_name: Name of the uploaded log file being reported on.
        generated_at: Timestamp of report generation (defaults to now).

    Returns:
        The generated PDF file as raw bytes.
    """
    generated_at = generated_at or datetime.now()
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        title="SOC Incident Report",
        author="AI SOC Analyst Assistant",
    )

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            fontSize=26,
            leading=32,
            textColor=PRIMARY_COLOR,
            spaceAfter=12,
            alignment=1,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSubtitle",
            fontSize=13,
            textColor=MUTED_COLOR,
            alignment=1,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            fontSize=16,
            textColor=PRIMARY_COLOR,
            spaceBefore=18,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyTextCustom",
            fontSize=10.5,
            leading=15,
            spaceAfter=8,
        )
    )

    story = []

    story.extend(_build_cover_page(styles, source_file_name, generated_at, analysis_result))
    story.append(PageBreak())

    story.extend(_build_executive_summary(styles, analysis_result))
    story.extend(_build_threat_score_section(styles, analysis_result))
    story.extend(_build_charts_section(styles, analysis_result))
    story.append(PageBreak())

    story.extend(_build_timeline_section(styles, analysis_result))
    story.extend(_build_mitre_section(styles, analysis_result))
    story.append(PageBreak())

    story.extend(_build_recommendations_section(styles, analysis_result))
    story.extend(_build_conclusion_section(styles, analysis_result))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    logger.info("Generated PDF report (%d bytes) for %s", len(pdf_bytes), source_file_name)
    return pdf_bytes


# --------------------------------------------------------------------------- #
# Section builders
# --------------------------------------------------------------------------- #

def _build_cover_page(styles, source_file_name: str, generated_at: datetime, result: dict) -> list:
    threat_score = result.get("threat_score", 0)
    elements = [
        Spacer(1, 4 * cm),
        Paragraph("🛡️ SOC INCIDENT REPORT", styles["ReportTitle"]),
        Paragraph("AI-Powered Security Log Analysis", styles["ReportSubtitle"]),
        Spacer(1, 2 * cm),
    ]

    meta_table = Table(
        [
            ["Source File:", source_file_name],
            ["Generated On:", generated_at.strftime("%Y-%m-%d %H:%M:%S")],
            ["Overall Threat Score:", f"{threat_score} / 100"],
            ["Classification:", _score_label(threat_score)],
            ["Generated By:", "AI SOC Analyst Assistant (Gemini 2.5 Flash + LangGraph)"],
        ],
        colWidths=[5 * cm, 9 * cm],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("TEXTCOLOR", (0, 0), (0, -1), MUTED_COLOR),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("LINEBELOW", (0, 0), (-1, -2), 0.5, colors.HexColor("#e5e7eb")),
            ]
        )
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 3 * cm))
    elements.append(
        Paragraph(
            "This report was generated automatically by an AI-driven Security "
            "Operations Center assistant. Findings should be validated by a "
            "qualified analyst before action is taken in production environments.",
            styles["ReportSubtitle"],
        )
    )
    return elements


def _score_label(score: int) -> str:
    settings = get_settings()
    if score >= settings.critical_score_threshold:
        return "CRITICAL"
    if score >= settings.high_score_threshold:
        return "HIGH"
    if score >= settings.medium_score_threshold:
        return "MEDIUM"
    return "LOW"


def _build_executive_summary(styles, result: dict) -> list:
    elements = [Paragraph("Executive Summary", styles["SectionHeading"])]
    summary_text = result.get("executive_summary") or "No executive summary available."
    elements.append(Paragraph(summary_text, styles["BodyTextCustom"]))

    threat_summary = result.get("threat_summary")
    if threat_summary:
        elements.append(Paragraph("Detailed Threat Summary", styles["SectionHeading"]))
        elements.append(Paragraph(threat_summary, styles["BodyTextCustom"]))
    return elements


def _build_threat_score_section(styles, result: dict) -> list:
    threat_score = result.get("threat_score", 0)
    severity_counts = result.get("severity_counts", {})

    elements = [Paragraph("Threat Score & Severity Breakdown", styles["SectionHeading"])]

    rows = [["Severity", "Count"]] + [[k, str(v)] for k, v in severity_counts.items()]
    if len(rows) == 1:
        rows.append(["No data", "0"])

    table = Table(rows, colWidths=[7 * cm, 7 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e5e7eb")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(table)
    elements.append(Spacer(1, 0.5 * cm))
    elements.append(
        Paragraph(
            f"<b>Overall Threat Score: {threat_score}/100 — {_score_label(threat_score)}</b>",
            styles["BodyTextCustom"],
        )
    )
    return elements


def _build_charts_section(styles, result: dict) -> list:
    elements = [Paragraph("Visual Analysis", styles["SectionHeading"])]

    severity_counts = result.get("severity_counts", {})
    threat_types = result.get("threat_types", {})

    images = []
    if severity_counts:
        images.append(_render_pie_chart(severity_counts))
    if threat_types:
        images.append(_render_bar_chart(threat_types))

    for img_buf in images:
        elements.append(Image(img_buf, width=14 * cm, height=8 * cm))
        elements.append(Spacer(1, 0.4 * cm))

    if not images:
        elements.append(Paragraph("No chartable data available.", styles["BodyTextCustom"]))
    return elements


def _render_pie_chart(severity_counts: dict) -> io.BytesIO:
    color_map = {"Critical": "#dc2626", "High": "#f97316", "Medium": "#eab308", "Low": "#22c55e"}
    labels = list(severity_counts.keys())
    sizes = list(severity_counts.values())
    plot_colors = [color_map.get(lbl, "#9ca3af") for lbl in labels]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.pie(sizes, labels=labels, autopct="%1.1f%%", colors=plot_colors, startangle=90)
    ax.set_title("Threat Severity Distribution")
    ax.axis("equal")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_bar_chart(threat_types: dict) -> io.BytesIO:
    labels = list(threat_types.keys())
    values = list(threat_types.values())

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color="#b91c1c")
    ax.set_title("Threat Types Detected")
    ax.set_ylabel("Count")
    plt.xticks(rotation=30, ha="right", fontsize=8)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _build_timeline_section(styles, result: dict) -> list:
    elements = [Paragraph("Attack Timeline", styles["SectionHeading"])]
    timeline_df = result.get("timeline_df")

    if timeline_df is None or timeline_df.empty:
        elements.append(Paragraph("No timeline data available.", styles["BodyTextCustom"]))
        return elements

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(timeline_df["timestamp"], timeline_df["event_count"], marker="o", color="#1e3a8a")
    ax.set_title("Events Over Time")
    ax.set_ylabel("Event Count")
    plt.xticks(rotation=30, ha="right", fontsize=7)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)

    elements.append(Image(buf, width=14 * cm, height=7 * cm))
    return elements


def _build_mitre_section(styles, result: dict) -> list:
    elements = [Paragraph("MITRE ATT&CK Mapping", styles["SectionHeading"])]
    mitre_mappings = result.get("mitre_mappings", [])

    if not mitre_mappings:
        elements.append(Paragraph("No MITRE ATT&CK techniques were mapped.", styles["BodyTextCustom"]))
        return elements

    rows = [["ID", "Technique", "Tactic"]]
    for m in mitre_mappings[:15]:
        rows.append([m.get("id", "N/A"), m.get("technique", "N/A"), m.get("tactic", "N/A")])

    table = Table(rows, colWidths=[2.5 * cm, 6 * cm, 5.5 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e5e7eb")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
            ]
        )
    )
    elements.append(table)
    return elements


def _build_recommendations_section(styles, result: dict) -> list:
    elements = [Paragraph("Incident Response Recommendations", styles["SectionHeading"])]
    recommendations = result.get("recommendations", [])

    if not recommendations:
        elements.append(Paragraph("No recommendations generated.", styles["BodyTextCustom"]))
        return elements

    for i, rec in enumerate(recommendations, start=1):
        elements.append(
            Paragraph(
                f"<b>{i}. {rec.get('action', 'Action')}</b> "
                f"— Priority: <font color='{_priority_hex(rec.get('priority', 'Medium'))}'>"
                f"{rec.get('priority', 'Medium')}</font>",
                styles["BodyTextCustom"],
            )
        )
        elements.append(
            Paragraph(
                f"<i>Reason:</i> {rec.get('reason', 'N/A')}<br/>"
                f"<i>Target:</i> {rec.get('target', 'N/A')}<br/>"
                f"<i>Steps:</i> {rec.get('steps', 'N/A')}",
                styles["BodyTextCustom"],
            )
        )
        elements.append(Spacer(1, 0.2 * cm))
    return elements


def _priority_hex(priority: str) -> str:
    return {
        "Critical": "#b91c1c",
        "High": "#b45309",
        "Medium": "#a16207",
        "Low": "#15803d",
    }.get(priority, "#374151")


def _build_conclusion_section(styles, result: dict) -> list:
    elements = [Paragraph("Conclusion", styles["SectionHeading"])]
    conclusion = result.get("conclusion")
    if not conclusion:
        threat_score = result.get("threat_score", 0)
        rec_count = len(result.get("recommendations", []))
        conclusion = (
            f"Based on the analysis, the environment received an overall threat "
            f"score of {threat_score}/100 ({_score_label(threat_score)}). "
            f"{rec_count} recommendation(s) have been issued above. Continuous "
            f"monitoring and timely remediation of the listed action items are "
            f"advised to reduce residual risk."
        )
    elements.append(Paragraph(conclusion, styles["BodyTextCustom"]))
    return elements
