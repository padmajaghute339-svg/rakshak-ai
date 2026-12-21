"""ReportLab PDF safety audit report generator with DB metadata tracking."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy.orm import Session

from backend.db_models import AppLog, ReportMetadata
from backend.services.analytics_service import analytics_service
from backend.services.model_service import model_info_service
from ml.config import REPORTS_DIR


def _safe_filename(title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", title.strip()).strip("_")[:48] or "rakshak_report"
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{slug}_{ts}.pdf"


def generate_safety_report_pdf(
    db: Session,
    title: str,
    region: str | None = None,
    user_id: int | None = None,
) -> ReportMetadata:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    generated_dir = REPORTS_DIR / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)

    filename = _safe_filename(title)
    out_path = generated_dir / filename

    analytics = analytics_service.get_analytics(region=region)
    kpis = analytics.get("kpis", {})
    perf = model_info_service.get_model_performance()
    fi = model_info_service.get_feature_importance()
    ds = model_info_service.get_dataset_info()

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("RakshakTitle", parent=styles["Title"], textColor=colors.HexColor("#0f172a"), fontSize=18)
    h2_style = ParagraphStyle("RakshakH2", parent=styles["Heading2"], textColor=colors.HexColor("#1e293b"), spaceBefore=12, spaceAfter=6)
    body_style = ParagraphStyle("RakshakBody", parent=styles["Normal"], fontSize=9.5, leading=13)

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm)
    story: list[Any] = []

    story.append(Paragraph(title, title_style))
    scope_txt = region if region and region != "All" else "All UK Regions"
    story.append(Paragraph(
        f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} &nbsp;|&nbsp; "
        f"<b>Scope:</b> {scope_txt} &nbsp;|&nbsp; "
        f"<b>Source:</b> {ds.get('dataset_name', 'UK DfT STATS19 2023')}",
        body_style,
    ))
    story.append(Spacer(1, 0.35 * cm))

    # KPI Summary Table
    story.append(Paragraph("1. Real Dataset KPI Summary", h2_style))
    kpi_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["Total Collisions", f"{kpis.get('total_accidents', 0):,}", "Total Casualties", f"{kpis.get('total_casualties', 0):,}"],
        ["Slight Collisions", f"{kpis.get('slight_count', 0):,}", "Serious Collisions", f"{kpis.get('serious_count', 0):,}"],
        ["Fatal Collisions", f"{kpis.get('fatal_count', 0):,}", "Severe Rate (S+F)", f"{kpis.get('severe_rate_pct', 0):.2f}%"],
        ["Avg Speed Limit", f"{kpis.get('avg_speed_limit_mph', 0)} mph", "Night Share", f"{kpis.get('night_share_pct', 0):.2f}%"],
    ]
    t = Table(kpi_rows, colWidths=[4.2 * cm, 3.8 * cm, 4.2 * cm, 3.8 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    story.append(t)

    # Model Benchmark Table
    story.append(Paragraph("2. Machine Learning & Deep Learning Benchmark", h2_style))
    model_rows = [["Model", "Family", "Macro F1", "Weighted F1", "Severe AUC", "Severe Recall"]]
    for m in perf.get("models", [])[:10]:
        model_rows.append([
            str(m.get("model_name", "")),
            str(m.get("model_family", "")),
            f"{m.get('macro_f1', 0):.4f}",
            f"{m.get('weighted_f1', 0):.4f}",
            f"{m.get('severe_or_fatal_roc_auc', 0):.4f}",
            f"{m.get('severe_recall', 0):.4f}",
        ])
    mt = Table(model_rows, colWidths=[4.4 * cm, 3.2 * cm, 2.0 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    story.append(mt)

    if perf.get("deep_learning_comparison"):
        story.append(Spacer(1, 0.2 * cm))
        story.append(Paragraph(f"<b>Deep Learning Note:</b> {perf['deep_learning_comparison'].get('summary', '')}", body_style))

    # Top SHAP Feature Drivers
    story.append(Paragraph("3. Top Global SHAP Feature Drivers", h2_style))
    fi_rows = [["Rank", "Feature Group", "Mean |SHAP| Impact"]]
    for idx, f in enumerate(fi.get("grouped_features", [])[:10], start=1):
        fi_rows.append([str(idx), str(f.get("label", "")), f"{f.get('importance', 0):.5f}"])
    ft = Table(fi_rows, colWidths=[1.6 * cm, 9.4 * cm, 4.0 * cm])
    ft.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0fdfa")]),
    ]))
    story.append(ft)

    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph(
        f"<b>Methodology & Causation Disclaimer:</b> {fi.get('causation_disclaimer', 'Model attributions reflect statistical correlations, not causation.')}",
        body_style,
    ))

    doc.build(story)
    file_size = out_path.stat().st_size

    rec = ReportMetadata(
        title=title,
        report_type="safety_audit_pdf",
        file_name=filename,
        file_size_bytes=file_size,
        filter_region=region if region and region != "All" else "All Regions",
        generated_by=user_id,
    )
    db.add(rec)
    db.add(AppLog(level="INFO", event="report_generated", detail=f"{filename} ({file_size} bytes)"))
    db.commit()
    db.refresh(rec)
    return rec


def get_report_path(file_name: str) -> Path:
    return (REPORTS_DIR / "generated" / Path(file_name).name).resolve()
