"""One-page PDF report."""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

import cv2
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import engine

INK, GREY, RULE = HexColor("#1B1D20"), HexColor("#5C6066"), HexColor("#D5D7DA")
PRINT = {"None": "#5C6066", "Initial": "#2E7D4F", "Moderate": "#A8650A", "Severe": "#B93826"}


def _picture(gray: np.ndarray, a: engine.Analysis | None, colour: str) -> Image:
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = gray.shape
    t = max(2, round(max(h, w) / 350))
    if a is not None:
        cs, _ = cv2.findContours(a.lung, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (214, 196, 94), t, cv2.LINE_AA)
        bgr = tuple(int(colour[i:i + 2], 16) for i in (5, 3, 1))
        for l in a.lesions:
            if l.included:
                cv2.polylines(img, [np.round(l.points).astype(np.int32)], True, bgr, t + 1, cv2.LINE_AA)
    k = 1000 / max(h, w)
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    data = io.BytesIO(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    side = 80 * mm
    s = side / max(h, w)
    return Image(data, w * s, h * s)


def rows(m: engine.Measurement) -> list[tuple[str, str]]:
    def area(px, cm2):
        return f"{px:,} px\u00b2" + (f"  ({cm2:.1f} cm\u00b2)" if cm2 is not None else "")

    return [
        ("Tumour area", area(m.lesion_px, m.lesion_cm2)),
        ("Tumour perimeter", f"{m.perimeter_px:,.0f} px" + (f"  ({m.perimeter_mm:.0f} mm)" if m.perimeter_mm is not None else "")),
        ("Total lung area", area(m.lung_px, m.lung_cm2)),
        ("Tumour to lung ratio", f"{m.ratio:.2f} %"),
    ]


def save(path: str, a: engine.Analysis) -> None:
    from .theme import SEVERITY
    m = engine.measure(a)
    base = ParagraphStyle("b", fontName="Helvetica", fontSize=10, leading=14, textColor=INK)
    small = ParagraphStyle("s", parent=base, fontSize=8.5, leading=12, textColor=GREY)
    h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=18, leading=24)
    h2 = ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=11.5, leading=18, spaceBefore=10)
    sev = ParagraphStyle("sev", parent=h1, textColor=HexColor(PRINT[m.severity]))
    grid = TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.5, RULE), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                       ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                       ("VALIGN", (0, 0), (-1, -1), "TOP")])
    found = [l for l in a.lesions if l.included]
    title = f"{m.severity} ({m.ratio:.2f} % of lung area)" if found else "Not graded: check the suspicious spot outside the lungs" if a.to_check \
        else "No tumour found" if not (a.detection and a.detection.suspicious) else "No region measured"
    pics = Table([[_picture(a.xray.gray, None, ""), _picture(a.xray.gray, a, SEVERITY[m.severity])],
                  [Paragraph("X-ray as opened", small), Paragraph("Lung outline and tumour outline", small)]],
                 colWidths=[84.5 * mm] * 2, hAlign="LEFT")
    pics.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story = [
        Paragraph("LungScan report", h1),
        Paragraph(f"{escape(a.xray.name)}, analysed {datetime.now():%d %B %Y, %H:%M}", small),
        Spacer(1, 8), Paragraph(title, sev), *[Paragraph(escape(w), base) for w in a.warnings], Spacer(1, 6), pics,
        Paragraph("Measurements", h2),
        Table([[Paragraph(k, base), Paragraph(v, base)] for k, v in rows(m)], colWidths=[60 * mm, 109 * mm], style=grid, hAlign="LEFT"),
    ]
    if found:
        story += [Paragraph("Marked regions", h2), Table(
            [[Paragraph(f"{i}. {l.location}", base),
              Paragraph(f"{engine.measure(a, [l]).ratio:.2f} % of lung area", base),
              Paragraph("Found automatically" if l.source == "auto" else ("Marked by the user" + (", not confirmed by the AI" if l.weak else "")), base)]
             for i, l in enumerate(found, 1)], colWidths=[60 * mm, 55 * mm, 54 * mm], style=grid, hAlign="LEFT")]
    story += [Paragraph("Severity scale", h2),
              Paragraph(f"Initial: below {engine.MODERATE_FROM:g} %. Moderate: {engine.MODERATE_FROM:g} % to {engine.SEVERE_FROM:g} %. "
                        f"Severe: {engine.SEVERE_FROM:g} % or more of the lung area.", base),
              Spacer(1, 10),
              Paragraph("Student project for digital image processing. This is not a medical device and its result is not a "
                        "diagnosis. Tuberculosis and other lung diseases can be flagged as a tumour, and tumours can be "
                        "missed. The severity scale describes size on the X-ray only; it is not a cancer stage.", small)]
    SimpleDocTemplate(path, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=14 * mm,
                      title="LungScan report", author="LungScan").build(story)
