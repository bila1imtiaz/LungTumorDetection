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
        for i, l in enumerate((l for l in a.lesions if l.included), 1):
            cv2.polylines(img, [np.round(l.points).astype(np.int32)], True, bgr, t + 1, cv2.LINE_AA)
            at = (int(l.points[:, 0].max()) + 2 * t, int(l.points[:, 1].min()) + 6 * t)
            cv2.putText(img, str(i), at, cv2.FONT_HERSHEY_SIMPLEX, t * 0.33, bgr, t, cv2.LINE_AA)
    k = 1000 / max(h, w)
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    data = io.BytesIO(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    side = 66 * mm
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


def save(path: str, a: engine.Analysis, details: dict[str, str] | None = None) -> None:
    from .theme import SEVERITY
    m = engine.measure(a)
    base = ParagraphStyle("b", fontName="Helvetica", fontSize=10, leading=14, textColor=INK)
    small = ParagraphStyle("s", parent=base, fontSize=8.5, leading=12, textColor=GREY)
    h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=18, leading=24)
    h2 = ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=11.5, leading=18, spaceBefore=10)
    sev = ParagraphStyle("sev", parent=h1, textColor=HexColor(PRINT[m.severity]))
    grid = TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.5, RULE), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                       ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                       ("VALIGN", (0, 0), (-1, -1), "TOP")])
    found = [l for l in a.lesions if l.included]
    title = f"{m.severity} ({m.ratio:.2f} % of lung area)" if found else "Not graded: check the suspicious spot outside the lungs" if a.to_check \
        else "No tumour found" if not (a.detection and a.detection.suspicious) else "No region measured"
    pics = Table([[_picture(a.xray.gray, None, ""), _picture(a.xray.gray, a, SEVERITY[m.severity])],
                  [Paragraph("X-ray as opened", small), Paragraph("Lung outline and tumour outline", small)]],
                 colWidths=[84.5 * mm] * 2, hAlign="LEFT")
    pics.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    x = a.xray
    exam = {k: v for k, v in (details or {}).items() if v and k != "Comment"}
    exam["File"] = x.name
    exam["Image"] = f"{x.gray.shape[1]} x {x.gray.shape[0]} px" + (f", {x.mm_per_px[1]:g} mm per px" if x.mm_per_px else ", physical size not stated in the file")
    if a.detection:
        exam["AI score"] = f"{a.detection.score * 100:.0f} of 100 (reported from 50; not a probability of cancer)"

    def table(rows_, widths, head=False):
        t = Table([[Paragraph(escape(c), small if head and not i else base) for c in r] for i, r in enumerate(rows_)],
                  colWidths=[w * mm for w in widths], style=grid, hAlign="LEFT")
        return t
    scale = (f"Scale by share of lung area. Initial: below {engine.MODERATE_FROM:g} %. Moderate: {engine.MODERATE_FROM:g} % to "
             f"{engine.SEVERE_FROM:g} %. Severe: {engine.SEVERE_FROM:g} % or more.")
    comment = (details or {}).get("Comment", "")
    story = [
        Paragraph("LungScan report", h1),
        Paragraph(f"Chest X-ray, analysed {datetime.now():%d %B %Y, %H:%M}", small),
        Spacer(1, 4), table(list(exam.items()), (34, 135)), Spacer(1, 8), Paragraph(title, sev), Paragraph(scale, small), *[Paragraph(escape(w), base) for w in a.warnings], Spacer(1, 6), pics,
        Paragraph("Measurements", h2),
        Table([[Paragraph(k, base), Paragraph(v, base)] for k, v in rows(m)], colWidths=[60 * mm, 109 * mm], style=grid, hAlign="LEFT"),
    ]
    if found:
        lines = [("Region", "Longest side", "Of lung area", "Found by")]
        for i, l in enumerate(found, 1):
            px, length = engine.longest(a, l)
            lines.append((f"{i}. {l.location}", f"{length:.0f} mm" if length is not None else f"{px:.0f} px",
                          f"{engine.measure(a, [l]).ratio:.2f} %",
                          f"AI, score {l.score * 100:.0f}" if l.source == "auto" else "User" + (", not confirmed by the AI" if l.weak else "")))
        story += [Paragraph("Marked regions", h2), table(lines, (62, 32, 32, 43), True)]
    if comment:
        story += [Paragraph("Comment", h2), Paragraph(escape(comment).replace("\n", "<br/>"), base)]

    def footer(canvas, _):
        p = Paragraph("Student project for digital image processing. This is not a medical device and its result is not a "
                      "diagnosis. Tuberculosis and other lung diseases can be flagged as a tumour, and tumours can be "
                      "missed. The severity scale describes size on the X-ray only; it is not a cancer stage.", small)
        p.wrap(174 * mm, 30 * mm)
        p.drawOn(canvas, 18 * mm, 10 * mm)
    SimpleDocTemplate(path, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=14 * mm, bottomMargin=27 * mm,
                      title="LungScan report", author="LungScan").build(story, onFirstPage=footer, onLaterPages=footer)
