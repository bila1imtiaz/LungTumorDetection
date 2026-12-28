"""Larger parts of the window: worklist, 'About the AI' page, report dialog, step pictures."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
                               QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from . import engine, theme
from .widgets import label, button, to_pixmap


@dataclass(eq=False)
class Study:
    """One X-ray of the worklist."""
    path: str
    sample: dict = field(default_factory=dict)
    state: str = "waiting"                        # waiting, running, done, failed
    analysis: engine.Analysis | None = None
    error: str = ""
    seconds: float = 0.0

    @property
    def title(self) -> str:
        return self.sample.get("title") or Path(self.path).name

    @property
    def score(self) -> float:
        return self.analysis.detection.score if self.analysis and self.analysis.detection else 0.0

    def order(self) -> tuple:
        """Suspicious first, highest score on top; then unfinished, clear and unreadable files."""
        if self.state == "done":
            return (0 if self.analysis.detection.suspicious else 2, -self.score)
        return (3 if self.state == "failed" else 1, 0)

    def status(self) -> tuple[str, str]:
        if self.state != "done":
            return {"waiting": "Waiting", "running": "Analysing\u2026", "failed": "Could not be read"}[self.state], theme.MUTED
        text, severity = engine.headline(self.analysis)
        if text.startswith("Check"):
            return text, theme.TEXT
        return text, theme.SEVERITY[severity]


class StudyRow(QPushButton):
    def __init__(self, study: Study):
        super().__init__()
        self.study = study
        self.setObjectName("study")
        self.setCheckable(True)
        self.setFixedHeight(60)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        h = QHBoxLayout(self)
        h.setContentsMargins(7, 6, 7, 6)
        h.setSpacing(9)
        self.pic = QLabel()
        self.pic.setFixedSize(46, 46)
        self.pic.setStyleSheet(f"background: {theme.VIEW};")
        self.name, self.text = label(), label()
        self.score = label("", "muted")
        for w in (self.name, self.text):
            w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        v = QVBoxLayout()
        v.setSpacing(1)
        v.addWidget(self.name)
        v.addWidget(self.text)
        h.addWidget(self.pic)
        h.addLayout(v, 1)
        h.addWidget(self.score)
        for w in (self.pic, self.name, self.text, self.score):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._drawn = False
        self.show_state()

    def show_state(self):
        s = self.study
        text, colour = s.status()
        self.name.setText(self.name.fontMetrics().elidedText(s.title, Qt.TextElideMode.ElideMiddle, 118))
        self.text.setText(text)
        self.text.setStyleSheet(f"color: {colour};")
        self.score.setText(f"{s.score * 100:.0f}" if s.state == "done" else "")
        self.setAccessibleName(f"{s.title}, {text}")
        tip = s.error or (f"{s.title}\nAI score {s.score * 100:.0f} of 100. From 50 the X-ray is reported as suspicious."
                          if s.state == "done" else s.title)
        self.setToolTip(tip)
        if s.analysis and not self._drawn:
            g = s.analysis.xray.gray
            k = 92 / max(g.shape)
            p = to_pixmap(cv2.resize(g, (max(round(g.shape[1] * k), 1), max(round(g.shape[0] * k), 1)), interpolation=cv2.INTER_AREA))
            p.setDevicePixelRatio(2)
            self.pic.setPixmap(p)
            self.pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._drawn = True


class StageCard(QWidget):
    """One picture of the 'How it works' page; the picture scales with the window."""

    def __init__(self, number: int, title: str, text: str, img: np.ndarray):
        super().__init__()
        self._pix: QPixmap = to_pixmap(img)
        self._pic = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self._pic.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._pic.setStyleSheet(f"background: {theme.VIEW};")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(3)
        v.addWidget(self._pic, 1)
        v.addSpacing(4)
        v.addWidget(label(f"{number}. {title}", "h2"))
        note = label(text, "muted", True)
        note.setAlignment(Qt.AlignmentFlag.AlignTop)
        note.setFixedHeight(2 * note.fontMetrics().lineSpacing() + 6)      # keeps all pictures level
        v.addWidget(note)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.layout().activate()
        ratio = self.devicePixelRatioF()
        p = self._pix.scaled(self._pic.size() * ratio, Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
        p.setDevicePixelRatio(ratio)
        self._pic.setPixmap(p)


# Measured on X-rays that were not used for training; see README.md.
RESULTS = [
    ("Test X-rays", "Tumours flagged", "Wrongly flagged"),
    ("JSRT, Japan (149 with a tumour, 93 without)", "70 %", "9 %"),
    ("PadChest and Open-I, Spain and USA (92 with, 79 without)", "83 %", "10 %"),
    ("ChestX-Det, USA (101 with, 64 without)", "73 %", "16 %"),
    ("ChestX-Det, other diseases (150 without a tumour)", "", "33 %"),
]


def about_page() -> QScrollArea:
    body = QWidget(objectName="root")
    v = QVBoxLayout(body)
    v.setContentsMargins(28, 22, 28, 24)
    v.setSpacing(6)

    def text(t, name=""):
        w = label(t, name, True)
        w.setMaximumWidth(720)
        v.addWidget(w)
    text("What it does", "h2")
    text("The AI looks for lung tumours on frontal chest X-rays of adults. Image processing then outlines each finding, "
         "measures it and compares its area with the area of the lungs.")
    v.addSpacing(14)
    text("How well it does it", "h2")
    text("Measured on X-rays the AI had never seen, with positions marked by radiologists.", "muted")
    table = QWidget()
    table.setMaximumWidth(720)
    g = QGridLayout(table)
    g.setContentsMargins(0, 4, 0, 0)
    g.setSpacing(0)
    g.setColumnStretch(0, 1)
    for i, row in enumerate(RESULTS):
        for j, cell in enumerate(row):
            c = label(cell, "cell" if i else "cellHead")
            if j:
                c.setMinimumWidth(118)
                c.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            g.addWidget(c, i, j)
    v.addWidget(table)
    v.addSpacing(14)
    text("What to keep in mind", "h2")
    text("A clear result does not rule out a tumour: about 1 in 4 X-rays with a tumour is missed.")
    text("Tuberculosis, infections and other diseases can be flagged as a tumour.")
    text("The automatic grade agrees with the radiologists in 46 % of cases. When a person circles the tumour, it agrees in 96 %.")
    text("The grade describes size on the X-ray. It is not a cancer stage.")
    v.addSpacing(14)
    text("What it is built on", "h2")
    text("RAD-DINO by Microsoft reads the X-ray. A small network trained for this project on 2,717 X-rays finds the tumour. "
         "35 reference X-rays with known lungs guide the lung outline.")
    v.addSpacing(14)
    text("Student project, not a medical device. Do not use it for diagnosis.", "muted")
    v.addStretch()
    scroll = QScrollArea(widgetResizable=True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(body)
    return scroll


class ReportDialog(QDialog):
    """Optional details printed on the PDF report."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Save PDF report")
        self.setMinimumWidth(420)
        v = QVBoxLayout(self)
        v.setContentsMargins(22, 18, 22, 18)
        v.setSpacing(6)
        self.patient, self.reader, self.comment = QLineEdit(), QLineEdit(), QPlainTextEdit()
        self.comment.setFixedHeight(84)
        self.comment.setTabChangesFocus(True)
        for name, field_ in (("Patient ID", self.patient), ("Read by", self.reader), ("Comment", self.comment)):
            cap = label(name)
            cap.setBuddy(field_)
            v.addWidget(cap)
            v.addWidget(field_)
            v.addSpacing(6)
        v.addWidget(label("All fields are optional and only appear on the report.", "muted"))
        v.addSpacing(8)
        h = QHBoxLayout()
        h.addStretch()
        h.addWidget(button("Cancel", self.reject))
        ok = button("Save report", self.accept, "primary")
        ok.setDefault(True)
        h.addWidget(ok)
        v.addLayout(h)

    def details(self) -> dict:
        return {"Patient ID": self.patient.text().strip(), "Read by": self.reader.text().strip(),
                "Comment": self.comment.toPlainText().strip()}
