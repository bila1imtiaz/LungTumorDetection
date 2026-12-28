"""LungScan main window."""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QIcon, QKeySequence, QPainterPath, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
                               QStackedWidget, QVBoxLayout, QWidget)

from . import engine, report, theme
from .widgets import Gauge, Viewer, outline_path, to_pixmap

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
SAMPLES = ROOT / "samples"


class _Signals(QObject):
    step = Signal(int, str)
    done = Signal(int, object, object)
    failed = Signal(int, str)


class _Job(QRunnable):
    def __init__(self, number: int, path: str):
        super().__init__()
        self.number, self.path, self.signals = number, path, _Signals()

    def run(self):
        try:
            xray = engine.load(self.path)
            a = engine.analyse(xray, lambda s: self.signals.step.emit(self.number, s))
            self.signals.done.emit(self.number, a, engine.stages(a))
        except engine.ImageError as exc:
            self.signals.failed.emit(self.number, str(exc))
        except Exception:
            traceback.print_exc()
            self.signals.failed.emit(self.number, "The analysis stopped unexpectedly. Try another image.")


def label(text: str = "", name: str = "", wrap: bool = False) -> QLabel:
    w = QLabel(text)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def button(text: str, slot=None, name: str = "", checkable: bool = False, tip: str = "") -> QPushButton:
    b = QPushButton(text)
    b.setObjectName(name)
    b.setCheckable(checkable)
    b.setToolTip(tip)
    if slot:
        (b.toggled if checkable else b.clicked).connect(slot)
    return b


def clear(layout):
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().hide()
            item.widget().deleteLater()


class StageCard(QWidget):
    """One picture of the 'How it works' page; the picture scales with the window."""

    def __init__(self, number: int, title: str, text: str, img: np.ndarray):
        super().__init__()
        self._pix = to_pixmap(img)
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


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LungScan")
        self.setWindowIcon(QIcon(str(engine.ASSETS / "icon.png")))
        self.setMinimumSize(1080, 660)
        self.resize(1360, 800)
        self.analysis: engine.Analysis | None = None
        self.expert: list[np.ndarray] = []
        self.job = 0
        self.pool = QThreadPool(self)
        self._live: set = set()
        try:
            self.samples = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.samples = []

        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self._header())
        self.pages = QStackedWidget()
        self.pages.addWidget(self._empty_page())
        self.pages.addWidget(self._work_page())
        v.addWidget(self.pages, 1)
        QShortcut(QKeySequence.StandardKey.Open, self, self.choose)
        QShortcut(QKeySequence.StandardKey.Save, self, self.export)
        QShortcut("Escape", self, lambda: self.mark_btn.setChecked(False))
        self.setAcceptDrops(True)

    # ---------------------------------------------------------------- layout
    def _header(self) -> QWidget:
        w = QFrame(objectName="header")
        h = QHBoxLayout(w)
        h.setContentsMargins(20, 10, 16, 10)
        h.setSpacing(10)
        h.addWidget(label("LungScan", "brand"))
        h.addSpacing(10)
        self.file_label = label("", "file")
        self.file_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        h.addWidget(self.file_label, 1)
        self.home_btn = button("Samples", self.home)
        self.export_btn = button("Save PDF report", self.export, tip="Ctrl+S")
        self.open_btn = button("Open X-ray", self.choose, "primary", tip="Ctrl+O")
        for b in (self.home_btn, self.export_btn, self.open_btn):
            h.addWidget(b)
        self.home_btn.hide()
        self.export_btn.hide()
        return w

    def _empty_page(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(48, 24, 48, 32)
        v.addStretch(2)
        centre = Qt.AlignmentFlag.AlignHCenter
        v.addWidget(label("Open a chest X-ray to begin", "emptyTitle"), 0, centre)
        v.addSpacing(4)
        v.addWidget(label("LungScan finds the suspected tumour, outlines it, and grades its size against the lungs.", "muted"), 0, centre)
        v.addSpacing(16)
        v.addWidget(button("Open X-ray", self.choose, "primary"), 0, centre)
        v.addSpacing(6)
        v.addWidget(label("You can also drop a PNG, JPG, TIFF, BMP or DICOM file here.", "muted"), 0, centre)
        v.addStretch(1)
        if self.samples:
            v.addWidget(label("Or try a sample", "h2"), 0, centre)
            v.addSpacing(8)
            row = QHBoxLayout()
            row.setSpacing(14)
            row.addStretch()
            for s in self.samples:
                row.addWidget(self._sample_card(s))
            row.addStretch()
            v.addLayout(row)
        v.addStretch(2)
        return w

    def _sample_card(self, s: dict) -> QPushButton:
        b = button("", lambda: self.open(str(SAMPLES / s["file"]), s), "sample")
        b.setAccessibleName(s["title"])
        b.setFixedSize(168, 208)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        v = QVBoxLayout(b)
        v.setContentsMargins(1, 1, 1, 8)
        pic = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        img = cv2.imdecode(np.fromfile(SAMPLES / s["file"], np.uint8), cv2.IMREAD_GRAYSCALE)
        pic.setPixmap(to_pixmap(cv2.resize(img, (166, 166), interpolation=cv2.INTER_AREA)))
        text = label(s["title"])
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for c in (pic, text):
            c.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            v.addWidget(c)
        return b

    def _work_page(self) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        left = QVBoxLayout()
        left.setSpacing(0)

        tabs = QHBoxLayout()
        tabs.setContentsMargins(20, 2, 20, 0)
        tabs.setSpacing(20)
        self.tab_group = QButtonGroup(self)
        for i, t in enumerate(("Result", "How it works")):
            b = button(t, name="tab")
            b.setCheckable(True)
            b.setChecked(i == 0)
            self.tab_group.addButton(b, i)
            tabs.addWidget(b)
        tabs.addStretch()
        left.addLayout(tabs)

        self.views = QStackedWidget()
        self.tab_group.idClicked.connect(self.views.setCurrentIndex)
        result = QWidget()
        rv = QVBoxLayout(result)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)
        self.viewer = Viewer()
        self.viewer.marked.connect(self.add_manual)
        self.viewer.dropped.connect(self.open)
        rv.addWidget(self.viewer, 1)
        bar = QFrame(objectName="bar")
        b = QHBoxLayout(bar)
        b.setContentsMargins(20, 9, 16, 9)
        b.setSpacing(18)
        self.show_tumour = QCheckBox("Tumour")
        self.show_lung = QCheckBox("Lung outline")
        self.show_enhanced = QCheckBox("Enhance contrast")
        self.show_expert = QCheckBox("Radiologist's outline")
        for c, on in ((self.show_tumour, True), (self.show_lung, True), (self.show_enhanced, False), (self.show_expert, False)):
            c.setChecked(on)
            b.addWidget(c)
            c.toggled.connect(self.redraw)
        self.show_enhanced.toggled.connect(lambda: self.show_image(False))
        b.addStretch()
        self.mark_btn = button("Mark a tumour", self._marking, checkable=True,
                               tip="Drag a circle over a suspicious spot, or click it. The app finds its border.")
        b.addWidget(self.mark_btn)
        b.addWidget(button("Fit", self.viewer.fit, tip="Show the whole X-ray. Scroll to zoom."))
        rv.addWidget(bar)
        self.views.addWidget(result)
        self.stage_page = QWidget()
        self.stage_grid = QGridLayout(self.stage_page)
        self.stage_grid.setContentsMargins(20, 14, 20, 16)
        self.stage_grid.setSpacing(16)
        self.views.addWidget(self.stage_page)
        left.addWidget(self.views, 1)
        h.addLayout(left, 1)
        h.addWidget(self._side())
        return w

    def _side(self) -> QWidget:
        side = QFrame(objectName="side")
        side.setFixedWidth(348)
        outer = QVBoxLayout(side)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget(objectName="sideBody")
        v = QVBoxLayout(body)
        v.setContentsMargins(22, 18, 22, 18)
        v.setSpacing(0)
        v.addWidget(label("Severity", "muted"))
        self.severity = label("", "severity")
        v.addWidget(self.severity)
        self.summary = label("", "", True)
        v.addWidget(self.summary)
        v.addSpacing(12)
        self.gauge = Gauge()
        v.addWidget(self.gauge)
        v.addSpacing(8)
        self.warning = label("", "warn", True)
        v.addWidget(self.warning)
        v.addSpacing(10)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)
        self.values = {}
        for i, key in enumerate(("Tumour area", "Perimeter", "Lung area", "Tumour to lung")):
            cell = QVBoxLayout()
            cell.setSpacing(0)
            big, sub = label("", "big"), label("", "muted")
            cell.addWidget(label(key, "muted"))
            cell.addWidget(big)
            cell.addWidget(sub)
            self.values[key] = (big, sub)
            grid.addLayout(cell, i // 2, i % 2)
        v.addLayout(grid)
        v.addSpacing(18)
        v.addWidget(label("Suspicious regions", "h2"))
        self.regions_note = label("", "muted", True)
        v.addWidget(self.regions_note)
        v.addSpacing(6)
        self.regions = QVBoxLayout()
        self.regions.setSpacing(2)
        v.addLayout(self.regions)
        v.addStretch()
        v.addSpacing(12)
        v.addWidget(label("Student project, not a medical device. The grade describes size on the X-ray, "
                          "not a cancer stage.", "muted", True))
        scroll.setWidget(body)
        outer.addWidget(scroll)
        return side

    # --------------------------------------------------------------- actions
    def home(self):
        self.job += 1                          # ignore any analysis still running
        self.pages.setCurrentIndex(0)
        self.file_label.setText("")
        self.home_btn.hide()
        self.export_btn.hide()

    def choose(self):
        kinds = " ".join("*" + t for t in engine.IMAGE_TYPES)
        path, _ = QFileDialog.getOpenFileName(self, "Open chest X-ray", "", f"X-ray images ({kinds})")
        if path:
            self.open(path)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open(e.mimeData().urls()[0].toLocalFile())

    def open(self, path: str, sample: dict | None = None):
        self.job += 1
        self._pending = sample
        self.file_label.setText("Loading")
        self.open_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.mark_btn.setEnabled(False)
        job = _Job(self.job, path)
        self._live.add(job)                    # keep the Python side alive until it reports back
        job.signals.step.connect(self._step)
        job.signals.done.connect(self._done)
        job.signals.failed.connect(self._failed)
        for s in (job.signals.done, job.signals.failed):
            s.connect(lambda *_, j=job: self._live.discard(j))
        self.pool.start(job)

    def _step(self, number: int, text: str):
        if number == self.job:
            self.file_label.setText(text + "\u2026")

    def _ready(self):
        self.open_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        self.mark_btn.setEnabled(True)

    def _failed(self, number: int, text: str):
        self._ready()
        if number != self.job:
            return
        showing = self.pages.currentIndex() == 1 and self.analysis
        self.file_label.setText(self.analysis.xray.name if showing else "")
        QMessageBox.warning(self, "X-ray not opened", text)

    def _done(self, number: int, a: engine.Analysis, stages: list):
        self._ready()
        if number != self.job:
            return
        self.analysis = a
        self.hints_shown = False
        sample = self._pending or {}
        self.expert = [np.array(p, np.float32) for p in sample.get("outlines", [])]
        self.file_label.setText(sample.get("title") or a.xray.name)
        self.show_expert.setVisible(bool(self.expert))
        self.show_expert.setChecked(False)
        self.mark_btn.setChecked(False)
        self.home_btn.setVisible(bool(self.samples))
        self.export_btn.show()
        self.pages.setCurrentIndex(1)
        self.tab_group.button(0).setChecked(True)
        self.views.setCurrentIndex(0)
        self._show_stages(stages)
        self.show_image(True)
        self.refresh()

    def _show_stages(self, stages):
        clear(self.stage_grid)
        for i, (t, d, img) in enumerate(stages):
            self.stage_grid.addWidget(StageCard(i + 1, t, d, img), i // 3, i % 3)
        for i in range(3):
            self.stage_grid.setColumnStretch(i, 1)
        for i in range(2):
            self.stage_grid.setRowStretch(i, 1)

    def _marking(self, on: bool):
        self.mark_btn.setText("Drag over the tumour" if on else "Mark a tumour")
        self.viewer.set_marking(on)

    def add_manual(self, x: float, y: float, r: float):
        a = self.analysis
        lesion = engine.outline_at(a, x, y, r if r > max(a.lung.shape) * 0.006 else None)
        # The marked region replaces automatic findings unless the user ticks them again.
        if not any(l.source == "manual" for l in a.lesions):
            for l in a.lesions:
                l.included = False
        a.lesions.append(lesion)
        self.mark_btn.setChecked(False)
        self.show_tumour.setChecked(True)
        self.refresh()

    def _toggle(self, lesion: engine.Lesion, on: bool):
        lesion.included = on
        self.refresh(rebuild=False)

    def _remove(self, lesion: engine.Lesion):
        self.analysis.lesions = [l for l in self.analysis.lesions if l is not lesion]
        self.refresh()

    def export(self):
        if not self.analysis or self.pages.currentIndex() != 1 or not self.export_btn.isEnabled():
            return
        start = str(Path.home() / "Documents" / f"{Path(self.analysis.xray.name).stem} report.pdf")
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF report", start, "PDF (*.pdf)")
        if not path:
            return
        try:
            report.save(path, self.analysis)
        except OSError:
            QMessageBox.warning(self, "Report not saved", "The file could not be written. Close it if it is open, or choose another folder.")
            return
        self.file_label.setText(f"Report saved to {path}")

    # --------------------------------------------------------------- display
    def show_image(self, refit: bool):
        if self.analysis:
            g = self.analysis.xray.gray
            self.viewer.set_image(engine.enhanced(g) if self.show_enhanced.isChecked() else g, refit)

    def redraw(self):
        a = self.analysis
        if not a:
            return
        self.viewer.clear_overlays()
        if self.show_lung.isChecked():
            contours, _ = cv2.findContours(a.lung, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            path = QPainterPath()
            for c in contours:
                path.addPath(outline_path(c[:, 0]))
            self.viewer.add_outline(path, theme.LUNG, 1.5)
        if self.show_tumour.isChecked():
            colour = theme.SEVERITY[engine.measure(a).severity]
            for l in self._visible():
                if l.included:
                    self.viewer.add_outline(outline_path(l.points), colour, 2.5, fill=True)
                else:
                    self.viewer.add_outline(outline_path(l.points), theme.IDLE, 1.6, dashed=True)
        if self.show_expert.isChecked():
            for p in self.expert:
                self.viewer.add_outline(outline_path(p), theme.EXPERT, 2, dashed=True)

    def _visible(self) -> list[engine.Lesion]:
        return [l for l in self.analysis.lesions if l.included or not l.hint or self.hints_shown]

    def _show_hints(self):
        self.hints_shown = not self.hints_shown
        self.refresh()

    def refresh(self, rebuild: bool = True):
        a = self.analysis
        m = engine.measure(a)
        found = [l for l in a.lesions if l.included]
        clear = bool(a.detection and not a.detection.suspicious)
        check = a.to_check
        self.severity.setText(m.severity if found else "No tumour found" if clear
                              else f"Check {len(check)} region{'s' * (len(check) > 1)}" if check else "No tumour marked")
        self.severity.setStyleSheet(f"color: {theme.SEVERITY[m.severity]}; font-size: {34 if found else 24}px;")
        if found:
            where = found[0].location if len(found) == 1 else f"{len(found)} regions"
            other = " Tuberculosis and other diseases can look the same." if any(l.source == "auto" for l in found) else ""
            self.summary.setText(f"{where}. Covers {m.ratio:.2f}% of the lung area.{other}")
        elif check:
            self.summary.setText("The AI marked a spot outside the lung outline. It may be the heart, or a tumour behind it. "
                                 "Tick it below to measure it.")
        elif not clear:
            self.summary.setText("Tick a region below to measure it, or mark one yourself.")
        else:
            self.summary.setText("The AI found no suspicious region. Small or hidden tumours can still be missed.")
        notes = list(a.warnings)
        if any(l.weak for l in found):
            notes.append("The AI sees nothing tumour-like at the spot you marked. This result relies on your marking.")
        if any(l.outside for l in found):
            notes.append("A ticked region lies outside the lung outline. It may be the heart.")
        self.warning.setText("\n".join(notes))
        self.warning.setVisible(bool(notes))
        self.gauge.set_ratio(m.ratio)

        def put(key, main, sub):
            self.values[key][0].setText(main)
            self.values[key][1].setText(sub)
        dash = "\u2013"
        if m.lesion_cm2 is not None:
            put("Tumour area", f"{m.lesion_cm2:.1f} cm\u00b2" if found else dash, f"{m.lesion_px:,} px\u00b2" if found else "")
            put("Perimeter", f"{m.perimeter_mm:.0f} mm" if found else dash, f"{m.perimeter_px:,.0f} px" if found else "")
            put("Lung area", f"{m.lung_cm2:.0f} cm\u00b2", f"{m.lung_px:,} px\u00b2")
        else:
            put("Tumour area", f"{m.lesion_px:,}" if found else dash, "square pixels" if found else "")
            put("Perimeter", f"{m.perimeter_px:,.0f}" if found else dash, "pixels" if found else "")
            put("Lung area", f"{m.lung_px:,}", "square pixels")
        put("Tumour to lung", f"{m.ratio:.2f}%" if found else dash, "")
        if rebuild:
            self._list_regions()
        self.redraw()

    def _list_regions(self):
        a = self.analysis
        clear(self.regions)
        shown = self._visible()
        self.regions_note.setText("Only ticked regions are measured." if shown else "None found.")
        for l in shown:
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 3, 0, 3)
            box = QCheckBox(l.location)
            box.setChecked(l.included)
            box.toggled.connect(lambda on, l=l: self._toggle(l, on))
            h.addWidget(box, 1)
            if l.source == "auto":
                s = label(f"score {l.score * 100:.0f}", "muted")
                s.setToolTip("How tumour-like the AI finds this spot, from 0 to 100. This is not a probability of cancer.")
                h.addWidget(s)
            else:
                h.addWidget(button("Remove", lambda _=False, l=l: self._remove(l), "remove"))
            self.regions.addWidget(row)
        hints = sum(l.hint for l in a.lesions)
        if hints:
            text = "Hide weak hints" if self.hints_shown else f"Show {hints} weak hint{'s' * (hints > 1)}"
            more = button(text, self._show_hints, "remove",
                          tip="Spots the AI looked at but found too weak to report. Most of them are not tumours.")
            self.regions.addWidget(more, 0, Qt.AlignmentFlag.AlignLeft)


def main():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LungScan")
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(theme.QSS)
    w = Window()
    w.show()
    if len(sys.argv) > 1:
        w.open(sys.argv[1])
    sys.exit(app.exec())
