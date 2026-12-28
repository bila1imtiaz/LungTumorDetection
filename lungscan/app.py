"""LungScan main window."""
from __future__ import annotations

import csv
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QIcon, QKeySequence, QPainterPath, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
                               QStackedWidget, QVBoxLayout, QWidget)

from . import detector, engine, report, theme
from .panels import ReportDialog, StageCard, Study, StudyRow, about_page
from .widgets import Gauge, Viewer, button, clear, label, outline_path, to_pixmap

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
SAMPLES = ROOT / "samples"
MAX_STUDIES = 40                  # each one keeps about 20 MB in memory


class _Signals(QObject):
    step = Signal(object, str)
    done = Signal(object, object, float)
    failed = Signal(object, str)


class _Job(QRunnable):
    def __init__(self, study: Study):
        super().__init__()
        self.study, self.signals = study, _Signals()

    def run(self):
        start = time.perf_counter()
        try:
            xray = engine.load(self.study.path)
            a = engine.analyse(xray, lambda s: self.signals.step.emit(self.study, s))
            self.signals.done.emit(self.study, a, time.perf_counter() - start)
        except engine.ImageError as exc:
            self.signals.failed.emit(self.study, str(exc))
        except Exception:
            traceback.print_exc()
            self.signals.failed.emit(self.study, "The analysis stopped unexpectedly. Try another image.")


class _WarmUp(QRunnable):
    """Loads the AI while the user is still choosing a file, so the first X-ray is not slower."""

    def run(self):
        try:
            detector.prepare()
        except Exception:
            traceback.print_exc()


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LungScan")
        self.setWindowIcon(QIcon(str(engine.ASSETS / "icon.png")))
        self.setMinimumSize(1260, 680)
        self.resize(1360, 800)
        self.analysis: engine.Analysis | None = None
        self.expert: list[np.ndarray] = []
        self.hints_shown = False
        self.contrast, self.brightness = 1.0, 0.0
        self.studies: list[Study] = []
        self.rows: dict[Study, StudyRow] = {}
        self.current: Study | None = None         # on screen
        self.wanted: Study | None = None          # shown as soon as it is ready
        self._job: _Job | None = None             # one analysis at a time; it already uses all cores
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.pool.start(_WarmUp())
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
        for key, slot in (("Escape", self.move_btn.click), ("F11", self._full_screen), ("I", self.invert_btn.click),
                          ("H", self.show_heat.click), ("T", self.show_tumour.click),
                          ("PgDown", lambda: self._neighbour(1)), ("PgUp", lambda: self._neighbour(-1))):
            QShortcut(key, self, slot)
        self.setAcceptDrops(True)

    # ---------------------------------------------------------------- layout
    def _header(self) -> QWidget:
        w = QFrame(objectName="header")
        h = QHBoxLayout(w)
        h.setContentsMargins(20, 10, 16, 10)
        h.setSpacing(10)
        logo = QLabel()
        pix = QPixmap(str(engine.ASSETS / "icon.png")).scaled(52, 52, Qt.AspectRatioMode.KeepAspectRatio,
                                                              Qt.TransformationMode.SmoothTransformation)
        pix.setDevicePixelRatio(2)
        logo.setPixmap(pix)
        h.addWidget(logo)
        h.addWidget(label("LungScan", "brand"))
        h.addSpacing(10)
        self.file_label = label("", "file")
        self.file_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        h.addWidget(self.file_label, 1)
        self.home_btn = button("Samples", self._home_or_back)
        self.export_btn = button("Save PDF report", self.export, tip="Ctrl+S")
        self.open_btn = button("Open X-rays", self.choose, "primary", tip="Ctrl+O. You can choose several files.")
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
        v.addWidget(label("Open chest X-rays to begin", "emptyTitle"), 0, centre)
        v.addSpacing(4)
        v.addWidget(label("LungScan finds the suspected tumour, outlines it, and grades its size against the lungs.", "muted"), 0, centre)
        v.addSpacing(16)
        v.addWidget(button("Open X-rays", self.choose, "primary"), 0, centre)
        v.addSpacing(6)
        v.addWidget(label("You can also drop files or a folder here: PNG, JPG, TIFF, BMP or DICOM.", "muted"), 0, centre)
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
        h.addWidget(self._worklist())
        left = QVBoxLayout()
        left.setSpacing(0)

        tabs = QHBoxLayout()
        tabs.setContentsMargins(18, 2, 14, 0)
        tabs.setSpacing(14)
        self.tab_group = QButtonGroup(self)
        for i, t in enumerate(("Result", "How it works", "About the AI")):
            b = button(t, name="tab")
            b.setCheckable(True)
            b.setChecked(i == 0)
            self.tab_group.addButton(b, i)
            tabs.addWidget(b)
        tabs.addStretch()
        self.tools = QWidget()
        t = QHBoxLayout(self.tools)
        t.setContentsMargins(0, 0, 0, 0)
        t.setSpacing(2)
        self.tool_group = QButtonGroup(self)
        made = []
        for name, tool, tip in (
                ("Move", "move", "Drag to move the X-ray, scroll to zoom. Esc returns to this tool."),
                ("Brightness", "light", "Drag left or right for contrast, up or down for brightness."),
                ("Ruler", "ruler", "Drag to measure a distance: in mm for DICOM files that state the pixel size, otherwise in pixels."),
                ("Mark a tumour", "mark", "Drag a circle over a suspicious spot, or click it. The app finds its border.")):
            b = button(name, name="tool", checkable=True, tip=tip)
            b.toggled.connect(lambda on, k=tool: on and self.viewer.set_tool(k))
            self.tool_group.addButton(b)
            t.addWidget(b)
            made.append(b)
        self.move_btn, self.light_btn, self.ruler_btn, self.mark_btn = made
        self.invert_btn = button("Invert", lambda _: self.show_image(False), "tool", True, "Show the negative (I)")
        t.addWidget(self.invert_btn)
        t.addWidget(button("Reset", self.reset_view, "tool", tip="Undo zoom, brightness, contrast, invert and rulers."))
        tabs.addWidget(self.tools)
        left.addLayout(tabs)

        self.views = QStackedWidget()
        self.tab_group.idClicked.connect(self._tab)
        result = QWidget()
        rv = QVBoxLayout(result)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)
        self.viewer = Viewer()
        self.viewer.marked.connect(self.add_manual)
        self.viewer.adjusted.connect(self._adjust)
        self.move_btn.setChecked(True)
        self.viewer.dropped.connect(self.open)
        rv.addWidget(self.viewer, 1)
        bar = QFrame(objectName="bar")
        b = QHBoxLayout(bar)
        b.setContentsMargins(20, 9, 16, 9)
        b.setSpacing(18)
        self.show_tumour = QCheckBox("Tumour")
        self.show_heat = QCheckBox("AI heatmap")
        self.show_heat.setToolTip("Colours show how tumour-like the AI finds each spot (H)")
        self.show_lung = QCheckBox("Lung outline")
        self.show_enhanced = QCheckBox("Enhance contrast")
        self.show_expert = QCheckBox("Radiologist's outline")
        for c, on in ((self.show_tumour, True), (self.show_lung, True), (self.show_heat, False), (self.show_enhanced, False), (self.show_expert, False)):
            c.setChecked(on)
            b.addWidget(c)
            c.toggled.connect(self.redraw)
        self.show_enhanced.toggled.connect(lambda: self.show_image(False))
        b.addStretch()
        rv.addWidget(bar)
        self.views.addWidget(result)
        self.stage_page = QWidget()
        self.stage_grid = QGridLayout(self.stage_page)
        self.stage_grid.setContentsMargins(20, 14, 20, 16)
        self.stage_grid.setSpacing(16)
        self.views.addWidget(self.stage_page)
        self.views.addWidget(about_page())
        left.addWidget(self.views, 1)
        h.addLayout(left, 1)
        h.addWidget(self._side())
        return w

    def _worklist(self) -> QWidget:
        self.list_panel = QFrame(objectName="list")
        self.list_panel.setFixedWidth(226)
        v = QVBoxLayout(self.list_panel)
        v.setContentsMargins(8, 14, 0, 10)
        v.setSpacing(4)
        self.list_title = label("", "h2")
        self.list_note = label("", "muted", True)
        for w in (self.list_title, self.list_note):
            w.setContentsMargins(8, 0, 8, 0)
            v.addWidget(w)
        v.addSpacing(6)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget(objectName="listBody")
        outer = QVBoxLayout(body)
        outer.setContentsMargins(0, 0, 8, 0)
        self.list_rows = QVBoxLayout()
        self.list_rows.setSpacing(3)
        outer.addLayout(self.list_rows)
        outer.addStretch()
        scroll.setWidget(body)
        v.addWidget(scroll, 1)
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 8, 0)
        h.addWidget(button("Export CSV", self.export_list, "remove", tip="Save the results of all X-rays as a table"))
        h.addStretch()
        h.addWidget(button("Clear list", self.clear_list, "remove"))
        v.addLayout(h)
        return self.list_panel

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
        v.addSpacing(4)
        self.score_line = label("", "muted")
        self.score_line.setToolTip("How suspicious the AI finds the whole X-ray, from 0 to 100. From 50 it is reported. "
                                   "This is not a probability of cancer.")
        v.addWidget(self.score_line)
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
        self.wanted = None                        # do not jump away when an analysis finishes
        self.pages.setCurrentIndex(0)
        self.file_label.setText("")
        self.export_btn.hide()
        self.home_btn.setText("Back to results")
        self.home_btn.setVisible(self.current is not None)

    def _home_or_back(self):
        if self.pages.currentIndex() == 0 and self.current:
            self.show_study(self.current)
        else:
            self.home()

    def _full_screen(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def choose(self):
        kinds = " ".join("*" + t for t in engine.IMAGE_TYPES)
        paths, _ = QFileDialog.getOpenFileNames(self, "Open chest X-rays", "", f"X-ray images ({kinds})")
        if paths:
            self.open_many(paths)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open_many([u.toLocalFile() for u in e.mimeData().urls()])

    def open_many(self, paths: list[str]):
        files = []
        for p in map(Path, paths):
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in engine.IMAGE_TYPES) if p.is_dir() else [p]
        if not files:
            QMessageBox.information(self, "Nothing to open", "This folder holds no X-ray images (PNG, JPG, BMP, TIFF or DICOM).")
            return
        new = {str(f) for f in files}
        room = MAX_STUDIES - sum(s.path not in new for s in self.studies)
        if len(files) > room:
            QMessageBox.information(self, "Too many X-rays", f"The list holds {MAX_STUDIES} X-rays. Only the first {max(room, 0)} of these "
                                                             f"{len(files)} are opened. Clear the list to make room.")
            files = files[:max(room, 0)]
        for i, f in enumerate(files):
            self.open(str(f), show=i == 0)

    def open(self, path: str, sample: dict | None = None, show: bool = True):
        """Add an X-ray to the list and analyse it. A file that is already there is analysed afresh."""
        old = next((s for s in self.studies if s.path == path), None)
        if old:
            self._drop(old)
        elif len(self.studies) >= MAX_STUDIES:
            QMessageBox.information(self, "List is full", f"The list holds {MAX_STUDIES} X-rays. Clear it to open more.")
            return
        study = Study(path, sample or {})
        self.studies.append(study)
        row = StudyRow(study)
        row.clicked.connect(lambda _=False, s=study: self.select(s))
        self.rows[study] = row
        if show:
            self.wanted = study
            self.file_label.setText("Loading")
        self._arrange()
        self._next()

    def _drop(self, study: Study):
        self.studies.remove(study)
        row = self.rows.pop(study)
        self.list_rows.removeWidget(row)
        row.hide()
        row.deleteLater()
        if self.wanted is study:
            self.wanted = None

    def clear_list(self):
        for s in list(self.studies):
            self._drop(s)
        self.current = self.analysis = None
        self.home()

    def select(self, study: Study):
        if study.state == "done":
            self.show_study(study)
        elif study.state == "failed":
            QMessageBox.warning(self, "X-ray not opened", study.error)
        else:
            self.wanted = study
        self._arrange()

    def _neighbour(self, step: int):
        done = [s for s in self.studies if s.state == "done"]
        if self.pages.currentIndex() == 1 and self.current in done:
            i = done.index(self.current) + step
            if 0 <= i < len(done):
                self.show_study(done[i])

    @property
    def busy(self) -> bool:
        return any(s.state in ("waiting", "running") for s in self.studies)

    def _next(self):
        """Start the next analysis: the X-ray the user is waiting for goes first."""
        waiting = [s for s in self.studies if s.state == "waiting"]
        if self._job or not waiting:
            return
        study = self.wanted if self.wanted in waiting else waiting[0]
        study.state = "running"
        self._job = _Job(study)
        self._job.signals.step.connect(self._step)
        self._job.signals.done.connect(self._done)
        self._job.signals.failed.connect(self._failed)
        self.pool.start(self._job)
        self._arrange()

    def _arrange(self):
        """Sort the list and bring its texts up to date."""
        self.studies.sort(key=Study.order)
        for i, s in enumerate(self.studies):
            row = self.rows[s]
            if self.list_rows.indexOf(row) != i:
                self.list_rows.removeWidget(row)
                self.list_rows.insertWidget(i, row)
            row.setChecked(s is (self.wanted or self.current))
            row.show_state()
        n, left = len(self.studies), sum(s.state in ("waiting", "running") for s in self.studies)
        found = sum(s.state == "done" and s.analysis.detection.suspicious for s in self.studies)
        self.list_title.setText(f"{n} X-rays")
        self.list_note.setText(f"Analysing, {left} to go" if left else f"{found} suspicious, highest score first")
        self.list_panel.setVisible(n > 1)

    def _step(self, study: Study, text: str):
        if study is self.wanted:
            self.file_label.setText(text + "\u2026")

    def _failed(self, study: Study, text: str):
        self._job = None
        if study in self.studies:
            study.state, study.error = "failed", text
            if study is self.wanted:
                self.wanted = None
                on_work = self.pages.currentIndex() == 1 and self.current
                self.file_label.setText(self.current.title if on_work else "")
                if sum(s.state != "failed" for s in self.studies) == 0 or not self.busy:
                    self._drop(study)
                    QMessageBox.warning(self, "X-ray not opened", text)
                else:                             # one bad file in a batch: carry on with the next
                    self.wanted = next(s for s in self.studies if s.state == "waiting")
        self._next()
        self._arrange()

    def _done(self, study: Study, a: engine.Analysis, seconds: float):
        self._job = None
        if study in self.studies:
            study.analysis, study.seconds, study.state = a, seconds, "done"
            if study is self.wanted:
                self.show_study(study)
        self._next()
        self._arrange()

    def show_study(self, study: Study):
        self.wanted = None
        self.current, self.analysis = study, study.analysis
        self.hints_shown = False
        self.expert = [np.array(p, np.float32) for p in study.sample.get("outlines", [])]
        self.file_label.setText(study.title)
        self.show_expert.setVisible(bool(self.expert))
        self.show_expert.setChecked(False)
        self.home_btn.setText("Samples")
        self.home_btn.setVisible(bool(self.samples))
        self.export_btn.show()
        self.pages.setCurrentIndex(1)
        self.tab_group.button(0).setChecked(True)
        self._tab(0)
        x = self.analysis.xray
        self.viewer.mm_per_px = x.mm_per_px
        size = f"{x.gray.shape[1]} \u00d7 {x.gray.shape[0]} px"
        self.viewer.notes = (f"{x.name}\n{size}" + (f", {x.mm_per_px[1]:g} mm per px" if x.mm_per_px else ""), "")
        self.reset_view()
        self.refresh()
        self._arrange()

    def _tab(self, i: int):
        self.views.setCurrentIndex(i)
        self.tools.setVisible(i == 0)
        if i == 1:
            self._show_stages(engine.stages(self.analysis))

    def _show_stages(self, stages):
        clear(self.stage_grid)
        for i, (t, d, img) in enumerate(stages):
            self.stage_grid.addWidget(StageCard(i + 1, t, d, img), i // 3, i % 3)
        for i in range(3):
            self.stage_grid.setColumnStretch(i, 1)
        for i in range(2):
            self.stage_grid.setRowStretch(i, 1)

    def add_manual(self, x: float, y: float, r: float):
        a = self.analysis
        lesion = engine.outline_at(a, x, y, r if r > max(a.lung.shape) * 0.006 else None)
        # The marked region replaces automatic findings unless the user ticks them again.
        if not any(l.source == "manual" for l in a.lesions):
            for l in a.lesions:
                l.included = False
        a.lesions.append(lesion)
        self.move_btn.setChecked(True)
        self.show_tumour.setChecked(True)
        self.refresh()

    def _toggle(self, lesion: engine.Lesion, on: bool):
        lesion.included = on
        self.refresh(rebuild=False)

    def _remove(self, lesion: engine.Lesion):
        self.analysis.lesions = [l for l in self.analysis.lesions if l is not lesion]
        self.refresh()

    def export(self):
        if not self.analysis or self.pages.currentIndex() != 1 :
            return
        ask = ReportDialog(self)
        if not ask.exec():
            return
        start = str(Path.home() / "Documents" / f"{Path(self.analysis.xray.name).stem} report.pdf")
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF report", start, "PDF (*.pdf)")
        if not path:
            return
        try:
            report.save(path, self.analysis, ask.details())
        except OSError:
            QMessageBox.warning(self, "Report not saved", "The file could not be written. Close it if it is open, or choose another folder.")
            return
        self.file_label.setText(f"Report saved to {path}")

    def export_list(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export results", str(Path.home() / "Documents" / "LungScan results.csv"), "CSV table (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                out = csv.writer(f)
                out.writerow(["File", "Result", "AI score (0-100)", "Measured regions", "Tumour area px", "Perimeter px",
                              "Lung area px", "Tumour to lung %", "Warnings"])
                for s in self.studies:
                    if s.state != "done":
                        out.writerow([Path(s.path).name, s.status()[0] + (f": {s.error}" if s.error else "")])
                        continue
                    m = engine.measure(s.analysis)
                    out.writerow([Path(s.path).name, s.status()[0], round(s.score * 100), sum(l.included for l in s.analysis.lesions),
                                  m.lesion_px, round(m.perimeter_px), m.lung_px, round(m.ratio, 2), " ".join(s.analysis.warnings)])
        except OSError:
            QMessageBox.warning(self, "Table not saved", "The file could not be written. Close it if it is open, or choose another folder.")
            return
        self.file_label.setText(f"Results saved to {path}")

    # --------------------------------------------------------------- display
    def show_image(self, refit: bool):
        if self.analysis:
            g = self.analysis.xray.gray
            if self.show_enhanced.isChecked():
                g = engine.enhanced(g)
            plain = self.contrast == 1 and self.brightness == 0
            self.viewer.notes = (self.viewer.notes[0], "" if plain else f"Contrast {self.contrast * 100:.0f} %, brightness {self.brightness:+.0f}")
            self.viewer.set_image(engine.adjusted(g, self.contrast, self.brightness, self.invert_btn.isChecked()), refit)

    def _adjust(self, dx: float, dy: float):
        self.contrast = float(np.clip(self.contrast * 1.006 ** dx, 0.3, 5))
        self.brightness = float(np.clip(self.brightness - dy * 0.6, -150, 150))
        self.show_image(False)

    def reset_view(self):
        self.contrast, self.brightness = 1.0, 0.0
        self.invert_btn.setChecked(False)
        self.move_btn.setChecked(True)
        self.viewer.clear_rulers()
        self.show_image(True)

    def redraw(self):
        a = self.analysis
        if not a:
            return
        self.viewer.clear_overlays()
        if self.show_heat.isChecked():
            self.viewer.add_heat(engine.heat_overlay(a))
        if self.show_lung.isChecked():
            contours, _ = cv2.findContours(a.lung, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            path = QPainterPath()
            for c in contours:
                path.addPath(outline_path(c[:, 0]))
            self.viewer.add_outline(path, theme.LUNG, 1.5)
        if self.show_tumour.isChecked():
            colour = theme.SEVERITY[engine.measure(a).severity]
            for i, l in enumerate(self._visible(), 1):
                top = l.points[l.points[:, 1].argmin()]
                self.viewer.add_tag(str(i), float(l.points[:, 0].max()), float(top[1]), colour if l.included else theme.IDLE)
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
        text, severity = engine.headline(a)
        self.severity.setText(text)
        self.severity.setStyleSheet(f"color: {theme.SEVERITY[severity]}; font-size: {34 if found else 24}px;")
        self.score_line.setText(f"AI score {a.detection.score * 100:.0f} of 100, analysed in {self.current.seconds:.1f} s")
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
        if self.current in self.rows:
            self.rows[self.current].show_state()

    def _list_regions(self):
        a = self.analysis
        clear(self.regions)
        shown = self._visible()
        self.regions_note.setText("Only ticked regions are measured." if shown else "None found.")
        for i, l in enumerate(shown, 1):
            row = QWidget()
            col = QVBoxLayout(row)
            col.setContentsMargins(0, 4, 0, 4)
            col.setSpacing(1)
            h = QHBoxLayout()
            box = QCheckBox(f"{i}. {l.location}")
            box.setChecked(l.included)
            box.toggled.connect(lambda on, l=l: self._toggle(l, on))
            h.addWidget(box, 1)
            if l.source == "auto":
                s = label(f"score {l.score * 100:.0f}", "muted")
                s.setToolTip("How tumour-like the AI finds this spot, from 0 to 100. This is not a probability of cancer.")
                h.addWidget(s)
            else:
                h.addWidget(button("Remove", lambda _=False, l=l: self._remove(l), "remove"))
            col.addLayout(h)
            px, mm = engine.longest(a, l)
            size = f"{mm:.0f} mm" if mm is not None else f"{px:.0f} px"
            h2 = QHBoxLayout()
            h2.setContentsMargins(24, 0, 0, 0)
            h2.addWidget(label(f"Longest {size}, {engine.measure(a, [l]).ratio:.2f}% of lung", "muted"), 1)
            h2.addWidget(button("Zoom", lambda _=False, l=l: self.viewer.look_at(l.points), "remove"))
            col.addLayout(h2)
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
        w.open_many(sys.argv[1:])
    sys.exit(app.exec())
