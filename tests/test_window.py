"""The window, driven without a screen."""
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lungscan import app, engine

CASES = [str(ROOT / "samples" / f"case-{i}.png") for i in (5, 2)]          # healthy first, tumour second


def finish(w):
    end = time.time() + 180
    while w.busy or w._job:
        assert time.time() < end
        QApplication.processEvents()
        time.sleep(0.005)


@pytest.fixture(scope="module")
def window(tmp_path_factory):
    QApplication.instance() or QApplication([])
    bad = tmp_path_factory.mktemp("x") / "broken.png"
    bad.write_bytes(b"not an image")
    w = app.Window()
    w.show()
    w.open_many([*CASES, str(bad)])
    finish(w)
    return w


def test_worklist_puts_the_suspicious_xray_first(window):
    assert [Path(s.path).name for s in window.studies] == ["case-2.png", "case-5.png", "broken.png"]
    assert [s.state for s in window.studies] == ["done", "done", "failed"]
    assert window.studies[1].status()[0] == "No tumour found"


def test_changes_to_one_xray_are_kept_and_do_not_leak(window):
    tumour, healthy = window.studies[:2]
    window.select(tumour)
    before = window.severity.text()
    window._toggle(tumour.analysis.lesions[0], False)
    window.select(healthy)
    assert window.severity.text() == "No tumour found"
    window.select(tumour)
    assert not tumour.analysis.lesions[0].included
    window._toggle(tumour.analysis.lesions[0], True)
    assert window.severity.text() == before


def test_view_tools_never_change_the_measurement(window):
    window.select(window.studies[0])
    m, gray = engine.measure(window.analysis), window.analysis.xray.gray.copy()
    window.invert_btn.click()
    window.show_heat.click()
    window._adjust(80, 40)
    assert engine.measure(window.analysis) == m and (window.analysis.xray.gray == gray).all()
    window.reset_view()
    window.show_heat.click()
    assert (window.contrast, window.brightness, window.invert_btn.isChecked()) == (1.0, 0.0, False)


def test_ruler_uses_the_pixel_size(window):
    v = window.viewer
    v.mm_per_px = (0.5, 0.2)                      # row, column
    assert v.length_text(100, 0) == "20.0 mm" and v.length_text(0, 100) == "50.0 mm"
    v.mm_per_px = None
    assert v.length_text(30, 40) == "50 px"
    window.ruler_btn.click()
    c = v.viewport().rect().center()
    QTest.mousePress(v.viewport(), Qt.MouseButton.LeftButton, pos=c)
    QTest.mouseRelease(v.viewport(), Qt.MouseButton.LeftButton, pos=c + QPoint(60, 0))
    assert len(v._rulers) == 2
    window.reset_view()
    assert not v._rulers


def test_results_are_exported_as_a_table(window, tmp_path, monkeypatch):
    out = tmp_path / "r.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    window.export_list()
    rows = list(csv.reader(out.open(encoding="utf-8-sig")))
    assert len(rows) == 4 and rows[1][0] == "case-2.png" and rows[2][1] == "No tumour found"


def test_opening_again_starts_afresh_and_a_bad_file_only_gives_a_message(window, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    n = len(window.studies)
    window.open(CASES[1])
    window.refresh()                              # the old result is still on screen
    finish(window)
    assert len(window.studies) == n and window.current.path == CASES[1]
    p = tmp_path / "bad.png"
    p.write_bytes(b"no")
    window.open(str(p))
    finish(window)
    assert len(shown) == 1 and len(window.studies) == n and window.pages.currentIndex() == 1


def test_clear_list_while_analysing(window):
    window.open_many(CASES)
    window.clear_list()
    finish(window)
    assert not window.studies and window.pages.currentIndex() == 0


def test_report_with_three_regions_and_a_comment_is_one_page(tmp_path):
    import re
    from lungscan import engine, report
    a = engine.analyse(engine.load(str(ROOT / "samples" / "case-2.png")))
    assert sum(l.included for l in a.lesions) == 3
    out = tmp_path / "r.pdf"
    report.save(str(out), a, {"Patient ID": "A1", "Read by": "Reader", "Comment": "Compare with the earlier X-ray. " * 9})
    assert len(re.findall(rb"/Type /Page\b", out.read_bytes())) == 1
