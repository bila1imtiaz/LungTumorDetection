import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lungscan import engine, report

SAMPLE = sorted((ROOT / "samples").glob("*.png"))[0]


@pytest.fixture(scope="module")
def analysis():
    return engine.analyse(engine.load(SAMPLE))


def disc(cx, cy, r, n=360):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1).astype(np.float32)


def test_circle_area_and_perimeter(analysis):
    a = engine.Analysis(analysis.xray, np.ones((1024, 1024), np.uint8), analysis.ctx)
    m = engine.measure(a, [engine.Lesion(disc(500, 500, 60), 1, "manual")])
    assert m.lesion_px == pytest.approx(np.pi * 60 ** 2, rel=0.03)
    assert m.perimeter_px == pytest.approx(2 * np.pi * 60, rel=0.03)
    assert m.ratio == pytest.approx(100 * m.lesion_px / 1024 ** 2)


def test_overlap_is_not_counted_twice(analysis):
    l = engine.Lesion(disc(300, 400, 40), 1, "manual")
    assert engine.measure(analysis, [l, l]).lesion_px == engine.measure(analysis, [l]).lesion_px


def test_severity_limits():
    got = [engine.severity_of(r) for r in (0, 0.5, 0.99, 1, 3.99, 4, 30)]
    assert got == ["None", "Initial", "Initial", "Moderate", "Moderate", "Severe", "Severe"]


def test_physical_units(analysis):
    x = engine.XRay(analysis.xray.gray, "x", (0.5, 0.5))
    m = engine.measure(engine.Analysis(x, analysis.lung, analysis.ctx), [engine.Lesion(disc(500, 500, 60), 1, "manual")])
    assert m.lesion_cm2 == pytest.approx(m.lesion_px * 0.0025)
    assert m.perimeter_mm == pytest.approx(m.perimeter_px * 0.5, rel=1e-3)


def test_outlines_an_artificial_tumour():
    g = engine.load(SAMPLE).gray.astype(np.float32)
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy, r = 0.30 * w, 0.42 * h, 0.045 * w
    g += 70 / (1 + np.exp((np.hypot(xx - cx, yy - cy) - r) / 3))
    a = engine.analyse(engine.XRay(np.clip(g, 0, 255).astype(np.uint8), "t"))
    l = engine.outline_at(a, cx, cy, r)
    got, true = engine.lesion_mask((h, w), [l]), engine.lesion_mask((h, w), [engine.Lesion(disc(cx, cy, r), 1, "")])
    assert (got & true).sum() / (got | true).sum() > 0.7


def test_size_does_not_change_the_ratio():
    g = engine.load(SAMPLE).gray
    r = []
    for s in (600, 1500):
        a = engine.analyse(engine.XRay(cv2.resize(g, (s, s), interpolation=cv2.INTER_AREA), "t"))
        r.append(engine.measure(a, [engine.outline_at(a, 0.3 * s, 0.4 * s, 0.05 * s)]).ratio)
    assert r[0] == pytest.approx(r[1], rel=0.15)


def test_marking_at_the_corner_does_not_crash(analysis):
    h, w = analysis.lung.shape
    for x, y in ((0, 0), (w, h), (w / 2, h - 1)):
        engine.measure(analysis, [engine.outline_at(analysis, x, y)])


@pytest.mark.parametrize("make", ["blank", "tiny", "text", "colour", "noise"])
def test_bad_files_give_a_clear_message(tmp_path, make):
    p = tmp_path / ("x.txt" if make == "text" else "x.png")
    rng = np.random.default_rng(0)
    img = {"blank": np.full((500, 500), 90, np.uint8), "tiny": rng.integers(0, 255, (50, 50), np.uint8),
           "colour": np.dstack([np.full((500, 500), v, np.uint8) for v in (200, 40, 10)])}.get(make)
    if img is None:
        p.write_bytes(b"not an image")
    else:
        cv2.imwrite(str(p), img)
    if make == "noise":
        p.write_bytes(b"\x89PNG broken")
    with pytest.raises(engine.ImageError):
        engine.load(p)


def test_dicom_spacing_and_inversion(tmp_path):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    g = engine.load(SAMPLE).gray
    meta = FileMetaDataset()
    meta.TransferSyntaxUID, meta.MediaStorageSOPClassUID = ExplicitVRLittleEndian, "1.2.840.10008.5.1.4.1.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = g.shape
    ds.SamplesPerPixel, ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 1, 16, 12, 11, 0
    ds.PhotometricInterpretation, ds.PixelSpacing = "MONOCHROME1", [0.2, 0.3]
    ds.PixelData = ((255 - g).astype(np.uint16) * 16).tobytes()
    ds.save_as(tmp_path / "x.dcm", enforce_file_format=True)
    x = engine.load(tmp_path / "x.dcm")
    assert x.mm_per_px == (0.2, 0.3)
    assert np.corrcoef(x.gray.ravel(), g.ravel())[0, 1] > 0.98


def test_report_is_written(analysis, tmp_path):
    analysis.xray.name = "a <b> & c.png"
    engine_l = engine.outline_at(analysis, 300, 400, 40)
    analysis.lesions.append(engine_l)
    report.save(str(tmp_path / "r.pdf"), analysis)
    assert (tmp_path / "r.pdf").read_bytes().startswith(b"%PDF")


def test_finds_an_obvious_tumour():
    a = engine.analyse(engine.load(ROOT / "samples" / "case-2.png"))
    assert a.detection.suspicious and a.lesions[0].included
    x, y = a.lesions[0].points.mean(0)
    assert abs(x - 244) < 40 and abs(y - 580) < 40
    assert not engine.outline_at(a, x, y, 35).weak


def test_regions_outside_the_lungs_are_not_ticked_by_the_app(monkeypatch):
    x = engine.load(ROOT / "samples" / "case-2.png")
    detect = engine.detector.detect

    def on_the_heart(gray, lung):
        d = detect(gray, lung)
        d.findings = [engine.detector.Finding(0.9, 500, 560, 30)]
        return d
    monkeypatch.setattr(engine.detector, "detect", on_the_heart)
    a = engine.analyse(x)
    assert a.lesions[0].outside and not a.lesions[0].included
    assert a.to_check == a.lesions and a.lesions[0].location == "Outside the lung outline"
    assert engine.measure(a).severity == "None"
    a.lesions[0].included = True                      # the user can still choose it
    assert engine.measure(a).ratio > 0 and not a.to_check


def test_weak_spots_are_hints_until_the_user_ticks_them(monkeypatch):
    detect = engine.detector.detect

    def weak(gray, lung):
        d = detect(gray, lung)
        d.suspicious, d.findings = False, [engine.detector.Finding(0.3, 244, 580, 30)]
        return d
    monkeypatch.setattr(engine.detector, "detect", weak)
    a = engine.analyse(engine.load(ROOT / "samples" / "case-2.png"))
    assert a.lesions[0].hint and not a.lesions[0].included and not a.to_check
    assert engine.measure(a).severity == "None"


def test_adult_samples_do_not_warn_about_a_child():
    for f in sorted((ROOT / "samples").glob("case-*.png")):
        assert not engine.analyse(engine.load(f)).warnings, f.name


def test_healthy_lungs_are_reported_clear():
    a = engine.analyse(engine.load(ROOT / "samples" / "case-5.png"))
    assert not a.detection.suspicious and engine.measure(a).severity == "None"


def test_resolution_and_brightness_do_not_change_the_answer():
    g = engine.load(ROOT / "samples" / "case-2.png").gray
    for v in (cv2.resize(g, (2200, 2200), interpolation=cv2.INTER_CUBIC), cv2.convertScaleAbs(g, alpha=0.7, beta=30)):
        a = engine.analyse(engine.XRay(v, "t"))
        assert a.detection.suspicious
        assert abs(a.lesions[0].points[:, 0].mean() / v.shape[1] - 244 / 1024) < 0.04


def test_unusual_images_give_a_warning_or_error():
    rng = np.random.default_rng(1)
    noise = cv2.GaussianBlur(rng.integers(0, 255, (900, 900), np.uint8), (0, 0), 6)
    try:
        a = engine.analyse(engine.XRay(cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX), "noise"))
    except engine.ImageError:
        return
    assert a.warnings
