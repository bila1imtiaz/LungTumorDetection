"""End-to-end analysis of one chest X-ray: load -> lungs -> tumour -> outline -> severity."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import detector, lungs, nodules

ASSETS = Path(__file__).parent / "assets"
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm")

# Tumour area as % of lung area. The limits are the rounded tertiles of the
# radiologist-outlined training cases (33rd pct 0.94 %, 67th pct 4.16 %).
MODERATE_FROM = 1.0
SEVERE_FROM = 4.0

# Automatic findings: how many to list, and the lowest score worth listing.
MAX_SHOWN = 3
SHOW_FROM = 0.15

# Hand-marked spots where the tumour map stays below this get a caution.
WEAK_MARK = 0.05
# A region with less than this share of its area inside the lungs counts as outside.
OUTSIDE_BELOW = 0.10


class ImageError(Exception):
    """A problem worth explaining to the user."""


@dataclass
class XRay:
    gray: np.ndarray
    name: str
    mm_per_px: tuple[float, float] | None = None      # (row, column) spacing


@dataclass
class Lesion:
    points: np.ndarray            # outline in full-resolution pixel coordinates
    score: float                  # suspicion 0..1
    source: str                   # "auto" or "manual"
    side: str = ""
    zone: str = ""
    included: bool = True
    hint: bool = False            # too weak to report; hidden until the user asks for it
    outside: bool = False         # not on the lungs: the heart, or a tumour hidden behind it

    @property
    def weak(self) -> bool:
        return self.source == "manual" and self.score < WEAK_MARK

    @property
    def location(self) -> str:
        return "Outside the lung outline" if self.outside else f"{self.side} lung, {self.zone} zone"


@dataclass
class Measurement:
    lesion_px: int
    lung_px: int
    perimeter_px: float
    ratio: float                  # percent
    severity: str                 # None / Initial / Moderate / Severe
    lesion_cm2: float | None = None
    lung_cm2: float | None = None
    perimeter_mm: float | None = None


@dataclass
class Analysis:
    xray: XRay
    lung: np.ndarray
    ctx: nodules.Context
    detection: detector.Detection | None = None
    lesions: list[Lesion] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def to_check(self) -> list[Lesion]:
        """Strong findings that were not ticked because they lie outside the lungs."""
        if not (self.detection and self.detection.suspicious) or any(l.included for l in self.lesions):
            return []
        return [l for l in self.lesions if l.source == "auto" and l.outside and not l.hint]


# ------------------------------------------------------------------ loading
def load(path: str | Path) -> XRay:
    path = Path(path)
    if path.suffix.lower() not in IMAGE_TYPES:
        raise ImageError(f"{path.suffix or 'This file type'} is not supported. "
                         "Open a PNG, JPG, BMP, TIFF or DICOM image.")
    if path.suffix.lower() == ".dcm":
        return _load_dicom(path)
    try:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    except (OSError, cv2.error):
        img = None
    if img is None:
        raise ImageError("This file could not be read as an image. It may be damaged.")
    if img.ndim == 3:
        if img.shape[2] == 2:
            img = img[..., 0]
        else:
            bgr = img[..., :3].astype(np.float32)
            if float((bgr.max(2) - bgr.min(2)).mean()) > 0.08 * np.iinfo(img.dtype).max if img.dtype.kind == "u" else False:
                raise ImageError("This is a colour picture, not an X-ray. Open a grayscale chest X-ray.")
            img = bgr.mean(2).astype(img.dtype)
    return XRay(_to_uint8(img), path.name)


def _load_dicom(path: Path) -> XRay:
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut
    try:
        ds = pydicom.dcmread(path)
        px = apply_voi_lut(apply_modality_lut(ds.pixel_array, ds), ds).astype(np.float32)
    except Exception as exc:
        raise ImageError("This DICOM file could not be read. It may use an unsupported compression.") from exc
    if px.ndim != 2:
        raise ImageError("This DICOM file holds several frames. Open a single chest X-ray.")
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":
        px = px.max() - px
    sp = ds.get("PixelSpacing") or ds.get("ImagerPixelSpacing")
    return XRay(_to_uint8(px), path.name, (float(sp[0]), float(sp[1])) if sp else None)


def _to_uint8(img: np.ndarray) -> np.ndarray:
    if min(img.shape[:2]) < 200:
        raise ImageError("This image is too small. Use an X-ray of at least 200 x 200 pixels.")
    if img.dtype != np.uint8:
        f = img.astype(np.float32)
        lo, hi = np.percentile(f, (0.1, 99.9))
        img = np.clip((f - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    if img.std() < 4:
        raise ImageError("This image is blank or has almost no contrast.")
    limit = 3000
    if max(img.shape) > limit * 2:
        raise ImageError("This image is larger than 6000 pixels. Reduce its size and try again.")
    return img


# ------------------------------------------------------------------ analysis
def _locate(a: Analysis, pts: np.ndarray) -> tuple[str, str]:
    h, w = a.lung.shape
    x0, x1, y0, y1 = (v / nodules.D for v in a.ctx.box)
    cx, cy = pts[:, 0].mean() / w, pts[:, 1].mean() / h
    # Standard frontal view: the patient's right is on the left of the image.
    side = "Right" if cx < (x0 + x1) / 2 else "Left"
    v = (cy - y0) / max(y1 - y0, 1e-6)
    return side, "upper" if v < 1 / 3 else "middle" if v < 2 / 3 else "lower"


def _lesion(a: Analysis, pts: np.ndarray, score: float, source: str) -> Lesion:
    h, w = a.lung.shape
    full = pts * (w / nodules.D, h / nodules.D)
    full = np.clip(full, 0, (w - 1, h - 1)).astype(np.float32)
    lesion = Lesion(full, score, source, *_locate(a, full))
    inside = a.lung[lesion_mask((h, w), [lesion]) > 0]
    lesion.outside = inside.size > 0 and float((inside > 0).mean()) < OUTSIDE_BELOW
    return lesion


def _outline(a: Analysis, x: float, y: float, radius: float) -> np.ndarray:
    """Border of the structure at (x, y), all in full-resolution pixels; result in DxD pixels."""
    h, w = a.lung.shape
    k = nodules.D / np.array([w, h])
    centre = np.clip(np.array([x, y]) * k, 0, nodules.D - 1)
    return nodules.trace_outlines(a.ctx, [(1.0, *centre, max(radius * float(np.sqrt(k.prod())), 3.0))])[0][0]


def analyse(xray: XRay, progress: Callable[[str], None] = lambda s: None) -> Analysis:
    progress("Finding the lungs")
    lung = lungs.segment_lungs(xray.gray)
    parts = cv2.connectedComponents(lung)[0] - 1
    if float(lung.mean()) < 0.06 or parts == 0:
        raise ImageError("No lungs were found. Open a frontal (front or back view) chest X-ray.")
    a = Analysis(xray, lung, nodules.Context(xray.gray, lung))
    progress("Searching for tumours")
    a.detection = d = detector.detect(xray.gray, lung)
    if d.child:
        a.warnings.append("This looks like a child's X-ray. LungScan is made for adults, so do not rely on the result.")
    elif d.unusual:
        a.warnings.append("This image does not look like a standard adult chest X-ray. Do not rely on the result.")
    if parts < 2:
        a.warnings.append("Only one lung was found, so the lung area may be too small.")
    progress("Measuring")
    for i, f in enumerate(d.findings[:MAX_SHOWN]):
        reported = d.suspicious and (i == 0 or f.score >= 0.5)
        if reported or f.score >= SHOW_FROM:
            a.lesions.append(_lesion(a, _outline(a, f.x, f.y, f.radius), f.score, "auto"))
            a.lesions[-1].included = reported and not a.lesions[-1].outside
            a.lesions[-1].hint = not reported
    return a


def outline_at(a: Analysis, x: float, y: float, radius: float | None = None) -> Lesion:
    """Guided mode: outline the structure at a marked spot (full-resolution coordinates)."""
    h, w = a.lung.shape
    x, y = float(np.clip(x, 0, w - 1)), float(np.clip(y, 0, h - 1))
    if not radius:
        ix, iy = int(x * nodules.D / w), int(y * nodules.D / h)
        radius = max(nodules.SIGMAS, key=lambda q: a.ctx.log[q][iy, ix]) * 1.414 * w / nodules.D
    score = 0.0
    if a.detection:
        bx, by, side = a.detection.box
        n = detector.GRID
        c, r = int((x - bx) * n / side), int((y - by) * n / side)
        if 0 <= c < n and 0 <= r < n:
            score = float(a.detection.heat[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].max())
    return _lesion(a, _outline(a, x, y, radius), score, "manual")


# ------------------------------------------------------------------ measuring
def severity_of(ratio: float) -> str:
    if ratio <= 0:
        return "None"
    return "Severe" if ratio >= SEVERE_FROM else "Moderate" if ratio >= MODERATE_FROM else "Initial"


def lesion_mask(shape: tuple[int, int], lesions: list[Lesion]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for l in lesions:
        cv2.fillPoly(m, [np.round(l.points).astype(np.int32)], 1)
    return m


def measure(a: Analysis, lesions: list[Lesion] | None = None) -> Measurement:
    """Area, perimeter and lung ratio of the given (default: all included) lesions."""
    if lesions is None:
        lesions = [l for l in a.lesions if l.included]
    mask = lesion_mask(a.lung.shape, lesions)
    # A tumour can hide the lung border, so its own area always counts as lung.
    lesion_px, lung_px = int(mask.sum()), int((mask | a.lung).sum())
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # Outlines are smoothed first: a pixel staircase would overstate the length.
    smooth = [_smooth(c[:, 0].astype(np.float32)) for c in contours]
    ratio = 100 * lesion_px / max(lung_px, 1)
    out = Measurement(lesion_px, lung_px, sum(cv2.arcLength(c, True) for c in smooth), ratio, severity_of(ratio))
    if a.xray.mm_per_px:
        ry, rx = a.xray.mm_per_px
        out.lesion_cm2, out.lung_cm2 = lesion_px * ry * rx / 100, lung_px * ry * rx / 100
        out.perimeter_mm = sum(cv2.arcLength((c * (rx, ry)).astype(np.float32), True) for c in smooth)
    return out


def longest(a: Analysis, l: Lesion) -> tuple[float, float | None]:
    """Longest straight distance across a region in pixels, and in mm when the file says how large a pixel is."""
    hull = cv2.convexHull(l.points.astype(np.float32))[:, 0]

    def span(p):
        return float(np.linalg.norm(p[:, None] - p[None], axis=2).max())
    if not a.xray.mm_per_px:
        return span(hull), None
    ry, rx = a.xray.mm_per_px
    return span(hull), span(hull * (rx, ry))


def headline(a: Analysis) -> tuple[str, str]:
    """(result in a few words, severity)"""
    m = measure(a)
    if any(l.included for l in a.lesions):
        return m.severity, m.severity
    if a.to_check:
        return f"Check {len(a.to_check)} region{'s' * (len(a.to_check) > 1)}", "None"
    if a.detection and not a.detection.suspicious:
        return "No tumour found", "None"
    return "No tumour marked", "None"


def _smooth(c: np.ndarray, k: int = 5) -> np.ndarray:
    if len(c) < 3 * k:
        return c
    pad = np.r_[c[-(k // 2):], c, c[:k // 2]]
    return np.stack([np.convolve(pad[:, i], np.ones(k) / k, "valid") for i in (0, 1)], 1).astype(np.float32)


# ------------------------------------------------------------------ pictures
def enhanced(gray: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(2.5, (8, 8)).apply(gray)


def adjusted(gray: np.ndarray, contrast: float = 1.0, brightness: float = 0.0, invert: bool = False) -> np.ndarray:
    """Display only: contrast around mid-grey, brightness in grey levels, negative."""
    lut = np.clip((np.arange(256) - 127.5) * contrast + 127.5 + brightness, 0, 255)
    return cv2.LUT(gray, (255 - lut if invert else lut).round().astype(np.uint8))


def heat_overlay(a: Analysis, size: int = 640) -> np.ndarray:
    """The AI tumour map as an RGBA picture with the X-ray's proportions; clear where the AI sees nothing."""
    h, w = a.lung.shape
    k = size / max(h, w)
    out = (max(round(w * k), 1), max(round(h * k), 1))
    x, y, side = a.detection.box
    n = detector.GRID
    cell = side / n
    m = np.float32([[cell * k, 0, (x + cell / 2) * k], [0, cell * k, (y + cell / 2) * k]])
    hot = cv2.warpAffine(a.detection.heat, m, out, flags=cv2.INTER_CUBIC).clip(0, 1)
    rgb = cv2.cvtColor(cv2.applyColorMap((hot * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    alpha = (np.clip((hot - 0.12) / 0.4, 0, 1) * 185).astype(np.uint8)
    return np.dstack([rgb, alpha])


def stages(a: Analysis) -> list[tuple[str, str, np.ndarray]]:
    """(title, explanation, RGB image) for each step of the algorithm."""
    def rgb(g):
        return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)

    size = nodules.D
    g = cv2.resize(a.xray.gray, (size, size), interpolation=cv2.INTER_AREA)
    lung = a.ctx.lung
    masked = rgb(enhanced(g))
    masked[lung == 0] = masked[lung == 0] // 5
    cs, _ = cv2.findContours(lung, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(masked, cs, -1, (94, 196, 214), 2, cv2.LINE_AA)
    d = a.detection
    view = rgb(cv2.resize(d.view, (size, size), interpolation=cv2.INTER_AREA))
    hot = cv2.resize(d.heat, (size, size), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    colour = cv2.cvtColor(cv2.applyColorMap((hot * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    heat = np.maximum((view * 0.45).astype(np.uint8), colour)
    final = rgb(g)
    scale = np.array([size / a.lung.shape[1], size / a.lung.shape[0]])
    for l in a.lesions:
        if l.included:
            cv2.polylines(final, [np.round(l.points * scale).astype(np.int32)], True, (255, 176, 46), 2, cv2.LINE_AA)
    return [
        ("Original", "Input converted to 8-bit grayscale.", rgb(g)),
        ("Contrast enhancement", "CLAHE: histogram equalisation in small tiles.", rgb(enhanced(g))),
        ("Lung segmentation", "Reference lungs aligned by affine and optical-flow registration.", masked),
        ("Lung close-up", "The lung region, enlarged for the neural network.", view),
        ("AI tumour map", "A neural network marks tumour-like spots. Bright means likely.", heat),
        ("Tumour outline", "Best closed edge, found by dynamic programming.", final),
    ]
