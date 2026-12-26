"""End-to-end analysis of one chest X-ray: load -> lungs -> tumour -> severity."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import lungs, nodules, ranking

ASSETS = Path(__file__).parent / "assets"
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm")

# Tumour area as % of lung area. The limits are the rounded tertiles of the
# radiologist-outlined training cases (33rd pct 0.94 %, 67th pct 4.16 %).
MODERATE_FROM = 1.0
SEVERE_FROM = 4.0

# Automatic findings: how many to list, and the score from which one is measured.
MAX_SHOWN = 3
REPORT_FROM = 0.5

# Hand-marked spots scoring below this get a caution. On training X-rays this catches 70 % of
# random spots in healthy lungs, but also 30 % of real tumours, so it must not reject anything.
WEAK_MARK = 0.03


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

    @property
    def weak(self) -> bool:
        return self.source == "manual" and self.score < WEAK_MARK

    @property
    def location(self) -> str:
        return f"{self.side} lung, {self.zone} zone"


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
    pool: tuple = ()              # every candidate: (blobs, measurements, pixel windows)
    lesions: list[Lesion] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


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
    return Lesion(full, score, source, *_locate(a, full))


def _describe(ctx: nodules.Context, cands: list) -> tuple[tuple, list[np.ndarray]]:
    """((blobs, measurements, pixel windows), outlines) of all measurable candidates."""
    kept, base, outlines = [], [], []
    for c, o in zip(cands, nodules.trace_outlines(ctx, cands)):
        f = nodules.describe(ctx, c, o)
        if f is not None:
            kept.append(c)
            base.append(f)
            outlines.append(o[0])
    if not kept:
        return (), []
    return (np.array(kept), np.array(base), nodules.sample_patches(ctx, kept)), outlines


def rank_candidates(ctx: nodules.Context) -> tuple[list[tuple[float, np.ndarray]], tuple]:
    """Distinct candidates as (suspicion, outline in DxD coordinates), best first, and the pool."""
    pool, outlines = _describe(ctx, nodules.find_candidates(ctx))
    if not pool:
        return [], ()
    scores, chosen = np.clip(ranking.suspicion(*pool), 1e-9, 1 - 1e-9), []
    for i in np.argsort(-scores):
        c = pool[0][i]
        if all(np.hypot(c[1] - k[1], c[2] - k[2]) > 0.8 * max(c[3], k[3]) for k in pool[0][chosen]):
            chosen.append(i)
    # The best score tends to go to an outline that is too tight. Of all outlines at the same
    # spot that score nearly as well, the largest matches the radiologists best.
    c, odds = pool[0], np.log(scores / (1 - scores))
    areas = np.array([cv2.contourArea(o.astype(np.float32)) for o in outlines])
    found = []
    for i in chosen:
        near = np.hypot(c[:, 1] - c[i, 1], c[:, 2] - c[i, 2]) < 0.8 * np.maximum(c[:, 3], c[i, 3])
        alike = near & (np.abs(np.log(c[:, 3] / c[i, 3])) < 1.1) & (odds >= odds[i] - 1)
        found.append((float(scores[i]), outlines[int(np.argmax(np.where(alike, areas, 0)))]))
    return found, pool


def analyse(xray: XRay, progress: Callable[[str], None] = lambda s: None) -> Analysis:
    progress("Finding the lungs")
    lung = lungs.segment_lungs(xray.gray)
    share = float(lung.mean())
    parts = cv2.connectedComponents(lung)[0] - 1
    if share < 0.06 or parts == 0:
        raise ImageError("No lungs were found. Open a frontal (front or back view) chest X-ray.")
    progress("Enhancing contrast")
    ctx = nodules.Context(xray.gray, lung)
    a = Analysis(xray, lung, ctx)
    if parts < 2:
        a.warnings.append("Only one lung was found, so the lung area may be too small.")
    progress("Searching for tumours")
    ranked, a.pool = rank_candidates(ctx)
    progress("Measuring")
    for s, p in ranked[:MAX_SHOWN]:
        if s < float(ranking.model()["show_from"]):
            break
        les = _lesion(a, p, s, "auto")
        les.included = s >= REPORT_FROM
        a.lesions.append(les)
    return a


def outline_at(a: Analysis, x: float, y: float, radius: float | None = None) -> Lesion:
    """Guided mode: outline the structure at a marked spot (full-resolution coordinates)."""
    h, w = a.lung.shape
    dx = float(np.clip(x * nodules.D / w, 0, nodules.D - 1))
    dy = float(np.clip(y * nodules.D / h, 0, nodules.D - 1))
    if radius and radius * nodules.D / w >= 3:
        cands = [(1.0, dx, dy, radius * nodules.D / w)]
    else:
        ix, iy = int(dx), int(dy)
        s = max(nodules.SIGMAS, key=lambda q: a.ctx.log[q][iy, ix])
        cands = [(1.0, dx, dy, s * 1.414)]
    outline = nodules.trace_outlines(a.ctx, cands)[0]
    near = min(nodules.SIGMAS, key=lambda q: abs(q * 1.414 - cands[0][3]))
    cand = (float(a.ctx.log[near][int(dy), int(dx)]), *cands[0][1:])
    f, score = nodules.describe(a.ctx, cand, outline), 0.0
    if f is not None and a.pool:
        # Scored next to the automatic candidates, because the score is relative to the X-ray.
        blobs, base, patches = a.pool
        score = float(ranking.suspicion(np.vstack([blobs, cand]), np.vstack([base, f]),
                                        np.concatenate([patches, nodules.sample_patches(a.ctx, [cand])]))[-1])
    return _lesion(a, outline[0], score, "manual")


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


def _smooth(c: np.ndarray, k: int = 5) -> np.ndarray:
    if len(c) < 3 * k:
        return c
    pad = np.r_[c[-(k // 2):], c, c[:k // 2]]
    return np.stack([np.convolve(pad[:, i], np.ones(k) / k, "valid") for i in (0, 1)], 1).astype(np.float32)


# ------------------------------------------------------------------ pictures
def enhanced(gray: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(2.5, (8, 8)).apply(gray)


def stages(a: Analysis) -> list[tuple[str, str, np.ndarray]]:
    """(title, explanation, RGB image) for each step of the algorithm."""
    def rgb(g):
        return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)

    size = nodules.D
    g = cv2.resize(a.xray.gray, (size, size), interpolation=cv2.INTER_AREA)
    lung = a.ctx.lung
    zone = a.ctx.zone > 0
    masked = rgb(enhanced(g))
    masked[lung == 0] = masked[lung == 0] // 5
    cs, _ = cv2.findContours(lung, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(masked, cs, -1, (94, 196, 214), 2, cv2.LINE_AA)
    flat = rgb(np.where(zone, np.clip((a.ctx.norm + 2.5) * 51, 0, 255), 0).astype(np.uint8))
    best = np.max([v for v in a.ctx.log.values()], 0)
    heat = cv2.applyColorMap((np.clip(best / 6, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    heat[~zone] = 0
    final = rgb(g)
    scale = np.array([size / a.lung.shape[1], size / a.lung.shape[0]])
    for l in a.lesions:
        if l.included:
            cv2.polylines(final, [np.round(l.points * scale).astype(np.int32)], True, (255, 176, 46), 2, cv2.LINE_AA)
    return [
        ("Original", "Input converted to 8-bit grayscale.", rgb(g)),
        ("Contrast enhancement", "CLAHE: histogram equalisation in small tiles.", rgb(enhanced(g))),
        ("Lung segmentation", "Reference lungs aligned by affine and optical-flow registration.", masked),
        ("Background removal", "Local mean and normal border brightness subtracted.", flat),
        ("Blob detection", "Difference of Gaussians at 7 sizes. Bright means tumour-like.", heat),
        ("Tumour outline", "Best closed edge, found by dynamic programming.", final),
    ]
