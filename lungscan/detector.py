"""Tumour detector: a neural network that reads chest X-rays.

RAD-DINO (Microsoft, MIT licence), a vision transformer pre-trained on chest X-rays,
turns the lung region into a 46 x 46 grid of descriptions. A small convolutional head,
trained for this project on outlined tumours, turns that grid into a tumour map, a size
estimate and one overall score. The network only *finds* tumours; outlining and
measuring are done by the image-processing code in nodules.py and engine.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).parent / "assets"
SIZE, GRID = 644, 46
WORK = 1024                       # the X-ray is reduced to this size first
MEAN, STD = 0.5307, 0.2583        # intensity statistics RAD-DINO was trained with


@dataclass
class Finding:
    score: float                  # 0..1, 0.5 = reported
    x: float                      # centre and radius in pixels of the opened X-ray
    y: float
    radius: float


@dataclass
class Detection:
    suspicious: bool              # does the X-ray as a whole look like it holds a tumour?
    score: float
    findings: list[Finding]
    heat: np.ndarray              # GRID x GRID tumour map, 0..1
    view: np.ndarray              # what the network sees, uint8
    box: tuple[float, float, float]
    unusual: bool                 # unlike the chest X-rays the network was trained on
    child: bool                   # looks like the X-ray of a child


@lru_cache(maxsize=1)
def _sessions():
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.log_severity_level = 3
    if cv2.getNumThreads() == 1:       # batch runs give each process one core
        opt.intra_op_num_threads = 1
    return [ort.InferenceSession(str(ASSETS / f), opt, providers=["CPUExecutionProvider"])
            for f in ("rad_dino_int8.onnx", "tumour_head.onnx")]


@lru_cache(maxsize=1)
def _levels() -> dict:
    with np.load(ASSETS / "levels.npz") as z:
        return {k: z[k] for k in z.files}


def prepare() -> None:
    """Load the networks ahead of the first X-ray."""
    _sessions()
    _levels()


def lung_box(lung: np.ndarray) -> tuple[float, float, float]:
    """Square (x, y, side) around both lungs with a small margin."""
    ys, xs = np.where(lung)
    m = 0.06 * lung.shape[1]
    x0, x1, y0, y1 = xs.min() - m, xs.max() + m, ys.min() - m, ys.max() + m
    s = max(x1 - x0, y1 - y0)
    return (x0 + x1) / 2 - s / 2, (y0 + y1) / 2 - s / 2, s


def close_up(gray: np.ndarray, box: tuple[float, float, float]) -> np.ndarray:
    """The lung square at SIZE x SIZE, stretched to 0..1."""
    x, y, s = box
    k = SIZE / s
    if k < 1:
        gray = cv2.GaussianBlur(gray, (0, 0), 0.45 / k)
    c = cv2.warpAffine(gray, np.float32([[k, 0, -x * k], [0, k, -y * k]]), (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    lo, hi = np.percentile(c[c > 0], (0.5, 99.5)) if (c > 0).any() else (0, 255)
    return np.clip((c.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)


def _lung_grid(lung: np.ndarray, box) -> np.ndarray:
    x, y, s = box
    soft = cv2.GaussianBlur((lung > 0).astype(np.float32), (0, 0), s / GRID / 2)
    return cv2.warpAffine(soft, np.float32([[GRID / s, 0, -x * GRID / s], [0, GRID / s, -y * GRID / s]]), (GRID, GRID))


def _sigmoid(v):
    return 1 / (1 + np.exp(-np.asarray(v, np.float64)))


def _peaks(logit: np.ndarray, size: np.ndarray, box, count: int = 5) -> list[tuple[float, float, float, float]]:
    """Local maxima of the tumour map as (logit, x, y, radius), without overlaps."""
    x0, y0, s = box
    top = cv2.dilate(logit, np.ones((3, 3), np.uint8))
    order = np.argsort(np.where(logit >= top, -logit, 99), axis=None)[:8]
    out: list = []
    for j in order:
        r, c = divmod(int(j), GRID)
        if logit[r, c] < top[r, c]:
            continue
        rows, cols = slice(max(r - 1, 0), r + 2), slice(max(c - 1, 0), c + 2)
        w = _sigmoid(logit[rows, cols])
        yy, xx = np.mgrid[rows.start:rows.start + w.shape[0], cols.start:cols.start + w.shape[1]] + 0.5
        x, y = x0 + (w * xx).sum() / w.sum() * s / GRID, y0 + (w * yy).sum() / w.sum() * s / GRID
        radius = float(np.exp(size[r, c])) * s / 100
        if all(np.hypot(x - p[1], y - p[2]) > 0.8 * max(radius, p[3]) for p in out):
            out.append((float(logit[r, c]), float(x), float(y), radius))
    return out[:count]


def detect(gray: np.ndarray, lung: np.ndarray) -> Detection:
    k = min(1.0, WORK / max(gray.shape))
    if k < 1:
        size = (round(gray.shape[1] * k), round(gray.shape[0] * k))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        lung = cv2.resize(lung, size, interpolation=cv2.INTER_NEAREST)
    box = lung_box(lung)
    view = close_up(gray, box)
    body, head = _sessions()
    pixels = np.repeat(((view - MEAN) / STD)[None, None], 3, 1).astype(np.float32)
    tokens = body.run(None, {"pixel_values": pixels})[0]
    logit, size, overall, summary = head.run(None, {"tokens": tokens[:, 1:], "lung": _lung_grid(lung, box)[None, None]})
    lv, logit, size = _levels(), logit[0, 0], size[0, 0]
    odds = 0.5 * np.sort(logit, axis=None)[-3:].mean() + 0.5 * float(overall[0])
    findings = [Finding(float(_sigmoid(v - lv["region"])), x / k, y / k, r / k)
                for v, x, y, r in _peaks(logit, size, box)]
    offset = (summary[0] - lv["typical"]) / lv["spread"]
    far = float((offset ** 2).mean())
    child = float(offset @ lv["child_weights"] + lv["child_bias"]) > 0
    return Detection(bool(odds > lv["image"]), float(_sigmoid(odds - lv["image"])), findings, _sigmoid(logit - lv["region"]).astype(np.float32),
                     (view * 255).astype(np.uint8), tuple(v / k for v in box), far > float(lv["far"]), child)
