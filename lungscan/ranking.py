"""Suspicion score: how tumour-like is a candidate compared with ribs and vessels?

Each candidate is described by about 240 classical measurements (shape and contrast,
edge-direction histograms, ring profiles, the mirrored spot of the other lung, the
surrounding anatomy). Boosted decision trees, i.e. lists of "is feature i below
threshold t?" questions, turn them into one score. No neural network is involved.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import nodules

MODEL = Path(__file__).parent / "assets" / "ranker.npz"
N = nodules.PATCH
_T = np.linspace(-1, 1, N)
_V, _U = np.meshgrid(_T, _T, indexing="ij")
_RING = np.minimum((np.hypot(_U, _V) * 2.5 / 0.35).astype(int), 7)
_OUTWARD = np.arctan2(_V, _U)
_RELATIVE = [0, 2, 3, 6, 7, 9, 13]          # base features also compared within the X-ray


def _standardise(p: np.ndarray) -> np.ndarray:
    return (p - p.mean((1, 2), keepdims=True)) / (p.std((1, 2), keepdims=True) + 1e-3)


def _edge_directions(p: np.ndarray, cells: int = 4, bins: int = 8) -> np.ndarray:
    """Histogram of oriented gradients; angles are relative to the outward direction."""
    gy, gx = np.gradient(p, axis=(1, 2))
    mag = np.hypot(gx, gy)
    angle = ((np.arctan2(gy, gx) - _OUTWARD) % (2 * np.pi)) / (2 * np.pi) * bins
    which, c, out = angle.astype(int) % bins, N // cells, []
    for i in range(cells):
        for j in range(cells):
            s = np.s_[:, i * c:(i + 1) * c, j * c:(j + 1) * c]
            out += [(mag[s] * (which[s] == k)).sum((1, 2)) for k in range(bins)]
    h = np.stack(out, 1)
    return h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-3)


def _rings(p: np.ndarray, spread: bool = True) -> np.ndarray:
    parts = [p[:, _RING == k].mean(1) for k in range(8)]
    if spread:
        parts += [p[:, _RING == k].std(1) for k in range(8)]
    return np.stack(parts, 1)


def features(cands: np.ndarray, base: np.ndarray, patches: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(measurements, close-up pixels, context pixels) for all candidates of one X-ray."""
    f, p, c = base.astype(np.float64), patches.astype(np.float32), np.asarray(cands, np.float64)
    spread = np.percentile(f, 90, 0) - np.percentile(f, 10, 0) + 1e-3
    relative = ((f - np.median(f, 0)) / spread)[:, _RELATIVE]
    dist = np.hypot(c[:, None, 1] - c[None, :, 1], c[:, None, 2] - c[None, :, 2])
    near = dist < 0.7 * np.maximum(c[:, None, 3], c[None, :, 3])
    np.fill_diagonal(near, False)
    support = np.stack([near.sum(1), (near * c[None, :, 0]).max(1)], 1)
    close = _standardise(p[:, 0])
    alike = (_standardise(p[:, 1]) * _standardise(p[:, 2])).mean((1, 2))[:, None]
    x = np.hstack([f, relative, support, alike, _rings(close), _rings(p[:, 1]),
                   _rings(p[:, 1] - p[:, 2], False), _edge_directions(p[:, 0])])
    return x.astype(np.float32), close.reshape(len(p), -1), p[:, 3].reshape(len(p), -1)


@lru_cache(maxsize=1)
def model() -> dict:
    with np.load(MODEL) as z:
        return {k: z[k] for k in z.files}


def project(x, close, context, m) -> np.ndarray:
    """Append the principal components of the two pixel windows."""
    return np.hstack([x, (close - m["close_mean"]) @ m["close_axes"].T,
                      (context - m["context_mean"]) @ m["context_axes"].T])


def suspicion(cands, base, patches) -> np.ndarray:
    """Score 0..1 per candidate. 0.5 is the level at which a region is reported."""
    m = model()
    x = project(*features(cands, base, patches), m)
    trees = np.arange(m["feature"].shape[0])[None, :]
    node = np.zeros((len(x), trees.size), int)
    rows = np.arange(len(x))[:, None]
    for _ in range(int(m["depth"])):                     # leaves point to themselves
        below = x[rows, m["feature"][trees, node]] <= m["threshold"][trees, node]
        node = np.where(below, m["left"][trees, node], m["right"][trees, node])
    raw = m["value"][trees, node].sum(1) + m["bias"]
    return 1 / (1 + np.exp(-raw))
