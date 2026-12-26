"""Lung-field segmentation (classical, no neural network).

1. Rank a small library of reference X-rays by similarity to the input.
2. Align the best matches: affine (ECC), then dense optical flow (DIS).
3. Average their warped lung masks -> probability map for *this* patient.
4. Threshold the map and clean up morphologically.

(A GrabCut refinement was tried and dropped: it lowered Dice from 0.965 to 0.963.)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ATLAS_PATH = Path(__file__).parent / "assets" / "lung_atlas.npz"
N = 256          # working resolution of this stage
TOP_K = 7


def normalise(gray: np.ndarray) -> np.ndarray:
    """Resize to NxN and equalise so that different X-ray machines look alike."""
    g = cv2.resize(gray, (N, N), interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(3.0, (4, 4)).apply(g)
    return cv2.GaussianBlur(g, (0, 0), 1.2)


@lru_cache(maxsize=1)
def load_atlas() -> tuple[np.ndarray, np.ndarray]:
    with np.load(ATLAS_PATH) as z:
        return z["images"], z["masks"]


def _zscore(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)


def lung_probability(gray: np.ndarray, exclude: int | None = None) -> np.ndarray:
    images, masks = load_atlas()
    g = normalise(gray)
    small = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)
    ranked = []
    for i, im in enumerate(images):
        if i == exclude:
            continue
        a = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            score, warp = cv2.findTransformECC(
                small, a, warp, cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4), None, 5)
        except cv2.error:            # no convergence: keep as a weak candidate
            score, warp = float((_zscore(small) * _zscore(a)).mean()) - 0.2, np.eye(2, 3, dtype=np.float32)
        if not 0.5 < abs(np.linalg.det(warp[:, :2])) < 2.0:
            score, warp = -1.0, np.eye(2, 3, dtype=np.float32)
        ranked.append((score, i, warp))
    ranked.sort(key=lambda t: -t[0])

    flow_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    prob, total = np.zeros((N, N), np.float32), 0.0
    for score, i, warp in ranked[:TOP_K]:
        w = warp.copy()
        w[:, 2] *= N / 64
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        im = cv2.warpAffine(images[i], w, (N, N), flags=flags, borderMode=cv2.BORDER_REPLICATE)
        mk = cv2.warpAffine(masks[i].astype(np.float32), w, (N, N), flags=flags)
        flow = cv2.GaussianBlur(flow_engine.calc(g, im, None), (0, 0), 5)
        mapx, mapy = xx + flow[..., 0], yy + flow[..., 1]
        im = cv2.remap(im, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mk = cv2.remap(mk, mapx, mapy, cv2.INTER_LINEAR)
        weight = max(float((_zscore(g) * _zscore(im)).mean()), 0.05) ** 4
        prob += weight * mk
        total += weight
    return prob / total


def _two_largest(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    out = np.zeros_like(mask)
    if n < 2:
        return out
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
    biggest = stats[order[0], cv2.CC_STAT_AREA]
    for k in order[:2]:
        if stats[k, cv2.CC_STAT_AREA] > 0.12 * biggest:
            out[lab == k] = 1
    return out


def segment_lungs(gray: np.ndarray, exclude: int | None = None) -> np.ndarray:
    """Return a uint8 0/1 mask with the same size as ``gray``."""
    prob = lung_probability(gray, exclude)
    mask = (prob > 0.5).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    mask = _two_largest(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mask = cv2.drawContours(np.zeros_like(mask), contours, -1, 1, -1)   # fill holes
    h, w = gray.shape
    big = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    big = cv2.GaussianBlur(big, (0, 0), max(h, w) / N)
    return (big > 0.5).astype(np.uint8)
