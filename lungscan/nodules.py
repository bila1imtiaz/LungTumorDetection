"""Tumour outlining (classical image processing).

The detector gives a rough centre and radius. The border is then the closed
minimum-cost path around that centre in polar coordinates (dynamic programming),
where cost is low on edges that get darker outwards.
"""
from __future__ import annotations

import cv2
import numpy as np

D = 512                                  # working resolution of this stage
SIGMAS = (3.0, 4.2, 6.0, 8.5, 12.0, 17.0, 24.0)
N_ANGLES, N_RADII = 72, 40


def lung_blur(img: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that only counts lung pixels (normalised convolution).

    Without this, the bright chest wall leaks inwards and is mistaken for tumours.
    """
    return cv2.GaussianBlur(img * weight, (0, 0), sigma) / (cv2.GaussianBlur(weight, (0, 0), sigma) + 1e-3)


def flatten_borders(img: np.ndarray, zone: np.ndarray, reach: int = 44) -> np.ndarray:
    """Remove the brightness ramp every normal lung shows towards its borders.

    For each lung, the median brightness at each distance from its left, right and
    lower border is estimated (in overlapping height bands) and subtracted. A tumour
    fills only a small part of a band, so the median hardly notices it.
    """
    out = img.copy()
    n, lab = cv2.connectedComponents(zone, connectivity=4)
    ys, xs = np.mgrid[0:zone.shape[0], 0:zone.shape[1]]
    for k in range(1, n):
        m = lab == k
        if m.sum() < 400:
            continue
        rows = np.where(m.any(1))[0]
        cols = np.where(m.any(0))[0]
        first, last = m.argmax(1), m.shape[1] - 1 - m[:, ::-1].argmax(1)
        bottom = m.shape[0] - 1 - m[::-1].argmax(0)
        y, x = ys[m], xs[m]
        v = (y - rows[0]) / max(rows[-1] - rows[0], 1)
        u = (x - cols[0]) / max(cols[-1] - cols[0], 1)
        for dist, along in ((x - first[y], v), (last[y] - x, v), (bottom[x] - y, u)):
            vals = out[m]
            d = np.clip(dist, 0, reach) // 2
            num = np.zeros(vals.size, np.float32)
            den = np.zeros(vals.size, np.float32)
            centres = (0.15, 0.5, 0.85)
            for c in centres:
                weight = np.clip(1 - np.abs(np.clip(along, .15, .85) - c) / 0.35, 0, 1).astype(np.float32)
                band = np.abs(along - c) < 0.3
                base = np.median(vals[band & (d >= reach // 2)]) if (band & (d >= reach // 2)).sum() > 30 else np.median(vals)
                prof = np.zeros(reach // 2 + 1, np.float32)
                for q in range(reach // 2):
                    sel = vals[band & (d == q)]
                    prof[q] = np.median(sel) - base if sel.size > 12 else 0
                prof = np.convolve(np.r_[prof[0], prof, 0], [.25, .5, .25], "valid")
                num += weight * prof[d]
                den += weight
            out[m] = vals - num / np.maximum(den, 1e-3)
    return out


class Context:
    """Filtered versions of one X-ray (all DxD)."""

    def __init__(self, gray: np.ndarray, lung: np.ndarray):
        g = cv2.resize(gray, (D, D), interpolation=cv2.INTER_AREA)
        self.lung = cv2.resize(lung, (D, D), interpolation=cv2.INTER_NEAREST)
        inside = g[self.lung > 0]
        lo, hi = np.percentile(inside, (1, 99)) if inside.size else (0, 255)
        self.gray = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1) * 200, -80, 330).astype(np.float32)
        self.zone = cv2.dilate(self.lung, np.ones((5, 5), np.uint8))
        w = self.zone.astype(np.float32)
        mean = lung_blur(self.gray, w, 38.0)
        std = np.sqrt(lung_blur((self.gray - mean) ** 2, w, 38.0))
        norm = np.clip((self.gray - mean) / (std + 4.0), -4, 4) * w
        self.norm = flatten_borders(norm, self.zone) * w
        self.smooth = cv2.GaussianBlur(self.gray, (0, 0), 1.5)
        self.gx = cv2.Sobel(self.smooth, cv2.CV_32F, 1, 0) / 8
        self.gy = cv2.Sobel(self.smooth, cv2.CV_32F, 0, 1) / 8
        xs = np.where(self.lung.any(0))[0]
        ys = np.where(self.lung.any(1))[0]
        self.box = (xs[0], xs[-1], ys[0], ys[-1]) if xs.size else (0, D - 1, 0, D - 1)
        # Difference of Gaussians per size: tells how large the structure at a clicked spot is.
        self.log = {}
        for s in SIGMAS:
            dog = lung_blur(self.norm, w, s) - lung_blur(self.norm, w, 1.6 * s)
            vals = dog[self.lung > 0]
            spread = 1.4826 * np.median(np.abs(vals - np.median(vals))) if vals.size else 1.0
            self.log[s] = dog / (spread + 1e-3) * w


_ANG = np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False, dtype=np.float32)
_COS, _SIN = np.cos(_ANG)[:, None], np.sin(_ANG)[:, None]


def trace_outlines(ctx: Context, cands: list) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Best closed boundary around every candidate, solved together for speed.

    Returns one (points, radii, inward gradient along the path) per candidate.
    """
    if not cands:
        return []
    x, y, r = (np.array([c[i] for c in cands], np.float32)[:, None, None] for i in (1, 2, 3))
    n = len(cands)
    radii = r * np.linspace(0.45, 1.9, N_RADII, dtype=np.float32)[None, None, :]      # n,1,R
    px, py = x + _COS[None] * radii, y + _SIN[None] * radii                           # n,A,R

    def sample(img):
        flat = cv2.remap(img, px.reshape(-1, N_RADII), py.reshape(-1, N_RADII),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return flat.reshape(n, N_ANGLES, N_RADII)

    inward = -(sample(ctx.gx) * _COS[None] + sample(ctx.gy) * _SIN[None])   # >0: darker outside
    scale = np.percentile(np.abs(inward), 90, axis=(1, 2), keepdims=True) + 1e-3
    # Mild preference for the radius suggested by the blob detector.
    cost = -np.clip(inward / scale, -1, 1.5) + 0.35 * (np.log(radii / (1.05 * r)) ** 2) / 0.12
    cost = cost.astype(np.float32)
    # Circular Viterbi: three laps, keep the middle one (independent of start angle).
    total = 3 * N_ANGLES
    shifts = (0, -1, 1, -2, 2)
    acc = cost[:, 0].copy()
    back = np.zeros((total, n, N_RADII), np.int16)
    padded = np.full((n, N_RADII + 4), np.inf, np.float32)
    for i in range(1, total):
        padded[:, 2:-2] = acc
        options = np.stack([padded[:, 2 - s:2 - s + N_RADII] + 0.12 * s * s for s in shifts])
        pick = options.argmin(0)
        back[i] = np.arange(N_RADII) - np.take(shifts, pick)
        acc = np.take_along_axis(options, pick[None], 0)[0] + cost[:, i % N_ANGLES]
    rows = np.arange(n)
    path = np.zeros((total, n), int)
    path[-1] = acc.argmin(1)
    for i in range(total - 1, 0, -1):
        path[i - 1] = back[i][rows, path[i]]
    path = path[N_ANGLES:2 * N_ANGLES].T                                    # n,A
    results = []
    for j in range(n):
        rr = radii[j, 0][path[j]]
        rr = np.convolve(np.r_[rr[-2:], rr, rr[:2]], [.1, .2, .4, .2, .1], "valid")
        pts = np.stack([x[j, 0, 0] + _COS[:, 0] * rr, y[j, 0, 0] + _SIN[:, 0] * rr], 1)
        results.append((pts, rr, inward[j, np.arange(N_ANGLES), path[j]]))
    return results
