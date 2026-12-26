"""Tumour candidate detection, outlining and measurement (classical DIP).

Detection : multi-scale blob filter (difference of Gaussians, approximating the
            Laplacian of Gaussian) on a contrast-normalised lung.
Outline   : closed minimum-cost path in polar coordinates (dynamic programming).
Ranking   : see ranking.py, which uses the measurements and pixel windows made here.
"""
from __future__ import annotations

import cv2
import numpy as np

D = 512                                  # working resolution of this stage
SIGMAS = (3.0, 4.2, 6.0, 8.5, 12.0, 17.0, 24.0)
N_ANGLES, N_RADII = 72, 40
FEATURES = ("log_response", "log_radius", "contrast", "edge_strength", "edge_uniformity",
            "circularity", "convergence", "ridge", "inner_std", "symmetry",
            "wall_distance", "height", "centrality", "rel_brightness", "scale_peak",
            "coverage")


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
    """Images shared by all candidates of one X-ray (all DxD)."""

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
        self.dist = cv2.distanceTransform(self.lung, cv2.DIST_L2, 5)
        xs = np.where(self.lung.any(0))[0]
        ys = np.where(self.lung.any(1))[0]
        self.box = (xs[0], xs[-1], ys[0], ys[-1]) if xs.size else (0, D - 1, 0, D - 1)
        # Mirror about the midline between the lungs, for left/right comparison.
        mid = (self.box[0] + self.box[1]) / 2
        flip = np.float32([[-1, 0, 2 * mid], [0, 1, 0]])
        base = cv2.GaussianBlur(self.norm, (0, 0), 5)
        self.asym = base - cv2.warpAffine(base, flip, (D, D), borderMode=cv2.BORDER_REPLICATE)
        # Difference of Gaussians (approximates LoG); z-scored so scales are comparable.
        self.log = {}
        for s in SIGMAS:
            dog = lung_blur(self.norm, w, s) - lung_blur(self.norm, w, 1.6 * s)
            vals = dog[self.lung > 0]
            spread = 1.4826 * np.median(np.abs(vals - np.median(vals))) if vals.size else 1.0
            self.log[s] = dog / (spread + 1e-3) * w


def find_candidates(ctx: Context, per_scale: int = 16) -> list[tuple[float, float, float, float]]:
    """Return (response, x, y, radius): the strongest blobs of every size band."""
    kept: list = []
    for s, resp in ctx.log.items():
        k = 2 * int(round(s)) + 1
        peak = (resp >= cv2.dilate(resp, np.ones((k, k), np.uint8))) & (resp > 0.8) & (ctx.zone > 0)
        found = sorted(((float(resp[y, x]), float(x), float(y), s * 1.414)
                        for y, x in zip(*np.nonzero(peak))), reverse=True)
        kept += found[:per_scale]
    return sorted(kept, reverse=True)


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


def describe(ctx: Context, cand: tuple, outline: tuple) -> np.ndarray | None:
    """Feature vector (see FEATURES) of one candidate and its traced outline."""
    resp, x, y, r = cand
    pts, rr, edge = outline
    rm = float(rr.mean())
    pad = int(2.0 * rr.max()) + 3
    x0, x1 = max(int(x) - pad, 0), min(int(x) + pad + 1, D)
    y0, y1 = max(int(y) - pad, 0), min(int(y) + pad + 1, D)
    region = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(region, [np.round(pts - (x0, y0)).astype(np.int32)], 1)
    k = 2 * max(2, int(0.45 * rm)) + 1
    ring = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) - region
    lung = ctx.zone[y0:y1, x0:x1]
    sub = ctx.gray[y0:y1, x0:x1]
    nrm = ctx.norm[y0:y1, x0:x1]
    inn, out = region > 0, (ring > 0) & (lung > 0)
    if out.sum() < 5:
        out = ring > 0
    if not inn.any() or not out.any():
        return None
    area = cv2.contourArea(pts.astype(np.float32))
    per = cv2.arcLength(pts.astype(np.float32), True)
    gx, gy = ctx.gx[y0:y1, x0:x1], ctx.gy[y0:y1, x0:x1]
    mag = np.hypot(gx, gy) + 1e-3
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - x, yy - y
    dd = np.hypot(dx, dy) + 1e-3
    conv = -(gx * dx + gy * dy) / (mag * dd)
    near = inn | out
    # Structure tensor: ribs/vessels have one dominant direction, tumours do not.
    a, b, c = (gx * gx)[near].mean(), (gy * gy)[near].mean(), (gx * gy)[near].mean()
    ridge = np.hypot(a - b, 2 * c) / (a + b + 1e-6)
    s = min(SIGMAS, key=lambda q: abs(q * 1.414 - r))
    i = SIGMAS.index(s)
    ix, iy = int(x), int(y)
    neigh = [ctx.log[SIGMAS[j]][iy, ix] for j in (i - 1, i + 1) if 0 <= j < len(SIGMAS)]
    bx0, bx1, by0, by1 = ctx.box
    f = np.array([
        resp,
        np.log(rm),
        float(nrm[inn].mean() - nrm[out].mean()),
        float(edge.mean()) / 5,
        float((edge > 0.3 * abs(edge.mean())).mean()),
        4 * np.pi * area / (per * per + 1e-6),
        float(conv[near].mean()),
        float(ridge),
        float(sub[inn].std()) / 20,
        float(ctx.asym[iy, ix]),
        min(float(ctx.dist[iy, ix]) / 40, 2.0),
        (y - by0) / max(by1 - by0, 1),
        abs(x - (bx0 + bx1) / 2) / max((bx1 - bx0) / 2, 1),
        float(sub[inn].mean()) / 100,
        resp - max(neigh),
        float((lung[inn] > 0).mean()),
    ], np.float32)
    return f


PATCH = 20                               # samples per side
CONTEXT = 72                             # half-width of the fixed-size context window


def sample_patches(ctx: Context, cands: list) -> np.ndarray:
    """Four PATCH x PATCH views of every candidate, shape (n, 4, PATCH, PATCH).

    0 brightness, 2.5 radii around it   1 the same on the flattened lung
    2 the mirrored spot of the other lung   3 fixed-size anatomical context
    """
    x, y, r = (np.array([c[i] for c in cands], np.float32)[:, None, None] for i in (1, 2, 3))
    t = np.linspace(-1, 1, PATCH, dtype=np.float32)
    v, u = np.meshgrid(t, t, indexing="ij")
    mid = (ctx.box[0] + ctx.box[1]) / 2
    out = np.zeros((len(cands), 4, PATCH, PATCH), np.float32)
    blur = {s: (cv2.GaussianBlur(ctx.gray, (0, 0), 0.11 * s * 1.414 * 1.2 + 0.3),
                cv2.GaussianBlur(ctx.norm, (0, 0), 0.11 * s * 1.414 * 1.2 + 0.3)) for s in SIGMAS}
    wide = cv2.GaussianBlur(ctx.norm + 1.5 * (ctx.zone > 0), (0, 0), 3.5)

    def grab(img, px, py):
        return cv2.remap(img, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    for i in range(len(cands)):
        s = min(SIGMAS, key=lambda q: abs(q * 1.414 - r[i, 0, 0]))
        g, n = blur[s]
        px, py = x[i] + 2.5 * r[i] * u, y[i] + 2.5 * r[i] * v
        out[i, 0], out[i, 1], out[i, 2] = grab(g, px, py), grab(n, px, py), grab(n, 2 * mid - px, py)
        out[i, 3] = grab(wide, x[i] + CONTEXT * u, y[i] + CONTEXT * v)
    return out
