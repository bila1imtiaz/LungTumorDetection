"""Learn the decision trees of the suspicion score.

usage: python tools/calibrate.py DATA_DIR OUTPUT.npz      (needs scikit-learn, takes about 15 minutes)
DATA_DIR holds train.json (ChestX_Det_train.json) and img/ with the X-rays.
To use the result, copy it to lungscan/assets/ranker.npz.

Every candidate blob of the training X-rays is measured (lungscan/ranking.py) and
labelled by its overlap with the radiologists' outlines. The reporting level is set by
4-fold cross-validation so that 25 % of healthy X-rays are flagged. The test split is
not used here; see evaluate.py.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lungscan import engine, lungs, nodules, ranking


def one(job):
    path, record = job
    cv2.setNumThreads(1)
    gray = engine.load(path).gray
    ctx = nodules.Context(gray, lungs.segment_lungs(gray))
    d, (h, w) = nodules.D, gray.shape

    def mask(points):
        return engine.lesion_mask((d, d), [engine.Lesion(points, 1, "")])

    truth = [mask(np.array(p, np.float32).reshape(-1, 2) * (d / w, d / h))
             for s, p in zip(record["syms"], record["polygons"]) if s in ("Mass", "Nodule")]
    (blobs, base, patches), outlines = engine._describe(ctx, nodules.find_candidates(ctx))
    labels = []
    for c, o in zip(blobs, outlines):
        m = mask(o)
        best = max([(m & t).sum() / max((m | t).sum(), 1) for t in truth], default=0)
        inside = any(t[int(c[2]), int(c[1])] for t in truth)
        # Ambiguous overlaps (-1) are left out.
        labels.append(1 if best >= 0.3 else 0 if best < 0.1 and not inside else -1)
    return ranking.features(blobs, base, patches), np.array(labels), not record["syms"]


def fit(rows):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    y = np.concatenate([r[1] for r in rows])
    x, close, context = (np.concatenate([r[0][j] for r in rows])[y >= 0] for j in range(3))
    y, m = y[y >= 0], {}
    for name, pixels in (("close", close), ("context", context)):
        p = PCA(24, svd_solver="randomized", random_state=0).fit(pixels[::3])
        m[name + "_mean"], m[name + "_axes"] = p.mean_.astype(np.float32), p.components_.astype(np.float32)
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    z = ranking.project(x, close, context, m)
    return m, [HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=60, l2_regularization=5,
        max_features=0.25, random_state=s).fit(z, y, w) for s in range(3)]


def raw(m, forests, row):
    z = ranking.project(*row[0], m)
    return np.mean([f.decision_function(z) for f in forests], 0)


def export(m, forests, level, show):
    """Flatten the trees into plain arrays, so the app does not need scikit-learn."""
    trees = [p[0].nodes for f in forests for p in f._predictors]
    shape = len(trees), max(map(len, trees))
    out = {k: np.zeros(shape, t) for k, t in (("feature", np.int16), ("left", np.int16), ("right", np.int16),
                                              ("threshold", np.float64), ("value", np.float32))}
    for i, t in enumerate(trees):
        n, leaf = len(t), t["is_leaf"].astype(bool)
        out["feature"][i, :n] = np.where(leaf, 0, t["feature_idx"])
        out["threshold"][i, :n] = np.where(leaf, 0, t["num_threshold"])
        out["left"][i, :n] = np.where(leaf, np.arange(n), t["left"])
        out["right"][i, :n] = np.where(leaf, np.arange(n), t["right"])
        out["value"][i, :n] = np.where(leaf, t["value"], 0) / len(forests)
    bias = np.mean([float(np.ravel(f._baseline_prediction)[0]) for f in forests]) - level
    return dict(m, **out, depth=max(t["depth"].max() for t in trees), bias=bias,
                show_from=1 / (1 + np.exp(level - show)))


def main():
    data, target = Path(sys.argv[1]), Path(sys.argv[2])
    jobs = [(data / "img" / r["file_name"], r) for r in json.loads((data / "train.json").read_text())
            if (data / "img" / r["file_name"]).exists()]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(one, jobs, chunksize=4))
    fold = np.random.default_rng(0).permutation(len(rows)) % 4
    healthy = []
    for f in range(4):
        parts = fit([r for r, k in zip(rows, fold) if k != f])
        healthy += [raw(*parts, r).max() for r, k in zip(rows, fold) if k == f and r[2]]
    np.savez_compressed(target, **export(*fit(rows), np.quantile(healthy, 0.75), np.quantile(healthy, 0.25)))


if __name__ == "__main__":
    main()
