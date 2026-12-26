"""Measure LungScan against radiologist outlines (ChestX-Det test split).

usage: python tools/evaluate.py DATA_DIR
DATA_DIR holds test.json (ChestX_Det_test.json) and img/ with the X-rays.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lungscan import engine

ORDER = ("None", "Initial", "Moderate", "Severe")


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def one(job):
    path, record = job
    cv2.setNumThreads(1)
    a = engine.analyse(engine.load(path))
    shape = a.lung.shape
    truth = [engine.Lesion(np.array(p, np.float32).reshape(-1, 2), 1, "") for s, p in
             zip(record["syms"], record["polygons"]) if s in ("Mass", "Nodule")]
    masks = [engine.lesion_mask(shape, [t]) for t in truth]
    row = dict(file=record["file_name"], truth=len(truth), flagged=any(l.included for l in a.lesions),
               auto=engine.measure(a).severity, true=engine.measure(a, truth).severity,
               true_ratio=engine.measure(a, truth).ratio, rank=None, top_iou=0.0, guided=[], guided_severity=None,
               score=a.lesions[0].score if a.lesions else 0)
    row["large"] = any(np.sqrt(m.sum() / np.pi) >= 0.0234 * shape[1] for m in masks)
    for k, l in enumerate(a.lesions):
        m = engine.lesion_mask(shape, [l])
        cx, cy = l.points.mean(0).astype(int)
        best = max([iou(m, t) for t in masks], default=0)
        if best > 0.2 or any(t[cy, cx] for t in masks):
            row["rank"], row["top_iou"] = k + 1, best
            break
    marks = []
    for t, m in zip(truth, masks):          # guided mode: user circles the tumour
        (x, y), _ = cv2.minEnclosingCircle(t.points)
        marks.append(engine.outline_at(a, x, y, float(np.sqrt(m.sum() / np.pi))))
        row["guided"].append(iou(engine.lesion_mask(shape, [marks[-1]]), m))
    if marks:
        row["guided_severity"] = engine.measure(a, marks).severity
    return row


def main():
    data = Path(sys.argv[1])
    jobs = [(data / "img" / r["file_name"], r) for r in json.loads((data / "test.json").read_text())
            if (data / "img" / r["file_name"]).exists()]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(one, jobs, chunksize=3))
    pos, neg = [r for r in rows if r["truth"]], [r for r in rows if not r["truth"]]
    big = [r for r in pos if r["large"]]

    def share(rs, f):
        return f"{100 * np.mean([bool(f(r)) for r in rs]):.0f} %"
    print(f"X-rays with tumour: {len(pos)} (with one of diameter >= 4.7 % of image width: {len(big)}), healthy: {len(neg)}")
    for name, rs in (("all", pos), ("larger tumours", big)):
        print(f"[{name}] top suggestion right: {share(rs, lambda r: r['rank'] == 1)}, "
              f"in top 3: {share(rs, lambda r: r['rank'])}")
    print("flagged automatically: tumour", share(pos, lambda r: r["flagged"]), "| healthy", share(neg, lambda r: r["flagged"]))
    print("outline overlap (IoU) when found: median %.2f" % np.median([r["top_iou"] for r in pos if r["rank"]]))
    print("automatic severity equals radiologist's:", share(pos, lambda r: r["auto"] == r["true"]))
    g = [v for r in pos for v in r["guided"]]
    print("guided outline IoU: median %.2f over %d tumours" % (np.median(g), len(g)))
    print("guided severity equals radiologist's:", share(pos, lambda r: r["guided_severity"] == r["true"]),
          "| within one grade:", share(pos, lambda r: abs(ORDER.index(r["guided_severity"]) - ORDER.index(r["true"])) <= 1))
    (data / "evaluation.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
