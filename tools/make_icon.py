"""Draw the app icon from a lung outline of the reference library."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lungscan import lungs

S = 1024
mask = (lungs.load_atlas()[1].astype(np.float32).mean(0) > 0.5).astype(np.uint8)
ys, xs = np.where(mask)
crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
crop = cv2.GaussianBlur(cv2.resize(crop, (700, 660), interpolation=cv2.INTER_CUBIC), (0, 0), 9) > 0.5
img = np.zeros((S, S, 4), np.uint8)
for a, b in (((0, 190), (S, S - 190)), ((190, 0), (S - 190, S))):
    cv2.rectangle(img, a, b, (36, 32, 28, 255), -1)
for c in ((190, 190), (S - 190, 190), (190, S - 190), (S - 190, S - 190)):
    cv2.circle(img, c, 190, (36, 32, 28, 255), -1, cv2.LINE_AA)
img[182:842, 162:862][crop] = (229, 234, 236, 255)
cv2.circle(img, (672, 520), 84, (36, 32, 28, 255), -1, cv2.LINE_AA)
cv2.circle(img, (672, 520), 56, (60, 170, 242, 255), -1, cv2.LINE_AA)
out = Path(__file__).resolve().parent.parent / "lungscan" / "assets"
small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
png = cv2.imencode(".png", small)[1].tobytes()
(out / "icon.png").write_bytes(png)
# An .ico file may simply wrap one 256 px PNG.
(out / "icon.ico").write_bytes(b"\0\0\1\0\1\0" + b"\0\0\0\0\1\0\x20\0" + len(png).to_bytes(4, "little") + (22).to_bytes(4, "little") + png)
