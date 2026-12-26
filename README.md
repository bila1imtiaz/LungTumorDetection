# LungScan

![LungScan analysing one X-ray](docs/demo.gif)

Desktop application that outlines a suspected lung tumour on a chest X-ray, measures it, and grades it
Initial, Moderate or Severe. It uses classical digital image processing and decision trees, with no neural network, and works offline.

## Run it

With Python 3.13 installed:

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt
    .venv\Scripts\python main.py

To build a standalone Windows app in `dist/LungScan`:

    .venv\Scripts\pip install pyinstaller
    .venv\Scripts\pyinstaller --windowed --name LungScan --icon lungscan/assets/icon.ico --add-data "lungscan/assets;lungscan/assets" --add-data "samples;samples" main.py

## Use it

1. Open an X-ray (PNG, JPG, BMP, TIFF, DICOM), drop one on the window, or pick a sample.
2. Read the severity, tumour area, perimeter, lung area and ratio on the right.
3. If the algorithm picked the wrong spot, tick another region, or press **Mark a tumour** and drag a circle over it.
   The algorithm then finds the exact border.
4. **How it works** shows every processing step for the open X-ray. **Save PDF report** exports the result.

Area and perimeter are in pixels, because ordinary image files do not store physical size. DICOM files usually do, so
they also give cm² and mm.

## Method

| Step | Technique |
|---|---|
| Contrast enhancement | CLAHE |
| Lung segmentation | The 7 most similar of 35 reference X-rays are aligned (affine ECC, then DIS optical flow) and their lung masks averaged |
| Background removal | Local mean and standard deviation (lung pixels only), then the normal brightness ramp at the lung border is subtracted |
| Tumour search | Difference of Gaussians at 7 sizes |
| Outline | Closed minimum-cost path in polar coordinates, by dynamic programming |
| Ranking | About 240 measurements per candidate (size, contrast, roundness, edge-direction histograms, ring profiles, the mirrored spot of the other lung, surrounding anatomy), scored by boosted decision trees |
| Measurement | Area = pixels inside the outline. Perimeter = length of the outline. Ratio = tumour area / lung area |

There is no neural network, but the decision trees are a classical machine learning method: their questions and
thresholds were learned from 663 training X-rays (`tools/calibrate.py`). Every other step is a fixed algorithm.

## Severity scale

| Grade | Tumour area / lung area |
|---|---|
| Initial | below 1 % |
| Moderate | 1 % to 4 % |
| Severe | 4 % or more |

The limits come from 393 training X-rays with tumours outlined by radiologists: one third of cases lie below 0.94 %
and one third above 4.16 %, rounded to 1 % and 4 %. The scale describes size on the X-ray. It is not a cancer stage.

## Accuracy

Unless noted, measured on X-rays that were not used for calibration: 101 with tumours and 64 healthy
(`tools/evaluate.py`).

| Test | Result |
|---|---|
| Lung area overlap (Dice), leave-one-out on 35 X-rays with reference masks | 0.965 |
| **Marked by the user:** severity equals the radiologists' | 96 % (90 % with a carelessly drawn circle) |
| Marked by the user: outline overlap (IoU), median | 0.77 (0.64 with a carelessly drawn circle) |
| **Fully automatic:** first suggestion is a real tumour | 37 % (49 % for larger tumours) |
| Fully automatic: a real tumour is among the 3 suggestions | 50 % (67 % for larger tumours) |
| Fully automatic: X-rays with a tumour that are flagged | 78 % (sometimes at the wrong spot) |
| Fully automatic: healthy X-rays wrongly flagged | 38 % |
| Fully automatic: outline overlap (IoU) when the tumour is found, median | 0.56 |
| Fully automatic: severity equals the radiologists' | 37 % |

The first version ranked candidates with a 16-feature formula. On the same X-rays it scored 31 % (first suggestion),
46 % (top 3), 63 % (flagged), 27 % (wrongly flagged) and 26 % (severity). With 101 cases, differences of a few points
can be chance.

"Larger" means a diameter of at least 4.7 % of the image width. The marked-by-user tests simulate the circle from the
radiologists' outline. Automatic detection is a suggestion to check, not an answer: ribs, vessels and the heart border
can look like tumours. The five samples come from the same test X-rays and were chosen for demonstration, so they look
better than average. In "Tricky case" the first suggestion is wrong and the real tumour is the second one.

This is a student project, not a medical device. Do not use it for diagnosis.

## Data

- ChestX-Det (Deepwise AI Lab): radiologist outlines on NIH ChestX-ray14 images, provided by the NIH Clinical Center.
- Montgomery County chest X-ray set, U.S. National Library of Medicine: reference lung masks.

## Files

`lungscan/` is the application (`lungs.py`, `nodules.py`, `ranking.py` and `engine.py` hold the algorithm), `samples/` the demo
X-rays, `tests/` the automated tests and `tools/` calibration and evaluation.
