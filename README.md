# LungScan

![LungScan analysing one X-ray](docs/demo.gif)

[Watch the full video](docs/demo.mp4)

Desktop application that finds a suspected lung tumour on a chest X-ray, outlines and measures it, and grades it
Initial, Moderate or Severe. A neural network finds the tumour; classical digital image processing segments the lungs,
traces the outline and does the measuring. It works offline on an ordinary laptop.

## Run it

With Python 3.13 installed:

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt
    .venv\Scripts\python main.py

To build a standalone Windows app in `dist/LungScan`:

    .venv\Scripts\pip install pyinstaller
    .venv\Scripts\pyinstaller --windowed --name LungScan --icon lungscan/assets/icon.ico --add-data "lungscan/assets;lungscan/assets" --add-data "samples;samples" main.py

## Use it

1. Open one or more X-rays (PNG, JPG, BMP, TIFF, DICOM), drop files or a folder on the window, or pick a sample. Several
   X-rays appear in a worklist, the most suspicious first. **Export CSV** saves the results as a table.
2. Read the severity, tumour area, perimeter, lung area and ratio on the right.
3. If the AI picked the wrong spot, tick another region, or press **Mark a tumour** and drag a circle over it.
   The app then finds the border. **Show weak hints** lists spots that were too weak to report.
4. **AI heatmap** colours what the AI finds tumour-like. **Brightness**, **Invert** and **Ruler** help to look closer;
   **Reset** undoes them.
5. **How it works** shows every processing step for the open X-ray, **About the AI** the test results.
   **Save PDF report** exports the result.

Keys: PgUp and PgDn for the next X-ray, H heatmap, T tumour outline, I invert, Esc move tool, F11 full screen.

Area and perimeter are in pixels, because ordinary image files do not store physical size. DICOM files usually do, so
they also give cm² and mm.

## Method

| Step | Technique |
|---|---|
| Contrast enhancement (display) | CLAHE |
| Lung segmentation | The 7 most similar of 35 reference X-rays are aligned (affine ECC, then DIS optical flow) and their lung masks averaged |
| Finding tumours | RAD-DINO, a vision transformer pre-trained on chest X-rays, reads the lung region; a small convolutional head trained for this project gives a tumour map, a size estimate and a yes/no score |
| Outline | Closed minimum-cost path in polar coordinates around each finding, by dynamic programming |
| Measurement | Area = pixels inside the outline. Perimeter = length of the outline. Ratio = tumour area / lung area |

The head was trained on 2,717 X-rays from ChestX-ray14, PadChest and Open-I: 1,095 with marked tumours, 1,027 without, and
595 that show another disease but no tumour.
X-rays that also occur in a test set were removed. The reporting level was set by cross-validation on training data so
that about 10 % of X-rays without a tumour or another marked disease are flagged.

## Severity scale

| Grade | Tumour area / lung area |
|---|---|
| Initial | below 1 % |
| Moderate | 1 % to 4 % |
| Severe | 4 % or more |

The limits come from 393 training X-rays with tumours outlined by radiologists: one third of cases lie below 0.94 %
and one third above 4.16 %, rounded to 1 % and 4 %. The scale describes size on the X-ray. It is not a cancer stage.

## Accuracy

All numbers are from X-rays that were not used for training. "Marked correctly" means that the X-ray was flagged and the
strongest finding lies on a real tumour.

| Test set | Tumour / no tumour | Tumour X-rays flagged | Marked correctly | X-rays without tumour wrongly flagged |
|---|---|---|---|---|
| JSRT, Japan (no JSRT X-ray was used in training) | 149 / 93 | 70 % | 60 % | 9 % |
| PadChest and Open-I, Spain and USA | 92 / 79 | 83 % | 70 % | 10 % |
| ChestX-Det, USA | 101 / 64 | 73 % | 56 % | 16 % |
| ChestX-Det, other diseases but no tumour | 0 / 150 | | | **33 %** |

| Measuring (ChestX-Det) | Result |
|---|---|
| Fully automatic: severity equals the radiologists' | 46 % |
| **Tumour marked by the user:** severity equals the radiologists' | 96 % (90 % with a carelessly drawn circle) |
| Outline overlap (IoU), median: automatic / marked by the user | 0.56 / 0.77 |
| Lung area overlap (Dice), leave-one-out on 35 X-rays with reference masks | 0.965 |

The earlier version without a neural network flagged 43 % of the JSRT tumour X-rays and wrongly flagged 33 % of the
others.

What this means in use:

- **A clear result does not rule out a tumour.** Up to 3 in 10 tumour X-rays are missed.
- **Other diseases can be flagged.** One in three X-rays with another disease is wrongly flagged (one in two before such
  X-rays were added to the training). In a check on 35 Montgomery County X-rays, 7 of 15 with tuberculosis were flagged,
  and none of the 20 healthy ones.
- **It is made for frontal X-rays of adults.** The app warns when an X-ray looks like a child's. On patients not used to
  build this check, it warned on 150 of 157 X-rays of children up to 10 and on 4 of 639 X-rays of adults. Teenagers are
  mostly not recognised. Pneumonia in children is often flagged as a tumour.
- **Marks outside the lung outline are shown but not graded.** They can be the heart or a tumour behind it. In tests
  with an earlier version, 15 of 20 such marks were real tumours, so the app asks the user to check them.
- The marked-by-user tests simulate the circle from the radiologists' outline.
- The five samples come from the ChestX-Det test set and were chosen for demonstration. In "Tricky case" the
  tumour is missed: it has to be marked by hand.

This is a student project, not a medical device. Do not use it for diagnosis.

## Data and models

- [RAD-DINO](https://huggingface.co/microsoft/rad-dino), Microsoft, MIT licence. Shared for research, not for clinical
  use. This project uses the 8-bit ONNX version by onnx-community.
- [NODE21](https://zenodo.org/records/5548363), CC BY-NC-ND 4.0: tumour positions on JSRT, PadChest, ChestX-ray14 and
  Open-I X-rays. Because of this licence the trained head is for non-commercial use.
- [ChestX-Det](https://github.com/Deepwise-AILab/ChestX-Det-Dataset), Deepwise AI Lab: radiologist outlines on
  ChestX-ray14 images, provided by the NIH Clinical Center.
- [Chest X-Ray Images (Pneumonia)](https://data.mendeley.com/datasets/rscbjbr9sj), Kermany et al., CC BY 4.0, and the ages
  listed with ChestX-ray14: used only for the check for children's X-rays.
- Montgomery County chest X-ray set, U.S. National Library of Medicine: reference lung masks.

## Files

`lungscan/` is the application (`detector.py` finds, `lungs.py` and `nodules.py` segment and outline, `engine.py` measures),
`samples/` the demo X-rays, `tests/` the automated tests and `tools/evaluate.py` the ChestX-Det evaluation.
