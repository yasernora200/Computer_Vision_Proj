# Smart Part Inspector: Member 1 (data, Gaussian, Canny)

This part prepares the data and provides the two first pipeline stages that every other member builds on.

```
data/metal_nut/        reference.png, train_good/, test/<defect>/, gt/<defect>/   (all 512x512)
cv_modules/filters.py  gaussian_blur(gray, size, sigma), canny_edges(gray, low, high), auto_thresholds(gray)
cv_modules/io_utils.py load_gray, load_bgr, to_gray, list_images, show_grid
tests/test_filters.py  21 tests (pytest)
evaluate_edges.py      measures how often the nut outline closes
report_figures.py      writes the report figures to outputs/
prepare_data.ipynb     resizes MVTec AD (metal_nut) and validates image/mask pairs
```

## Setup and run

```bash
pip install -r requirements.txt
python -m pytest -q tests        # 21 passed
python evaluate_edges.py         # threshold comparison table
python report_figures.py         # figures in outputs/
```

```python
from cv_modules import gaussian_blur, canny_edges, load_gray

gray    = load_gray("data/metal_nut/test/good/000.png")
blurred = gaussian_blur(gray, 5, 1.0)
edges   = canny_edges(blurred)              # automatic thresholds
edges   = canny_edges(blurred, 20, 60)      # or fixed (web sliders)
```

Contract with the team: grayscale `uint8 (H, W)` in, `uint8` out, edge maps contain only 0 and 255.

## Design decisions

**Gaussian and Canny use OpenCV.** Both are standard, well tested functions, so the module wraps them with input validation instead of re-implementing them.

**Canny thresholds are chosen automatically.** The dataset is dark (median gray level 26 of 255). The usual fixed pair 50/150 discards most real edges, so the nut outline stays open and the mask built from it fails. `auto_thresholds` takes percentiles of the image's own gradient strengths (60th and 90th, scaled by 1/4 for the 3x3 Sobel gain).

## Results (115 test images)

"Closed" means: closing the gaps in the edge map and filling the largest contour gives a nut mask with IoU >= 0.9 against an independent Otsu foreground.

| Canny thresholds | Outline closed | Mean IoU |
|---|---|---|
| fixed 50/150 (initial notebook) | 18.3% | 0.275 |
| fixed 10/40 | 89.6% | 0.916 |
| median rule (0.66 / 1.33 x median) | 89.6% | 0.920 |
| **percentile auto (this project)** | **98.3%** | **0.979** |

The result is identical for any percentile pair between 40/85 and 80/95 (`python evaluate_edges.py --grid`).

Known limits:
- Two `color` images score below 0.9. The outline in them is closed; the Otsu reference foreground is what is imprecise there, so the real figure is slightly better than 98.3%.
- The automatic edge map also contains the metal's surface texture inside the nut. This does not affect the outline, because `clean_mask` keeps only the largest external contour, but the edge map looks busy.

## Data

MVTec AD, category `metal_nut` (Bergmann et al., CVPR 2019). Download it from the official page, extract to `raw/metal_nut/`, then run `prepare_data.ipynb`. The nut has four teeth (it is not hexagonal).




## Team Contributions

- **Member 1** — Data preparation, Gaussian smoothing, and Canny edge detection.
- **Member 2** — Morphology, mask cleanup, and defect evaluation. See [Member 2 documentation](README_member2.md).
- **Member 3 — Yahya (Features & Shape)** — ORB vs SURF (mahotas) feature matching with kNN + Lowe ratio 0.75 + RANSAC homography inliers; Hough lines/circles; polygon fitting and shape features; `align_to_reference` and `process()` API for Member 5 integration; 19-image real MVTec metal_nut evaluation with outputs in `outputs/part3/`. Headline results: ORB 217 good matches / 100 inliers, mean about 13.8 ms; SURF (mahotas) 1655 good matches / 227 inliers, mean about 626 ms; inner-hole circle found 19/19; outer circle missing on flip 0/4 (flip flag). See [README_Yahya.md](parts/README_Yahya.md), [Part3_Features_Shape.ipynb](parts/Part3_Features_Shape.ipynb), and [results.json](outputs/part3/results.json).
