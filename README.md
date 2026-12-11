# Smart Part Inspector: Member 1 (data, Gaussian, Canny)

Classical computer-vision pipeline that extracts image features in phases: acquisition & normalization, augmentation & spatial filtering, feature extraction (ORB/SURF, Hough, polygon fitting), pattern recognition & similarity, and integration with a final report. Built on the MVTec AD `metal_nut` dataset.

## Team
- **Member 1 — Mostafa** (`MostafaEno`): Image Acquisition & Normalization (Phase 0.1 + Phase 1.1)
- **Member 2 — Eman** (`EManHEkal159-STudent`): Data Augmentation & Spatial Filtering (Phase 1.2 + Phase 2.1)
- **Member 3 — Yahya** (`Yahya3513`): Feature Extraction (Phase 0.2 + Phase 3)
- **Member 4 — Nourhan** (`yasernora200`): Pattern Recognition & Similarity (Phase 4 + Phase 5)
- **Member 5 — Mohamed** (`alaswadm195-hub`): Integration & Final Reporting (Phase 6)

## Phase 0 Summary ✅
- **Phase 0.1 — Data loading & preprocessing (Mostafa):** image loading, resize to 224×224, normalization, and data augmentation.
- **Phase 0.2 — Feature extraction skeleton (Yahya):** `features_shape.py` with an ORB baseline; delivered in full on `main` — ORB vs real SURF (mahotas) matching, Hough lines/circles, and polygon fitting on 19 MVTec images. See `parts/README_Yahya.md` and `outputs/part3/results.json`.

## Phases
| Phase | Work | Owner | Status |
|---|---|---|---|
| 0 | Setup: data loading + feature skeleton | Mostafa + Yahya | ✅ Done |
| 1 | Acquisition & normalization + augmentation | Mostafa + Eman | In progress |
| 2 | Spatial filtering & frequency domain | Eman | Pending |
| 3 | Feature extraction (ORB/SIFT/SURF, Hough, polygon) | Yahya | Core delivered on main |
| 4 | Pattern recognition (classification, clustering) | Nourhan | Pending |
| 5 | Similarity & retrieval | Nourhan | Pending |
| 6 | Integration, evaluation & final report | Mohamed | Pending |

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

- **Gaussian and Canny use OpenCV.** Both are standard, well tested functions, so the module wraps them rather than reimplementing them. The 5x5 kernel matches the classical recipe and smooths the metal's surface texture without erasing the nut outline; sigma = 1.0 is left as a parameter because the report may want a small sweep.
- **Canny thresholds are chosen automatically.** The dataset is dark (median gray level 26 of 255). The classical fixed thresholds 50/150 keep only the strongest edges and leave the outline open, so morphology and shape features built on it fail. The automatic thresholds are two percentiles (65th and 90th) of the blurred image's gray levels, floored at 3 and 8 so that a very dark image does not get thresholds so low that noise becomes edges. They are computed from the image itself, so the same rule works on the bright MVTec originals and on darker, underexposed variants.

## Results (115 test images)

"Closed" means: closing the gaps in the edge map and filling the largest contour gives a nut mask with IoU > 0.9 against the reference foreground.

| Canny thresholds | Outline closed | Mean IoU |
|---|---|---|
| fixed 50/150 (initial notebook) | 18.3% | 0.275 |
| fixed 10/40 | 89.6% | 0.916 |
| median rule (0.66 / 1.33 x median) | 89.6% | 0.920 |
| **percentile auto (this project)** | **98.3%** | **0.979** |

The result is identical for any percentile pair between 40/85 and 80/95 (`python evaluate_edges.py --sweep`), so the rule is not tuned to this dataset.

Known limits:

- Two `color` images score below 0.9. The outline in them is closed; the Otsu reference foreground is what is wrong (the color defect changes the brightness inside the nut). Against a better reference they would pass.
- The automatic edge map also contains the metal's surface texture inside the nut. This does not affect the outline metrics but will matter if later members count edges directly.

## Data

MVTec AD, category `metal_nut` (Bergmann et al., CVPR 2019). Download it from the official page, extract, and run `prepare_data.ipynb`; it resizes the images to 512x512, checks that every defect image has a matching ground-truth mask, and writes the `data/metal_nut/` folder.

# Smart Part Inspector: Member 1 (data, Gaussian, Canny)

This part prepares the data and provides the two first pipeline stages that every other member builds on.

### 1) Why 224x224?
Resizing the input images to a unified size of 224x224 helps standardize the dataset and makes feature extraction more consistent. Using a fixed input size also helps reduce variation caused by different image dimensions and makes later processing steps easier to apply consistently. In addition, 224x224 is a commonly used size in computer vision and is suitable for extracting stable features from the images.

### 2) Why augmentation?
Data augmentation was used to increase the diversity of the dataset and make the model or feature extraction process more robust to variations in the input images. It helps reduce overfitting and improves generalization by exposing the pipeline to slightly different versions of the same image. In this project, augmentation supports the later stages of feature extraction and similarity analysis by making the extracted features more reliable across different image conditions.

### 3) Why the nut outline must close?
A closed nut outline is important because it allows the system to extract a clear and complete shape from the image. If the outline is broken, the extracted contour may be incomplete, which can lead to inaccurate shape measurements and weaker feature extraction. A closed contour makes it easier to compute shape-related features and compare images in later stages of the project.

### 4) Why grayscale `uint8`?
Using grayscale `uint8` provides a simple and efficient representation of the image for classical computer vision tasks. Many feature extraction and edge detection methods work directly on grayscale images, so converting to grayscale reduces unnecessary complexity while preserving the important structural information. The `uint8` format is standard for image processing libraries and helps keep the pipeline consistent and computationally efficient.

### 5) Project structure
The project structure was organized to separate data preparation, feature extraction, and later processing stages clearly. This makes the workflow easier to understand, maintain, and extend. It also supports teamwork by allowing each member to work on a specific part of the pipeline without affecting the others. A clear structure is important for documenting the project and for integrating all parts into the final system.

## Team Contributions
- **Member 1 — Mostafa:** Morphology, mask cleanup, and defect evaluation: implemented morphological opening/closing, largest-contour mask cleanup, hole filling, and defect-area metrics, plus tests and report figures (`cv_modules/morphology.py`, `tests/test_morphology.py`, `report_figures_m2.py`, `eval_defects.py`).
- **Member 2 — Eman:** 2.5D lighting, shading, and surface normals: implemented lighting/shading simulation, gradient-based normal estimation, and photometric checks on the metal-nut images, with tests and figures (`cv_modules/lighting.py`, `tests/test_lighting.py`, `report_figures_m4.py`, `README_Eman`).
- **Member 3 — Yahya:** ORB shape features and template matching: implemented ORB feature extraction and brute-force descriptor matching against a reference part, plus shape/contour descriptors and tests (`cv_modules/features_shape.py`, `tests/test_features_shape.py`, `report_figures_m3.py`, `parts/README_Yahya.md`).
- **Member 4 — Nourhan:** Data preparation, Gaussian blur, and Canny edge detection: prepared and validated the MVTec `metal_nut` data, implemented the Gaussian/Canny filter stage with automatic percentile thresholds, and added tests and evaluation (`cv_modules/filters.py`, `cv_modules/io_utils.py`, `tests/test_filters.py`, `evaluate_edges.py`).
