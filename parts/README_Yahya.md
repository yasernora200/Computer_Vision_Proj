# README — Yahya (Member 3: Features & Shape)

Pattern Recognition / Computer Vision project — MVTec AD `metal_nut` defect inspection.

## Yahya's task

Member 3 is responsible for the **features and shape** stage:

1. Match a query nut image against one fixed good reference image using **ORB vs SURF**.
2. Compare the two methods by speed and by an accuracy proxy (RANSAC homography inliers).
3. Detect **Hough lines and circles** on the query image.
4. Fit a **polygon** to the nut contour and compute shape features.
5. Export numeric results and figures that Member 5 can use in the pipeline and report.

## What Yahya did

- Built the first Part 3 notebook (`part3_features_shape.ipynb`) with ORB matching, Lowe-ratio filtering, affine/RANSAC verification, and a synthetic 30° rotation test. In that controlled test the recovered angle was **29.989°** with **812 inliers out of 830** good matches and a mean pixel error of **0.175 px**.
- Solved the SURF availability problem: standard OpenCV wheels exclude SURF for patent reasons, so the notebook used **real SURF through `mahotas`** instead of reporting SIFT as SURF.
- Completed the runnable Member 3 module with a fixed comparison protocol:
  - grayscale → resize to 512×512 → Gaussian blur (5×5, σ=1.0) for matching;
  - matching direction fixed to **query → reference**;
  - kNN (k=2) + Lowe ratio 0.75 for both ORB and SURF;
  - RANSAC homography inliers as the accuracy proxy;
  - runtime measured for extraction + matching + RANSAC.
- Implemented `align_to_reference(query, reference, method="SURF")`, the real SURF/ORB + homography alignment API that replaces the temporary `cv_modules/align_stub.py` stand-in expected by Member 2's morphology code.
- Implemented two-pass Hough circle detection for the metal nut:
  - inner hole: radius 45–95;
  - outer ring: radius 140–240;
  - Hough lines from Canny edges (50/150, L2 gradient).
- Implemented polygon fitting with `approxPolyDP`, plus circularity and radial-deviation shape features for this round part.
- Ran the fixed real-data evaluation: reference `good/000.png`, 3 good controls, and 4 images from each defect class (`bent`, `color`, `flip`, `scratch`) — **19 query runs** total.
- Exported Member 5-ready outputs: `outputs/part3/results.json`, `outputs/part3/summary_by_class.csv`, and representative figures under `outputs/part3/figures/`.

## Files added / structure fixed

The repository already had Member 1/2 work in `cv_modules/`, while `TASKS.md` expected a `parts/part3_features_shape.py` entry point. Part 3 now satisfies both structures:

| Path | Purpose |
|---|---|
| `cv_modules/features_shape.py` | Importable Part 3 core used by the pipeline (`process`, `align_to_reference`, `run_dataset`, matching, Hough, polygon). |
| `cv_modules/__init__.py` | Updated exports so Member 3 functions are available from `cv_modules` like Member 1/2 functions. |
| `parts/part3_features_shape.py` | Member 3 CLI wrapper promised by `TASKS.md`; re-exports the core API. |
| `parts/run_part3_real.py` | Reproducible 19-image real-data evaluation runner. |
| `parts/Part3_Features_Shape.ipynb` | Executed notebook with the synthetic check, real-data run, charts, figures, and findings. |
| `parts/README_Yahya.md` | This file: Yahya's Member 3 contribution and handoff notes. |
| `outputs/part3/results.json` | Aggregate Member 5-facing results for all 19 runs. |
| `outputs/part3/summary_by_class.csv` | Per-class ORB vs SURF and shape summary table. |
| `outputs/part3/figures/` | Representative match/Hough/polygon figures. |
| `tests/test_features_shape.py` | Synthetic pytest coverage for polygon features, Hough hole detection, alignment, and the Member 5 `process` record. |

## How to run

Install dependencies (the repository `requirements.txt` now includes `mahotas` for real SURF):

```bash
pip install -r requirements.txt
```

Run one pair:

```bash
python parts/part3_features_shape.py \
  --reference data/metal_nut/test/good/000.png \
  --query data/metal_nut/test/bent/000.png \
  --out-dir outputs/part3/bent_000
```

Run the full 19-image evaluation:

```bash
python parts/run_part3_real.py --data-dir data/metal_nut/test --out-dir outputs/part3
```

Member 5 can also import the stage directly:

```python
from cv_modules.features_shape import align_to_reference, process

alignment = align_to_reference("data/metal_nut/test/bent/000.png", "data/metal_nut/test/good/000.png")
print(alignment["n_inliers"], alignment["inlier_ratio"])

record = process("data/metal_nut/test/good/000.png", "data/metal_nut/test/flip/000.png")
print(record["matching"])
print(record["hough"]["outer_circle_missing"])
print(record["polygon"])
```

## Results summary

Reference: `good/000.png`. Queries: 3 good controls + 4 images per defect class.

| Class | Method | Mean good matches | Mean inliers | Mean inlier ratio | Mean runtime |
|---|---|---:|---:|---:|---:|
| good | ORB | 17.0 | 9.3 | 0.544 | 14.2 ms |
| good | SURF (mahotas) | 91.0 | 14.0 | 0.152 | 637.6 ms |
| bent | ORB | 9.0 | 4.5 | 0.513 | 13.9 ms |
| bent | SURF (mahotas) | 90.0 | 10.3 | 0.111 | 624.5 ms |
| color | ORB | 13.0 | 5.5 | 0.360 | 16.5 ms |
| color | SURF (mahotas) | 92.3 | 14.8 | 0.159 | 625.2 ms |
| flip | ORB | 3.0 | 1.0 | 0.143 | 9.9 ms |
| flip | SURF (mahotas) | 65.8 | 8.0 | 0.125 | 619.6 ms |
| scratch | ORB | 16.5 | 7.0 | 0.352 | 14.8 ms |
| scratch | SURF (mahotas) | 97.5 | 13.3 | 0.136 | 628.2 ms |

Across all 19 runs, ORB produced **217** good matches and **100** inliers in about **13.8 ms** per pair on average. SURF produced **1655** good matches and **227** inliers in about **626.5 ms** per pair on average. ORB is therefore roughly **45× faster**, while SURF finds more matches and more absolute inliers but with a lower inlier ratio because its match denominator is much larger.

Shape findings:

| Class | Hole circle | Outer circle | Mean circularity | Mean radial std ratio |
|---|---|---|---:|---:|
| good | 3/3 | 3/3 | 0.633 | 0.111 |
| bent | 4/4 | 4/4 | 0.587 | 0.126 |
| color | 4/4 | 4/4 | 0.606 | 0.119 |
| flip | 4/4 | 0/4 | 0.600 | 0.118 |
| scratch | 4/4 | 4/4 | 0.625 | 0.111 |

## Findings for Member 5 and the report

- **ORB is the speed winner.** It is suitable when runtime matters.
- **SURF is the match-count winner.** It finds many more candidate matches and more absolute RANSAC inliers, especially on flip images where ORB nearly collapses.
- Do not judge accuracy by inlier ratio alone: SURF's ratio is lower mainly because it returns far more good matches. Report good matches, inliers, ratio, and runtime together.
- **Flip flag:** the outer Hough circle is missing in all 4 flip images and present in all other classes. Member 5 can use `hough.outer_circle_missing` as a simple flip indicator.
- **Localisation:** the inner-hole circle is found in all 19 runs, so it is a reliable centre/localisation feature.
- **Bent shape signal:** bent nuts have the lowest circularity (0.587 vs 0.633 for good) and the highest radial deviation (0.126 vs 0.111). Polygon vertex count saturates around 12 and does not separate defect types by itself.

## Data and honesty notes

- The uploaded evaluation was generated from the local MVTec AD `metal_nut` test mirror (reference + 19 query images, resized to 512×512) because the repository `data/metal_nut` folder currently contains only `reference.png`. When the full test split is committed under `data/metal_nut/test`, rerun `parts/run_part3_real.py` with that path.
- Reference and query images are different physical nuts. Homography inliers therefore measure cross-instance descriptor robustness, not final classification accuracy. This limitation should be stated in the report.
- SURF here is real SURF through `mahotas`. It is not bit-identical to OpenCV's patented SURF implementation, but it implements the SURF detector/descriptor and avoids mislabelling SIFT as SURF.
- Match figures draw RANSAC inliers only, so they show geometrically consistent matches rather than every Lowe-ratio candidate.
