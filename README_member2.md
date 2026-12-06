# Member 2: morphology, nut mask, defect detection

Requires Member 1's modules (`cv_modules/filters.py`, `io_utils.py`) and `data/metal_nut/reference.png`.

```
cv_modules/morphology.py   clean_mask, find_defects, skeleton, thin, thicken, endpoints, ...
cv_modules/align_stub.py   temporary rotation alignment until Member 3 delivers align_to_reference
tests/test_morphology.py   27 tests (pytest)
eval_defects.py            IoU / Dice / AUC per defect type, writes outputs/defect_eval.csv
report_figures_m2.py       8 figures for the report -> outputs/m2_fig*.png
```

```bash
python -m pytest -q tests      # 48 passed (Member 1 + Member 2)
python eval_defects.py         # table below, ~30 s
python report_figures_m2.py    # figures
```

## API

| Function | In | Out |
|---|---|---|
| `clean_mask(edges)` | Canny edge map | nut mask, 0 / 255 |
| `find_defects(gray, mask, reference=None, ref_mask=None)` | image + its mask (aligned to the reference when one is given) | defect map, 0 / 255 |
| `skeleton(mask)` | mask | 1-pixel skeleton, 0 / 255 |
| `structuring_element`, `thin`, `thicken`, `endpoints`, `hit_or_miss`, `defect_area_ratio` | | report helpers |

Use in `pipeline.run` (replace the stub by Member 3's `align_to_reference` when ready):

```python
ref       = load_gray("data/metal_nut/reference.png")
ref_mask  = clean_mask(canny_edges(gaussian_blur(ref)))
mask      = clean_mask(canny_edges(gaussian_blur(gray)))
aligned, aligned_mask, M, ncc = align_by_rotation(gray, mask, ref, ref_mask)   # stub
defects   = find_defects(aligned, aligned_mask, ref, ref_mask)                 # reference mode
```

The defect map is in the reference frame. `back_to_original(defects, M)` maps it back onto the photo.

## How it works

* **Nut mask.** Dilate the one-pixel edges, close the gaps, fill the largest outer contour, erode back, open. The outline closes on 98.3% of the 115 test images (IoU >= 0.9 against an independent Otsu foreground). Gaps up to about 4 px in the edge line are bridged.
* **Defects with a reference.** After alignment, the image is brightness-matched to the reference (median / MAD), blurred, and subtracted. Regions are kept by hysteresis (a pixel above 70 gray levels, grown to everything connected above 40) and cleaned by opening. Parts of the outline that differ from the reference outline (bent or missing tooth) are added with an XOR + opening.
* **Defects without a reference.** Multi-scale top-hat / bottom-hat (kernels 15, 31, 61), each pixel compared with the pixels at the same distance from the nut centre. No alignment needed, but weak (see results).
* **Skeleton, thickening, Hit-or-Miss.** Thinning is implemented as `A - HitOrMiss(A, B)` over 8 rotated kernels until nothing changes. Thickening is thinning of the complement. Endpoints use 8 Hit-or-Miss kernels.

## Results (115 test images, `python eval_defects.py`)

| Defect | n | IoU | Dice | AUC | IoU single image |
|---|---|---|---|---|---|
| bent | 25 | 0.220 | 0.352 | 0.87 | 0.025 |
| color | 22 | 0.110 | 0.184 | 0.69 | 0.056 |
| flip | 23 | 0.147 | 0.256 | 0.99 | 0.025 |
| scratch | 23 | 0.062 | 0.108 | 0.67 | 0.017 |

On the 22 good images the false-alarm area is 3.0% of the nut with the reference (1.6% single image). AUC is the chance that a defective image has a larger defect area than a good one (0.5 = chance).

## Why the numbers are modest (for the report)

1. **The surface is textured metal.** Its natural texture varies as much as many defects, so a single-image top-hat finds texture everywhere. Without a reference, IoU is 0.02 to 0.06 and the image-level AUC is close to chance for bent and scratch. The reference removes the texture that every nut shares.
2. **The kernel must be larger than the defect.** The color spots are about 35 px wide: bottom-hat with k=15 does not see them, k=61 does (figure 4).
3. **Bent is a shape defect.** Part of its ground truth lies outside the nut outline (where the tooth should be), so only the outline comparison can find it.
4. **Scratches are faint** and thin. Pixel-level IoU on a thin region is very sensitive to a one or two pixel offset.
5. **Flip.** The whole nut is the ground truth (48% of the image). Its detection works through alignment: the correlation with the reference is 0.50 for flipped nuts against 0.77 for the others, so Member 3's `n_inliers` check will mark them `match_failed`.
6. **The alignment here is a stub** (rotation and translation). Member 3's homography will be more accurate, which should raise these numbers.

Thresholds (70 / 40) trade detection against false alarms: 80 / 45 gives 1.6% false alarms and bent IoU 0.28, but lower color and scratch scores.

## Other measurements

* Thickening vs dilation (figure 7): two blobs 6 px apart stay two parts under thickening and become one under dilation with a 9x9 element.
* Skeleton endpoints on the 22 good images: 8 to 17 on the raw mask (bumps in the outline create short branches), 6 to 9 on a smoothed mask. The 8 expected endpoints are the corners of the 4 teeth.
