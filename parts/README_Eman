# README — Eman (Member 4: 2.5D Height-Map & Phong Lighting)

Coursework project in Computer Vision & Pattern Recognition — surface height-map reconstruction and illumination analysis on MVTec AD `metal_nut`.

## Scope and responsibilities

For the 4th part of the project, my responsibility covers **2.5D height-map mesh construction and Phong lighting evaluation**:

* Build a 2.5D elevation surface $Z(x, y)$ and triangular mesh (`vertices`, `faces`, `normals`, and 3D surface area) from `512×512` grayscale images with optional reference alignment and defect-mask depth adjustment.
* Evaluate per-vertex illumination across three Phong lighting configurations: **Directional**, **Point** (distance-attenuated), and **Spot** (cone-attenuated with smooth inner/outer angular transition).
* Export ASCII `.ply` 3D meshes (including optional vertex normals) and produce `2×3` comparison charts (`lighting_comparison.png`).
* Execute batch runs across `good`, `bent`, `color`, `flip`, and `scratch` to generate `results.json`, `summary_by_class.csv`, and representative 3D/visual outputs for downstream integration and reporting.

## Work completed

* Updated and verified `cv_modules/lighting_3d.py`, fixing newline formatting inside `export_ply` so `.ply` headers, vertex/normal/color entries, and face indices serialize cleanly.
* Standardized the image-to-mesh pipeline (`512×512` grayscale -> optional `align_to_reference` -> `5×5` Gaussian smoothing with `σ=1.2` -> grid sampling with `step=2`, yielding `256×256` = `65,536` vertices and `130,050` faces).
* Ran and validated `parts/Part4_3D_Lighting.ipynb` in Google Colab for both single-sample inspection (`mesh_directional.ply` around `6115.9 KB`) and multi-class evaluation in `outputs/part4/`.

## Execution guide

From the root directory `Computer_Vision_Proj`, install dependencies:

```bash
pip install -r requirements.txt
```

Run `parts/Part4_3D_Lighting.ipynb` in Colab, or invoke `process` and `run_dataset` directly from Python:

```python
from cv_modules.lighting_3d import process, run_dataset

single_out = process(
    query="data/metal_nut/scratch/000.png",
    reference="data/metal_nut/good/000.png",
    out_dir="outputs/part4/single_run",
    image_name="scratch/000.png",
    defect_type="scratch",
    export_all_ply=True,
)

batch_summary = run_dataset("data/metal_nut", out_dir="outputs/part4", representative_exports=True)
```

## Summary of outputs

Reference image: `good/000.png` (`step=2`, `z_scale=40.0`). Batch evaluation covers `good` (`001`–`003`) plus `4` samples each in `bent`, `color`, `flip`, and `scratch` (`19` total images).

| Class | Sample count | Mean `z_std` | Mean 3D Area | Directional lum | Point lum | Spot lum | Avg runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `good` | 3 | — | 314601.0 | 0.664 | 0.3971 | 0.1481 | 951.5 ms |
| `bent` | 4 | 7.4465 | 311916.5 | 0.6646 | — | — | — |
| `color` | 4 | — | ~306600.0 | ~0.671 | ~0.402 | ~0.151 | — |
| `flip` | 4 | — | ~313053.9 | ~0.665 | ~0.397 | ~0.148 | — |
| `scratch` | 4 | — | ~316718.3 | ~0.662 | ~0.396 | ~0.147 | — |

* Across all 19 processed images, mesh resolution stayed fixed at `65,536` vertices and `130,050` faces, while surface area and height variation (`z_std`) shifted with intensity and geometric changes.
* Average luminance is consistently highest under directional light (~`0.662`–`0.679`), moderate under point light (~`0.395`–`0.406`), and lowest under spot light (~`0.147`–`0.154`) due to angular cone falloff (`smoothstep`) and distance attenuation (`attenuation_ref=240.0`).
* Initial execution on the first image includes setup/alignment overhead (~`2.4`–`3.8 s`), whereas later images in the same run complete in roughly `129`–`243 ms`.

## Notes for integration and reporting

* **Mesh stability:** Using `step=2` on `512×512` inputs keeps vertex (`65,536`) and triangle (`130,050`) counts uniform while exposing relief and area differences across classes.
* **Illumination behavior:** Directional shading keeps broad surface details visible, whereas point and spot lighting highlight local falloff and darker regions (`shadow_ratio` peaks in spot mode).
* **Generated artifacts:** Downstream modules and the final report can consume `outputs/part4/results.json`, `outputs/part4/summary_by_class.csv`, `lighting_comparison.png`, and exported `.ply` meshes (`mesh_directional.ply`, `mesh_point.ply`, `mesh_spot.ply`).

## Dataset note

* Currently, `data/metal_nut` in the repository contains `reference.png` rather than the full MVTec AD `metal_nut` test set. To execute the 19-image run in Colab, `good/000.png`–`003.png` and four images per defect class (`bent`, `color`, `flip`, `scratch`) were generated locally from the reference image so `run_dataset` could produce `results.json` and `summary_by_class.csv`.
* Once the full MVTec AD `metal_nut` images are placed in `data/metal_nut`, re-run `run_dataset` to replace synthetic-derived metrics with real dataset measurements.
