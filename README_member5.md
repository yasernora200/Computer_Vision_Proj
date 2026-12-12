# Smart Part Inspector — Member 5 / Vision Lab V6

Local academic Flask interface and integration adapter. This archive only contains Member 5 files. It requires team commit `2213690a` or later with `cv_modules/lighting_3d.py`.

## Windows run

From the existing repository and Python 3.12 virtual environment:

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt -r requirements-member5.txt
.\.venv\Scripts\python.exe -m pytest -q -rs tests
.\.venv\Scripts\python.exe run_member5.py
```

First place the authorized calibrated model using `prepare_member5.ps1` (see DEPLOY_MEMBER5.md). Open http://127.0.0.1:5000/ and inspect a reference sample or a local dataset image. No Open3D dependency is required by the actual Part 4 implementation. Full MVTec data are needed for real-data evaluation, not for the reference smoke test.

## V3

- Retains V2 landing, pipeline replay, comparisons, actual ORB/SURF/Hough/polygon output, defect overlays, experimental decision threshold, analytics and presentation.
- `member5_mesh.py` calls Eman's `build_height_mesh`, `shade_directional`, `shade_point`, `shade_spot` and `export_ply` directly, without modifying those functions. The aligned image and its defect mask share a coordinate frame; otherwise raw grayscale is used without a defect-depth adjustment. Default `step=2`, `z_scale=40` and `defect_depth=15` are unchanged.
- WebGL 2 indexed mesh with actual RGB vertex colors, orbit, zoom, solid/wire/points, auto-rotate and fullscreen. No additional browser shading is applied. WebGL 2 is required for visual rendering, but stats and PLY export remain available without it.
- `/api/inspect` returns little-endian binary buffers as base64 (positions float32, indices uint32, colors uint8), geometry metrics, and a mesh job identifier. `/api/relight` calls team illumination with validated parameters; `/api/mesh/ply` calls the original PLY exporter. Four most recent meshes are cached in server memory; restart or eviction requires reinspection. Browser controls use team defaults and retain the last successfully applied light for export.
- The presentation and printable report show the current viewport snapshot and mesh statistics when available. JSON export includes metadata, not raw geometry.
- Geometry is an intensity-derived 2.5D relief over the image grid, not measured depth or physical dimensions. Lighting uses the fixed view vector in Member 4's functions; orbit changes the display, not the lighting camera. Member 4's documented batch metrics were derived from synthetic examples, not a real defect dataset.
- The defect-area score remains within the aligned part mask. The experimental decision threshold is optional and uncalibrated. A valid homography alone does not establish accurate registration. No production quality certification is claimed.

## Verification

Run the included Member 5 tests on the actual repository. The new tests verify geometry counts, real illumination changes, serialization, PLY export, validation and API responses. This build environment lacks the installed team modules and Flask/Mahotas, so a full actual integration run remains to be performed in the team environment. Frontend and adapter checks performed during packaging are described in the accompanying chat.

## V4 — Member 5 display improvements

- Full height map remains the default. Isolated part is an optional visibility filter sampled from the existing Member 2 mask, with an estimated hole cut out from the first valid Member 3 Hough circle when available. The mask is transformed into the same frame as the mesh. It can be imperfect; no new geometry is reconstructed. Original vertex positions, normals, faces, statistics, shading and PLY export are unchanged.
- Sparse wire grid is a display subset of original grid edges; spacing 1 draws actual triangle edges. Point size and camera presets are display-only. XYZ axes, ground grid and schematic light guides do not affect illumination. The elevation palette uses original z values; it is not a depth or damage measurement.
- Comparison requests all three team default lighting configurations for the same mesh, captures the same camera view in full-grid solid mode and restores the user's display. PNG export saves the viewport. The original fixed view vector in team lighting remains unchanged.
- V4 replaces only Member 5 files. Syntax checks and browser tests with simulated responses were performed; actual WebGL rendering and team-integrated tests require verification on the target machine.


## V5 — rigid registration integration

- The 40-image training-only comparison favored the existing team `align_stub.align_by_rotation` function (40/40 valid, mean mask IoU 0.9781, mean apparent defect area 2.86%). V5 uses this rigid rotation + translation for reference-based scoring; the existing ORB/SURF/Hough/polygon lab remains unchanged and independent.
- The registration adapter rejects empty masks, non-rigid or nonfinite transforms, undefined correlation and mask overlap below a fixed 0.50 sanity floor. This is not a learned defect threshold. Low registration quality is unscored, not automatically good/defective. The `homography` field retains a 3x3 query-to-reference matrix for compatibility; `transform_type` is `rigid_affine`. Registration has no feature inliers; those remain in `features.matching`.
- The defect map, overlay, isolated mask and mesh share reference coordinates; inverse transform maps defects back to the query for evaluation. The interface reports mask IoU, not classification accuracy. A high overlap does not establish good surface registration or defect detection.
- `member5_benchmark.py` calibrates the 95th percentile on a deterministic 40-image training subset then evaluates the 115 held-out test images. No test scores are used for calibration. The reference itself can be in the training subset. Calibration and test files are written outside the repository. Run `python member5_benchmark.py` from the repository root. The web threshold remains optional/experimental until evaluated; no automatic threshold is set.

## V6 — multi-feature experiment and release preparation

The optional normal-only model uses 120 normal training images to fit robust patch and fusion statistics and 100 separate normal training images for the 95th-percentile threshold. Five features: grayscale defect area, shape mismatch, correlation loss, LAB chromatic difference, local texture. Score is the maximum robust standardized feature; it is unitless, not a probability. Model threshold from the recorded run: 4.316491407707009. V5 area threshold: 5.714906680947056 percent (optional, separate). The V6 display uses its own original BGR reference decode and rigid alignment to reproduce the offline experiment rather than using V5's potentially different grayscale decoding. No change to V5 defect maps, team algorithms, or 2.5D mesh. The API's displayed processing time now includes V6 scoring but not response serialization.

### Observed developmental evaluation (115 MVTec AD metal_nut test images)

| Metric | V5 | V6 |
|---|---:|---:|
| Accuracy | 48.70% | 61.74% |
| Precision | 97.22% | 98.04% |
| Recall | 37.63% | 53.76% |
| F1 | 54.26% | 69.44% |
| Coverage | 100% | 100% |
| TP / TN / FP / FN | 35 / 21 / 1 / 58 | 50 / 21 / 1 / 43 |

V6: 21/22 good classified correctly; 10/25 bent, 14/22 color, 23/23 flip, 3/23 scratch detected. V5 mean defect localization IoU = 0.1376 over 93 defective images. V6 classification only; no localization improvement measured. Same test set inspected during development; not independent validation. Not suitable for certified industrial quality decisions. V5 end-to-end pipeline mean 2166 ms on developer machine; V6 offline feature timing not comparable. 70 tests passed on developer Windows environment before this release patch. Re-run tests and parity after applying it. New model file must be supplied locally, not committed by default.

- `member5_v6_experiment.py`: original reproducibility script; requires prepared full dataset, run from root. Writes model and CSV outside repository. No retraining needed for existing model.
- `prepare_member5.ps1`: validate and copy existing model locally; SHA256 check and local Git exclusion.
- `run_member5.py`: portable launcher, `--production` for single-process Waitress behind reverse proxy; no hardcoded Windows paths.
- `verify_member5_parity.py`: compares actual Flask inspection scores with original saved CSV; five images by default or all 115 with `--all`.
- `DEPLOY_MEMBER5.md` and `deploy_member5/`: release checks, server and HTTPS subdomain templates. Review license and security before any publication. No server/domain configured by this patch.
