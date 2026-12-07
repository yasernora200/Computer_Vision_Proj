# Pattern Recognition — Tasks

Team: Eman, Nourhan (yasernora200), Yahya (Yahya3513), Mostafa (MostafaEno), Mohamed.

- [x] Member 1 — Nourhan (filters/data): move notebook functions into `parts/part1_filters.py`, add README section and requirements. Data preparation and Gaussian/Canny notebooks are already done.
- [x] Member 2 — Mostafa (morphology): `parts/part2_morphology.py` — opening/closing, noise removal, defect masks. Member 2 work already started in `cv_modules/morphology.py`.
- [x] Member 3 — Yahya (features/shape): `parts/part3_features_shape.py` — SURF vs ORB matching, Hough lines/circles, polygon fitting, with speed/accuracy comparison on real MVTec images. Done: entry point `parts/part3_features_shape.py` with the importable core in `cv_modules/features_shape.py`; outputs in `outputs/part3/`; notebook done at `parts/Part3_Features_Shape.ipynb`; `align_to_reference` replaces the `align_stub` placeholder.
- [ ] Member 4 — Eman (3D/lighting): `parts/part4_3d_lighting.py` — 2.5D height-map mesh, point/directional/spot lighting, .ply export.
- [ ] Member 5 — Mohamed (integration): `web/app.py` + `pipeline.py`, results analysis and final report.
- [ ] Agree the 2.5D interpretation with the supervisor.
- [ ] Run on real MVTec images and record SURF vs ORB speed/accuracy. Part 3 was run on 19 real MVTec images with ORB vs SURF (mahotas); results in `outputs/part3/results.json`.
- [ ] Convert each part to a Jupyter notebook with outputs. Part 3 notebook is done (`parts/Part3_Features_Shape.ipynb`).

GitHub issues: #1 Member 1, #2 Member 2, #3 Member 3, #4 Member 4, #5 Member 5, #6 supervisor agreement.
