"""Evaluate defect detection against the ground-truth masks.

For every test image the script
  1. builds the nut mask (Member 1 edges + Member 2 ``clean_mask``),
  2. aligns the image to ``reference.png`` (rotation stub until Member 3 delivers),
  3. runs ``find_defects`` with the reference, and also without it (fallback),
  4. compares with ``gt/<defect>/XXX_mask.png`` using IoU and Dice.

Image-level quality is the AUC of "defect area ratio" for good vs defective images
(0.5 = no better than chance, 1.0 = perfect separation).

Usage:  python eval_defects.py [--csv outputs/defect_eval.csv]
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from cv_modules import canny_edges, gaussian_blur, list_images, load_gray
from cv_modules.align_stub import align_by_rotation, back_to_original
from cv_modules.io_utils import DATA_ROOT
from cv_modules.morphology import clean_mask, defect_area_ratio, find_defects

CATEGORIES = ("bent", "color", "flip", "scratch")


def nut_mask(gray: np.ndarray) -> np.ndarray:
    return clean_mask(canny_edges(gaussian_blur(gray, 5, 1.0)))


def iou_dice(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    p, g = pred > 0, gt > 0
    inter, union = (p & g).sum(), (p | g).sum()
    total = p.sum() + g.sum()
    return (float(inter / union) if union else 1.0,
            float(2 * inter / total) if total else 1.0)


def auc(scores: np.ndarray, is_defect: np.ndarray) -> float:
    pos, neg = scores[is_defect], scores[~is_defect]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def load_gt(category: str, path: Path) -> np.ndarray:
    if category == "good":
        return np.zeros((512, 512), np.uint8)
    return load_gray(DATA_ROOT / "gt" / category / f"{path.stem}_mask.png")


def run(data_root: Path = DATA_ROOT):
    ref = load_gray(data_root / "reference.png")
    ref_mask = nut_mask(ref)
    rows = []
    for p in list_images(data_root / "test"):
        cat = p.parent.name
        gray = load_gray(p)
        mask = nut_mask(gray)
        aligned, aligned_mask, m, ncc = align_by_rotation(gray, mask, ref, ref_mask)
        d_ref = back_to_original(find_defects(aligned, aligned_mask, ref, ref_mask), m)
        d_single = find_defects(gray, mask)
        gt = load_gt(cat, p)
        i_r, d_r = iou_dice(d_ref, gt)
        i_s, d_s = iou_dice(d_single, gt)
        rows.append({
            "image": f"{cat}/{p.name}", "category": cat, "ncc": ncc,
            "iou_ref": i_r, "dice_ref": d_r, "area_ref": defect_area_ratio(d_ref, mask),
            "iou_single": i_s, "dice_single": d_s, "area_single": defect_area_ratio(d_single, mask),
        })
    return rows


def summarize(rows) -> None:
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r)
    is_def = np.array([r["category"] != "good" for r in rows])
    print(f"{'defect':8s} {'n':>3s} | {'IoU':>6s} {'Dice':>6s} {'AUC':>5s} | "
          f"{'IoU':>6s} {'Dice':>6s} {'AUC':>5s} | {'NCC':>5s}")
    print(f"{'':8s} {'':>3s} | {'with reference':^19s} | {'single image':^19s} |")
    for c in CATEGORIES:
        rs = by[c]
        sel = np.array([r["category"] in (c, "good") for r in rows])
        a_ref = auc(np.array([r["area_ref"] for r in rows])[sel], is_def[sel])
        a_one = auc(np.array([r["area_single"] for r in rows])[sel], is_def[sel])
        print(f"{c:8s} {len(rs):3d} | {np.mean([r['iou_ref'] for r in rs]):6.3f} "
              f"{np.mean([r['dice_ref'] for r in rs]):6.3f} {a_ref:5.2f} | "
              f"{np.mean([r['iou_single'] for r in rs]):6.3f} "
              f"{np.mean([r['dice_single'] for r in rs]):6.3f} {a_one:5.2f} | "
              f"{np.mean([r['ncc'] for r in rs]):5.2f}")
    g = by["good"]
    print(f"{'good':8s} {len(g):3d} | false-alarm area: with reference "
          f"{np.mean([r['area_ref'] for r in g]) * 100:.2f}% of the nut, single image "
          f"{np.mean([r['area_single'] for r in g]) * 100:.2f}%  | NCC {np.mean([r['ncc'] for r in g]):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_ROOT))
    ap.add_argument("--csv", default=str(Path(__file__).parent / "outputs" / "defect_eval.csv"))
    args = ap.parse_args()
    rows = run(Path(args.data))
    summarize(rows)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("per-image results:", args.csv)


if __name__ == "__main__":
    main()
