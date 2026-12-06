"""Measure how well the edge map outlines the nut.

Idea: if Canny finds a *closed* outline, then closing the gaps and filling the
largest contour gives a solid nut mask. We compare that mask with an independent
foreground (Otsu threshold on the gray image, the nut is brighter than the black
background) using IoU. IoU >= 0.9 counts as "outline closed".

Usage:
    python evaluate_edges.py                  # compare the three methods
    python evaluate_edges.py --grid           # sweep the auto percentiles
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import cv2
import numpy as np

from cv_modules import canny_edges, gaussian_blur, list_images, load_gray
from cv_modules.filters import auto_thresholds
from cv_modules.io_utils import DATA_ROOT

CLOSED_IOU = 0.9


def largest_filled_contour(binary: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(binary)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return out


def reference_foreground(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, m = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return largest_filled_contour(m)


def mask_from_edges(edges: np.ndarray, close: int = 7) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
    return largest_filled_contour(cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    return float((a & b).sum() / max((a | b).sum(), 1))


def median_auto(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    med = float(np.median(gray))
    return cv2.Canny(gray, int(max(0, (1 - sigma) * med)),
                     int(min(255, (1 + sigma) * med)), L2gradient=True)


def evaluate(name: str, edge_fn, images, refs, cats, close: int = 7) -> dict:
    scores = np.array([iou(mask_from_edges(edge_fn(g), close), r)
                       for g, r in zip(images, refs)])
    by_cat = defaultdict(list)
    for c, s in zip(cats, scores):
        by_cat[c].append(s >= CLOSED_IOU)
    row = {"name": name, "closed": float((scores >= CLOSED_IOU).mean() * 100),
           "mean_iou": float(scores.mean()),
           "by_cat": {c: float(np.mean(v) * 100) for c, v in sorted(by_cat.items())}}
    cats_txt = "  ".join(f"{c}:{v:3.0f}%" for c, v in row["by_cat"].items())
    print(f"{name:34s} closed={row['closed']:5.1f}%  meanIoU={row['mean_iou']:.3f}  | {cats_txt}")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_ROOT))
    ap.add_argument("--grid", action="store_true")
    args = ap.parse_args()

    paths = list_images(f"{args.data}/test")
    images = [load_gray(p) for p in paths]
    refs = [reference_foreground(g) for g in images]
    cats = [p.parent.name for p in paths]
    print(f"{len(images)} test images, median gray level "
          f"{np.median([np.median(g) for g in images]):.0f}/255\n")

    blur = lambda g: gaussian_blur(g, 5, 1.0)
    if args.grid:
        for lo in (40, 50, 60, 70, 80):
            for hi in (85, 88, 90, 92, 95):
                if lo < hi:
                    evaluate(f"auto percentiles {lo}/{hi}",
                             lambda g, lo=lo, hi=hi: canny_edges(blur(g), *auto_thresholds(blur(g), lo, hi)),
                             images, refs, cats)
        return

    evaluate("fixed 50/150 (original notebook)", lambda g: canny_edges(blur(g), 50, 150),
             images, refs, cats)
    evaluate("fixed 10/40", lambda g: canny_edges(blur(g), 10, 40), images, refs, cats)
    evaluate("median rule (0.66*med, 1.33*med)", lambda g: median_auto(blur(g)),
             images, refs, cats)
    evaluate("percentile auto (this project)", lambda g: canny_edges(blur(g)),
             images, refs, cats)


if __name__ == "__main__":
    main()
