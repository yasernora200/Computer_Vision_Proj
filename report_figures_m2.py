"""Figures for Member 2's part of the report, written to ./outputs.

    python eval_defects.py          # writes outputs/defect_eval.csv (needed for fig 8)
    python report_figures_m2.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cv_modules import canny_edges, gaussian_blur, load_gray  # noqa: E402
from cv_modules.align_stub import align_by_rotation, back_to_original  # noqa: E402
from cv_modules.io_utils import DATA_ROOT  # noqa: E402
from cv_modules.morphology import (clean_mask, endpoints, find_defects, skeleton,  # noqa: E402
                                   structuring_element, thicken)
from eval_defects import iou_dice, load_gt, nut_mask  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)


def show(ax, img, title, cmap="gray"):
    ax.imshow(img, cmap=cmap, vmin=0, vmax=255 if img.ndim == 2 else None)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def overlay(gray, mask, color=(255, 0, 0)):
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    out[mask > 0] = color
    return out


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110)
    plt.close(fig)


# 1 ---------------------------------------------------------------------------
def fig_structuring_elements():
    fig, axes = plt.subplots(3, 3, figsize=(6.5, 6.5))
    for r, shape in enumerate(("rect", "ellipse", "cross")):
        for c, size in enumerate((3, 5, 9)):
            show(axes[r, c], structuring_element(shape, size) * 255, f"{shape} {size}x{size}")
    fig.suptitle("Structuring elements (white = part of the element)")
    save(fig, "m2_fig1_structuring_elements.png")


# 2 ---------------------------------------------------------------------------
def fig_basic_operations():
    img = np.zeros((120, 120), np.uint8)
    cv2.rectangle(img, (25, 30), (95, 90), 255, -1)
    rng = np.random.default_rng(3)
    for _ in range(35):                                   # salt noise outside
        y, x = rng.integers(0, 120, 2)
        if img[max(y - 6, 0):y + 7, max(x - 6, 0):x + 7].sum() == 0:
            img[y, x] = 255
    for _ in range(25):                                   # pepper holes inside
        y, x = rng.integers(35, 85, 2), rng.integers(30, 90, 2)
        img[y[0], x[0]] = 0
    se = structuring_element("ellipse", 3)
    ops = {
        "input (salt noise + holes)": img,
        "dilation: grows white": cv2.dilate(img, se),
        "erosion: shrinks white": cv2.erode(img, se),
        "opening = erode, dilate\n(removes specks)": cv2.morphologyEx(img, cv2.MORPH_OPEN, se),
        "closing = dilate, erode\n(fills holes)": cv2.morphologyEx(img, cv2.MORPH_CLOSE, se),
    }
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    for ax, (t, im) in zip(axes, ops.items()):
        show(ax, im, t)
    save(fig, "m2_fig2_basic_operations.png")


# 3 ---------------------------------------------------------------------------
def fig_clean_mask():
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    for r, (cat, name) in enumerate([("good", "000.png"), ("bent", "000.png")]):
        gray = load_gray(DATA_ROOT / "test" / cat / name)
        edges = canny_edges(gaussian_blur(gray, 5, 1.0))
        thick = cv2.dilate(edges, structuring_element("ellipse", 3))
        closed = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, structuring_element("ellipse", 7))
        mask = clean_mask(edges)
        show(axes[r, 0], edges, f"{cat}: edges (Member 1)")
        show(axes[r, 1], closed, "dilate + close: gaps joined")
        show(axes[r, 2], mask, "largest contour filled, opened")
        show(axes[r, 3], overlay(gray, cv2.morphologyEx(mask, cv2.MORPH_GRADIENT,
                                                         structuring_element("ellipse", 3)),
                                 (255, 255, 0)), "mask outline on the photo")
    save(fig, "m2_fig3_clean_mask.png")


# 4 ---------------------------------------------------------------------------
def fig_tophat_bottomhat():
    gray = load_gray(DATA_ROOT / "test" / "color" / "000.png")
    gt = load_gt("color", Path("000.png"))
    ys, xs = np.nonzero(gt)
    cy, cx = int(ys.mean()), int(xs.mean())
    crop = lambda im: im[max(cy - 70, 0):cy + 70, max(cx - 70, 0):cx + 70]
    blurred = cv2.GaussianBlur(gray, (0, 0), 2)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5))
    show(axes[0], crop(gray), "color defect (dark spot, ~35 px wide)")
    for ax, (k, op, nm) in zip(axes[1:], [(15, cv2.MORPH_BLACKHAT, "bottom-hat k=15"),
                                          (61, cv2.MORPH_BLACKHAT, "bottom-hat k=61"),
                                          (15, cv2.MORPH_TOPHAT, "top-hat k=15"),
                                          (61, cv2.MORPH_TOPHAT, "top-hat k=61")]):
        r = cv2.morphologyEx(blurred, op, structuring_element("ellipse", k))
        show(ax, crop(r), nm, cmap="magma")
    fig.suptitle("Bottom-hat shows dark details, top-hat bright ones. The kernel must be "
                 "larger than the defect: k=15 misses the 35 px spot, k=61 finds it", fontsize=10)
    save(fig, "m2_fig4_tophat_bottomhat.png")


# 5 ---------------------------------------------------------------------------
def fig_defect_results():
    ref = load_gray(DATA_ROOT / "reference.png")
    ref_mask = nut_mask(ref)
    cats = ("bent", "color", "scratch", "flip")
    fig, axes = plt.subplots(len(cats), 3, figsize=(10.5, 3.4 * len(cats)))
    for r, cat in enumerate(cats):
        name = "000.png"
        gray = load_gray(DATA_ROOT / "test" / cat / name)
        mask = nut_mask(gray)
        aligned, am, m, _ = align_by_rotation(gray, mask, ref, ref_mask)
        pred = back_to_original(find_defects(aligned, am, ref, ref_mask), m)
        gt = load_gt(cat, Path(name))
        iou, dice = iou_dice(pred, gt)
        show(axes[r, 0], gray, f"{cat}/{name}")
        show(axes[r, 1], overlay(gray, gt), "ground truth (red)")
        show(axes[r, 2], overlay(gray, pred, (0, 200, 255)),
             f"detected (blue), IoU={iou:.2f}, Dice={dice:.2f}")
    fig.suptitle("Defect detection with the reference (first image of each type, not selected)")
    save(fig, "m2_fig5_defect_results.png")


# 6 ---------------------------------------------------------------------------
def fig_skeleton_hit_or_miss():
    gray = load_gray(DATA_ROOT / "test" / "good" / "000.png")
    mask = clean_mask(canny_edges(gaussian_blur(gray, 5, 1.0)))
    smooth = cv2.morphologyEx(mask, cv2.MORPH_OPEN, structuring_element("ellipse", 41))
    smooth = ((cv2.GaussianBlur(smooth, (0, 0), 6) > 127) * 255).astype(np.uint8)
    rows = []
    for nm, m in (("raw mask", mask), ("smoothed mask", smooth)):
        sk = skeleton(m)
        ep = endpoints(sk)
        n_ep = cv2.connectedComponents(ep)[0] - 1
        vis = cv2.cvtColor(m // 3, cv2.COLOR_GRAY2RGB)
        vis[cv2.dilate(sk, np.ones((3, 3), np.uint8)) > 0] = (255, 255, 255)
        vis[cv2.dilate(ep, structuring_element("ellipse", 9)) > 0] = (255, 40, 40)
        rows.append((nm, vis, n_ep))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (nm, vis, n) in zip(axes, rows):
        show(ax, vis, f"{nm}: skeleton (white), endpoints by Hit-or-Miss (red): {n}")
    fig.suptitle("Thinning gives the skeleton (white); Hit-or-Miss finds its endpoints (red), "
                 "the corners of the 4 teeth")
    save(fig, "m2_fig6_skeleton_hit_or_miss.png")


# 7 ---------------------------------------------------------------------------
def fig_thickening_vs_dilation():
    a = np.zeros((90, 130), np.uint8)
    a[15:75, 10:40] = 255
    a[15:75, 46:76] = 255                                   # two blobs, 6 px apart
    cv2.circle(a, (105, 45), 22, 255, -1)
    cv2.circle(a, (105, 45), 8, 0, -1)                      # a ring with a hole
    dil = cv2.dilate(a, structuring_element("rect", 9))
    thk = thicken(a, 10)
    # white parts with 4-connectivity, background with 8-connectivity: a one-pixel
    # diagonal line then separates two parts, as it does to the eye
    count = lambda im: cv2.connectedComponents((im > 0).astype(np.uint8), connectivity=4)[0] - 1
    holes = lambda im: cv2.connectedComponents((im == 0).astype(np.uint8), connectivity=8)[0] - 2
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (t, im) in zip(axes, [("original", a), ("dilation 9x9", dil), ("thickening, 10 iterations", thk)]):
        show(ax, im, f"{t}\nparts: {count(im)}, holes: {max(holes(im), 0)}")
    fig.suptitle("Dilation merges the two blobs and shrinks the hole to a dot; thickening grows the "
                 "shapes but keeps every part separate (thin line) and keeps the hole")
    save(fig, "m2_fig7_thickening_vs_dilation.png")


# 8 ---------------------------------------------------------------------------
def fig_iou_by_type():
    csv_path = OUT / "defect_eval.csv"
    if not csv_path.exists():
        print("defect_eval.csv missing: run eval_defects.py first")
        return
    rows = list(csv.DictReader(open(csv_path)))
    cats = ["bent", "color", "scratch", "flip"]
    mean = lambda key, c: float(np.mean([float(r[key]) for r in rows if r["category"] == c]))
    with_ref = [mean("iou_ref", c) for c in cats]
    single = [mean("iou_single", c) for c in cats]
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    b1 = ax.bar(x - 0.2, with_ref, 0.4, label="with reference (aligned)", color="#059669")
    b2 = ax.bar(x + 0.2, single, 0.4, label="single image (fallback)", color="#9ca3af")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.2f}",
                ha="center", fontsize=9)
    ax.set_xticks(x, cats)
    ax.set_ylabel("mean IoU with ground truth")
    ax.set_title("Defect detection quality per defect type")
    ax.legend()
    save(fig, "m2_fig8_iou_by_type.png")


if __name__ == "__main__":
    for f in (fig_structuring_elements, fig_basic_operations, fig_clean_mask, fig_tophat_bottomhat,
              fig_defect_results, fig_skeleton_hit_or_miss, fig_thickening_vs_dilation, fig_iou_by_type):
        f()
        print("done:", f.__name__)
