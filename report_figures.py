"""Generate the figures Member 1 needs for the report into ./outputs.

    python report_figures.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cv_modules import canny_edges, gaussian_blur, load_gray  # noqa: E402
from cv_modules.io_utils import DATA_ROOT  # noqa: E402
from evaluate_edges import iou, mask_from_edges, reference_foreground  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)


def show(ax, img, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def fig_gaussian_params():
    """Effect of kernel size and sigma, zoomed on one nut tooth so the change is visible."""
    gray = load_gray(DATA_ROOT / "test" / "scratch" / "000.png")
    crop = lambda im: im[290:420, 290:420]
    cfgs = [(None, None)] + [(k, s) for k, s in [(3, 0.5), (5, 1.0), (5, 2.0), (9, 3.0)]]
    fig, axes = plt.subplots(1, len(cfgs), figsize=(3 * len(cfgs), 3.4))
    for ax, (k, s) in zip(axes, cfgs):
        if k is None:
            show(ax, crop(gray), "original")
        else:
            show(ax, crop(gaussian_blur(gray, k, s)), f"size={k}, sigma={s}")
    fig.suptitle("Gaussian filter: larger sigma removes more noise but also blurs real edges")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_gaussian_params.png", dpi=110)
    plt.close(fig)


def fig_pipeline(category: str, name: str):
    gray = load_gray(DATA_ROOT / "test" / category / name)
    blurred = gaussian_blur(gray, 5, 1.0)
    fixed = canny_edges(blurred, 50, 150)
    auto = canny_edges(blurred)
    ref = reference_foreground(gray)
    m_fixed, m_auto = mask_from_edges(fixed), mask_from_edges(auto)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    show(axes[0, 0], gray, f"input ({category}/{name})")
    show(axes[0, 1], blurred, "Gaussian (5, sigma 1)")
    show(axes[0, 2], fixed, "Canny fixed 50/150")
    show(axes[0, 3], auto, "Canny auto thresholds")
    show(axes[1, 0], ref, "reference foreground (Otsu)")
    axes[1, 1].axis("off")
    show(axes[1, 2], m_fixed, f"mask from fixed, IoU={iou(m_fixed, ref):.2f}")
    show(axes[1, 3], m_auto, f"mask from auto, IoU={iou(m_auto, ref):.2f}")
    fig.tight_layout()
    fig.savefig(OUT / f"fig2_pipeline_{category}_{name[:-4]}.png", dpi=100)
    plt.close(fig)


def fig_threshold_comparison():
    """Bar chart: percent of test images whose outline closes, fixed vs auto."""
    paths = sorted((DATA_ROOT / "test").rglob("*.png"))
    imgs = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths]
    refs = [reference_foreground(g) for g in imgs]
    blur = lambda g: gaussian_blur(g, 5, 1.0)
    methods = {
        "fixed 50/150": lambda g: canny_edges(blur(g), 50, 150),
        "fixed 20/60": lambda g: canny_edges(blur(g), 20, 60),
        "fixed 10/40": lambda g: canny_edges(blur(g), 10, 40),
        "auto (ours)": lambda g: canny_edges(blur(g)),
    }
    vals = {n: np.mean([iou(mask_from_edges(f(g)), r) >= 0.9 for g, r in zip(imgs, refs)]) * 100
            for n, f in methods.items()}
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bars = ax.bar(vals.keys(), vals.values(), color=["#b45309", "#d97706", "#2563eb", "#059669"])
    for b, v in zip(bars, vals.values()):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_ylabel("% of test images with a closed outline")
    ax.set_title(f"Canny thresholds on {len(imgs)} test images")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_threshold_comparison.png", dpi=110)
    plt.close(fig)
    return vals


if __name__ == "__main__":
    fig_gaussian_params()
    fig_pipeline("good", "000.png")
    fig_pipeline("scratch", "000.png")
    print(fig_threshold_comparison())
    print("saved to", OUT)
