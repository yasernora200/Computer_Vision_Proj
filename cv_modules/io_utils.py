"""Small helpers shared by the whole team: load images, list a folder, plot."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

IMAGE_SIZE = 512
DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "metal_nut"


def load_gray(path: str | Path) -> np.ndarray:
    """Read an image as uint8 grayscale with shape (H, W)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def load_bgr(path: str | Path) -> np.ndarray:
    """Read an image as uint8 BGR with shape (H, W, 3)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def to_gray(img_bgr: np.ndarray) -> np.ndarray:
    """BGR (H, W, 3) -> grayscale (H, W). A grayscale input is returned as is."""
    if img_bgr.ndim == 2:
        return img_bgr
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def list_images(folder: str | Path, pattern: str = "*.png") -> list[Path]:
    """Sorted list of images in ``folder`` (recursive)."""
    return sorted(Path(folder).rglob(pattern))


def show_grid(images: Sequence[np.ndarray], titles: Sequence[str] | None = None,
              cols: int = 3, figsize_per_cell: float = 3.4, save_to: str | Path | None = None):
    """Show images side by side with matplotlib (gray for 2D, RGB for BGR)."""
    import matplotlib.pyplot as plt

    n = len(images)
    cols = max(1, min(cols, n))
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(figsize_per_cell * cols,
                                                  figsize_per_cell * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for i, img in enumerate(images):
        if img.ndim == 2:
            axes[i].imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if titles is not None:
            axes[i].set_title(titles[i], fontsize=10)
    fig.tight_layout()
    if save_to is not None:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=110)
    return fig
