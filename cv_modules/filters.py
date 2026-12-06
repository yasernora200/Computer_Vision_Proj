"""Gaussian smoothing and Canny edge detection (Member 1).

Public API (agreed with the rest of the team):

    gaussian_blur(gray, size, sigma)  -> uint8 image, same shape
    canny_edges(gray, low, high)      -> uint8 edge map with values 0 / 255

``canny_edges`` can also pick its two thresholds automatically when ``low`` and
``high`` are left as ``None``. This matters for this dataset: the images are
dark (median gray level is about 26 out of 255), so the classic fixed pair
50 / 150 throws away most of the real edges and the nut outline stays open.
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULT_KERNEL = 5
DEFAULT_SIGMA = 1.0

# ``auto_thresholds`` takes percentiles of the Sobel gradient magnitude and
# multiplies them by AUTO_SCALE. A 3x3 Sobel responds with 4x the gray-level
# step of an edge, and the dark, low-contrast metal edges in this dataset need
# thresholds well below that, so the scale is 1/4. The values below were chosen
# with ``evaluate_edges.py --grid``: any pair from about 50/85 to 70/92 gives the
# same result on this dataset, so they are not fragile.
AUTO_LOW_PERCENTILE = 60.0
AUTO_HIGH_PERCENTILE = 90.0
AUTO_SCALE = 0.25
# Gradients weaker than this are treated as flat background when computing the
# percentiles, otherwise the black background drags the thresholds to zero.
_MIN_GRADIENT = 4.0


def _check_gray(img: np.ndarray, name: str = "image") -> None:
    if not isinstance(img, np.ndarray) or img.ndim != 2:
        raise ValueError(f"{name} must be a 2D grayscale numpy array")
    if img.dtype != np.uint8:
        raise ValueError(f"{name} must be uint8, got {img.dtype}")


def gaussian_blur(gray: np.ndarray, size: int = DEFAULT_KERNEL,
                  sigma: float = DEFAULT_SIGMA) -> np.ndarray:
    """Smooth ``gray`` with a ``size`` x ``size`` Gaussian kernel.

    ``size`` must be a positive odd integer. ``sigma`` > 0 controls the
    strength: larger sigma removes more noise but also blurs real edges.
    """
    _check_gray(gray, "gray")
    if size < 1 or size % 2 == 0:
        raise ValueError(f"size must be a positive odd integer, got {size}")
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    return cv2.GaussianBlur(gray, (size, size), sigmaX=sigma, sigmaY=sigma)


def auto_thresholds(gray: np.ndarray,
                    low_pct: float = AUTO_LOW_PERCENTILE,
                    high_pct: float = AUTO_HIGH_PERCENTILE) -> tuple[float, float]:
    """Pick Canny thresholds from the image's own gradient strengths.

    The thresholds are percentiles of the Sobel gradient magnitude, taken over
    the pixels that have a real gradient. They adapt to dark, bright and
    low-contrast images, unlike a fixed pair.
    """
    _check_gray(gray, "gray")
    if not 0 < low_pct < high_pct < 100:
        raise ValueError("need 0 < low_pct < high_pct < 100")
    f = gray.astype(np.float32)
    mag = np.hypot(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3),
                   cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3))
    strong = mag[mag > _MIN_GRADIENT]
    if strong.size == 0:                      # flat image: nothing to detect
        return 1.0, 2.0
    low, high = np.percentile(strong, [low_pct, high_pct]) * AUTO_SCALE
    return float(max(low, 1.0)), float(max(high, low + 1.0))


def canny_edges(gray: np.ndarray, low: float | None = None,
                high: float | None = None) -> np.ndarray:
    """Canny edge map of ``gray`` (values 0 and 255).

    Pass ``low`` and ``high`` for fixed thresholds (what the web sliders do),
    or leave them as ``None`` to use ``auto_thresholds``. If only one is
    given the other is derived from it (high = 3 * low, or low = high / 3).
    """
    _check_gray(gray, "gray")
    if low is None and high is None:
        low, high = auto_thresholds(gray)
    elif low is None:
        low = high / 3.0
    elif high is None:
        high = low * 3.0
    if low < 0 or high <= low:
        raise ValueError(f"need 0 <= low < high, got low={low}, high={high}")
    return cv2.Canny(gray, low, high, L2gradient=True)
