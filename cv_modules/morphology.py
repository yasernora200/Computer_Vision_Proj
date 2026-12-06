"""Morphological operations: nut mask, small-defect detection, skeleton (Member 2).

Public API (agreed with the rest of the team):

    clean_mask(edges)                        -> uint8 mask of the nut (0 / 255)
    find_defects(gray, mask, reference=None, ref_mask=None)
                                             -> uint8 defect map (0 / 255)
    skeleton(mask)                           -> uint8 one-pixel-wide skeleton (0 / 255)

Helpers used for the report: ``structuring_element``, ``thin``, ``thicken``,
``endpoints`` (Hit-or-Miss) and ``defect_area_ratio``.

Everything is built on OpenCV's morphology functions. Inputs and outputs follow
the team contract: uint8, 512x512, masks contain only 0 and 255.

Two ways to find defects
------------------------
* **With a reference** (recommended): ``gray`` and ``mask`` must already be aligned
  to the reference image (what Member 3's ``align_to_reference`` returns). The
  difference with the reference is cleaned with morphology, and the nut shape is
  compared with the reference shape. This finds bent teeth and color defects.
* **Without a reference** (fallback): multi-scale top-hat / bottom-hat, compared
  against the other pixels at the same distance from the nut centre. It needs no
  alignment but is much less accurate on this metal texture (see README).
"""
from __future__ import annotations

import cv2
import numpy as np

_SHAPES = {
    "rect": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}


# ----------------------------------------------------------------------------
# validation and basic helpers
# ----------------------------------------------------------------------------
def _check_2d_uint8(img: np.ndarray, name: str) -> None:
    if not isinstance(img, np.ndarray) or img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError(f"{name} must be a 2D uint8 array")


def structuring_element(shape: str = "ellipse", size: int = 5) -> np.ndarray:
    """Structuring element (rect / ellipse / cross) of ``size`` x ``size``."""
    if shape not in _SHAPES:
        raise ValueError(f"shape must be one of {sorted(_SHAPES)}, got {shape!r}")
    if size < 1 or size % 2 == 0:
        raise ValueError(f"size must be a positive odd integer, got {size}")
    return cv2.getStructuringElement(_SHAPES[shape], (size, size))


def _largest_filled_contour(binary: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(binary)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return out


def _remove_small(binary: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return (keep[lab] * 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# 1. nut mask
# ----------------------------------------------------------------------------
def clean_mask(edges: np.ndarray, close_size: int = 7, open_size: int = 5,
               thick_size: int = 3) -> np.ndarray:
    """Turn an edge map into a solid mask of the nut.

    1. Dilation thickens the one-pixel edges (closing alone cannot bridge a gap
       in a line that thin).
    2. Closing joins the remaining gaps so the outline becomes a closed curve.
    3. The largest outer contour is the nut; it is filled, then eroded by the same
       amount as step 1 so the outline returns to its true position.
    4. Opening removes thin spikes left by stray edges.
    """
    _check_2d_uint8(edges, "edges")
    thick = cv2.dilate(edges, structuring_element("ellipse", thick_size))
    closed = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, structuring_element("ellipse", close_size))
    mask = cv2.erode(_largest_filled_contour(closed), structuring_element("ellipse", thick_size))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, structuring_element("ellipse", open_size))


# ----------------------------------------------------------------------------
# 2. Hit-or-Miss, thinning, thickening, skeleton
#    OpenCV hit-or-miss kernels: 1 = must be foreground, -1 = must be background,
#    0 = don't care.
# ----------------------------------------------------------------------------
def _rotations(k: np.ndarray) -> list[np.ndarray]:
    return [np.rot90(k, i).astype(np.int8).copy() for i in range(4)]


_THIN_KERNELS = (
    _rotations(np.array([[-1, -1, -1], [0, 1, 0], [1, 1, 1]], np.int8))
    + _rotations(np.array([[0, -1, -1], [1, 1, -1], [0, 1, 0]], np.int8))
)

_ENDPOINT_KERNELS = (
    # one neighbour straight up/down/left/right
    _rotations(np.array([[-1, -1, -1], [-1, 1, -1], [0, 1, 0]], np.int8))
    # one neighbour on a diagonal
    + _rotations(np.array([[-1, -1, -1], [-1, 1, 0], [-1, 0, 1]], np.int8))
)


def hit_or_miss(binary: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Pixels where ``kernel`` matches the foreground and background pattern."""
    _check_2d_uint8(binary, "binary")
    return cv2.morphologyEx(binary, cv2.MORPH_HITMISS, kernel)


def thin(binary: np.ndarray, iterations: int | None = None) -> np.ndarray:
    """Thinning: repeatedly remove ``A - HitOrMiss(A, B)`` for 8 rotated kernels.

    With ``iterations=None`` it runs until nothing changes and returns the
    skeleton. A smaller number gives a partially thinned shape.
    """
    _check_2d_uint8(binary, "binary")
    a = np.where(binary > 0, 255, 0).astype(np.uint8)
    limit = iterations if iterations is not None else 10_000
    for _ in range(limit):
        before = a
        for k in _THIN_KERNELS:
            a = cv2.subtract(a, cv2.morphologyEx(a, cv2.MORPH_HITMISS, k))
        if np.array_equal(a, before):
            break
    return a


def thicken(binary: np.ndarray, iterations: int | None = None) -> np.ndarray:
    """Thickening = thinning of the complement: ``thicken(A) = not thin(not A)``.

    Unlike dilation it never merges parts that were separate: the gap between two
    blobs is only thinned to a one-pixel line, not closed. The image is padded
    first so the frame of the picture does not act as an object.
    """
    _check_2d_uint8(binary, "binary")
    margin = (iterations or 0) + 4
    a = np.where(binary > 0, 255, 0).astype(np.uint8)
    comp = cv2.copyMakeBorder(cv2.bitwise_not(a), margin, margin, margin, margin,
                              cv2.BORDER_CONSTANT, value=255)
    out = cv2.bitwise_not(thin(comp, iterations))
    return np.ascontiguousarray(out[margin:-margin, margin:-margin])


def skeleton(mask: np.ndarray) -> np.ndarray:
    """One-pixel-wide skeleton of ``mask`` (0 / 255), by morphological thinning."""
    _check_2d_uint8(mask, "mask")
    return thin(mask)


def endpoints(skel: np.ndarray) -> np.ndarray:
    """Endpoints of a skeleton, found with Hit-or-Miss (0 / 255)."""
    _check_2d_uint8(skel, "skel")
    s = np.where(skel > 0, 255, 0).astype(np.uint8)
    out = np.zeros_like(s)
    for k in _ENDPOINT_KERNELS:
        out = cv2.bitwise_or(out, cv2.morphologyEx(s, cv2.MORPH_HITMISS, k))
    return out


# ----------------------------------------------------------------------------
# 3. defects
# ----------------------------------------------------------------------------
def _hysteresis(strong: np.ndarray, weak: np.ndarray) -> np.ndarray:
    """Keep the connected parts of ``weak`` that contain at least one ``strong`` pixel."""
    _, lab = cv2.connectedComponents(weak.astype(np.uint8))
    keep = np.unique(lab[strong & weak])
    keep = keep[keep > 0]
    return (np.isin(lab, keep) * 255).astype(np.uint8)


def _radial_zscore(feature: np.ndarray, region: np.ndarray, bins: int = 60) -> np.ndarray:
    """|feature - mean| / std, with statistics per ring around the region's centre."""
    ys, xs = np.nonzero(region)
    if ys.size == 0:
        return np.zeros(feature.shape, np.float32)
    cy, cx = ys.mean(), xs.mean()
    yy, xx = np.mgrid[:feature.shape[0], :feature.shape[1]]
    radius = np.hypot(yy - cy, xx - cx)
    idx = np.clip((radius / (radius[region].max() + 1e-9) * bins).astype(int), 0, bins - 1)
    f, i = feature[region], idx[region]
    cnt = np.maximum(np.bincount(i, minlength=bins), 1)
    mu = np.bincount(i, f, minlength=bins) / cnt
    sd = np.sqrt(np.maximum(np.bincount(i, f * f, minlength=bins) / cnt - mu ** 2, 1e-6))
    z = np.zeros(feature.shape, np.float32)
    z[region] = np.abs(f - mu[i]) / np.maximum(sd[i], 2.0)
    return z


def _defects_vs_reference(gray, mask, reference, ref_mask, hi, lo, min_area):
    inner = cv2.erode(ref_mask, structuring_element("ellipse", 15)) > 0
    b = cv2.GaussianBlur(gray, (0, 0), 2.0).astype(np.float32)
    rb = cv2.GaussianBlur(reference, (0, 0), 2.0).astype(np.float32)
    # Match brightness and contrast of the nut to the reference. Median and MAD are
    # used instead of mean and std so that a large defect cannot distort the match.
    med_b, med_r = np.median(b[inner]), np.median(rb[inner])
    mad_b = np.median(np.abs(b[inner] - med_b)) + 1e-6
    mad_r = np.median(np.abs(rb[inner] - med_r)) + 1e-6
    diff = np.abs((b - med_b) / mad_b * mad_r + med_r - rb)
    texture = _hysteresis((diff > hi) & inner, (diff > lo) & inner)
    texture = cv2.morphologyEx(texture, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # shape defects (bent or missing tooth): parts of the outline that differ
    shape = cv2.morphologyEx(cv2.bitwise_xor(mask, ref_mask), cv2.MORPH_OPEN,
                             structuring_element("ellipse", 15))
    return _remove_small(cv2.bitwise_or(texture, shape), min_area)


def _defects_single_image(gray, mask, hi, lo, min_area):
    inner = cv2.erode(mask, structuring_element("ellipse", 15)) > 0
    b = cv2.GaussianBlur(gray, (0, 0), 2.0)
    z = np.zeros(gray.shape, np.float32)
    for k in (15, 31, 61):
        ker = structuring_element("ellipse", k)
        for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
            z = np.maximum(z, _radial_zscore(cv2.morphologyEx(b, op, ker).astype(np.float32), inner))
    return _remove_small(_hysteresis(z > hi, z > lo), min_area)


def find_defects(gray: np.ndarray, mask: np.ndarray,
                 reference: np.ndarray | None = None, ref_mask: np.ndarray | None = None,
                 *, hi: float | None = None, lo: float | None = None,
                 min_area: int = 80) -> np.ndarray:
    """Defect map (0 / 255) of one nut.

    With ``reference`` and ``ref_mask``: ``gray`` and ``mask`` must be aligned to
    the reference. Thresholds ``hi`` / ``lo`` (default 70 / 40 gray levels) are for
    the difference image; a region is kept if it contains a pixel above ``hi`` and
    grows to everything connected above ``lo``.

    Without a reference: single-image fallback (defaults ``hi=5``, ``lo=3``
    standard deviations).
    """
    _check_2d_uint8(gray, "gray")
    _check_2d_uint8(mask, "mask")
    if (reference is None) != (ref_mask is None):
        raise ValueError("reference and ref_mask must be given together")
    if reference is not None:
        _check_2d_uint8(reference, "reference")
        _check_2d_uint8(ref_mask, "ref_mask")
        return _defects_vs_reference(gray, mask, reference, ref_mask,
                                     70.0 if hi is None else hi,
                                     40.0 if lo is None else lo, min_area)
    return _defects_single_image(gray, mask, 5.0 if hi is None else hi,
                                 3.0 if lo is None else lo, min_area)


def defect_area_ratio(defects: np.ndarray, mask: np.ndarray) -> float:
    """Defect area divided by nut area (0 when the mask is empty)."""
    area = int(np.count_nonzero(mask))
    return float(np.count_nonzero(defects & mask) / area) if area else 0.0
