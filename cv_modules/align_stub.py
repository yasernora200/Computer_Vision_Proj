"""Temporary stand-in for Member 3's ``align_to_reference`` (SURF + homography).

Team rule: until a colleague delivers a function, use a simple stub with the same
purpose so nobody waits. This one aligns by rotation + translation only, which is
enough for the metal nuts (they are centred and only rotated). Replace it with
the real ``align_to_reference`` when it is ready.

The nut has 4-fold symmetry, so the mask alone gives four equally good angles;
the gray-level correlation picks the best of them. The correlation of the best
match is returned too: for a flipped nut (mirror image) it is clearly lower.
"""
from __future__ import annotations

import cv2
import numpy as np


def _centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def align_by_rotation(gray: np.ndarray, mask: np.ndarray,
                      ref_gray: np.ndarray, ref_mask: np.ndarray):
    """Rotate/translate ``gray`` onto the reference.

    Returns ``(aligned_gray, aligned_mask, M, ncc)`` where ``M`` is the 2x3 affine
    matrix (use ``cv2.invertAffineTransform`` to bring results back) and ``ncc`` is
    the correlation with the reference inside the nut.
    """
    h, w = gray.shape
    c, rc = _centroid(mask), _centroid(ref_mask)

    def matrix(angle):
        m = cv2.getRotationMatrix2D(c, angle, 1.0)
        m[:, 2] += (rc[0] - c[0], rc[1] - c[1])
        return m

    # stage 1: angles where the outline fits the reference outline best
    coarse = sorted(
        ((_iou(cv2.warpAffine(mask, matrix(a), (w, h), flags=cv2.INTER_NEAREST), ref_mask), a)
         for a in range(0, 360, 3)), reverse=True)
    # stage 2: among the best angles (and +-3 degrees) pick the best gray correlation
    inner = cv2.erode(ref_mask, np.ones((15, 15), np.uint8)) > 0
    rb = cv2.GaussianBlur(ref_gray, (0, 0), 2).astype(np.float32)[inner]
    best_ncc, best_m = -2.0, matrix(0)
    for _, a0 in coarse[:12]:
        for da in np.arange(-3, 3.1, 1.0):
            m = matrix(a0 + da)
            gw = cv2.GaussianBlur(cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR),
                                  (0, 0), 2).astype(np.float32)[inner]
            ncc = float(np.corrcoef(gw, rb)[0, 1])
            if ncc > best_ncc:
                best_ncc, best_m = ncc, m
    aligned = cv2.warpAffine(gray, best_m, (w, h), flags=cv2.INTER_LINEAR)
    aligned_mask = cv2.warpAffine(mask, best_m, (w, h), flags=cv2.INTER_NEAREST)
    return aligned, aligned_mask, best_m, best_ncc


def back_to_original(img: np.ndarray, m: np.ndarray, nearest: bool = True) -> np.ndarray:
    """Bring a map from the reference frame back to the original photo."""
    flag = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(img, cv2.invertAffineTransform(m), img.shape[::-1], flags=flag)
