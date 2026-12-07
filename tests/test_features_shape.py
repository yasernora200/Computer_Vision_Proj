"""Tests for Member 3 (Yahya) features & shape module.

The tests use synthetic images only, so they run without the gitignored
MVTec dataset folders.
"""

import cv2
import numpy as np

from cv_modules.features_shape import (
    align_to_reference,
    detect_hough_circles,
    fit_polygon,
    make_object_mask,
    process,
)


def synthetic_nut():
    img = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(img, (256, 256), 150, 180, -1)
    cv2.circle(img, (256, 256), 65, 0, -1)
    cv2.rectangle(img, (90, 90), (150, 150), 220, -1)
    cv2.rectangle(img, (360, 350), (430, 420), 140, -1)
    return img


def test_fit_polygon_circle_features():
    img = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(img, (256, 256), 140, 255, -1)
    result = fit_polygon(make_object_mask(img))
    assert result["vertex_count"] >= 6
    assert result["circularity"] > 0.75
    assert result["radial_std_ratio"] < 0.05


def test_detect_hough_circles_finds_hole():
    img = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(img, (256, 256), 65, 255, 3)
    cv2.circle(img, (256, 256), 180, 255, 3)
    result = detect_hough_circles(img)
    assert result["hole_found"] is True
    assert result["hole_circles"]


def test_align_to_reference_recovers_rotation():
    ref = synthetic_nut()
    matrix = cv2.getRotationMatrix2D((256, 256), 20, 1.0)
    query = cv2.warpAffine(ref, matrix, (512, 512))
    result = align_to_reference(query, ref, method="ORB")
    assert result["aligned"].shape == (512, 512)
    assert result["homography"] is not None
    assert result["n_inliers"] >= 4


def test_process_returns_member5_record():
    ref = synthetic_nut()
    record = process(ref, ref)
    assert {m["method"].split()[0] for m in record["matching"]} == {"ORB", "SURF"} or {
        m["method"] for m in record["matching"]
    } == {"ORB", "SIFT (SURF fallback)"}
    assert "outer_circle_missing" in record["hough"]
    assert record["polygon"]["vertex_count"] >= 4
