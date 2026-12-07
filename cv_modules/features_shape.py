"""Member 3 (Yahya) — features & shape for Pattern Recognition.

This module is the importable core for Part 3 of the classical MVTec AD
``metal_nut`` inspection pipeline. It lives in ``cv_modules`` so Member 5's
pipeline can import it the same way it imports Member 1/2 modules
(``filters.py``, ``morphology.py``). The thin CLI wrapper expected by
``TASKS.md`` is ``parts/part3_features_shape.py``.

What Part 3 does
----------------
1. Feature matching of a query image against one fixed good reference
   image with ORB and with real SURF, recording speed and an accuracy
   proxy (homography inliers) for the report comparison.
2. Hough line and circle detection on the query image.
3. Polygon fitting (``approxPolyDP``) plus round-part shape features
   (circularity and radial deviation) on the largest contour.

Fixed comparison protocol (so ORB and SURF numbers are comparable)
------------------------------------------------------------------
- Preprocessing: grayscale -> resize to 512x512 -> Gaussian blur
  (5x5, sigma=1.0) for matching. Canny edges (50/150, L2 gradient) are
  computed from the same blurred image for Hough lines.
- Matching direction: query -> reference for every method.
- Matching rule: kNN (k=2) + Lowe ratio test 0.75 for both binary
  (ORB) and float (SURF/SIFT) descriptors.
- Accuracy proxy: RANSAC homography inliers and inlier ratio.
- Runtime: feature extraction for both images + matching + RANSAC.

SURF implementation note
------------------------
Standard OpenCV wheels exclude SURF for patent reasons
(``SURF_create`` raises "patented and excluded" without
``OPENCV_ENABLE_NONFREE``). Yahya's notebook solved this with real SURF
from ``mahotas`` (Bay et al.'s SURF), so this module prefers mahotas
SURF and labels it ``SURF (mahotas)``. If mahotas is unavailable it
falls back to SIFT and labels the result ``SIFT (SURF fallback)`` —
SIFT numbers must never be reported as SURF.

Main entry points for Member 5
------------------------------
- ``process(reference, query, out_dir=None)``: one reference/query pair.
- ``align_to_reference(query, reference, method="SURF")``: real
  SURF/ORB + homography alignment replacing ``cv_modules/align_stub.py``.
- ``run_dataset(data_dir, out_dir)``: the fixed 19-image evaluation
  (reference ``good/000.png``; 3 good controls + 4 images per defect
  class) writing ``results.json`` and representative figures.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

try:  # Real SURF through mahotas (Yahya's notebook approach).
    from mahotas.features.surf import surf as _mahotas_surf
except Exception:  # pragma: no cover - environment dependent
    _mahotas_surf = None


TARGET_SIZE = (512, 512)
CLASSES = ("good", "bent", "color", "flip", "scratch")
REFERENCE_IMAGE = "good/000.png"


# ----------------------------------------------------------------------
# Image preparation
# ----------------------------------------------------------------------

def load_gray_512(path_or_array):
    """Load an image as grayscale and resize it to 512x512."""
    if isinstance(path_or_array, (str, os.PathLike)):
        img = cv2.imread(str(path_or_array), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"could not read image: {path_or_array}")
    else:
        img = np.asarray(path_or_array)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.shape != (TARGET_SIZE[1], TARGET_SIZE[0]):
        img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    return img


def blur_for_matching(gray512):
    """Member 1 front-end used before matching: Gaussian 5x5, sigma 1.0."""
    return cv2.GaussianBlur(gray512, (5, 5), 1.0)


def prepare_edges(gray512):
    """Canny edges from the blurred image (50/150, L2 gradient)."""
    return cv2.Canny(blur_for_matching(gray512), 50, 150, L2gradient=True)


# ----------------------------------------------------------------------
# Feature extraction and matching: ORB vs SURF
# ----------------------------------------------------------------------

def extract_orb(gray_blurred):
    detector = cv2.ORB_create(nfeatures=1500)
    kp, des = detector.detectAndCompute(gray_blurred, None)
    return list(kp or []), des


def extract_surf_mahotas(gray_blurred):
    """Extract real SURF keypoints/descriptors with mahotas.

    mahotas returns one ``(N, 70)`` array ordered
    ``(y, x, scale, score, laplacian, angle, D0..D63)``. The descriptor
    block is therefore ``pts[:, 6:]`` and OpenCV keypoints use
    ``x=row[1]``, ``y=row[0]``.
    """
    if _mahotas_surf is None:
        raise RuntimeError("mahotas is not available")
    img = np.ascontiguousarray(gray_blurred, dtype=np.uint8)
    pts = _mahotas_surf(img)
    if pts is None or len(pts) == 0:
        return [], None
    kp = [
        cv2.KeyPoint(float(row[1]), float(row[0]), float(row[2]), float(row[5]))
        for row in pts
    ]
    des = pts[:, 6:].astype(np.float32)
    return kp, des


def extract_sift(gray_blurred):
    detector = cv2.SIFT_create()
    kp, des = detector.detectAndCompute(gray_blurred, None)
    return list(kp or []), des


def extract_features(gray_blurred, method):
    """Return ``(keypoints, descriptors, norm, label)`` for one method."""
    method = method.upper()
    if method == "ORB":
        kp, des = extract_orb(gray_blurred)
        return kp, des, cv2.NORM_HAMMING, "ORB"
    if method in ("SURF", "SIFT"):
        try:
            kp, des = extract_surf_mahotas(gray_blurred)
            return kp, des, cv2.NORM_L2, "SURF (mahotas)"
        except Exception:
            kp, des = extract_sift(gray_blurred)
            return kp, des, cv2.NORM_L2, "SIFT (SURF fallback)"
    raise ValueError(f"method must be ORB or SURF, got {method!r}")


def good_matches(des_query, des_ref, norm):
    """kNN + Lowe ratio matches in the fixed query -> reference direction."""
    if des_query is None or des_ref is None or len(des_query) == 0 or len(des_ref) == 0:
        return []
    bf = cv2.BFMatcher(norm)
    pairs = bf.knnMatch(des_query, des_ref, k=2)
    good = []
    for pair in pairs:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    return sorted(good, key=lambda m: m.distance)


def match_features(ref_blurred, query_blurred, method):
    """Match one query image to the reference and verify with RANSAC."""
    t0 = time.perf_counter()
    kp_query, des_query, norm, label = extract_features(query_blurred, method)
    kp_ref, des_ref, _, _ = extract_features(ref_blurred, method)
    good = good_matches(des_query, des_ref, norm)

    inliers = 0
    inlier_matches = []
    homography_found = False
    if len(good) >= 4:
        src = np.float32([kp_query[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if homography is not None and mask is not None:
            homography_found = True
            inliers = int(mask.sum())
            inlier_matches = [m for m, keep in zip(good, mask.ravel()) if keep]

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    result = {
        "method": label,
        "n_keypoints_ref": int(len(kp_ref)),
        "n_keypoints_query": int(len(kp_query)),
        "n_good_matches": int(len(good)),
        "n_inliers": int(inliers),
        "inlier_ratio": round(float(inliers / len(good)), 4) if good else 0.0,
        "homography_found": bool(homography_found),
        "runtime_ms": round(float(runtime_ms), 2),
    }
    # Private drawing payload; stripped before JSON serialisation.
    result["_kp_ref"] = kp_ref
    result["_kp_query"] = kp_query
    result["_good"] = good
    result["_inlier_matches"] = inlier_matches
    return result


def draw_matches(ref_gray, query_gray, result, max_draw=40):
    """Draw query->reference matches for report figures.

    RANSAC inliers are drawn when available so report figures show the
    geometrically consistent matches instead of every Lowe-ratio match.
    """
    matches = result.get("_inlier_matches") or result["_good"]
    return cv2.drawMatches(
        query_gray,
        result["_kp_query"],
        ref_gray,
        result["_kp_ref"],
        matches[:max_draw],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )


def align_to_reference(query, reference, method="SURF"):
    """Align a query image to the reference frame with feature homography.

    This is the real Member 3 alignment API expected by
    ``cv_modules/morphology.py``; it replaces the temporary
    ``cv_modules/align_stub.py`` stand-in. Matching uses the same fixed
    protocol as the Part 3 comparison: 512x512 grayscale, Gaussian blur,
    query -> reference kNN + Lowe ratio, RANSAC homography.

    Returns a dictionary with the aligned grayscale image, the 3x3
    homography (as nested lists, or ``None`` if estimation failed), and
    matching quality metrics. If alignment fails, ``aligned`` is the
    unmodified 512x512 query image so downstream code can still run.
    """
    ref = load_gray_512(reference)
    qry = load_gray_512(query)
    ref_blurred = blur_for_matching(ref)
    qry_blurred = blur_for_matching(qry)

    t0 = time.perf_counter()
    kp_query, des_query, norm, label = extract_features(qry_blurred, method)
    kp_ref, des_ref, _, _ = extract_features(ref_blurred, method)
    good = good_matches(des_query, des_ref, norm)

    homography = None
    inliers = 0
    aligned = qry.copy()
    if len(good) >= 4:
        src = np.float32([kp_query[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        estimated, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if estimated is not None and mask is not None:
            homography = estimated
            inliers = int(mask.sum())
            aligned = cv2.warpPerspective(qry, homography, (ref.shape[1], ref.shape[0]))

    return {
        "aligned": aligned,
        "homography": homography.tolist() if homography is not None else None,
        "method": label,
        "n_keypoints_ref": int(len(kp_ref)),
        "n_keypoints_query": int(len(kp_query)),
        "n_good_matches": int(len(good)),
        "n_inliers": int(inliers),
        "inlier_ratio": round(float(inliers / len(good)), 4) if good else 0.0,
        "runtime_ms": round(float((time.perf_counter() - t0) * 1000.0), 2),
    }


# ----------------------------------------------------------------------
# Hough lines / circles and polygon fitting
# ----------------------------------------------------------------------

def detect_hough_lines(edges, threshold=80, min_length=60, max_gap=10):
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold,
        minLineLength=min_length, maxLineGap=max_gap,
    )
    if lines is None:
        return []
    return [tuple(map(int, seg)) for seg in np.asarray(lines).reshape(-1, 4)]


def _hough_pass(blurred, param2, min_radius, max_radius, min_dist=100):
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_dist,
        param1=120, param2=param2, minRadius=min_radius, maxRadius=max_radius,
    )
    if circles is None:
        return []
    return [(int(x), int(y), int(r)) for x, y, r in np.round(circles[0]).astype(int)]


def detect_hough_circles(gray512):
    """Two targeted Hough passes for the metal nut.

    Tuned on real MVTec frames: the inner hole (radius 45-95) is a
    reliable localisation feature; the outer ring (radius 140-240) is
    missing on flip images, so ``outer_circle_missing`` is a usable
    flip flag for Member 5's pipeline.
    """
    blurred = cv2.medianBlur(gray512, 5)
    hole = _hough_pass(blurred, param2=50, min_radius=45, max_radius=95)
    outer = _hough_pass(blurred, param2=100, min_radius=140, max_radius=240)
    return {
        "hole_circles": hole,
        "outer_circles": outer,
        "hole_found": bool(hole),
        "outer_circle_missing": not bool(outer),
    }


def make_object_mask(gray512):
    """Otsu object mask with border-based polarity correction."""
    _, mask = cv2.threshold(gray512, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    if np.mean(border) > 127:
        mask = cv2.bitwise_not(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)


def fit_polygon(mask, epsilon_ratio=0.02):
    """Fit a polygon and compute round-part shape features."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {
            "vertices": [], "vertex_count": 0, "contour_area": 0.0,
            "perimeter": 0.0, "circularity": 0.0, "radial_std_ratio": 0.0,
            "mean_radius": 0.0,
        }
    largest = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(largest, True))
    area = float(cv2.contourArea(largest))
    approx = cv2.approxPolyDP(largest, epsilon_ratio * perimeter, True)
    pts = largest.reshape(-1, 2).astype(np.float64)
    centroid = pts.mean(axis=0)
    radii = np.linalg.norm(pts - centroid, axis=1)
    return {
        "vertices": [tuple(map(int, p[0])) for p in approx],
        "vertex_count": int(len(approx)),
        "contour_area": round(area, 1),
        "perimeter": round(perimeter, 1),
        "circularity": round(float(4 * np.pi * area / (perimeter ** 2)), 4) if perimeter else 0.0,
        "radial_std_ratio": round(float(radii.std() / radii.mean()), 4) if radii.mean() else 0.0,
        "mean_radius": round(float(radii.mean()), 1),
    }


# ----------------------------------------------------------------------
# Part 3 processing API
# ----------------------------------------------------------------------

def _public_match(result):
    return {k: v for k, v in result.items() if not k.startswith("_")}


def process(reference, query, out_dir=None, image_name=None, defect_type=None):
    """Run Part 3 for one reference/query pair.

    ``reference`` and ``query`` may be file paths or grayscale/BGR arrays.
    If ``out_dir`` is given, match/Hough/polygon figures and a per-pair
    ``results.json`` are written there. The returned dictionary is the
    Member 5-facing record for this image.
    """
    ref = load_gray_512(reference)
    qry = load_gray_512(query)
    ref_blurred = blur_for_matching(ref)
    qry_blurred = blur_for_matching(qry)

    matching = []
    figures = {}
    out_path = Path(out_dir) if out_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    for method in ("ORB", "SURF"):
        result = match_features(ref_blurred, qry_blurred, method)
        matching.append(_public_match(result))
        if out_path:
            key = "matches_orb" if result["method"] == "ORB" else "matches_surf"
            filename = f"{key}.png"
            cv2.imwrite(str(out_path / filename), draw_matches(ref, qry, result))
            figures[key] = filename

    edges = prepare_edges(qry)
    lines = detect_hough_lines(edges)
    circles = detect_hough_circles(qry)
    hough = {
        "line_count": int(len(lines)),
        "lines": lines,
        **circles,
    }

    polygon = fit_polygon(make_object_mask(qry))

    if out_path:
        hough_img = cv2.cvtColor(qry, cv2.COLOR_GRAY2BGR)
        for x1, y1, x2, y2 in lines:
            cv2.line(hough_img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        for x, y, r in circles["hole_circles"]:
            cv2.circle(hough_img, (x, y), r, (0, 0, 255), 2)
            cv2.circle(hough_img, (x, y), 2, (255, 0, 0), 3)
        for x, y, r in circles["outer_circles"]:
            cv2.circle(hough_img, (x, y), r, (255, 0, 255), 2)
            cv2.circle(hough_img, (x, y), 2, (255, 0, 0), 3)
        cv2.imwrite(str(out_path / "hough.png"), hough_img)
        figures["hough"] = "hough.png"

        poly_img = cv2.cvtColor(qry, cv2.COLOR_GRAY2BGR)
        if polygon["vertices"]:
            pts = np.array(polygon["vertices"], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(poly_img, [pts], True, (255, 128, 0), 2)
        cv2.imwrite(str(out_path / "polygon.png"), poly_img)
        figures["polygon"] = "polygon.png"

    record = {
        "image": image_name or (os.path.basename(str(query)) if isinstance(query, (str, os.PathLike)) else "query"),
        "defect_type": defect_type,
        "matching": matching,
        "hough": hough,
        "polygon": polygon,
        "figures": figures,
    }

    if out_path:
        with open(out_path / "results.json", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

    return record


def _mean(rows, getter):
    values = [getter(r) for r in rows]
    return round(float(np.mean(values)), 4) if values else 0.0


def summarise_by_class(runs):
    summary = {}
    for cls in CLASSES:
        rows = [r for r in runs if r["defect_type"] == cls]
        if not rows:
            continue
        methods = {}
        for method_label in sorted({m["method"] for r in rows for m in r["matching"]}):
            mrows = [next(m for m in r["matching"] if m["method"] == method_label) for r in rows]
            methods[method_label] = {
                "mean_good_matches": _mean(mrows, lambda m: m["n_good_matches"]),
                "mean_inliers": _mean(mrows, lambda m: m["n_inliers"]),
                "mean_inlier_ratio": _mean(mrows, lambda m: m["inlier_ratio"]),
                "mean_runtime_ms": _mean(mrows, lambda m: m["runtime_ms"]),
            }
        summary[cls] = {
            "n_images": len(rows),
            "matching": methods,
            "mean_hough_lines": _mean(rows, lambda r: r["hough"]["line_count"]),
            "hole_found": f"{sum(1 for r in rows if r['hough']['hole_found'])}/{len(rows)}",
            "outer_found": f"{sum(1 for r in rows if not r['hough']['outer_circle_missing'])}/{len(rows)}",
            "mean_polygon_vertices": _mean(rows, lambda r: r["polygon"]["vertex_count"]),
            "mean_circularity": _mean(rows, lambda r: r["polygon"]["circularity"]),
            "mean_radial_std_ratio": _mean(rows, lambda r: r["polygon"]["radial_std_ratio"]),
        }
    return summary


def run_dataset(data_dir, out_dir="outputs/part3", representative_figures=True):
    """Run the fixed 19-image Part 3 evaluation and write aggregate outputs."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    if representative_figures:
        figures_dir.mkdir(parents=True, exist_ok=True)

    reference_path = data_dir / REFERENCE_IMAGE
    if not reference_path.exists():
        raise FileNotFoundError(f"reference image not found: {reference_path}")

    representative = {
        "good/001.png", "bent/000.png", "color/000.png",
        "flip/000.png", "scratch/000.png",
    }
    runs = []
    for cls in CLASSES:
        indexes = (1, 2, 3) if cls == "good" else (0, 1, 2, 3)
        for idx in indexes:
            rel = f"{cls}/{idx:03d}.png"
            query_path = data_dir / rel
            pair_out = None
            if representative_figures and rel in representative:
                pair_out = figures_dir / f"{cls}_{idx:03d}"
            record = process(
                reference_path, query_path, out_dir=pair_out,
                image_name=rel, defect_type=cls,
            )
            if pair_out:
                record["figures"] = {
                    k: f"figures/{cls}_{idx:03d}/{v}" for k, v in record["figures"].items()
                }
            runs.append(record)
            print(f"{rel}: " + "; ".join(
                f"{m['method']} good={m['n_good_matches']} inliers={m['n_inliers']} "
                f"ratio={m['inlier_ratio']:.3f} {m['runtime_ms']:.1f}ms"
                for m in record["matching"]
            ))

    try:
        display_data_dir = str(data_dir.resolve().relative_to(Path.cwd().resolve()))
    except Exception:
        display_data_dir = "MVTec AD metal_nut test split (local mirror)"
    aggregate = {
        "metadata": {
            "member": "Member 3 — Yahya (features & shape)",
            "reference": REFERENCE_IMAGE,
            "preprocessing": "grayscale -> resize 512x512 -> Gaussian blur 5x5 sigma=1.0 for matching; Canny 50/150 L2gradient for Hough lines",
            "matching_direction": "query -> reference",
            "matching_rule": "kNN k=2 + Lowe ratio 0.75; RANSAC homography inliers as accuracy proxy",
            "methods": ["ORB", "SURF (mahotas) with SIFT fallback only if mahotas is unavailable"],
            "data_dir": display_data_dir,
            "n_runs": len(runs),
        },
        "runs": runs,
        "summary_by_class": summarise_by_class(runs),
    }

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)

    csv_path = out_dir / "summary_by_class.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "class", "method", "n_images", "mean_good_matches", "mean_inliers",
            "mean_inlier_ratio", "mean_runtime_ms", "mean_hough_lines",
            "hole_found", "outer_found", "mean_polygon_vertices",
            "mean_circularity", "mean_radial_std_ratio",
        ])
        for cls, row in aggregate["summary_by_class"].items():
            for method, m in row["matching"].items():
                writer.writerow([
                    cls, method, row["n_images"], m["mean_good_matches"],
                    m["mean_inliers"], m["mean_inlier_ratio"], m["mean_runtime_ms"],
                    row["mean_hough_lines"], row["hole_found"], row["outer_found"],
                    row["mean_polygon_vertices"], row["mean_circularity"],
                    row["mean_radial_std_ratio"],
                ])

    print(f"Wrote {out_dir / 'results.json'} and {csv_path}")
    return aggregate


__all__ = [
    "process",
    "run_dataset",
    "align_to_reference",
    "match_features",
    "detect_hough_lines",
    "detect_hough_circles",
    "fit_polygon",
    "load_gray_512",
]
