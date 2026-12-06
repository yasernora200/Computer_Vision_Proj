import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cv_modules import canny_edges, gaussian_blur  # noqa: E402
from cv_modules.io_utils import DATA_ROOT  # noqa: E402
from cv_modules.morphology import (clean_mask, defect_area_ratio, endpoints,  # noqa: E402
                                   find_defects, hit_or_miss, skeleton,
                                   structuring_element, thicken, thin)


def n_components(img, connectivity=4):
    # 4-connectivity for solid parts: a one-pixel diagonal gap separates two parts.
    # Use 8 for one-pixel-wide lines such as a skeleton.
    return cv2.connectedComponents((img > 0).astype(np.uint8), connectivity=connectivity)[0] - 1


def disc(size=200, radius=70, center=None):
    center = center or (size // 2, size // 2)
    img = np.zeros((size, size), np.uint8)
    cv2.circle(img, center, radius, 255, -1)
    return img


# ---------------- structuring element ----------------
@pytest.mark.parametrize("shape", ["rect", "ellipse", "cross"])
def test_structuring_element_shape_and_size(shape):
    se = structuring_element(shape, 7)
    assert se.shape == (7, 7) and se.dtype == np.uint8 and se[3, 3] == 1


def test_structuring_element_cross_and_rect_differ():
    assert structuring_element("rect", 5).sum() == 25
    assert structuring_element("cross", 5).sum() == 9


@pytest.mark.parametrize("shape,size", [("triangle", 5), ("rect", 4), ("rect", 0)])
def test_structuring_element_rejects_bad_input(shape, size):
    with pytest.raises(ValueError):
        structuring_element(shape, size)


# ---------------- clean_mask ----------------
def test_clean_mask_fills_a_ring_with_a_gap():
    edges = np.zeros((200, 200), np.uint8)
    cv2.circle(edges, (100, 100), 70, 255, 1)
    edges[28:36, 98:102] = 0                         # a small gap in the outline
    mask = clean_mask(edges)
    assert set(np.unique(mask)) <= {0, 255}
    inter = ((mask > 0) & (disc() > 0)).sum()
    union = ((mask > 0) | (disc() > 0)).sum()
    assert inter / union > 0.95


def test_clean_mask_keeps_only_the_largest_object():
    edges = np.zeros((200, 200), np.uint8)
    cv2.circle(edges, (80, 100), 60, 255, 1)
    cv2.circle(edges, (175, 25), 12, 255, 1)         # small stray ring
    mask = clean_mask(edges)
    assert n_components(mask) == 1 and mask[25, 175] == 0


def test_clean_mask_empty_and_validation():
    assert clean_mask(np.zeros((64, 64), np.uint8)).sum() == 0
    with pytest.raises(ValueError):
        clean_mask(np.zeros((64, 64, 3), np.uint8))
    with pytest.raises(ValueError):
        clean_mask(np.zeros((64, 64), np.float32))


# ---------------- hit-or-miss, thinning, skeleton, endpoints ----------------
def test_hit_or_miss_finds_isolated_pixels_only():
    img = np.zeros((20, 20), np.uint8)
    img[5, 5] = 255                                  # isolated
    img[10:13, 10:13] = 255                          # block, not isolated
    kernel = np.array([[-1, -1, -1], [-1, 1, -1], [-1, -1, -1]], np.int8)
    hits = hit_or_miss(img, kernel)
    assert hits[5, 5] == 255 and hits.sum() == 255


def test_skeleton_of_a_bar_is_a_thin_connected_subset():
    bar = np.zeros((60, 120), np.uint8)
    bar[20:40, 10:110] = 255
    s = skeleton(bar)
    assert s.sum() > 0 and n_components(s, 8) == 1
    assert ((s > 0) & (bar == 0)).sum() == 0         # inside the shape
    assert (s > 0).sum() < (bar > 0).sum() * 0.15    # much thinner
    assert np.array_equal(skeleton(s), s)            # idempotent


def test_endpoints_of_a_line_are_its_two_ends():
    line = np.zeros((20, 40), np.uint8)
    line[10, 5:35] = 255
    ends = endpoints(line)
    ys, xs = np.nonzero(ends)
    assert sorted(zip(ys.tolist(), xs.tolist())) == [(10, 5), (10, 34)]


def test_skeleton_validation():
    with pytest.raises(ValueError):
        skeleton(np.zeros((8, 8, 3), np.uint8))


# ---------------- thickening vs dilation ----------------
def two_blobs():
    a = np.zeros((60, 60), np.uint8)
    a[10:50, 10:27] = 255
    a[10:50, 33:50] = 255                            # 6 px gap between them
    return a


def test_thicken_contains_the_shape():
    a = two_blobs()
    assert ((a > 0) & (thicken(a, 5) == 0)).sum() == 0
    assert (thicken(a, 5) > 0).sum() > (a > 0).sum()


def test_thickening_keeps_parts_separate_but_dilation_merges_them():
    a = two_blobs()
    assert n_components(a) == 2
    assert n_components(cv2.dilate(a, structuring_element("rect", 9))) == 1
    assert n_components(thicken(a, 10)) == 2


def test_thin_with_few_iterations_is_between_shape_and_skeleton():
    bar = np.zeros((60, 120), np.uint8)
    bar[20:40, 10:110] = 255
    part = thin(bar, 2)
    assert skeleton(bar).sum() < part.sum() < bar.sum()


# ---------------- defects ----------------
def textured_nut(seed=0):
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (256, 256)).astype(np.float32), (0, 0), 3)
    img = (110 + 12 * tex / tex.std()).astype(np.uint8)
    mask = disc(256, 90)
    return cv2.bitwise_and(img, img, mask=mask), mask


def test_reference_mode_no_defects_on_identical_image():
    ref, ref_mask = textured_nut()
    assert find_defects(ref.copy(), ref_mask.copy(), ref, ref_mask).sum() == 0


def test_reference_mode_finds_a_dark_spot():
    ref, ref_mask = textured_nut()
    gray = ref.copy()
    cv2.circle(gray, (150, 110), 14, 0, -1)
    out = find_defects(gray, ref_mask, ref, ref_mask)
    assert set(np.unique(out)) <= {0, 255}
    spot = np.zeros_like(out)
    cv2.circle(spot, (150, 110), 14, 255, -1)
    assert ((out > 0) & (spot > 0)).sum() > 0.5 * (spot > 0).sum()
    assert ((out > 0) & (spot == 0)).sum() < 0.3 * (spot > 0).sum()


def test_reference_mode_finds_a_shape_defect():
    ref, ref_mask = textured_nut()
    mask = ref_mask.copy()
    mask[60:110, 40:100] = 0                         # part of the outline missing
    out = find_defects(cv2.bitwise_and(ref, ref, mask=mask), mask, ref, ref_mask)
    assert out[70:100, 55:90].sum() > 0 and out[200:, 200:].sum() == 0


def test_reference_and_ref_mask_must_come_together():
    ref, ref_mask = textured_nut()
    with pytest.raises(ValueError):
        find_defects(ref, ref_mask, reference=ref)


def test_single_image_mode_returns_binary_map_of_same_shape():
    ref, ref_mask = textured_nut()
    out = find_defects(ref, ref_mask)
    assert out.shape == ref.shape and out.dtype == np.uint8
    assert set(np.unique(out)) <= {0, 255}


def test_single_image_mode_on_flat_image_finds_nothing():
    flat = np.full((200, 200), 90, np.uint8)
    assert find_defects(flat, disc()).sum() == 0


def test_defect_area_ratio():
    mask = disc()
    defects = np.zeros_like(mask)
    defects[90:110, 90:110] = 255
    assert defect_area_ratio(defects, mask) == pytest.approx(400 / (mask > 0).sum())
    assert defect_area_ratio(defects, np.zeros_like(mask)) == 0.0


# ---------------- real data (skipped when the dataset is missing) ----------------
needs_data = pytest.mark.skipif(
    not ((DATA_ROOT / "test" / "good").exists() and (DATA_ROOT / "reference.png").exists()),
    reason="dataset or reference.png not found in data/metal_nut")


def load(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


@needs_data
def test_clean_mask_gives_one_solid_object_on_good_nuts():
    paths = sorted((DATA_ROOT / "test" / "good").glob("*.png"))
    ok = 0
    for p in paths:
        m = clean_mask(canny_edges(gaussian_blur(load(p), 5, 1.0)))
        area = (m > 0).mean()
        ok += n_components(m) == 1 and 0.35 < area < 0.65
    assert ok / len(paths) >= 0.9


@needs_data
def test_alignment_correlation_separates_flipped_nuts():
    from cv_modules.align_stub import align_by_rotation

    def nut(g):
        return clean_mask(canny_edges(gaussian_blur(g, 5, 1.0)))

    ref = load(DATA_ROOT / "reference.png")
    ref_mask = nut(ref)
    scores = {}
    for cat in ("good", "flip"):
        vals = []
        for p in sorted((DATA_ROOT / "test" / cat).glob("*.png"))[:6]:
            g = load(p)
            vals.append(align_by_rotation(g, nut(g), ref, ref_mask)[3])
        scores[cat] = vals
    assert min(scores["good"]) > max(scores["flip"])


@needs_data
def test_few_false_alarms_on_good_nuts_with_reference():
    from cv_modules.align_stub import align_by_rotation

    def nut(g):
        return clean_mask(canny_edges(gaussian_blur(g, 5, 1.0)))

    ref = load(DATA_ROOT / "reference.png")
    ref_mask = nut(ref)
    ratios = []
    for p in sorted((DATA_ROOT / "test" / "good").glob("*.png"))[:8]:
        g = load(p)
        aligned, am, _, _ = align_by_rotation(g, nut(g), ref, ref_mask)
        ratios.append(defect_area_ratio(find_defects(aligned, am, ref, ref_mask), am))
    assert np.mean(ratios) < 0.05
