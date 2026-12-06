import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cv_modules import auto_thresholds, canny_edges, gaussian_blur  # noqa: E402
from cv_modules.io_utils import DATA_ROOT  # noqa: E402


def white_square(size=128, lo=40, hi=200):
    img = np.full((size, size), lo, np.uint8)
    img[32:96, 32:96] = hi
    return img


# ---------------- Gaussian ----------------
def test_gaussian_keeps_shape_and_dtype():
    img = np.random.default_rng(0).integers(0, 256, (64, 80), dtype=np.uint8)
    out = gaussian_blur(img, 5, 1.0)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_gaussian_constant_image_unchanged():
    img = np.full((50, 50), 117, np.uint8)
    assert np.array_equal(gaussian_blur(img, 7, 2.0), img)


def test_gaussian_reduces_noise():
    rng = np.random.default_rng(1)
    noisy = np.clip(128 + rng.normal(0, 20, (128, 128)), 0, 255).astype(np.uint8)
    assert gaussian_blur(noisy, 5, 1.5).std() < noisy.std() * 0.6


def test_gaussian_stronger_sigma_smooths_more():
    rng = np.random.default_rng(2)
    noisy = rng.integers(0, 256, (96, 96), dtype=np.uint8)
    assert gaussian_blur(noisy, 9, 3.0).std() < gaussian_blur(noisy, 9, 1.0).std()


@pytest.mark.parametrize("size", [0, 2, 4, -3])
def test_gaussian_rejects_bad_size(size):
    with pytest.raises(ValueError):
        gaussian_blur(np.zeros((8, 8), np.uint8), size, 1.0)


def test_gaussian_rejects_bad_sigma_and_input():
    with pytest.raises(ValueError):
        gaussian_blur(np.zeros((8, 8), np.uint8), 5, 0)
    with pytest.raises(ValueError):
        gaussian_blur(np.zeros((8, 8, 3), np.uint8), 5, 1.0)
    with pytest.raises(ValueError):
        gaussian_blur(np.zeros((8, 8), np.float32), 5, 1.0)


# ---------------- Canny ----------------
def test_canny_output_is_binary_uint8():
    e = canny_edges(gaussian_blur(white_square()), 50, 150)
    assert e.dtype == np.uint8 and e.shape == (128, 128)
    assert set(np.unique(e)) <= {0, 255}


def test_canny_square_gives_only_its_border():
    e = canny_edges(gaussian_blur(white_square()), 50, 150)
    ys, xs = np.nonzero(e)
    assert len(ys) > 0
    # every edge pixel lies within 3 px of the square's border (32..95)
    d_in = np.minimum.reduce([np.abs(xs - 32), np.abs(xs - 95), np.abs(ys - 32), np.abs(ys - 95)])
    assert d_in.max() <= 3
    # nothing inside the flat square or in the flat background
    assert e[40:88, 40:88].sum() == 0 and e[:20].sum() == 0


def test_canny_flat_image_has_no_edges():
    assert canny_edges(np.full((64, 64), 90, np.uint8), 50, 150).sum() == 0
    assert canny_edges(np.full((64, 64), 90, np.uint8)).sum() == 0  # auto thresholds too


def test_canny_lower_thresholds_find_more_edges():
    rng = np.random.default_rng(3)
    img = gaussian_blur(rng.integers(0, 256, (96, 96), dtype=np.uint8), 5, 1.0)
    assert (canny_edges(img, 5, 15) > 0).sum() > (canny_edges(img, 80, 200) > 0).sum()


def test_canny_one_threshold_derives_the_other():
    img = gaussian_blur(white_square())
    assert np.array_equal(canny_edges(img, low=20), canny_edges(img, 20, 60))
    assert np.array_equal(canny_edges(img, high=60), canny_edges(img, 20, 60))


@pytest.mark.parametrize("low,high", [(100, 50), (50, 50), (-1, 10)])
def test_canny_rejects_bad_thresholds(low, high):
    with pytest.raises(ValueError):
        canny_edges(white_square(), low, high)


# ---------------- auto thresholds ----------------
def test_auto_thresholds_ordered_and_positive():
    lo, hi = auto_thresholds(gaussian_blur(white_square()))
    assert 1 <= lo < hi


def test_auto_thresholds_adapt_to_contrast():
    low_contrast = auto_thresholds(white_square(lo=40, hi=70))
    high_contrast = auto_thresholds(white_square(lo=10, hi=240))
    assert high_contrast[1] > low_contrast[1]


# ---------------- real data (skipped when the dataset is missing) ----------------
needs_data = pytest.mark.skipif(not (DATA_ROOT / "test" / "good").exists(),
                                reason="dataset not found in data/metal_nut")


@needs_data
def test_auto_canny_closes_the_outline_on_good_nuts():
    from evaluate_edges import iou, mask_from_edges, reference_foreground

    paths = sorted((DATA_ROOT / "test" / "good").glob("*.png"))
    ok = 0
    for p in paths:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        edges = canny_edges(gaussian_blur(g, 5, 1.0))
        if iou(mask_from_edges(edges), reference_foreground(g)) >= 0.9:
            ok += 1
    assert ok / len(paths) >= 0.9        # DoD: closed outline on >= 90% of good images


@needs_data
def test_dataset_images_have_the_agreed_format():
    p = next((DATA_ROOT / "test" / "good").glob("*.png"))
    img = cv2.imread(str(p))
    assert img.shape == (512, 512, 3) and img.dtype == np.uint8
    ref = cv2.imread(str(DATA_ROOT / "reference.png"))
    assert ref is not None and ref.shape == (512, 512, 3)
