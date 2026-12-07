"""Member 3 (Yahya) — features & shape CLI wrapper.

The implementation lives in ``cv_modules/features_shape.py`` so the whole
team imports Part 3 the same way as the other ``cv_modules`` stages. This
file keeps the ``parts/part3_features_shape.py`` entry point promised in
``TASKS.md`` and exposes the same ``process`` function for Member 5.

Examples (from the repository root):
  python parts/part3_features_shape.py \
      --reference data/metal_nut/test/good/000.png \
      --query data/metal_nut/test/bent/000.png \
      --out-dir outputs/part3/bent_000

  python parts/run_part3_real.py --data-dir data/metal_nut/test
"""

from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cv_modules.features_shape import (  # noqa: E402,F401
    align_to_reference,
    detect_hough_circles,
    detect_hough_lines,
    fit_polygon,
    match_features,
    process,
    run_dataset,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="good reference image")
    parser.add_argument("--query", required=True, help="test image to inspect")
    parser.add_argument("--out-dir", default="outputs/part3/single_pair")
    args = parser.parse_args()

    record = process(args.reference, args.query, out_dir=args.out_dir)
    for m in record["matching"]:
        print(
            f"{m['method']}: good={m['n_good_matches']} inliers={m['n_inliers']} "
            f"ratio={m['inlier_ratio']:.3f} runtime={m['runtime_ms']:.1f} ms"
        )
    print(
        f"Hough: {record['hough']['line_count']} lines, "
        f"hole={record['hough']['hole_found']}, "
        f"outer_missing={record['hough']['outer_circle_missing']}"
    )
    print(
        f"Polygon: {record['polygon']['vertex_count']} vertices, "
        f"circularity={record['polygon']['circularity']:.3f}, "
        f"radial_std={record['polygon']['radial_std_ratio']:.3f}"
    )
    print(f"Outputs in {args.out_dir}")


if __name__ == "__main__":
    main()
