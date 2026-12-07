"""Run Yahya's Part 3 evaluation on real MVTec metal_nut test images.

Fixed protocol: reference ``good/000.png``; queries are 3 good controls
(001-003) plus 000-003 of bent/color/flip/scratch (19 runs). Outputs go
to ``outputs/part3/results.json`` and ``outputs/part3/summary_by_class.csv``
with representative figures under ``outputs/part3/figures/``.

Usage (from the repository root):
  python parts/run_part3_real.py --data-dir data/metal_nut/test

If the repository copy of the dataset is not present, pass the local
MVTec mirror test folder instead, for example:
  python parts/run_part3_real.py --data-dir data_mirror/metal_nut/test
"""

from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cv_modules.features_shape import run_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/metal_nut/test")
    parser.add_argument("--out-dir", default="outputs/part3")
    args = parser.parse_args()
    run_dataset(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
