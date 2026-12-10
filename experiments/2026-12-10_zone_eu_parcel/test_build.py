"""The chip set's rule of one class per parcel piece."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import build_chipset as bc  # noqa: E402


def test_one_class_per_piece():
    parcels = np.array([[1, 1, 1, 2], [1, 3, 3, 2], [0, 4, 4, 2]])
    mask = np.array([[5, 5, 2, 7], [5, 1, 4, -1], [3, 6, 6, 7]])
    out, pieces, pixels = bc.resolve_mixed(mask, parcels)
    # parcel 1: class 5 x3 beats class 2 x1; parcel 2: 7 x2, the unlabelled pixel stays; parcel 3: tie 1/4, all
    # ignored; parcel 4 and the unlabelled-parcel pixel untouched
    want = np.array([[5, 5, -1, 7], [5, -1, -1, -1], [3, 6, 6, 7]])
    assert np.array_equal(out, want)
    assert (pieces, pixels) == (2, 3)
    assert np.array_equal(mask[0], [5, 5, 2, 7])           # the input is not changed


def test_clean_chip_unchanged():
    parcels = np.array([[1, 1], [2, 0]])
    mask = np.array([[3, 3], [-1, 4]])
    out, pieces, pixels = bc.resolve_mixed(mask, parcels)
    assert out is mask and (pieces, pixels) == (0, 0)
