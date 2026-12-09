"""Checks of the parcel pooling: ``poetry run pytest -q experiments/2026-12-09_parcel_classification/test_pooling.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pooling  # noqa: E402


def test_bilinear_matrix_matches_torch():
    """The 1-D weights reproduce ``F.interpolate(..., mode="bilinear", align_corners=False)``."""
    rng = np.random.default_rng(0)
    for h, w, out in [(14, 14, 224), (16, 16, 224), (3, 5, 17)]:
        f = rng.normal(size=(2, h, w)).astype(np.float32)
        ref = torch.nn.functional.interpolate(torch.from_numpy(f)[None], size=(out, out), mode="bilinear",
                                              align_corners=False)[0].numpy()
        ay, ax = pooling.bilinear_matrix(h, out), pooling.bilinear_matrix(w, out)
        got = np.einsum("ia,cab,jb->cij", ay, f, ax)
        assert np.allclose(got, ref, atol=1e-5)
        assert np.allclose(ay.sum(1), 1.0) and np.allclose(ax.sum(1), 1.0)


def test_token_pooling_equals_mean_of_stretched_map():
    """Pooling tokens through the weights equals stretching to 10 m and averaging over each parcel."""
    rng = np.random.default_rng(1)
    c, h, out = 6, 14, 224
    feats = rng.normal(size=(c, h, h)).astype(np.float32)
    parcels = rng.integers(0, 4, size=(out, out)).astype(np.int64)      # 0 = no parcel
    mask = rng.integers(-1, 3, size=(out, out)).astype(np.int64)        # -1 = outside the scheme
    mask[parcels == 0] = -1
    # one class per parcel, as the chip set guarantees
    for p in (1, 2, 3):
        mask[(parcels == p) & (mask >= 0)] = p - 1
    ids, sums, counts, npix, ref = pooling.chip_parcel_sums_tokens(feats, mask, parcels)
    stretched = torch.nn.functional.interpolate(torch.from_numpy(feats)[None], size=(out, out), mode="bilinear",
                                                align_corners=False)[0].numpy()
    for i, p in enumerate(ids):
        sel = (parcels == p) & (mask >= 0)
        assert counts[i, 0] == sel.sum() == npix[i]
        assert np.allclose(sums[i] / counts[i, 0], stretched[:, sel].mean(1), atol=1e-4)
        assert ref[i] == p - 1


def test_dense_pooling_skips_nan_per_channel():
    """A NaN pixel leaves only its own channel's mean, as for a month never observed."""
    x = np.ones((2, 4, 4), np.float32)
    x[1, 0, 0] = np.nan
    x[0, 1, 1] = 5.0
    parcels = np.zeros((4, 4), np.int64)
    parcels[:2, :2] = 7
    mask = np.where(parcels > 0, 3, -1)
    ids, sums, counts, npix, ref = pooling.chip_parcel_sums_dense(x, mask, parcels)
    assert ids.tolist() == [7] and ref.tolist() == [3] and npix.tolist() == [4]
    assert counts[0].tolist() == [4, 3]
    assert np.allclose(sums[0] / counts[0], [(3 + 5) / 4, 1.0])


def test_accumulator_pools_across_chips():
    acc = pooling.Accumulator(np.array([3, 9, 12]), channels=2, per_channel=True)
    acc.add(np.array([9, 3]), np.array([[1.0, 2.0], [4.0, 4.0]]), np.array([[1, 1], [2, 2]]), np.array([1, 2]),
            np.array([1, 0]))
    acc.add(np.array([9]), np.array([[3.0, 6.0]]), np.array([[1, 2]]), np.array([2]), np.array([1]))
    acc.add(np.array([5]), np.array([[1.0, 1.0]]), np.array([[1, 1]]), np.array([1]), np.array([0]))   # not wanted
    mean, n, ref = acc.result()
    assert np.allclose(mean[0], [2.0, 2.0]) and np.allclose(mean[1], [2.0, 8.0 / 3.0])
    assert np.isnan(mean[2]).all() and n.tolist() == [2, 3, 0]
    assert ref.tolist() == [0, 1, -1]
