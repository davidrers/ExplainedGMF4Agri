"""Checks of the raw-band baseline: the 168-channel stack's layout, per-channel piece sums over finite values, the
parcel vectors built from them, and the runner's handling of its arm.

    poetry run pytest -q experiments/2026-12-10_zone_eu_parcel/test_raw_bands.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import raw_bands as rb  # noqa: E402
import tessera_head as th  # noqa: E402

ZMINI = REPO / "data" / "eurocrops_chips" / "EU_2021_zones9_mini"


def _toy():
    g = np.random.default_rng(0)
    x = g.normal(size=(5, 6, 6)).astype(np.float32)
    x[2, 0, 0] = np.nan                       # one missing value of one channel
    x[4, :3, :] = np.nan                      # a channel missing over half the chip
    parcels = np.zeros((6, 6), np.int64)
    parcels[:3, :] = 11
    parcels[3:, :4] = 12
    mask = np.where(parcels == 11, 3, np.where(parcels == 12, 1, -1))
    mask[5, 0] = -1                           # an unlabelled pixel inside parcel 12
    return x, mask, parcels


def test_stack_pieces_sum_each_channel_over_its_finite_values():
    x, mask, parcels = _toy()
    pc = rb.stack_pieces(x, mask, parcels)
    assert pc["parcel_id"].tolist() == [11, 12] and pc["label"].tolist() == [3, 1]
    for i, p in enumerate([11, 12]):
        sel = (parcels == p) & (mask >= 0)
        assert pc["count"][i] == sel.sum()
        v = x[:, sel]
        np.testing.assert_allclose(pc["sums"][i], np.nansum(v, 1), rtol=1e-5)
        np.testing.assert_array_equal(pc["nvalid"][i], np.isfinite(v).sum(1))
    assert pc["nvalid"][0, 4] == 0            # channel 4 never finite in parcel 11


def test_stack_pieces_without_labelled_pixels():
    x, mask, parcels = _toy()
    pc = rb.stack_pieces(x, np.full_like(mask, -1), parcels)
    assert len(pc["parcel_id"]) == 0 and pc["nvalid"].shape == (0, 5) and pc["sums"].shape == (0, 5)


def test_pieces_give_per_channel_means_across_chips(tmp_path):
    x, mask, parcels = _toy()
    a, b = rb.stack_pieces(x, mask, parcels), rb.stack_pieces(x * 2, mask, parcels)
    rows = {"chips": np.array(["A", "B"]), "piece_chip": np.concatenate([np.zeros(2, np.int32), np.ones(2, np.int32)])}
    for k in ("parcel_id", "label", "count", "nvalid", "sums"):
        rows[k] = np.concatenate([a[k], b[k]])
    np.savez(tmp_path / "chunk_0000.npz", **rows)
    p = th.Pieces(tmp_path)
    v = p.vectors(["A", "B"])
    assert v["ids"].tolist() == [11, 12]
    sel = (parcels == 11) & (mask >= 0)
    want = np.nanmean(np.concatenate([x[:, sel], 2 * x[:, sel]], 1), 1)
    want[4] = np.nan                           # never finite: NaN, standardised to the mean later
    np.testing.assert_allclose(v["X"][0], want, rtol=1e-5)
    assert v["npix"][0] == 2 * sel.sum()
    one = p.vectors(["A"])
    np.testing.assert_allclose(one["X"][1], np.nanmean(x[:, (parcels == 12) & (mask >= 0)], 1), rtol=1e-5)


@pytest.mark.skipif(not ZMINI.exists(), reason="needs the zone pilot chip set")
def test_stack_is_month_major_s2_then_s1():
    import rasterio

    cid = sorted(p.name[: -len("_merged.tif")] for p in (ZMINI / "chips").glob("*_merged.tif"))[0]
    x = rb.read_stack(ZMINI / "chips", cid, s2_bands=12, n_months=12)
    assert x.shape == (168, 224, 224) and x.dtype == np.float32
    with rasterio.open(ZMINI / "chips" / f"{cid}_merged.tif") as s:
        s2 = s.read().astype(np.float32)
    with rasterio.open(ZMINI / "chips" / f"{cid}_s1rtc.tif") as s:
        s1 = s.read().astype(np.float32)
    for m in (0, 5, 11):
        np.testing.assert_array_equal(x[m * 14:m * 14 + 12], s2[m * 12:(m + 1) * 12])
        np.testing.assert_array_equal(x[m * 14 + 12:(m + 1) * 14], s1[m * 2:(m + 1) * 2])


@pytest.mark.skipif(not ZMINI.exists(), reason="needs the zone pilot chip set")
def test_pool_pieces_writes_resumable_chunks(tmp_path):
    cids = sorted(p.name[: -len("_merged.tif")] for p in (ZMINI / "chips").glob("*_merged.tif"))[:3]
    rb.pool_pieces(ZMINI, cids[:2], tmp_path, workers=2, log=lambda *_: None)
    rb.pool_pieces(ZMINI, cids, tmp_path, workers=2, log=lambda *_: None)      # adds only the third chip
    p = th.Pieces(tmp_path)
    assert p.chips == set(cids) and len(list(tmp_path.glob("chunk_*.npz"))) == 2
    assert p.nvalid.shape[1] == p.sums.shape[1] == 168


def test_runner_loads_a_stack_arm_and_checks_what_it_reads():
    import run
    from gfm4agri.pipeline.config import CONFIGS, arm_dirs

    arm = run.load_arm_any("mlp_raw_s2s1", arm_dirs(HERE / "raw.yaml", CONFIGS))
    assert arm["route"] == "stack" and arm["reads"] == "unet_r18_scratch_s2s1"
    assert run.chipset_view({"mlp_raw_s2s1": arm})["mlp_raw_s2s1"]["model"]["backbone"] == "unet_r18_scratch_s2s1"
