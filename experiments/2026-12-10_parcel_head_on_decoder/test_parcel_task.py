"""Checks of the parcel head on the decoder: piece pooling, whole-parcel accumulation, and that the parcel raster
gets the same flip and rotation as the mask and the image on both data paths.

    poetry run pytest -q experiments/2026-12-10_parcel_head_on_decoder/test_parcel_task.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import parcel_task as pt  # noqa: E402
from gfm4agri.benchmark.cached import apply_d4  # noqa: E402
from gfm4agri.benchmark.segmentation_data import AUGMENT_SYMMETRIES  # noqa: E402

MINI = REPO / "data" / "eurocrops_chips" / "EE_2021_rev_mini"
BIG = 22_253_348          # a parcel id beyond 2**24, as in Estonia


def _toy(seed=0):
    g = np.random.default_rng(seed)
    b, c, h, w = 2, 3, 8, 8
    feats = g.normal(size=(b, c, h, w)).astype(np.float32)
    parcels = np.zeros((b, h, w), np.int64)
    parcels[0, :4, :] = BIG
    parcels[0, 4:, :5] = 7
    parcels[1, :, :3] = BIG              # the same parcel in the second chip: a second piece
    parcels[1, :, 3:] = 9
    cls = {BIG: 2, 7: 0, 9: 5}
    mask = np.vectorize(lambda p: cls.get(p, -1))(parcels).astype(np.int64)
    mask[0, 0, 0] = -1                    # an unlabelled pixel inside a parcel
    mask[1, 0, 7] = -1
    return feats, mask, parcels, cls


def test_pool_fragments_matches_numpy():
    feats, mask, parcels, cls = _toy()
    fr = pt.pool_fragments(torch.from_numpy(feats), torch.from_numpy(mask), torch.from_numpy(parcels))
    got = {(int(b), int(p)): (s.numpy(), int(n), int(lab)) for b, p, s, n, lab in
           zip(fr["chip"], fr["parcel"], fr["sums"], fr["counts"], fr["label"])}
    want = {}
    for b in range(feats.shape[0]):
        for p in np.unique(parcels[b]):
            sel = (parcels[b] == p) & (mask[b] >= 0) & (p > 0)
            if sel.any():
                want[(b, int(p))] = (feats[b][:, sel].sum(1), int(sel.sum()), cls[int(p)])
    assert set(got) == set(want)
    for k in want:
        np.testing.assert_allclose(got[k][0], want[k][0], rtol=1e-5)
        assert got[k][1:] == want[k][1:]


def test_pool_fragments_rejects_two_classes():
    feats, mask, parcels, _ = _toy()
    mask[0, 1, 1] = 3                     # one pixel of parcel BIG in another class
    with pytest.raises(ValueError):
        pt.pool_fragments(torch.from_numpy(feats), torch.from_numpy(mask), torch.from_numpy(parcels))


def test_accumulator_gives_whole_parcel_means():
    feats, mask, parcels, cls = _toy()
    ids = np.array([7, 9, 11, BIG], np.int64)          # 11 has no pixel and is dropped
    acc = pt.ParcelAccumulator(ids, feats.shape[1], "cpu")
    for b in range(feats.shape[0]):                     # one chip per batch
        acc.add(pt.pool_fragments(torch.from_numpy(feats[b:b + 1]), torch.from_numpy(mask[b:b + 1]),
                                  torch.from_numpy(parcels[b:b + 1])))
    got_ids, means, labels, npix = acc.result()
    assert got_ids.tolist() == [7, 9, BIG]
    for i, p in enumerate(got_ids.tolist()):
        sel = (parcels == p) & (mask >= 0)
        want = feats.transpose(0, 2, 3, 1)[sel].mean(0)
        np.testing.assert_allclose(means[i].numpy(), want, rtol=1e-5)
        assert int(labels[i]) == cls[p] and int(npix[i]) == int(sel.sum())


def test_accumulator_rejects_unknown_parcels():
    feats, mask, parcels, _ = _toy()
    acc = pt.ParcelAccumulator(np.array([7, 9], np.int64), feats.shape[1], "cpu")
    with pytest.raises(ValueError):
        acc.add(pt.pool_fragments(torch.from_numpy(feats), torch.from_numpy(mask), torch.from_numpy(parcels)))


@pytest.mark.parametrize("k,flip", AUGMENT_SYMMETRIES)
def test_d4_torch_is_the_core_d4(k, flip):
    g = np.random.default_rng(1)
    a2 = g.integers(0, 100, size=(6, 6))
    np.testing.assert_array_equal(pt.d4_torch(torch.from_numpy(a2), k, flip).numpy(), apply_d4(a2, k, flip))
    a4 = g.normal(size=(3, 2, 6, 6)).astype(np.float32)          # (C, T, H, W)
    hwc = a4.transpose(2, 3, 0, 1).reshape(6, 6, -1)
    want = apply_d4(hwc, k, flip).reshape(6, 6, 3, 2).transpose(2, 3, 0, 1)
    np.testing.assert_array_equal(pt.d4_torch(torch.from_numpy(a4), k, flip).numpy(), want)


@pytest.mark.skipif(not MINI.exists(), reason="needs the pilot chip set")
@pytest.mark.parametrize("k,flip", AUGMENT_SYMMETRIES)
def test_end_to_end_sample_is_turned_as_the_core_turns_it(k, flip, monkeypatch):
    """The U-Net path: image, mask and parcels of one training chip under each symmetry, against the core NumpyD4
    on the flattened (H, W, T x C) stack, which is what TerraTorch's transform pipeline hands it."""
    from gfm4agri.benchmark.segmentation_data import _numpy_d4
    from gfm4agri.pipeline.config import resolve_split

    dm = pt.ParcelSegDataModule(MINI, "unet_r18_scratch_s2s1", normalisation="chips", batch_size=1, num_workers=0,
                                augment=True, split_dir=resolve_split(MINI))
    dm.setup("fit")
    ds = dm.train_dataset
    ds.d4 = False
    plain = ds[0]
    img, mask, par = plain["image"], plain["mask"], plain["parcels"]
    assert img.dim() == 4 and tuple(img.shape[-2:]) == tuple(mask.shape) == tuple(par.shape) == (224, 224)
    assert img.shape[0] == 14 and img.shape[1] == 12          # (C, T, H, W): 12 S2 + 2 S1 bands, 12 months
    ds.d4 = True
    monkeypatch.setattr(torch, "randint", lambda *a, **kw: torch.tensor(AUGMENT_SYMMETRIES.index((k, flip))))
    turned = ds[0]
    core = _numpy_d4()
    hwc = img.permute(2, 3, 1, 0).reshape(224, 224, -1).numpy()       # flattened (H, W, T x C)
    want = core._apply(hwc, k, flip).reshape(224, 224, 12, 14).transpose(3, 2, 0, 1)
    np.testing.assert_array_equal(turned["image"].numpy(), want)
    np.testing.assert_array_equal(turned["mask"].numpy(), core._apply(mask.numpy(), k, flip))
    np.testing.assert_array_equal(turned["parcels"].numpy(), core._apply(par.numpy(), k, flip))


@pytest.mark.skipif(not (REPO / "data/embeddings/terramind_v1_large_s2s1/EE_2021_rev_mini/cache.json").exists(),
                    reason="needs the pilot feature cache")
def test_cached_sample_keeps_parcels_on_the_mask():
    """The token path: under every cached variant each parcel keeps one class, and its pixel count and class are
    those of the unturned rasters."""
    from gfm4agri.pipeline.config import resolve_split

    cache = REPO / "data/embeddings/terramind_v1_large_s2s1/EE_2021_rev_mini"
    dm = pt.ParcelCachedDataModule(MINI, cache, batch_size=1, num_workers=0, split_dir=resolve_split(MINI))
    dm.setup("fit")
    ds = dm.train_dataset
    cid = ds.chip_ids[0]
    raw_m, raw_p = pt._read_int(str(ds.label_dir / f"{cid}.mask.tif")), pt._read_int(str(ds.label_dir / f"{cid}.parcels.tif"))
    sel = (raw_m >= 0) & (raw_p > 0)
    ref = dict(zip(*np.unique(raw_p[sel], return_counts=True)))
    for v in ds.variants:
        ds.variants = [v]
        item = ds[0]
        fr = pt.pool_fragments(torch.zeros(1, 1, 224, 224), item["mask"][None], item["parcels"][None])
        got = dict(zip(fr["parcel"].tolist(), fr["counts"].tolist()))
        assert got == {int(p): int(n) for p, n in ref.items()}
        cls = dict(zip(fr["parcel"].tolist(), fr["label"].tolist()))
        assert all(cls[int(p)] == int(raw_m[raw_p == p][raw_m[raw_p == p] >= 0][0]) for p in ref)
        ds.variants = dm._dataset("train", True).variants
