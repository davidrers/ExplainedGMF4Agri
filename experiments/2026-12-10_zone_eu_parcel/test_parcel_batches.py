"""Checks of the parcels-first batches (``batch_parcels`` in a spec): every update holds a fixed number of drawn
parcels, the chips that carry them, and their whole-parcel means, as TESSERA's parcel table does.

    poetry run pytest -q experiments/2026-12-10_zone_eu_parcel/test_parcel_batches.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import parcel_task as pt  # noqa: E402

ZMINI = REPO / "data" / "eurocrops_chips" / "EU_2021_zones9_mini"
MINI = REPO / "data" / "eurocrops_chips" / "EE_2021_rev_mini"
BIG = 22_253_348


def _sampler(n=10, bs=3, seed=0):
    ids = np.arange(100, 100 + n, dtype=np.int64)
    # parcel i lies in chip i // 2, and every third parcel also in the next chip (a parcel cut by a chip edge)
    chips = [np.array([i // 2] + ([i // 2 + 1] if i % 3 == 0 else []), np.int64) for i in range(n)]
    return ids, chips, pt.ParcelBatchSampler(ids, chips, batch_size=bs, seed=seed)


def _targets(batch):
    ts = {t for _, t in batch}
    assert len(ts) == 1, "every item of a batch carries the same targets"
    return ts.pop()


def test_every_batch_holds_the_parcels_and_all_their_chips():
    ids, chips, s = _sampler()
    where = dict(zip(ids.tolist(), chips))
    batches = list(s)
    assert len(batches) == len(s) == 10 // 3
    for b in batches:
        t = _targets(b)
        assert len(t) == 3 and len(set(t)) == 3
        got = [c for c, _ in b]
        assert len(got) == len(set(got)), "a chip enters a batch once"
        assert set(got) == {int(c) for p in t for c in where[p]}
    assert s.chip_counts == [len(b) for b in batches]


def test_a_pass_uses_each_parcel_at_most_once_and_passes_reshuffle():
    _, _, s = _sampler(n=12, bs=4)
    first = [p for b in s for p in _targets(b)]
    second = [p for b in s for p in _targets(b)]
    assert len(first) == len(set(first)) == 12 and len(second) == 12
    assert first != second


def test_the_last_partial_batch_is_dropped_as_in_the_tessera_loop():
    _, _, s = _sampler(n=10, bs=4)
    assert [len(_targets(b)) for b in s] == [4, 4]


def test_batches_follow_the_seed():
    seq = lambda seed: [_targets(b) for _ in range(2) for b in _sampler(seed=seed)[2]]  # noqa: E731
    assert seq(0) == seq(0)
    assert seq(0) != seq(1)


def test_batch_size_is_capped_at_the_parcels():
    _, _, s = _sampler(n=5, bs=32)
    assert [len(_targets(b)) for b in s] == [5]
    with pytest.raises(ValueError):
        _sampler(n=1, bs=32)


def test_restrict_keeps_only_the_targets():
    parcels = np.array([[1, 1, 2], [3, 0, 2]], np.int64)
    mask = np.array([[4, 4, 5], [6, -1, 5]], np.int64)
    np.testing.assert_array_equal(pt.restrict(mask, parcels, (2, 3), -1), [[-1, -1, 5], [6, -1, 5]])
    tm = pt.restrict(torch.from_numpy(mask), torch.from_numpy(parcels), (1,), -1)
    assert torch.equal(tm, torch.tensor([[4, 4, -1], [-1, -1, -1]]))


def _toy(seed=0):
    g = np.random.default_rng(seed)
    feats = g.normal(size=(2, 3, 8, 8)).astype(np.float32)
    parcels = np.zeros((2, 8, 8), np.int64)
    parcels[0, :4, :] = BIG
    parcels[0, 4:, :5] = 7
    parcels[1, :, :3] = BIG              # the same parcel in the second chip
    parcels[1, :, 3:] = 9
    cls = {BIG: 2, 7: 0, 9: 5}
    mask = np.vectorize(lambda p: cls.get(p, -1))(parcels).astype(np.int64)
    mask[0, 0, 0] = -1
    return feats, mask, parcels, cls


def test_whole_parcel_means_join_the_pieces_of_a_parcel():
    feats, mask, parcels, cls = _toy()
    fr = pt.pool_fragments(torch.from_numpy(feats), torch.from_numpy(mask), torch.from_numpy(parcels))
    ids, means, labels, counts = pt.whole_parcel_means(fr)
    assert ids.tolist() == [7, 9, BIG]
    for i, p in enumerate(ids.tolist()):
        sel = (parcels == p) & (mask >= 0)
        np.testing.assert_allclose(means[i].numpy(), feats.transpose(0, 2, 3, 1)[sel].mean(0), rtol=1e-5)
        assert int(labels[i]) == cls[p] and int(counts[i]) == int(sel.sum())


class _Ident(torch.nn.Module):
    out_channels = 3

    def forward(self, x):
        return x


def test_whole_parcel_training_loss_is_the_plain_mean_over_parcels():
    feats, mask, parcels, _ = _toy()
    task = pt.ParcelTask(_Ident(), [f"c{i}" for i in range(6)], lr=1e-3, weight_decay=0.0, hidden=(4,), dropout=0.0,
                         train_ids=np.array([7, 9, BIG]), train_pixels=np.array([1, 1, 1]), eval_ids={},
                         out_size=(8, 8), whole_parcels=True)
    task.train()
    task.log = lambda *a, **kw: None
    batch = {"image": torch.from_numpy(feats), "mask": torch.from_numpy(mask), "parcels": torch.from_numpy(parcels)}
    loss = task.training_step(batch, 0)
    fr = pt.pool_fragments(torch.from_numpy(feats), torch.from_numpy(mask), torch.from_numpy(parcels))
    _, x, y, _ = pt.whole_parcel_means(fr)
    torch.testing.assert_close(loss, F.cross_entropy(task.head(x), y))


@pytest.mark.skipif(not MINI.exists(), reason="needs the pilot chip set")
def test_end_to_end_item_masks_to_the_batch_targets():
    from gfm4agri.pipeline.config import resolve_split

    dm = pt.ParcelSegDataModule(MINI, "unet_r18_scratch_s2s1", normalisation="chips", batch_size=1, num_workers=0,
                                augment=False, split_dir=resolve_split(MINI))
    dm.setup("fit")
    ds = dm.train_dataset
    full = ds[0]
    present = [int(p) for p in torch.unique(full["parcels"][full["mask"] >= 0]).tolist() if p > 0]
    target = (present[0],)
    item = ds[(0, target)]
    lab = item["mask"] >= 0
    assert set(torch.unique(item["parcels"][lab]).tolist()) == set(target)
    assert int(lab.sum()) == int(((full["parcels"] == target[0]) & (full["mask"] >= 0)).sum())
    assert pt.train_chip_ids(ds)[0] in str(full["filename"])


@pytest.mark.skipif(not (REPO / "data/embeddings/terramind_v1_large_s2s1/EE_2021_rev_mini/cache.json").exists(),
                    reason="needs the pilot feature cache")
def test_cached_item_masks_to_the_batch_targets():
    from gfm4agri.pipeline.config import resolve_split

    cache = REPO / "data/embeddings/terramind_v1_large_s2s1/EE_2021_rev_mini"
    dm = pt.ParcelCachedDataModule(MINI, cache, batch_size=1, num_workers=0, split_dir=resolve_split(MINI))
    dm.setup("fit")
    ds = dm.train_dataset
    ds.variants = [pt.IDENTITY]
    full = ds[0]
    present = [int(p) for p in torch.unique(full["parcels"][full["mask"] >= 0]).tolist() if p > 0]
    item = ds[(0, (present[0],))]
    assert set(torch.unique(item["parcels"][item["mask"] >= 0]).tolist()) == {present[0]}
    assert pt.train_chip_ids(ds) == ds.chip_ids


@pytest.mark.skipif(not ZMINI.exists(), reason="needs the zone pilot chip set")
@pytest.mark.parametrize("pool,k", [("EU", 10), ("21", 50), ("24", 10)])
def test_real_batches_carry_every_pixel_of_their_targets(pool, k):
    """On the zone pilot: each batch's chips hold all labelled pixels of its targets, as the chip table counts them."""
    import rasterio

    import draw as dr
    import run
    from gfm4agri.pipeline.config import resolve_split

    L = run.Layout(ZMINI, resolve_split(ZMINI))
    keep = dr.drawn(L.draws, pool, k, 0)
    order = L.train_chips(keep)[::-1]                      # any dataset order: the sampler maps ids to positions
    s = run.parcel_sampler(L, keep, order, batch_size=32, seed=0)
    tot = dict(zip(*[a.tolist() for a in L.train_totals(keep)]))
    assert sorted(s.parcel_ids.tolist()) == sorted(tot)
    b = next(iter(s))
    targets = _targets(b)
    assert len(targets) == min(32, len(tot))
    got = dict.fromkeys(targets, 0)
    for i, _ in b:
        cid = order[i]
        with rasterio.open(ZMINI / "chips" / f"{cid}.mask.tif") as src:
            m = src.read(1).astype(np.int64)
        with rasterio.open(ZMINI / "chips" / f"{cid}.parcels.tif") as src:
            p = src.read(1).astype(np.int64)
        m = pt.restrict(m, p, targets, -1)
        u, n = np.unique(p[m >= 0], return_counts=True)
        for a, c in zip(u.tolist(), n.tolist()):
            got[a] += c
    assert got == {t: tot[t] for t in targets}


def test_parcel_sampler_refuses_a_parcel_whose_chip_is_missing():
    import pandas as pd

    import run

    class FakeLayout:
        _train_cp = pd.DataFrame({"chip_id": ["A", "B", "B"], "parcel_id": [1, 1, 2], "pixels": [5, 3, 4]})

        def train_totals(self, keep):
            t = self._train_cp[self._train_cp.parcel_id.isin(keep)].groupby("parcel_id").pixels.sum()
            return t.index.to_numpy(np.int64), t.to_numpy(np.int64)

    s = run.parcel_sampler(FakeLayout(), np.array([1, 2]), ["B", "A"], batch_size=2, seed=0)
    assert [sorted(c for c, _ in b) for b in s] == [[0, 1]]
    with pytest.raises(ValueError):
        run.parcel_sampler(FakeLayout(), np.array([1, 2]), ["B"], batch_size=2, seed=0)


def _seen(ds, sampler, *, num_workers, prefetch, updates, collate=None):
    """The first ``updates`` batches a fit would see: rounds of the persistent loader one after another."""
    torch.manual_seed(5)
    dl = pt._persistent_loader(ds, 1, num_workers, collate, batch_sampler=sampler, prefetch=prefetch)
    out, rng = [], None
    while len(out) < updates:
        for b in dl:
            rng = torch.get_rng_state() if rng is None else rng
            out.append({k: b[k].clone() for k in ("image", "mask", "parcels")})
            if len(out) == updates:
                break
    return out, rng


@pytest.mark.skipif(not ZMINI.exists() or not MINI.exists(), reason="needs the pilot chip sets")
@pytest.mark.parametrize("seed_workers", ["0", "1"])
@pytest.mark.parametrize("route", ["cache", "seg"])
def test_long_rounds_give_the_tensors_of_one_pass_rounds(route, seed_workers, monkeypatch):
    """Same parcels, chips and flips in the same order, and the main process's generator left where it was."""
    from functools import partial

    from lightning.fabric.utilities.seed import pl_worker_init_function

    from gfm4agri.pipeline.config import resolve_split

    monkeypatch.setenv("PL_SEED_WORKERS", seed_workers)
    if seed_workers == "1":                                # what Lightning's trainer does to every loader
        plain = pt._persistent_loader

        def seeded(*a, **kw):
            dl = plain(*a, **kw)
            dl.worker_init_fn = partial(pl_worker_init_function, rank=0)
            return dl

        monkeypatch.setattr(pt, "_persistent_loader", seeded)
    if route == "cache":
        cache = REPO / "data/embeddings/terramind_v1_large_s2s1/EE_2021_rev_mini"
        if not (cache / "cache.json").exists():
            pytest.skip("needs the pilot feature cache")
        dm = pt.ParcelCachedDataModule(MINI, cache, batch_size=1, num_workers=0, split_dir=resolve_split(MINI))
    else:
        dm = pt.ParcelSegDataModule(MINI, "unet_r18_scratch_s2s1", normalisation="chips", batch_size=1,
                                    num_workers=0, augment=True, split_dir=resolve_split(MINI))
    dm.setup("fit")
    ds, W = dm.train_dataset, 3
    assert pt.n_flips(ds) > 1
    # 11 parcels, 2 per update: 5 batches a pass over 3 workers, so passes end with the workers out of step
    chips = [np.array([i % 7] + ([i % 7 + 1] if i % 3 == 0 else []), np.int64) for i in range(11)]
    make = lambda: pt.ParcelBatchSampler(np.arange(1, 12), chips, batch_size=2, seed=3)  # noqa: E731
    collate = getattr(dm, "collate_fn", None)
    old, rng_old = _seen(ds, make(), num_workers=W, prefetch=1, updates=12, collate=collate)
    long = make()
    long.long_rounds(7, num_workers=W, n_variants=pt.n_flips(ds))
    assert long.passes == 2 and len(long) == 10
    new, rng_new = _seen(ds, long, num_workers=W, prefetch=2, updates=12, collate=collate)
    assert torch.equal(rng_old, rng_new)
    for a, b in zip(old, new):
        for k in a:
            assert torch.equal(a[k], b[k]), k
    # the flips matter to this check: another flip stream gives other tensors
    other = make()
    other.long_rounds(7, num_workers=W, n_variants=pt.n_flips(ds))
    other._streams = [torch.Generator().manual_seed(99 + w) for w in range(W)]
    alt, _ = _seen(ds, other, num_workers=W, prefetch=2, updates=12, collate=collate)
    assert any(not torch.equal(a["image"], b["image"]) for a, b in zip(old, alt))


@pytest.mark.parametrize("seed_workers", ["0", "1"])
def test_reading_the_worker_streams_leaves_every_generator_alone(seed_workers, monkeypatch):
    """Dropout draws from the GPU's generator: a fit is reproduced only if that one is left alone too."""
    import random

    monkeypatch.setenv("PL_SEED_WORKERS", seed_workers)
    cuda = torch.cuda.is_available()

    def state():
        return (torch.get_rng_state().tolist(), torch.cuda.get_rng_state().tolist() if cuda else None,
                random.getstate(), np.random.get_state()[1].tolist())

    torch.manual_seed(11)
    before = state()
    assert len(pt.worker_generators(4)) == 4
    assert state() == before


class _OpenFiles(torch.utils.data.Dataset):
    """Each worker's count of rasters it still holds open, after reading one chip."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return 60

    def __getitem__(self, i):
        import os

        self.ds[(i % 32, (1,))]
        fds = [os.path.realpath(f"/proc/self/fd/{f}") for f in os.listdir("/proc/self/fd")]
        return sum(f.endswith(".tif") for f in fds)


@pytest.mark.skipif(not MINI.exists(), reason="needs the pilot chip set")
def test_a_worker_lets_go_of_the_rasters_it_has_read():
    """The image and mask of at most 12 reads stay open; without the collection all 32 chips' do."""
    from gfm4agri.pipeline.config import resolve_split

    dm = pt.ParcelSegDataModule(MINI, "unet_r18_scratch_s2s1", normalisation="chips", batch_size=1, num_workers=0,
                                augment=False, split_dir=resolve_split(MINI))
    dm.setup("fit")
    n = [int(b) for b in torch.utils.data.DataLoader(_OpenFiles(dm.train_dataset), batch_size=None, num_workers=1)]
    assert max(n) <= 2 * 12 + 2, n
