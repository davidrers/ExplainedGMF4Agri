"""``SharedPool`` gives the parcel means of the fits' own pooling, for every model at once."""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "2026-12-10_zone_eu_parcel"), str(HERE)]

import importlib.util  # noqa: E402

import parcel_task as pt  # noqa: E402

spec = importlib.util.spec_from_file_location("cross_zone_run", HERE / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_shared_pool_equals_the_fits_pooling():
    g = torch.Generator().manual_seed(0)
    ids = np.arange(1, 41) * 7
    label = {int(p): int(p) % 9 for p in ids}
    pool = run.SharedPool(ids, 5, 3)
    acc = [pt.ParcelAccumulator(ids, 5, "cpu") for _ in range(3)]
    for _ in range(4):
        # parcels repeat over chips and batches, some pixels are unlabelled, some parcels never appear
        parcels = torch.as_tensor(ids)[torch.randint(30, (2, 4, 4), generator=g)].repeat_interleave(4, 1).repeat_interleave(4, 2)
        mask = parcels.clone().apply_(lambda p: label[p])
        mask[torch.rand(mask.shape, generator=g) < 0.3] = -1
        assert pool.begin(mask, parcels)
        for a in acc:
            f = torch.randn(2, 5, 16, 16, generator=g)
            pool.add(f)
            a.add(pt.pool_fragments(f, mask, parcels))
        pool.end()
    pid, ref, npix, means = pool.result()
    assert 0 < len(pid) < len(ids)
    for a, m in zip(acc, means):
        i, x, y, n = a.result()
        assert np.array_equal(i.numpy(), pid) and np.array_equal(y.numpy(), ref) and np.array_equal(n.numpy(), npix)
        assert torch.equal(x, m)


def test_a_batch_without_labels_is_skipped():
    pool = run.SharedPool(np.array([1]), 2, 1)
    assert not pool.begin(torch.full((1, 4, 4), -1), torch.ones(1, 4, 4, dtype=torch.long))
