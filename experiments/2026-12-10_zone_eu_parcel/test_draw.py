"""Checks of the spread, nested draw (draw.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import draw  # noqa: E402


def test_hilbert_visits_every_cell_once_through_neighbours():
    order = 5
    n = 1 << order
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    d = draw.hilbert_d(x.ravel(), y.ravel(), order)
    assert sorted(d.tolist()) == list(range(n * n))
    pos = np.empty((n * n, 2), int)
    pos[d] = np.column_stack([x.ravel(), y.ravel()])
    steps = np.abs(np.diff(pos, axis=0)).sum(1)
    assert (steps == 1).all()


def test_radical_inverse_prefixes_are_equally_spaced():
    phi = draw.radical_inverse(2 * 5 ** 4)
    for L in (2, 10, 50, 250):
        assert np.allclose(np.sort(phi[:L]), np.arange(L) / L)


def test_visit_positions_are_a_permutation_and_systematic():
    for n in (1, 2, 7, 64, 250, 1000, 1003):
        r = draw.visit_positions(n, 0.37)
        assert sorted(r.tolist()) == list(range(n))
    n = 1003
    r = draw.visit_positions(n, 0.81)
    for k in (10, 50, 250):
        gaps = np.diff(np.sort(r[:k]))
        assert gaps.min() >= np.floor(n / k) and gaps.max() <= np.ceil(n / k)


def _layout(n_blocks: int, per_block, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    xy = rng.choice(300 * 300, size=n_blocks, replace=False)
    rows = []
    pid = 1
    for i, c in enumerate(xy):
        for _ in range(per_block(i)):
            rows.append((pid, c // 300, c % 300))
            pid += 1
    return pd.DataFrame(rows, columns=["parcel_id", "bx", "by"])


def test_nested_one_per_block_then_second_round():
    p = _layout(120, lambda i: 1 + i % 4)
    o = draw.order_parcels(p, np.random.default_rng(1), 250)
    assert len(o) == 250 and o.parcel_id.is_unique
    first = o[o["round"] == 0]
    assert len(first) == 120 and not first.duplicated(["bx", "by"]).any()
    assert (o["round"].diff().fillna(0) >= 0).all()          # rounds in order: no second parcel before every first
    o2 = draw.order_parcels(p, np.random.default_rng(1), 250)
    assert o.parcel_id.tolist() == o2.parcel_id.tolist()     # reproducible
    # a short pool takes all it has
    small = _layout(5, lambda i: 2)
    assert len(draw.order_parcels(small, np.random.default_rng(0), 250)) == 10


def test_each_block_has_the_same_chance():
    p = _layout(400, lambda i: 1 + (i % 7 == 0) * 30)        # some blocks hold many parcels
    k, runs = 50, 3000
    hits = np.zeros(400)
    block_of = (p.bx * 300 + p.by).to_numpy()
    blocks = np.unique(block_of)
    for s in range(runs):
        o = draw.order_parcels(p, np.random.default_rng(s), k)
        hits[np.searchsorted(blocks, (o.bx * 300 + o.by).to_numpy())] += 1
    rate = hits / runs
    assert abs(rate.mean() - k / 400) < 1e-9
    # within binomial noise of k / N for every block (no block favoured by its parcel count or its place)
    sd = np.sqrt(k / 400 * (1 - k / 400) / runs)
    assert np.abs(rate - k / 400).max() < 6 * sd


def test_prefix_is_more_spread_than_a_random_pick():
    p = _layout(2000, lambda i: 1, seed=3)
    xy = p[["bx", "by"]].to_numpy(float)

    def min_nn(sel):
        a = xy[sel]
        d = np.sqrt(((a[:, None] - a[None]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        return d.min(1).mean()

    spread, rand = [], []
    for s in range(30):
        o = draw.order_parcels(p, np.random.default_rng(s), 50)
        spread.append(min_nn(np.searchsorted(p.parcel_id, o.parcel_id)))
        rand.append(min_nn(np.random.default_rng(100 + s).choice(len(p), 50, replace=False)))
    assert np.mean(spread) > 1.3 * np.mean(rand)


def test_drawn_selects_prefix_per_species():
    d = pd.DataFrame({"pool": "21", "species": [0] * 5 + [1] * 5, "draw": 0, "rank": list(range(5)) * 2,
                      "parcel_id": np.arange(10)})
    assert draw.drawn(d, "21", 2, 0).tolist() == [0, 1, 5, 6]
