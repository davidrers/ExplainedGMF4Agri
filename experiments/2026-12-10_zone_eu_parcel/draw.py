"""The draw of the first paper runs: k parcels per species, spread evenly over the pool, nested over k.

Decision 18 of `docs/phase1/paper/transfer_plan.md` (user, 10 December 2026), for the 9 zone models and the EU model:

* **stratified by species:** each of the 9 species is drawn on its own, with the same k (10, 50, 250); a species with
  fewer parcels than k in the pool takes all it has;
* **spread evenly:** the candidates are the trainable parcels of the species in the pool, each placed in the block
  (4 x 4 chips) of the chip holding most of its pixels. The blocks holding the species are put on a Hilbert curve
  (one of the grid's eight orientations, drawn at random) and visited at the points of a mixed-radix (2, 5, 5, ...)
  van der Corput sequence along it, from a random start: the first 2 x 5**j visits are equally spaced along the curve
  (a systematic sample), so the first 10, 50 and 250 are each spread over the whole pool, and every later visit falls
  between earlier ones. Each block gives one parcel (drawn at random within it) per round, and
  a block gives a second parcel only once every block holding the species has given one. Every block has the same
  chance of being visited early, so a region's share follows how much of the species' land it holds, not how many
  parcels it has;
* **nested:** a budget k takes the first k parcels of that order, so the 10 are among the 50 and the 50 among the 250;
* **three draws** from three random starts; every model trains on the same parcels.

The zone model's pool is its zone's trainable parcels, the EU model's the trainable parcels of all 9 zones (ignoring
zones and countries). A parcel is trainable when it lies in training chips and the 1,600 m buffer does not withhold it.

    poetry run python experiments/2026-12-10_zone_eu_parcel/draw.py --chips data/eurocrops_chips/EU_2021_zones9

Writes ``draws.parquet`` (pool, species, draw, rank, parcel, block) into the split directory, and into this folder
``draw_counts.csv`` (per pool and species: pool parcels and blocks; per budget the parcels drawn, their labelled
hectares and the chips they touch) and ``figures/draw_maps.png``.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ZONES = (11, 12, 13, 14, 15, 17, 20, 21, 24)
POOLS = (*[str(z) for z in ZONES], "EU")
BUDGETS = (10, 50, 250)
DRAWS = (0, 1, 2)
SEED = 20261210
HILBERT_ORDER = 10                       # 1,024 x 1,024 blocks of 8.96 km: all of Europe's grid
PIXEL_HA = 0.01


# --------------------------------------------------------------------------------------------- the order

def hilbert_d(x: np.ndarray, y: np.ndarray, order: int = HILBERT_ORDER) -> np.ndarray:
    """Position along the Hilbert curve of order ``order`` of each cell ``(x, y)``, ``0 <= x, y < 2**order``."""
    x, y = np.asarray(x, np.int64).copy(), np.asarray(y, np.int64).copy()
    n = 1 << order
    d = np.zeros_like(x)
    s = n >> 1
    while s > 0:
        rx = ((x & s) > 0).astype(np.int64)
        ry = ((y & s) > 0).astype(np.int64)
        d += s * s * ((3 * rx) ^ ry)
        # rotate the quadrant
        flip = ry == 0
        swap_back = flip & (rx == 1)
        x = np.where(swap_back, n - 1 - x, x)
        y = np.where(swap_back, n - 1 - y, y)
        x, y = np.where(flip, y, x), np.where(flip, x, y)
        s >>= 1
    return d


def _orient(bx: np.ndarray, by: np.ndarray, k: int, order: int = HILBERT_ORDER) -> tuple[np.ndarray, np.ndarray]:
    """One of the eight orientations of the grid (``k`` in 0 .. 7)."""
    n = (1 << order) - 1
    x, y = np.asarray(bx, np.int64), np.asarray(by, np.int64)
    if k & 1:
        x = n - x
    if k & 2:
        y = n - y
    if k & 4:
        x, y = y, x
    return x, y


RADICES = (2, 5)                          # budgets 10 = 2 x 5, 50 = 2 x 5**2, 250 = 2 x 5**3


def radical_inverse(n: int) -> np.ndarray:
    """The first ``n`` points of the van der Corput sequence in the mixed radix 2, 5, 5, 5, ...: for every
    ``L = 2 x 5**j``, the first ``L`` points are exactly ``0, 1/L, ..., (L-1)/L`` in some order."""
    i = np.arange(n, dtype=np.int64)
    phi = np.zeros(n)
    scale, rest, b = 1.0, i.copy(), 0
    while (rest > 0).any():
        base = RADICES[min(b, len(RADICES) - 1)]
        scale /= base
        phi += (rest % base) * scale
        rest //= base
        b += 1
    return phi


def visit_positions(n: int, u: float) -> np.ndarray:
    """``0 .. n-1`` (positions along the curve) in visiting order from the start ``u`` in [0, 1): position
    ``floor(((u + phi_i) mod 1) n)`` for the sequence ``phi``, first occurrences kept, positions never hit appended in
    curve order. While ``L <= n`` the first ``L = 2 x 5**j`` positions are a systematic sample of step ``n / L``."""
    if n <= 1:
        return np.arange(n)
    m = 2
    while m < 4 * n:
        m *= 5
    pos = np.floor(((u + radical_inverse(m)) % 1.0) * n).astype(np.int64)
    _, first = np.unique(pos, return_index=True)
    seen = pos[np.sort(first)]
    rest = np.setdiff1d(np.arange(n), seen)
    return np.concatenate([seen, rest])


def spread_order(bx: np.ndarray, by: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices of the blocks ``(bx, by)`` in visiting order: along a Hilbert curve of random orientation, at the
    points of :func:`visit_positions` from a random start."""
    n = len(bx)
    if n == 0:
        return np.zeros(0, np.int64)
    x, y = _orient(bx, by, int(rng.integers(8)))
    curve = np.argsort(hilbert_d(x, y), kind="stable")
    return curve[visit_positions(n, float(rng.random()))]


def order_parcels(parcels: pd.DataFrame, rng: np.random.Generator, k_max: int) -> pd.DataFrame:
    """The first ``k_max`` parcels of one species in one pool, in drawing order.

    ``parcels`` has ``parcel_id``, ``bx``, ``by``. Round ``r`` takes the ``r``-th parcel (in a random order within the
    block) of every block that holds more than ``r``, the blocks in :func:`spread_order`.
    """
    if parcels.empty:
        return parcels.assign(rank=np.zeros(0, int), round=np.zeros(0, int))
    p = parcels.iloc[rng.permutation(len(parcels))].copy()
    p["within"] = p.groupby(["bx", "by"]).cumcount()
    out, taken, r = [], 0, 0
    while taken < min(k_max, len(p)):
        this = p[p.within == r]
        o = spread_order(this.bx.to_numpy(), this.by.to_numpy(), rng)
        out.append(this.iloc[o].assign(round=r))
        taken += len(this)
        r += 1
    res = pd.concat(out, ignore_index=True).head(k_max)
    return res.assign(rank=np.arange(len(res))).drop(columns="within")


# --------------------------------------------------------------------------------------------- pools

def trainable_parcels(chips: Path, split_dir: Path) -> pd.DataFrame:
    """Every trainable parcel: ``parcel_id``, ``class_index``, training ``pixels``, and the chip, block and zone of the
    training chip that holds most of its pixels."""
    cp = pd.read_parquet(chips / "chip_parcels.parquet")
    cells = pd.read_csv(split_dir / "chips.csv", usecols=["chip_id", "bx", "by", "split", "zone", "country"])
    t = cp.merge(cells[cells.split == "train"], on="chip_id")
    withheld = np.load(split_dir / "buffer_parcels.npy")
    t = t[~t.parcel_id.isin(withheld)]
    if t.groupby("parcel_id").class_index.nunique().max() > 1:
        raise ValueError("a parcel carries two classes")
    total = t.groupby("parcel_id").pixels.sum().rename("pixels")
    major = t.sort_values(["parcel_id", "pixels", "chip_id"]).drop_duplicates("parcel_id", keep="last")
    major = major.drop(columns="pixels").set_index("parcel_id").join(total).reset_index()
    return major[["parcel_id", "class_index", "pixels", "chip_id", "bx", "by", "zone", "country"]]


def pool_of(parcels: pd.DataFrame, pool: str) -> pd.DataFrame:
    return parcels if pool == "EU" else parcels[parcels.zone == int(pool)]


def make_draws(parcels: pd.DataFrame, n_species: int, k_max: int = max(BUDGETS)) -> pd.DataFrame:
    rows = []
    for pi, pool in enumerate(POOLS):
        pp = pool_of(parcels, pool)
        for s in range(n_species):
            ps = pp[pp.class_index == s][["parcel_id", "bx", "by"]]
            for d in DRAWS:
                rng = np.random.default_rng([SEED, d, pi, s])
                o = order_parcels(ps, rng, k_max)
                rows.append(o.assign(pool=pool, species=s, draw=d))
    cols = ["pool", "species", "draw", "rank", "round", "parcel_id", "bx", "by"]
    return pd.concat(rows, ignore_index=True)[cols]


def load_draws(split_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(split_dir) / "draws.parquet")


def drawn(draws: pd.DataFrame, pool: str, k: int, draw: int) -> np.ndarray:
    """The parcel ids of a training set: the first ``k`` of every species' order, sorted."""
    d = draws[(draws["pool"] == str(pool)) & (draws["draw"] == int(draw)) & (draws["rank"] < int(k))]
    return np.sort(d.parcel_id.to_numpy(np.int64))


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------------- outputs

def counts(parcels: pd.DataFrame, draws: pd.DataFrame, chips_of: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    rows = []
    for pool in POOLS:
        pp = pool_of(parcels, pool)
        for s, name in enumerate(names):
            ps = pp[pp.class_index == s]
            row = {"pool": pool, "species": name, "pool_parcels": len(ps),
                   "pool_blocks": int(ps[["bx", "by"]].drop_duplicates().shape[0])}
            for k in BUDGETS:
                n, ha, ch = [], [], []
                for d in DRAWS:
                    ids = draws[(draws["pool"] == pool) & (draws.species == s) & (draws.draw == d)
                                & (draws["rank"] < k)].parcel_id
                    n.append(len(ids))
                    ha.append(float(ps.set_index("parcel_id").loc[ids, "pixels"].sum()) * PIXEL_HA)
                    ch.append(chips_of[chips_of.parcel_id.isin(ids)].chip_id.nunique())
                row |= {f"k{k}_parcels": int(np.min(n)), f"k{k}_ha_mean": round(float(np.mean(ha)), 1),
                        f"k{k}_chips_mean": round(float(np.mean(ch)), 1)}
            rows.append(row)
    return pd.DataFrame(rows)


def maps(parcels: pd.DataFrame, draws: pd.DataFrame, names: list[str], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blocks = parcels[["bx", "by", "zone"]].drop_duplicates(["bx", "by"])
    zcol = dict(zip(ZONES, plt.get_cmap("tab10").colors))
    scol = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), constrained_layout=True)
    panels = [("EU", 10), ("EU", 50), ("EU", 250)]
    for ax, (pool, k) in zip(axes[0], panels):
        ax.scatter(blocks.bx, blocks.by, s=1, c="#d9d9d9", marker="s", linewidths=0)
        d = draws[(draws["pool"] == pool) & (draws.draw == 0) & (draws["rank"] < k)]
        for s, name in enumerate(names):
            ds = d[d.species == s]
            ax.scatter(ds.bx, ds.by, s=10 if k < 250 else 3, color=scol[s], label=name, linewidths=0)
        ax.set_title(f"EU model, k = {k} per species, draw 0 ({len(d)} parcels)")
    axes[0][0].legend(markerscale=2, fontsize=8, loc="upper left")
    for ax, k in zip(axes[1], BUDGETS):
        for z in ZONES:
            bz = blocks[blocks.zone == z]
            ax.scatter(bz.bx, bz.by, s=1, color=zcol[z], alpha=0.15, marker="s", linewidths=0)
        d = draws[(draws["pool"] != "EU") & (draws.draw == 0) & (draws["rank"] < k)]
        for z in ZONES:
            dz = d[d["pool"] == str(z)]
            ax.scatter(dz.bx, dz.by, s=6 if k < 250 else 2, color=zcol[z], label=f"zone {z}", linewidths=0)
        ax.set_title(f"zone models, k = {k} per species, draw 0, coloured by zone")
    axes[1][0].legend(markerscale=2, fontsize=8, loc="upper left")
    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Drawn training parcels (one dot per parcel, at its block); grey or faint: blocks of the pools")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", required=True)
    ap.add_argument("--split", default=None)
    args = ap.parse_args()
    import sys

    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from gfm4agri.pipeline.config import resolve_split

    chips = Path(args.chips).resolve()
    split_dir = resolve_split(chips, args.split)
    names = [c["name"] for c in json.loads((chips / "manifest.json").read_text())["classes"]]
    parcels = trainable_parcels(chips, split_dir)
    draws = make_draws(parcels, len(names))
    draws.to_parquet(split_dir / "draws.parquet", index=False)
    chips_of = pd.read_parquet(chips / "chip_parcels.parquet", columns=["chip_id", "parcel_id"])
    train = set(pd.read_csv(split_dir / "chips.csv").query("split == 'train'").chip_id)
    chips_of = chips_of[chips_of.chip_id.isin(train)]
    c = counts(parcels, draws, chips_of, names)
    mini = chips.name.endswith("_mini")
    c.to_csv(HERE / ("draw_counts_mini.csv" if mini else "draw_counts.csv"), index=False)
    maps(parcels, draws, names, HERE / "figures" / ("draw_maps_mini.png" if mini else "draw_maps.png"))
    union = {}
    for pool in POOLS:
        ids = draws[draws["pool"] == pool].parcel_id
        union[pool] = chips_of[chips_of.parcel_id.isin(ids)].chip_id.nunique()
    all_ids = draws.parcel_id
    print(f"{len(parcels):,} trainable parcels; draws.parquet {len(draws):,} rows, sha256 "
          f"{sha256(split_dir / 'draws.parquet')[:12]}")
    print("training chips touched over the three draws at k = 250:",
          ", ".join(f"{p} {n:,}" for p, n in union.items()),
          f"; all pools {chips_of[chips_of.parcel_id.isin(all_ids)].chip_id.nunique():,}")
    short = c[c.k250_parcels < 250][["pool", "species", "pool_parcels", "pool_blocks", "k250_parcels"]]
    print("cells short of 250:\n" + (short.to_string(index=False) if len(short) else "  none"))


if __name__ == "__main__":
    main()
