"""Build the chip set of the first paper runs: every exported chip of the 9 GAEZ zones, all countries, one split.

The transfer export (`scripts/hub/build_sample_chips.py`, `scripts/hub/build_sample_masks.py`) wrote the drawn chips
of each country into `data/eurocrops_chips/<CC>_2021_transfer/`, with masks on the plan's 21 species (codes 0 to 20),
9 group-only codes (21 to 29) and -1. The zone models and the EU model of the first runs (transfer_plan.md, decisions
13, 18 and 19) draw from and are tested on the chips of all countries at once, so this script writes one chip set,
`data/eurocrops_chips/EU_2021_zones9/`, and never writes into the exports:

* ``chips/``: for every exported chip whose cell lies in one of the 9 zones (11, 12, 13, 14, 15, 17, 20, 21, 24; the
  cell's climatic class after special classes take their underlying climate, decision 3), relative links to the
  export's Sentinel-2 composite, Sentinel-1 composite and report, and two rasters of its own:
  * ``.mask.tif``: the 9 species of decision 10 as classes 0 to 8, every other code the ignore index;
  * ``.parcels.tif``: the export's parcel ids made unique across countries (country number x 10**7 + id).
  Where overlapping polygons give one parcel piece pixels of two classes (5 parcels, 25 pixels, in Italy and
  Lithuania), the piece keeps the class most of its pixels carry and its other pixels take the ignore index; on a tie
  all of its pixels do. The networks require one class per parcel.
* ``manifest.json``, ``s1_rtc.json``: the 9 classes, every chip with its bounds, split, zone and country, and per-band
  statistics of 200 training chips drawn over all countries (all months pooled).
* ``chip_parcels.parquet``: ``(chip_id, parcel_id, class_index, pixels)`` over the labelled pixels of every chip.
* ``splits/zones9__<hash>/``: the chip lists, ``buffer_parcels.npy``, ``split.json`` and ``chips.csv`` (chip, country,
  column, row, block, split, zone). A block's role comes from the draw (`samples.csv`): **test** where the export
  marks its pool as test (one role per block for every model, decision 7); **training** where any sample drew it for
  training (313 blocks are validation blocks of one sample and training blocks of another; a zone's pool is every
  exported chip of its class in a training block, decision 6); **validation** otherwise. The validation blocks serve
  only the check of decision 14. The buffer withholds from training every parcel with a pixel within 1,600 m of a test
  or validation block of any country.

    poetry run python experiments/2026-12-10_zone_eu_parcel/build_chipset.py [--workers 32] [--mini]

``--repair`` processes again only the chips whose parcel pieces carry two classes in ``chip_parcels.parquet`` (after
the rule above was added) and keeps every other chip's rows and records, then writes the tables, manifest and split
as a full build would.

``--mini`` writes the pilot, `EU_2021_zones9_mini`: per zone two training blocks, one validation and one test block
(zone 21's training blocks from Estonia and Latvia, whose exports link further into the main chip sets), with the
full set's held-out blocks for its buffer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
TRANSFER = REPO / "docs" / "research" / "transferability"
CHIPS = REPO / "data" / "eurocrops_chips"
NAME = "EU_2021_zones9"
BUILT_BY = "experiments/2026-12-10_zone_eu_parcel/build_chipset.py"
ZONES = (11, 12, 13, 14, 15, 17, 20, 21, 24)
COUNTRIES = ("AT", "BE", "BG", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "IE", "IT", "LT", "LV", "NL", "PT", "SE",
             "SI", "SK")
ID_OFFSET = 10 ** 7                     # largest export parcel id is 1,280,935 (Spain)
#: The 9 species of decision 10, in the order of the plan, and their codes in the export's 21-species masks.
SPECIES = ("wheat", "barley", "oats", "maize", "rapeseed", "potatoes", "dry pulses", "forage legumes", "grassland")
CELL, BLOCK, PX, CHIP_PX = 2240.0, 8960.0, 10.0, 224
BUFFER_M = 1600.0
IGNORE = -1
LINKED = ("_merged.tif", "_s1rtc.tif", ".report.json")
STATS_SAMPLE, STATS_SEED = 200, 0
REFERENCE = CHIPS / "EE_2021_rev"       # the S2 description and the S1 sidecar layout of the country chip sets


def country_offset(cc: str) -> int:
    return (COUNTRIES.index(cc) + 1) * ID_OFFSET


def species_lut() -> np.ndarray:
    """Export mask code (-1 .. 29, shifted by one) -> class 0 .. 8 or the ignore index."""
    meta = json.loads((CHIPS / "DE_2021_transfer" / "masks.json").read_text())
    codes = [meta["class_list"].index(s) for s in SPECIES]
    lut = np.full(len(meta["class_list"]) + 1, IGNORE, np.int16)
    for k, c in enumerate(codes):
        lut[c + 1] = k
    return lut


def cells_table() -> pd.DataFrame:
    """Every exported chip in the 9 zones, with its zone, country, block and role."""
    cells = pd.read_csv(TRANSFER / "export_cells.csv")
    lp = pd.read_parquet(REPO / "data/eurocrops/label_parcels_2021.parquet", columns=["country", "gx", "gy", "climate"])
    zone = (lp.groupby(["country", "gx", "gy"]).climate.agg(lambda s: int(s.value_counts().index[0]))
            .rename("zone").reset_index().rename(columns={"gx": "col", "gy": "row"}))
    cells = cells.merge(zone, on=["country", "col", "row"], how="left")
    if cells.zone.isna().any():
        raise SystemExit(f"{int(cells.zone.isna().sum())} exported cells have no parcel in the label table")
    samples = pd.read_csv(TRANSFER / "samples.csv")
    roles = samples.groupby(["country", "bx", "by"])["sample"].agg(set).rename("roles").reset_index()
    cells = cells.merge(roles, on=["country", "bx", "by"], how="left")
    if cells.roles.isna().any():
        raise SystemExit(f"{int(cells.roles.isna().sum())} exported cells lie in no drawn block")
    if (cells[cells.pool == "test"].roles.map(lambda r: r != {"test"})).any():
        raise SystemExit("a test block is drawn in another role too")
    cells["split"] = np.where(cells.pool == "test", "test",
                              np.where(cells.roles.map(lambda r: "train" in r), "train", "val"))
    cells = cells[cells.zone.isin(ZONES)].copy()
    cells["zone"] = cells.zone.astype(int)
    cells["chip_id"] = [f"{c}_{x:05d}_{y:05d}" for c, x, y in zip(cells.country, cells.col, cells.row)]
    return cells[["chip_id", "country", "col", "row", "bx", "by", "split", "zone"]].reset_index(drop=True)


def mini_cells(cells: pd.DataFrame) -> pd.DataFrame:
    """Per zone two training blocks, one validation and one test block: the blocks with the most chips of the zone,
    zone 21's training blocks from Estonia and Latvia."""
    keep = []
    for z, d in cells.groupby("zone"):
        blocks = d.groupby(["country", "bx", "by", "split"]).size().rename("n").reset_index()
        for split, n in (("train", 2), ("val", 1), ("test", 1)):
            b = blocks[blocks.split == split]
            if z == 21 and split == "train":
                b = pd.concat([b[b.country == "EE"].nlargest(1, "n"), b[b.country == "LV"].nlargest(1, "n")])
            keep.append(b.nlargest(n, "n"))
    keep = pd.concat(keep)[["country", "bx", "by", "split"]]
    return cells.merge(keep, on=["country", "bx", "by", "split"])


def held_out_blocks(cells: pd.DataFrame) -> np.ndarray:
    """``(x0, y0, x1, y1)`` of every test or validation block, of any country: no training parcel may come near."""
    exp = pd.read_csv(TRANSFER / "export_cells.csv")
    test = exp[exp.pool == "test"][["bx", "by"]]
    val = cells[cells.split == "val"][["bx", "by"]]
    b = pd.concat([test, val]).drop_duplicates().to_numpy(float)
    return np.column_stack([b[:, 0] * BLOCK, b[:, 1] * BLOCK, (b[:, 0] + 1) * BLOCK, (b[:, 1] + 1) * BLOCK])


def resolve_mixed(mask: np.ndarray, parcels: np.ndarray) -> tuple[np.ndarray, int, int]:
    """One class per parcel piece: a piece whose pixels carry two or more classes keeps the class most of them carry,
    its other pixels take the ignore index, and all of them on a tie. Returns the mask, the pieces and the pixels
    changed."""
    sel = (mask >= 0) & (parcels > 0)
    if not sel.any():
        return mask, 0, 0
    pairs, counts = np.unique(np.stack([parcels[sel], mask[sel]]), axis=1, return_counts=True)
    ids, n_cls = np.unique(pairs[0], return_counts=True)
    mixed = ids[n_cls > 1]
    if not len(mixed):
        return mask, 0, 0
    mask = mask.copy()
    changed = 0
    for pid in mixed:
        cls, n = pairs[1][pairs[0] == pid], counts[pairs[0] == pid]
        order = np.argsort(-n)
        keep = cls[order[0]] if n[order[0]] > n[order[1]] else -1
        hit = (parcels == pid) & (mask >= 0) & (mask != keep)
        changed += int(hit.sum())
        mask[hit] = IGNORE
    return mask, int(len(mixed)), changed


def process(task: tuple) -> dict:
    """Write one chip's mask, parcel raster and links; return its parcel rows, pixel counts and buffered parcels."""
    import rasterio

    cid, cc, col, row, split, out, blocks, lut = task
    src = CHIPS / f"{cc}_2021_transfer" / "chips"
    dst = out / "chips"
    for sfx in LINKED:
        link = dst / f"{cid}{sfx}"
        if not link.is_symlink():
            os.symlink(os.path.relpath(src / f"{cid}{sfx}", dst), link)
    with rasterio.open(src / f"{cid}.mask.tif") as m:
        mask0, mprof = m.read(1), m.profile
    with rasterio.open(src / f"{cid}.parcels.tif") as p:
        par0, pprof = p.read(1).astype(np.int64), p.profile
    mask = lut[mask0.astype(np.int64) + 1]
    parcels = np.where(par0 > 0, par0 + country_offset(cc), 0)
    if parcels.max() >= 2 ** 31:
        raise ValueError(f"{cid}: parcel id beyond int32")
    mask, mixed_pieces, mixed_pixels = resolve_mixed(mask, parcels)
    with rasterio.open(dst / f"{cid}.mask.tif", "w", **(mprof | {"dtype": "int16"})) as w:
        w.write(mask.astype(np.int16), 1)
    with rasterio.open(dst / f"{cid}.parcels.tif", "w", **(pprof | {"dtype": "int32"})) as w:
        w.write(parcels.astype(np.int32), 1)

    sel = (mask >= 0) & (parcels > 0)
    pairs, counts = np.unique(np.stack([parcels[sel], mask[sel]]), axis=1, return_counts=True)
    rows = pd.DataFrame({"chip_id": cid, "parcel_id": pairs[0].astype(np.int64),
                         "class_index": pairs[1].astype(np.int16), "pixels": counts.astype(np.int64)})
    withheld = np.zeros(0, np.int64)
    if split == "train":
        x0, y1 = col * CELL, (row + 1) * CELL
        near = blocks[(blocks[:, 2] > x0 - BUFFER_M) & (blocks[:, 0] < x0 + CELL + BUFFER_M)
                      & (blocks[:, 3] > y1 - CELL - BUFFER_M) & (blocks[:, 1] < y1 + BUFFER_M)]
        if len(near):
            xs = x0 + (np.arange(CHIP_PX) + 0.5) * PX
            ys = y1 - (np.arange(CHIP_PX) + 0.5) * PX
            close = np.zeros((CHIP_PX, CHIP_PX), bool)
            for bx0, by0, bx1, by1 in near:
                dx = np.maximum(np.maximum(bx0 - xs, xs - bx1), 0.0)[None, :]
                dy = np.maximum(np.maximum(by0 - ys, ys - by1), 0.0)[:, None]
                close |= np.hypot(dx, dy) <= BUFFER_M
            withheld = np.unique(parcels[close & (parcels > 0)]).astype(np.int64)
    ppc = np.bincount(mask[mask >= 0], minlength=len(SPECIES))
    return {"chip_id": cid, "rows": rows, "withheld": withheld,
            "labelled_share": round(float((mask >= 0).mean()), 4), "n_parcels": int(len(np.unique(pairs[0]))),
            "pixels_per_class": ppc, "mixed": (mixed_pieces, mixed_pixels)}


def stats(paths: list[Path], n_months: int, n_bands: int, nan_aware: bool) -> tuple[list, list]:
    """Per-band mean and standard deviation, all months pooled."""
    import rasterio

    s = np.zeros(n_bands); s2 = np.zeros(n_bands); n = np.zeros(n_bands)
    for path in paths:
        with rasterio.open(path) as src:
            a = src.read().astype(np.float64).reshape(n_months, n_bands, -1)
        ok = np.isfinite(a) if nan_aware else np.ones_like(a, bool)
        a = np.where(ok, a, 0.0)
        s += a.sum((0, 2)); s2 += (a * a).sum((0, 2)); n += ok.sum((0, 2))
    mean = s / n
    return mean.tolist(), np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12)).tolist()


def kept_records(out: Path, cells: pd.DataFrame, names: list[str]) -> tuple[list[dict], set]:
    """For ``--repair``: the chips to process again (those with a two-class parcel piece in the stored table) and the
    stored records of every other chip, as ``process`` returns them (the stored buffer rides on the first)."""
    old = pd.read_parquet(out / "chip_parcels.parquet")
    g = old.groupby(["chip_id", "parcel_id"]).class_index.nunique()
    redo = set(g[g > 1].index.get_level_values(0))
    meta = {c["chip_id"]: c for c in json.loads((out / "manifest.json").read_text())["chips"]}
    sdir = next((out / "splits").glob("zones9__*"))
    buffer = np.load(sdir / "buffer_parcels.npy")
    groups = dict(tuple(old[~old.chip_id.isin(redo)].groupby("chip_id")))
    empty = old.iloc[:0]
    kept = []
    for cid in cells.chip_id:
        if cid in redo:
            continue
        m = meta[cid]
        kept.append({"chip_id": cid, "rows": groups.get(cid, empty), "withheld": np.zeros(0, np.int64),
                     "labelled_share": m["labelled_share"], "n_parcels": m["n_parcels"],
                     "pixels_per_class": np.array([m["pixels_per_class"].get(n, 0) for n in names], np.int64),
                     "mixed": (0, 0)})
    kept[0]["withheld"] = buffer.astype(np.int64)
    return kept, redo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--mini", action="store_true")
    ap.add_argument("--repair", action="store_true", help="process again only the chips with two-class pieces")
    args = ap.parse_args()
    t0 = time.time()
    name = NAME + ("_mini" if args.mini else "")
    out = CHIPS / name
    if (out / "manifest.json").exists():
        old = json.loads((out / "manifest.json").read_text())
        if old.get("built_by") != BUILT_BY:
            raise SystemExit(f"{out} holds a manifest this script did not write")
    (out / "chips").mkdir(parents=True, exist_ok=True)

    full = cells_table()
    cells = mini_cells(full) if args.mini else full
    blocks = held_out_blocks(full)
    lut = species_lut()
    print(f"{name}: {len(cells):,} chips ({', '.join(f'{k} {v:,}' for k, v in cells.split.value_counts().items())}) "
          f"in {cells.country.nunique()} countries; {len(blocks):,} held-out blocks")

    names = [s.replace(" ", "_") for s in SPECIES]
    kept = []
    redo = set(cells.chip_id)
    if args.repair:
        kept, redo = kept_records(out, cells, names)
        print(f"repair: {len(redo)} chips processed again ({', '.join(sorted(redo))}), {len(kept):,} kept")
    tasks = [(r.chip_id, r.country, int(r.col), int(r.row), r.split, out, blocks, lut) for r in cells.itertuples()
             if r.chip_id in redo]
    with ProcessPoolExecutor(args.workers) as ex:
        res = kept + list(ex.map(process, tasks, chunksize=32))
    by_id = {r["chip_id"]: r for r in res}
    mixed = np.sum([r["mixed"] for r in res], axis=0)
    print(f"two-class parcel pieces resolved: {int(mixed[0])}, {int(mixed[1])} pixels set to the ignore index")

    table = pd.concat([r["rows"] for r in res], ignore_index=True)
    if table.groupby("parcel_id").class_index.nunique().max() > 1:
        raise SystemExit("a parcel carries different classes in different chips")
    table.to_parquet(out / "chip_parcels.parquet", index=False)
    (out / "chip_parcels.parquet.sha256").write_text(
        hashlib.sha256((out / "chip_parcels.parquet").read_bytes()).hexdigest() + "\n")
    withheld = np.unique(np.concatenate([r["withheld"] for r in res]))

    train_ids = sorted(cells[cells.split == "train"].chip_id)
    rng = np.random.default_rng(STATS_SEED)
    sample = sorted(rng.choice(train_ids, size=min(STATS_SAMPLE, len(train_ids)), replace=False).tolist())
    src_of = dict(zip(cells.chip_id, cells.country))
    path = lambda c, sfx: CHIPS / f"{src_of[c]}_2021_transfer" / "chips" / f"{c}{sfx}"  # noqa: E731
    ref = json.loads((REFERENCE / "manifest.json").read_text())
    s2_mean, s2_std = stats([path(c, "_merged.tif") for c in sample], 12, 12, nan_aware=False)
    s1_mean, s1_std = stats([path(c, "_s1rtc.tif") for c in sample], 12, 2, nan_aware=True)
    computed_on = (f"{len(sample)} training chips of the split over all countries, sampled with seed {STATS_SEED}, "
                   "all months pooled")
    screening = json.loads((CHIPS / "DE_2021_transfer" / "export.json").read_text())["screening"]

    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    chips_meta = []
    for r in cells.sort_values("chip_id").itertuples():
        x0, y0 = r.col * CELL, r.row * CELL
        p = by_id[r.chip_id]
        chips_meta.append({"chip_id": r.chip_id, "col": int(r.col), "row": int(r.row), "country": r.country,
                           "zone": int(r.zone), "bounds_3035": [x0, y0, x0 + CELL, y0 + CELL], "split": r.split,
                           "labelled_share": p["labelled_share"], "n_parcels": p["n_parcels"],
                           "pixels_per_class": {names[k]: int(v) for k, v in enumerate(p["pixels_per_class"]) if v}})
    total = np.sum([r["pixels_per_class"] for r in res], axis=0)
    manifest = {
        "dataset": f"eurocrops_transfer_{name}",
        "purpose": "the zone models and the EU model of the first paper runs (docs/phase1/paper/transfer_plan.md, "
                   "decisions 13, 18, 19): every exported chip of the 9 GAEZ zones, all countries, linked from the "
                   "<CC>_2021_transfer exports",
        "built_by": BUILT_BY,
        "created": created,
        "country": "EU",
        "countries": sorted(cells.country.unique().tolist()),
        "year": 2021,
        "label_source": "EuroCrops 2021 as exported for the transfer plan; masks of scripts/hub/build_sample_masks.py",
        "class_scheme": {"rule": "the 9 species of decision 10 as classes 0 to 8; every other species, group-only "
                                 "code and unlabelled pixel the ignore index",
                         "species": list(SPECIES)},
        "classes": [{"index": k, "hcat_code": f"species:{s}", "name": names[k]} for k, s in enumerate(SPECIES)],
        "ignore_index": IGNORE,
        "parcel_ids": f"country number (1 = {COUNTRIES[0]} .. {len(COUNTRIES)} = {COUNTRIES[-1]}, alphabetical) "
                      f"x {ID_OFFSET} + the export's parcel id",
        "zones": list(ZONES),
        "label_rule": "pixel centre inside a parcel whose crop maps to one of the 9 species; all other pixels "
                      "ignore_index; dense",
        "mixed_parcels": {"rule": "a parcel piece whose pixels carry two or more classes (overlapping polygons) keeps "
                                  "the class most of them carry; its other pixels, or all of them on a tie, take "
                                  "ignore_index",
                          "pieces": int(mixed[0]), "pixels": int(mixed[1])},
        "grid": ref["grid"],
        "imagery": {**ref["imagery"], "screening": screening},
        "chips": chips_meta,
        "normalisation": {"computed_on": computed_on, "band_names": ref["imagery"]["band_names"],
                          "means": [round(x, 2) for x in s2_mean], "stds": [round(x, 2) for x in s2_std]},
        "pixels_per_class_total": {names[k]: int(v) for k, v in enumerate(total)},
        "derived_from": {"chip_sets": "data/eurocrops_chips/<CC>_2021_transfer", "linked": list(LINKED),
                         "draw": "docs/research/transferability/samples.csv, export_cells.csv"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    s1 = json.loads((REFERENCE / "s1_rtc.json").read_text())
    s1.update({"created": created, "config": {"chip_set": name, "source": "<CC>_2021_transfer"},
               "n_chips": len(cells),
               "normalisation": {"computed_on": computed_on, "band_names": s1["band_names"],
                                 "means": [round(x, 4) for x in s1_mean], "stds": [round(x, 4) for x in s1_std]}})
    (out / "s1_rtc.json").write_text(json.dumps(s1, indent=2))

    config = {"name": "zones9", "zones": list(ZONES), "mini": args.mini, "block_chips": 4, "buffer_m": BUFFER_M,
              "roles": "test where the export's pool is test; training where any sample drew the block for "
                       "training; validation otherwise",
              "held_out": "every test block of the transfer draw (export_cells.csv, pool = test) and every "
                          "validation block of the set",
              "draw": "docs/research/transferability/samples.csv"}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    split_name = f"zones9__{config_hash[:8]}"
    sdir = out / "splits" / split_name
    for other in (out / "splits").glob("*") if (out / "splits").exists() else []:
        if other.name != split_name:
            raise SystemExit(f"{out / 'splits'} holds another split, {other.name}: remove it first")
    sdir.mkdir(parents=True, exist_ok=True)
    lists = {}
    for split, fname in (("train", "training"), ("val", "validation"), ("test", "test")):
        ids = sorted(cells[cells.split == split].chip_id)
        (sdir / f"{fname}_data.txt").write_text("\n".join(ids) + "\n")
        lists[fname] = len(ids)
    np.save(sdir / "buffer_parcels.npy", withheld.astype(np.int64))
    cells.assign(labelled_share=cells.chip_id.map(lambda c: by_id[c]["labelled_share"])).to_csv(
        sdir / "chips.csv", index=False)

    t = table.merge(cells[["chip_id", "split", "zone"]], on="chip_id")
    partitions = {}
    for split in ("train", "val", "test"):
        ts = t[t.split == split]
        partitions[split] = {"chips": int(cells.split.eq(split).sum()),
                             "blocks": int(cells[cells.split == split][["bx", "by"]].drop_duplicates().shape[0]),
                             "parcels": int(ts.parcel_id.nunique()), "labelled_pixels": int(ts.pixels.sum())}
    tr = t[t.split == "train"]
    tr_ids = np.unique(tr.parcel_id)
    split_rec = {
        "split": split_name, "created": created, "config": config, "config_hash": config_hash,
        "block_size_m": BLOCK,
        "protocol": "the blocks of the transfer draw in their roles (samples.csv; a block drawn for training by any "
                    "sample is a training block), every exported chip of the 9 zones; training parcels within "
                    f"{BUFFER_M:.0f} m of a test or validation block withheld from training (ignore_index)",
        "chip_set": f"data/eurocrops_chips/{name}",
        "manifest_sha256": hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest(),
        "partitions": partitions,
        "buffer": {"buffer_m": BUFFER_M, "held_out_blocks": int(len(blocks)),
                   "withheld_parcels": int(len(np.intersect1d(tr_ids, withheld))),
                   "pool_parcels_lost_share": round(float(np.isin(tr_ids, withheld).mean()), 4),
                   "pool_pixels_lost_share": round(float(tr[tr.parcel_id.isin(withheld)].pixels.sum()
                                                         / max(tr.pixels.sum(), 1)), 4)},
        "lists": lists,
    }
    (sdir / "split.json").write_text(json.dumps(split_rec, indent=1))
    b = split_rec["buffer"]
    print(f"lists {lists}; buffer: {b['withheld_parcels']:,} training parcels withheld "
          f"({b['pool_parcels_lost_share']:.1%} of parcels, {b['pool_pixels_lost_share']:.1%} of pixels)")
    print(f"split {split_name}; done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
