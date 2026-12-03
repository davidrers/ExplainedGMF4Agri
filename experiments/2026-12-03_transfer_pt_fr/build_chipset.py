"""Build the chip set of a country model of the transfer plan, in the layout the K-shot runner reads.

A copy of `experiments/2026-12-03_transfer_de/build_chipset.py` with the country as an argument; the German chip set
was built by that script and is not rebuilt by this one.

The transfer export (`scripts/hub/build_sample_chips.py`, `scripts/hub/build_sample_masks.py`) wrote every drawn chip
of a country into `data/eurocrops_chips/<CC>_2021_transfer/`: the country sample and the chips of the zone samples that
fall in Germany, with masks on the 21 species of the plan (codes 0 to 20), 9 group-only codes (21 to 29) and -1 for
everything else. The runner needs a chip set holding one model's chips, a manifest, a parcel table and a split. This
script writes them into a new chip set, `data/eurocrops_chips/<CC>_2021_transfer_country/`, and never writes into the
export:

* ``chips/``: for every chip of the sample "country <CC>" of `samples.csv` (its training, validation and test blocks),
  relative links to the export's Sentinel-2 composite, Sentinel-1 composite, report and parcel raster, and a mask of
  its own: the export's mask with the group-only codes set to the ignore index. Germany's labels name a group without
  its species on 1.45 % (Portugal) and 2.38 % (France) of the labelled pixels of their export folders (France's bare
  "legumes", mixed grains, Portugal's "permanent crops"); they are ignored here, as the main workflow ignores land off
  its class list, in place of the plan's two-level loss.
* ``manifest.json``: the 21 species as classes, the Sentinel-2 description, every chip with its bounds and split, and
  per-band statistics of 200 training chips (all months pooled, as the country chip sets compute them).
* ``s1_rtc.json``: the Sentinel-1 sidecar, with statistics of the same 200 training chips.
* ``chip_parcels.parquet``: ``(chip_id, parcel_id, class_index, pixels)`` over the labelled pixels of every chip.
* ``splits/country_<CC>__<hash>/``: the chip lists, ``buffer_parcels.npy`` and ``split.json``. The buffer withholds from
  training every parcel with a pixel within 1,600 m of a held-out block: any test block of the transfer draw (all
  countries, so that the later cross-country and zone tests stay clean as well) and the model's validation blocks.

    poetry run python experiments/2026-12-03_transfer_pt_fr/build_chipset.py --country PT [--workers 16] [--mini]

``--mini`` writes a pilot, `<CC>_2021_transfer_country_mini`, of two training blocks, one validation and one test block.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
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
SOURCE = COUNTRY = MODEL = None   # set by main() from --country
CELL, BLOCK, PX, CHIP_PX = 2240.0, 8960.0, 10.0, 224
BUFFER_M = 1600.0
N_SPECIES, IGNORE = 21, -1
LINKED = ("_merged.tif", "_s1rtc.tif", ".report.json", ".parcels.tif")
STATS_SAMPLE, STATS_SEED = 200, 0
REFERENCE = CHIPS / "EE_2021_rev"   # the S2 description and the S1 sidecar layout are those of the country chip sets


def chip_id(col: int, row: int) -> str:
    return f"{COUNTRY}_{col:05d}_{row:05d}"


def roles(mini: bool) -> pd.DataFrame:
    """The chips of the country model and their role, from the draw."""
    s = pd.read_csv(TRANSFER / "samples.csv")
    s = s[s.model == MODEL][["bx", "by", "sample"]].drop_duplicates()
    if s.duplicated(["bx", "by"]).any():
        raise SystemExit("a block holds two roles in the draw")
    cells = pd.read_csv(TRANSFER / "export_cells.csv")
    cells = cells[cells.country == COUNTRY].merge(s, on=["bx", "by"])
    if mini:   # two training blocks, one validation and one test block, the first in the draw's order
        keep = pd.concat([s[s["sample"] == r].head(n) for r, n in (("train", 2), ("val", 1), ("test", 1))])
        cells = cells.merge(keep[["bx", "by"]], on=["bx", "by"])
    cells["chip_id"] = [chip_id(c, r) for c, r in zip(cells.col, cells.row)]
    return cells.rename(columns={"sample": "split"})[["chip_id", "col", "row", "bx", "by", "split"]]


def held_out_blocks(model_cells: pd.DataFrame) -> np.ndarray:
    """``(x0, y0, x1, y1)`` of every block whose land no training parcel may come near."""
    cells = pd.read_csv(TRANSFER / "export_cells.csv")
    test = cells[cells.pool == "test"][["bx", "by"]]
    val = model_cells[model_cells.split == "val"][["bx", "by"]]
    b = pd.concat([test, val]).drop_duplicates().to_numpy(float)
    return np.column_stack([b[:, 0] * BLOCK, b[:, 1] * BLOCK, (b[:, 0] + 1) * BLOCK, (b[:, 1] + 1) * BLOCK])


def process(task: tuple) -> dict:
    """Write one chip's mask and links; return its parcel rows, pixel counts and buffered parcels."""
    import rasterio

    cid, col, row, split, out, blocks, source = task
    src = source / "chips"
    dst = out / "chips"
    for sfx in LINKED:
        link = dst / f"{cid}{sfx}"
        if not link.is_symlink():
            os.symlink(os.path.relpath(src / f"{cid}{sfx}", dst), link)
    with rasterio.open(src / f"{cid}.mask.tif") as m:
        mask, profile = m.read(1), m.profile
    with rasterio.open(src / f"{cid}.parcels.tif") as p:
        parcels = p.read(1)
    group_px = int((mask >= N_SPECIES).sum())
    mask = np.where(mask >= N_SPECIES, IGNORE, mask).astype(np.int16)
    with rasterio.open(dst / f"{cid}.mask.tif", "w", **profile) as w:
        w.write(mask, 1)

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
    ppc = np.bincount(mask[mask >= 0], minlength=N_SPECIES)
    return {"chip_id": cid, "rows": rows, "withheld": withheld, "group_px": group_px,
            "labelled_share": round(float((mask >= 0).mean()), 4), "n_parcels": int(len(np.unique(pairs[0]))),
            "pixels_per_class": ppc}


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--mini", action="store_true")
    ap.add_argument("--country", required=True, help="two-letter code, e.g. PT")
    args = ap.parse_args()
    global SOURCE, COUNTRY, MODEL
    COUNTRY, MODEL = args.country.upper(), f"country {args.country.upper()}"
    SOURCE = CHIPS / f"{COUNTRY}_2021_transfer"
    t0 = time.time()
    name = f"{COUNTRY}_2021_transfer_country" + ("_mini" if args.mini else "")
    out = CHIPS / name
    if (out / "manifest.json").exists():
        old = json.loads((out / "manifest.json").read_text())
        if old.get("built_by") != "experiments/2026-12-03_transfer_pt_fr/build_chipset.py":
            raise SystemExit(f"{out} holds a manifest this script did not write")
    (out / "chips").mkdir(parents=True, exist_ok=True)

    cells = roles(args.mini)
    blocks = held_out_blocks(roles(False))   # the full model's validation blocks, also for the pilot
    print(f"{name}: {len(cells):,} chips "
          f"({', '.join(f'{k} {v:,}' for k, v in cells.split.value_counts().items())}); "
          f"{len(blocks):,} held-out blocks")

    tasks = [(r.chip_id, int(r.col), int(r.row), r.split, out, blocks, SOURCE) for r in cells.itertuples()]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(process, tasks, chunksize=16))
    by_id = {r["chip_id"]: r for r in res}

    classes_csv = (TRANSFER / "crop_classes.csv").read_bytes()
    masks_meta = json.loads((SOURCE / "masks.json").read_text())
    species = masks_meta["class_list"][:N_SPECIES]
    names = [s.replace(" ", "_") for s in species]

    # parcel table and buffer
    table = pd.concat([r["rows"] for r in res], ignore_index=True)
    table.to_parquet(out / "chip_parcels.parquet", index=False)
    (out / "chip_parcels.parquet.sha256").write_text(
        hashlib.sha256((out / "chip_parcels.parquet").read_bytes()).hexdigest() + "\n")
    withheld = np.unique(np.concatenate([r["withheld"] for r in res])) if res else np.zeros(0, np.int64)

    # statistics on a sample of the training chips
    train_ids = sorted(cells[cells.split == "train"].chip_id)
    rng = np.random.default_rng(STATS_SEED)
    sample = sorted(rng.choice(train_ids, size=min(STATS_SAMPLE, len(train_ids)), replace=False).tolist())
    ref = json.loads((REFERENCE / "manifest.json").read_text())
    s2_mean, s2_std = stats([SOURCE / "chips" / f"{c}_merged.tif" for c in sample], 12, 12, nan_aware=False)
    s1_mean, s1_std = stats([SOURCE / "chips" / f"{c}_s1rtc.tif" for c in sample], 12, 2, nan_aware=True)
    computed_on = f"{len(sample)} training chips of the split, sampled with seed {STATS_SEED}, all months pooled"

    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    chips_meta = []
    for r in cells.sort_values("chip_id").itertuples():
        x0, y0 = r.col * CELL, r.row * CELL
        p = by_id[r.chip_id]
        chips_meta.append({"chip_id": r.chip_id, "col": int(r.col), "row": int(r.row),
                           "bounds_3035": [x0, y0, x0 + CELL, y0 + CELL], "split": r.split,
                           "labelled_share": p["labelled_share"], "n_parcels": p["n_parcels"],
                           "pixels_per_class": {names[k]: int(v) for k, v in enumerate(p["pixels_per_class"]) if v}})
    total = np.sum([r["pixels_per_class"] for r in res], axis=0)
    group_px = int(sum(r["group_px"] for r in res))
    manifest = {
        "dataset": f"eurocrops_transfer_{name}",
        "purpose": f"the country model {COUNTRY} of the spatial transfer plan (docs/research/transferability/"
                   f"transfer_plan.md): the chips of the sample '{MODEL}', linked from {SOURCE.name}",
        "built_by": "experiments/2026-12-03_transfer_pt_fr/build_chipset.py",
        "created": created,
        "country": COUNTRY,
        "year": 2021,
        "label_source": "the 2021 label files of docs/research/transferability/label_blocks.py (EuroCrops v2, v11 where "
                        "v2 lacks the year); masks of scripts/hub/build_sample_masks.py",
        "class_scheme": {"table": "docs/research/transferability/crop_classes.csv",
                         "crop_classes_sha256": hashlib.sha256(classes_csv).hexdigest(),
                         "rule": "the 21 species of the transfer plan; group-only labels (codes 21 to 29 in the "
                                 "export's masks) set to the ignore index",
                         "group_only_pixels_ignored": group_px,
                         "group_only_share_of_labelled": round(group_px / max(int(total.sum()) + group_px, 1), 5)},
        "classes": [{"index": k, "hcat_code": f"species:{s}", "name": names[k]} for k, s in enumerate(species)],
        "ignore_index": IGNORE,
        "label_rule": "pixel centre inside a parcel whose crop maps to one of the 21 species; all other pixels "
                      "ignore_index; dense",
        "grid": ref["grid"],
        "imagery": {**ref["imagery"], "screening": json.loads((SOURCE / "export.json").read_text())["screening"]},
        "chips": chips_meta,
        "normalisation": {"computed_on": computed_on, "band_names": ref["imagery"]["band_names"],
                          "means": [round(x, 2) for x in s2_mean], "stds": [round(x, 2) for x in s2_std]},
        "pixels_per_class_total": {names[k]: int(v) for k, v in enumerate(total)},
        "derived_from": {"chip_set": f"data/eurocrops_chips/{SOURCE.name}", "linked": list(LINKED),
                         "draw": f"docs/research/transferability/samples.csv, model '{MODEL}'"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    s1 = json.loads((REFERENCE / "s1_rtc.json").read_text())
    s1.update({"created": created, "config": {"chip_set": name, "source": SOURCE.name},
               "n_chips": len(cells),
               "normalisation": {"computed_on": computed_on, "band_names": s1["band_names"],
                                 "means": [round(x, 4) for x in s1_mean], "stds": [round(x, 4) for x in s1_std]}})
    (out / "s1_rtc.json").write_text(json.dumps(s1, indent=2))

    # the split
    config = {"name": f"country_{COUNTRY}", "country": COUNTRY, "year": 2021, "model": MODEL, "mini": args.mini,
              "block_chips": 4, "buffer_m": BUFFER_M,
              "held_out": "every test block of the transfer draw (export_cells.csv, pool = test) and the model's "
                          "validation blocks",
              "draw": "docs/research/transferability/samples.csv"}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    split_name = f"country_{COUNTRY}__{config_hash[:8]}"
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

    t = table.merge(cells[["chip_id", "split"]], on="chip_id")
    major = t.groupby(["parcel_id", "class_index"]).pixels.sum().reset_index().sort_values("pixels") \
        .drop_duplicates("parcel_id", keep="last").set_index("parcel_id").class_index
    per_class, partitions = {}, {}
    for split in ("train", "val", "test"):
        ts = t[t.split == split]
        partitions[split] = {"chips": int(cells.split.eq(split).sum()),
                             "blocks": int(cells[cells.split == split][["bx", "by"]].drop_duplicates().shape[0]),
                             "parcels": int(ts.parcel_id.nunique()), "labelled_pixels": int(ts.pixels.sum())}
    tr = t[t.split == "train"]
    tr_ids = np.unique(tr.parcel_id)
    trainable = np.setdiff1d(tr_ids, withheld)
    for k, n in enumerate(names):
        cls_ids = major[major == k].index.to_numpy()
        per_class[n] = {"pool_trainable": int(np.isin(trainable, cls_ids).sum()),
                        "pool_withheld": int(np.isin(np.intersect1d(tr_ids, withheld), cls_ids).sum()),
                        "val": int(np.isin(t[t.split == "val"].parcel_id.unique(), cls_ids).sum()),
                        "test": int(np.isin(t[t.split == "test"].parcel_id.unique(), cls_ids).sum())}
    lost_px = tr[tr.parcel_id.isin(withheld)].pixels.sum()
    split_rec = {
        "split": split_name, "created": created, "config": config, "config_hash": config_hash,
        "block_size_m": BLOCK,
        "protocol": f"the blocks of the transfer draw's sample '{MODEL}' (whole blocks of 4 x 4 chips, spread and "
                    "balanced on the crop mix, samples.csv): training, validation and test as drawn; training parcels "
                    f"within {BUFFER_M:.0f} m of any test block of the draw or of a validation block withheld from "
                    "training (ignore_index), training chips kept",
        "chip_set": f"data/eurocrops_chips/{name}",
        "manifest_sha256": hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest(),
        "partitions": partitions,
        "buffer": {"buffer_m": BUFFER_M, "held_out_blocks": int(len(blocks)),
                   "withheld_parcels": int(len(np.intersect1d(tr_ids, withheld))),
                   "pool_parcels_lost_share": round(1 - len(trainable) / max(len(tr_ids), 1), 4),
                   "pool_pixels_lost_share": round(float(lost_px / max(tr.pixels.sum(), 1)), 4)},
        "lists": lists,
        "per_class_parcels": per_class,
    }
    (sdir / "split.json").write_text(json.dumps(split_rec, indent=1))
    cells.merge(pd.DataFrame({"chip_id": list(by_id), "labelled_share": [r["labelled_share"] for r in res]}),
                on="chip_id").to_csv(sdir / "chips.csv", index=False)

    b = split_rec["buffer"]
    print(f"lists {lists}; group-only pixels ignored {group_px:,} "
          f"({manifest['class_scheme']['group_only_share_of_labelled']:.2%} of labelled)")
    print(f"buffer: {b['withheld_parcels']:,} training parcels withheld, {b['pool_parcels_lost_share']:.1%} of "
          f"parcels, {b['pool_pixels_lost_share']:.1%} of pixels")
    print(f"split {split_name}; done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
