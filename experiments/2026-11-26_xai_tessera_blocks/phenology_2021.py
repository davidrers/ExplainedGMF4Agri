"""Dense Sentinel-2 NDVI curves of 2021 for all 20 Estonian classes, as notebook 07 builds them.

    poetry run python experiments/2026-11-26_xai_tessera_blocks/phenology_2021.py [--windows 40] [--workers 4]

Notebook 07 (`notebooks/eda/07_class_phenology_three_seasons.ipynb`) follows the 10 leading classes. This runs its own
extraction (`notebooks/eda/analysis/eurocrops/_class_phenology.py`, imported, not changed) for every class the model
has, 2021 only, Sentinel-2 only: parcels read in windows of 2 x 2 chips through STAC, every acquisition reduced over
each parcel after the scene-classification screening, per-parcel series on a ten-day grid, the class median with the
interquartile band across parcels.

Changed from notebook 07: all 20 classes; parcels of 0.3 ha or more (notebook 07: 1 ha, which leaves almost no
vegetable or orchard parcel); windows chosen greedily to fill a quota of ``--quota`` parcels per class, rare classes
first (notebook 07: by class diversity), at least 10 km apart; per-parcel pulls in their own folder
(`data/eurocrops/phenology_all20/`), so notebook 07's are untouched.

Writes ``results/<name>/EE_2021_rev/phenology/{sample,s2_curves_2021}.parquet``.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src")]
spec = importlib.util.spec_from_file_location("class_phenology",
                                              REPO / "notebooks/eda/analysis/eurocrops/_class_phenology.py")
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)

OUT = REPO / "results" / HERE.name / "EE_2021_rev" / "phenology"
cp.N_CLASSES = 20
_vla = cp.vector_layer_aliases                     # the core now takes the country (Estonia's per-country aliases)
cp.vector_layer_aliases = lambda scheme: _vla(scheme, "Estonia" if "Estonia" in (scheme.get("vector_layer_aliases") or {})
                                              else "EE")
cp.MIN_AREA_HA = 0.3
cp.PULL_DIR = REPO / "data" / "eurocrops" / "phenology_all20"
YEAR = 2021


def select_windows_quota(parcels: pd.DataFrame, n_max: int, quota: int, min_sep_km: float) -> pd.DataFrame:
    """Windows taken greedily: the one that fills most of the classes' remaining quotas (rare classes weigh more)."""
    per = cp.MAX_PER_CLASS_PER_WINDOW
    counts = parcels.groupby(["wcol", "wrow", "hcat"]).size().unstack(fill_value=0)
    avail = parcels.hcat.value_counts()
    need = {h: min(quota, int(avail[h])) for h in counts.columns}
    weight = {h: 1.0 / avail[h] for h in counts.columns}
    win_m = cp.CHIP_M * cp.WINDOW_CHIPS
    sep = min_sep_km * 1000 / win_m
    taken, rows = [], []
    C = counts.to_numpy()
    keys = list(counts.index)
    cols = list(counts.columns)
    w = np.array([weight[h] for h in cols])
    while len(rows) < n_max and sum(need.values()) > 0:
        nd = np.array([need[h] for h in cols])
        gain = (np.minimum(np.minimum(C, per), nd) * w).sum(1)
        for k, (a, b) in enumerate(keys):
            if any(np.hypot(a - x, b - y) < sep for x, y in taken):
                gain[k] = -1
        k = int(np.argmax(gain))
        if gain[k] <= 0:
            break
        a, b = keys[k]
        taken.append((a, b))
        for j, h in enumerate(cols):
            need[h] -= min(need[h], per, int(C[k, j]))
        rows.append({"window": f"EE_{a:05d}_{b:05d}", "wcol": int(a), "wrow": int(b),
                     "n_classes": int((C[k] > 0).sum()), "n_parcels": int(C[k].sum()),
                     "xmin": a * win_m, "ymin": b * win_m, "xmax": (a + 1) * win_m, "ymax": (b + 1) * win_m})
    short = {h: n for h, n in need.items() if n > 0}
    print(f"{len(rows)} windows; classes short of {quota}: {short}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=40)
    ap.add_argument("--quota", type=int, default=40)
    ap.add_argument("--min-sep-km", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stages", nargs="+", default=["fetch", "aggregate"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    parcels = cp.load_parcels()
    print(f"{len(parcels):,} parcels of {parcels.hcat.nunique()} classes pass the filters", flush=True)
    windows = select_windows_quota(parcels, args.windows, args.quota, args.min_sep_km)
    sample = cp.sample_parcels(parcels, windows)
    sample_out = sample[["parcel_id", "hcat", "crop", "rank", "window", "area_ha", "compactness"]].copy()
    sample_out.to_parquet(OUT / "sample.parquet", index=False)
    windows.to_parquet(OUT / "windows.parquet", index=False)
    print(sample.groupby("crop").size().sort_values(ascending=False).to_string(), flush=True)
    if "fetch" in args.stages:
        t0 = time.time()

        def one(w):
            inside = sample[sample["window"] == w["window"]]
            try:
                cp.pull_s2(w, YEAR, inside, False)
            except Exception as exc:
                print(f"    s2 {w['window']} FAILED: {type(exc).__name__}: {exc}", flush=True)

        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(one, [w for _, w in windows.iterrows()]))
        print(f"fetch took {(time.time() - t0) / 60:.1f} min", flush=True)
    if "aggregate" in args.stages:
        s2 = [pd.read_parquet(p) for p in sorted(cp.PULL_DIR.glob(f"s2_*_{YEAR}.parquet"))]
        d = cp.to_dekads(pd.concat(s2, ignore_index=True), ["NDVI", "NDMI"])
        c = cp.class_curves(d, sample_out, ["NDVI", "NDMI"])
        c.to_parquet(OUT / "s2_curves_2021.parquet", index=False)
        print(c.groupby("crop").n_parcels.max().to_string(), flush=True)
        print(f"wrote {OUT / 's2_curves_2021.parquet'}", flush=True)


if __name__ == "__main__":
    main()
