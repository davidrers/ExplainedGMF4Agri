"""Is AlphaEarth's low score outside Estonia, near zero in the Mediterranean, a fault of its input?
``reference/alphaearth_input_check.json``.

    poetry run python experiments/2026-11-26_delineation_countries/check_alphaearth_input.py

Two chips of every block (the first and the middle one), read as the fit reads them:

* **registration**: the edges of the embedding (gradient magnitude, mean over the 64 dimensions) correlated with the
  edges of the July Sentinel-2 composite (B04, B08), as exported and shifted by up to 2 px, and mirrored north to
  south (the tiles are stored bottom-up). A sound export peaks at shift (0, 0) and loses the correlation mirrored;
* **shift of the features**: the embedding standardised with the Estonian statistics, its root mean square over pixels
  and dimensions (1 on the Estonian training chips by construction), for AlphaEarth and, by the same rule, TESSERA.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import common as C
from predict_arms import TESSERA_EE

EE = C.ROOT / "data/eurocrops_chips/EE_2021_rev/alphaearth_v1.json"


def edges(a):
    gy, gx = np.gradient(a.astype(np.float32), axis=(1, 2))
    return np.hypot(gx, gy)


def corr(a, b):
    a, b = a[3:-3, 3:-3], b[3:-3, 3:-3]
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def one(args):
    import rasterio

    cid, stats, tdir = args
    with rasterio.open(C.CHIP_DIR / f"{cid}_alphaearth.tif") as s:
        e = s.read()
    s2 = C.read_s2(cid)[6][[C.B["B04"], C.B["B08"]]].astype(np.float32)
    s2 = s2 / np.maximum(s2.std(axis=(1, 2), keepdims=True), 1)
    ge, gs = edges(e).mean(0), edges(s2).mean(0)
    sh = {(dy, dx): corr(np.roll(ge, (dy, dx), (0, 1)), gs) for dy in range(-2, 3) for dx in range(-2, 3)}
    m, sd = (np.asarray(v, np.float32)[:, None, None] for v in stats["aef"])
    out = {"chip": cid, "corr": sh[(0, 0)], "best": max(sh, key=sh.get), "mirrored": corr(ge[::-1], gs),
           "rms_alphaearth": float(np.sqrt((((e - m) / sd) ** 2).mean()))}
    with rasterio.open(f"{tdir}/{cid}{stats['suffix']}") as s:
        t = s.read().astype(np.float32)
    m, sd = (np.asarray(v, np.float32)[:, None, None] for v in stats["tes"])
    out["rms_tessera"] = float(np.sqrt((((t - m) / sd) ** 2).mean()))
    return out


def main():
    from report import ZONES

    sc = pd.read_csv(C.HERE / "reference" / "sample_chips.csv").sort_values("chip_id")
    ids = [g.chip_id.iloc[i] for _, g in sc.groupby(["country", "bx", "by"]) for i in (0, len(g) // 2)]
    a, t = json.loads(EE.read_text())["normalisation"], json.loads(TESSERA_EE.read_text())["normalisation"]
    meta = json.loads((C.RESULTS / "arm_tessera_v2_medium/P100/meta.json").read_text())["input"]
    stats = {"aef": (a["means"], a["stds"]), "tes": (t["means"], t["stds"]), "suffix": meta["suffix"]}
    with ProcessPoolExecutor(16) as ex:
        df = pd.DataFrame(ex.map(one, [(c, stats, f"{meta['dir']}/chips") for c in ids]))
    df["zone"] = [next(z for z, cc in ZONES.items() if C.country(c) in cc) for c in df.chip]
    res = {z: {"chips": len(g), "edge_corr": g["corr"].median(), "edge_corr_mirrored": g["mirrored"].median(),
               "chips_best_at_zero_shift": int((g.best == (0, 0)).sum()),
               "chips_best_within_1px": int(sum(max(map(abs, b)) <= 1 for b in g.best)),
               "rms_alphaearth": g.rms_alphaearth.median(), "rms_tessera": g.rms_tessera.median()}
           for z, g in df.groupby("zone")}
    (C.HERE / "reference" / "alphaearth_input_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
