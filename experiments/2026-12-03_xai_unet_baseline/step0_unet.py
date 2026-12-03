"""Step 0 for the baseline: the reference input (the mean field) and the check that the chain reproduces the model.

    poetry run python experiments/2026-12-03_xai_unet_baseline/step0_unet.py --stage mean [--workers 24]
    poetry run python experiments/2026-12-03_xai_unet_baseline/step0_unet.py --stage verify [--chips 300]

*mean*: the species-balanced training mean of the 14 inputs, by the TESSERA run's rule (training chips, labelled
pixels, a value counted only where finite, the mean of the species' means); asserted equal to TESSERA's mean field on
the 12 inputs they share, so both models are explained from the same reference. *verify*: on test chips, the
baseline's pixel predictions (fp32 and bf16) against its stored ``predictions_test.npz``, per pixel and per parcel.
Pass criterion, fixed before the check: fp32 pixels >= 0.990 and parcels >= 0.995.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import chain_unet as chain  # noqa: E402

OUT = chain.results_dir() / "step0"
TESSERA_MEAN = chain.REPO / "results/2026-11-26_xai_tessera_blocks/EE_2021_rev/step0/mean_field.npz"


def chip_sums(chip: str):
    d = chain.read_chip(chip)
    lab = ((d["mask"] >= 0) & (d["parcels"] > 0)).ravel()
    cls = d["mask"].ravel()[lab]
    X = d["X"][lab].astype(np.float64)
    fin = np.isfinite(X)
    X = np.where(fin, X, 0.0)
    out = {}
    for c in np.unique(cls):
        r = cls == c
        out[int(c)] = (X[r].sum(0), fin[r].sum(0))
    return out


def mean_field(workers: int) -> None:
    from gfm4agri.benchmark.segmentation_data import split_list
    from gfm4agri.pipeline.config import resolve_split

    names = json.loads((chain.CELL / "results.json").read_text())["class_names"]
    k = len(names)
    train = split_list(chain.CHIPS, "train", resolve_split(chain.CHIPS, None)).read_text().split()
    c_sum, c_n = np.zeros((k, 12, chain.NF)), np.zeros((k, 12, chain.NF))
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for j, r in enumerate(pool.map(chip_sums, train, chunksize=8)):
            for c, (s, n) in r.items():
                c_sum[c] += s
                c_n[c] += n
            if (j + 1) % 1000 == 0:
                print(f"{j + 1} / {len(train)} chips, {(time.time() - t0) / 60:.1f} min", flush=True)
    species, sidx = chain.species_of_classes(names)
    sp_n = np.stack([c_n[sidx == j].sum(0) for j in range(len(species))])
    with np.errstate(invalid="ignore", divide="ignore"):
        sp_mean = np.stack([c_sum[sidx == j].sum(0) for j in range(len(species))]) / sp_n
    present = (sp_n > 0).all((1, 2))
    base = np.nanmean(sp_mean[present], 0)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "mean_field.npz", baseline=base, species_mean=sp_mean, species_present=present,
             species=np.array(species), class_sum=c_sum, class_n=c_n, features=np.array(chain.FEATURES))
    tess = np.load(TESSERA_MEAN)["baseline"]
    mine = base[:, [chain.FEATURES.index(f) for f in chain.TESSERA_FEATURES]]
    rel = np.abs(mine - tess) / np.maximum(np.abs(tess), 1e-6)
    print(f"mean field of {len(train)} chips; against TESSERA's on the 12 shared inputs: largest relative difference "
          f"{rel.max():.2e}", flush=True)
    assert np.allclose(mine, tess, rtol=1e-3, atol=1e-2), "the baseline's mean field differs from TESSERA's"
    print("the two models share the same reference input (assert passed)", flush=True)


def verify(n_chips: int) -> None:
    import torch

    from gfm4agri.benchmark.segmentation_data import split_list
    from gfm4agri.pipeline.config import resolve_split

    model = chain.load_model()
    stored = np.load(chain.CELL / "predictions_test.npz")
    pos = {c: i for i, c in enumerate(stored["ids"])}
    test = [c for c in split_list(chain.CHIPS, "test", resolve_split(chain.CHIPS, None)).read_text().split()
            if c in pos][:n_chips]
    agree = {p: [0, 0, 0, 0] for p in ("bf16-mixed", "32")}
    for j, cid in enumerate(test):
        d = chain.read_chip(cid)
        lab = (d["mask"] >= 0) & (d["parcels"] > 0)
        ref = stored["pred"][pos[cid]].astype(np.int64)
        x = torch.from_numpy(chain.to_maps(chain.standardise(model, d["X"]), d["hw"])).to(model.device)[None]
        for p in agree:
            with torch.no_grad():
                got = chain.crop_logp(model, x, p)[0].argmax(0).cpu().numpy()
            a = agree[p]
            a[0] += int((got[lab] == ref[lab]).sum())
            a[1] += int(lab.sum())
            ids = d["parcels"][lab]
            for fid in np.unique(ids):
                s = ids == fid
                a[2] += int(np.bincount(got[lab][s], minlength=20).argmax() == np.bincount(ref[lab][s], minlength=20).argmax())
                a[3] += 1
        if (j + 1) % 100 == 0 or j + 1 == len(test):
            print(f"{j + 1} / {len(test)}: " + ", ".join(f"{p} pixels {a[0] / a[1]:.5f} parcels {a[2] / a[3]:.5f}"
                                                         for p, a in agree.items()), flush=True)
    res = {p: {"pixel_agreement": a[0] / a[1], "parcel_agreement": a[2] / a[3], "pixels": a[1], "parcels": a[3]}
           for p, a in agree.items()}
    res["chips"] = len(test)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verify.json").write_text(json.dumps(res, indent=1))
    ok = res["32"]["pixel_agreement"] >= 0.990 and res["32"]["parcel_agreement"] >= 0.995
    print(json.dumps(res), flush=True)
    print("PASS" if ok else "FAIL: nothing is explained until the cause is found", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["mean", "verify"], required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--chips", type=int, default=300)
    args = ap.parse_args()
    mean_field(args.workers) if args.stage == "mean" else verify(args.chips)
