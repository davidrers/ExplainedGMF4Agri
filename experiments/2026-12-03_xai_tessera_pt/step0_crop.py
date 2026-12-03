"""Step 0 of a crop-only run: the reference input (the mean field) and the check that the chain reproduces the model.

    XAI_RUN=PT poetry run python experiments/2026-12-03_xai_tessera_pt/step0_crop.py --stage mean [--workers 24]
    XAI_RUN=PT poetry run python experiments/2026-12-03_xai_tessera_pt/step0_crop.py --stage verify [--chips 300]

*mean*: the species-balanced training mean of the 12 inputs, by the rule of the TESSERA runs (training chips, labelled
pixels, a value counted only where finite, the mean of the species' means). For ``EE`` it is the verified mean field
of `experiments/2026-11-26_xai_tessera_blocks`, copied: the same composites, the same rule. *verify*: the pixel
predictions (fp32, and fp16 as stored) on test chips against the fit's ``predictions_test.npz``, per pixel and per
parcel. Pass criterion, fixed before the check: fp32 pixels >= 0.990 and parcels >= 0.995.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import chain_crop as chain  # noqa: E402

OUT = chain.results_dir() / "step0"
EE_MEAN = chain.REPO / "results/2026-11-26_xai_tessera_blocks/EE_2021_rev/step0/mean_field.npz"


def chip_sums(chip: str):
    d = chain.read_chip(chip)
    lab = ((d["mask"] >= 0) & (d["parcels"] > 0)).ravel()
    cls = d["mask"].ravel()[lab]
    X = d["X"][lab].astype(np.float64)
    fin = np.isfinite(X)
    X = np.where(fin, X, 0.0)
    return {int(c): (X[cls == c].sum(0), fin[cls == c].sum(0)) for c in np.unique(cls)}


def mean_field(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if chain.RUN == "EE":
        shutil.copy(EE_MEAN, OUT / "mean_field.npz")
        print(f"copied the verified Estonian mean field from {EE_MEAN}")
        return
    from gfm4agri.benchmark.segmentation_data import split_list

    names = json.loads((chain.CELL / "results.json").read_text())["class_names"]
    train = split_list(chain.CHIPS, "train", chain.split_dir()).read_text().split()
    c_sum, c_n = np.zeros((len(names), 12, 12)), np.zeros((len(names), 12, 12))
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for j, r in enumerate(pool.map(chip_sums, train, chunksize=8)):
            for c, (s, n) in r.items():
                c_sum[c] += s
                c_n[c] += n
            if (j + 1) % 500 == 0:
                print(f"{j + 1} / {len(train)} chips, {(time.time() - t0) / 60:.1f} min", flush=True)
    species, sidx = chain.species_of_classes(names)
    sp_n = np.stack([c_n[sidx == j].sum(0) for j in range(len(species))])
    with np.errstate(invalid="ignore", divide="ignore"):
        sp_mean = np.stack([c_sum[sidx == j].sum(0) for j in range(len(species))]) / sp_n
    present = (sp_n > 0).all((1, 2))
    np.savez(OUT / "mean_field.npz", baseline=np.nanmean(sp_mean[present], 0), species_mean=sp_mean,
             species_present=present, species=np.array(species), species_pixels=sp_n[:, 0, 0],
             features=np.array(chain.FEATURES))
    print(f"mean field of {len(train)} training chips, {int(present.sum())} of {len(species)} species present: "
          f"{[s for s, p in zip(species, present) if not p]} absent", flush=True)


def verify(n_chips: int) -> None:
    import torch

    from gfm4agri.benchmark.segmentation_data import split_list

    model = chain.load_model()
    stored = np.load(chain.CELL / "predictions_test.npz")
    pos = {c: i for i, c in enumerate(stored["ids"])}
    test = [c for c in split_list(chain.CHIPS, "test", chain.split_dir()).read_text().split() if c in pos][:n_chips]
    agree = {p: [0, 0, 0, 0] for p in ("16-mixed", "32")}
    for j, cid in enumerate(test):
        d = chain.read_chip(cid)
        lab = (d["mask"] >= 0) & (d["parcels"] > 0)
        ref = stored["pred"][pos[cid]].astype(np.int64)
        emb = torch.from_numpy(chain.encode(model, d["X"], "32")).to(model.device)
        for p in agree:
            with torch.no_grad():
                got = chain.head_logp(model, emb, p).argmax(0).cpu().numpy().reshape(d["hw"])
            a = agree[p]
            a[0] += int((got[lab] == ref[lab]).sum())
            a[1] += int(lab.sum())
            ids = d["parcels"][lab]
            for fid in np.unique(ids):
                s = ids == fid
                k = len(model.class_names)
                a[2] += int(np.bincount(got[lab][s], minlength=k).argmax() == np.bincount(ref[lab][s], minlength=k).argmax())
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
