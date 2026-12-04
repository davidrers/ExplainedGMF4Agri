"""Test-set scores of a crop-only fit from its stored predictions, for the species pages: the pixel confusion matrix,
each class's pixel F1, and each class's parcel F1 (a test parcel takes the class most of its pixels were predicted as,
protocol D28). The crop-only fits store no confusion matrix, and the transfer plan's have no parcel scores yet.

    poetry run python experiments/2026-12-03_xai_tessera_pt/metrics_crop.py --run PT|EE|PT_unet

Writes ``results/<name>/<run>/metrics.json``. Its pixel Macro-F1 must equal the fit's logged ``test/F1_Score``, and for
Estonia its parcel Macro-F1 the stored ``parcel_metrics``: both are asserted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CELLS = {
    "PT": ("results/transfer_pt_fr/PT_2021_transfer_country/tessera_v2_medium/P100_draw0_seed0",
           "data/eurocrops_chips/PT_2021_transfer_country"),
    "EE": ("results/kshot/EE_2021_rev/tessera_v2_medium/P100_draw0_seed0", "data/eurocrops_chips/EE_2021_rev"),
    "PT_unet": ("results/transfer_pt_fr/PT_2021_transfer_country/unet_r18_scratch_s2s1/P100_draw0_seed0",
                "data/eurocrops_chips/PT_2021_transfer_country"),
}


def f1(conf: np.ndarray) -> np.ndarray:
    tp = np.diag(conf)
    return 2 * tp / np.maximum(conf.sum(0) + conf.sum(1), 1)


def main(run: str) -> None:
    import rasterio

    cell, chips = REPO / CELLS[run][0], REPO / CELLS[run][1]
    r = json.loads((cell / "results.json").read_text())
    names = r["class_names"]
    k = len(names)
    st = np.load(cell / "predictions_test.npz")
    px, pc = np.zeros((k, k), np.int64), np.zeros((k, k), np.int64)
    for i, chip in enumerate(st["ids"]):
        with rasterio.open(chips / "chips" / f"{chip}.mask.tif") as m, rasterio.open(chips / "chips" / f"{chip}.parcels.tif") as p:
            mask, par = m.read(1).astype(np.int64), p.read(1).astype(np.int64)
        pred = st["pred"][i].astype(np.int64)
        lab = mask >= 0
        px += np.bincount(mask[lab] * k + pred[lab], minlength=k * k).reshape(k, k)
        sel = lab & (par > 0)
        ids, y, yh = par[sel], mask[sel], pred[sel]
        for fid in np.unique(ids):
            s = ids == fid
            pc[np.bincount(y[s], minlength=k).argmax(), np.bincount(yh[s], minlength=k).argmax()] += 1
    present = px.sum(1) > 0
    f_px, f_pc = f1(px), f1(pc)
    out = {"class_names": names, "pixel_confusion": px.tolist(), "parcel_confusion": pc.tolist(),
           "pixel_f1": dict(zip(names, f_px.round(4).tolist())), "parcel_f1": dict(zip(names, f_pc.round(4).tolist())),
           "pixel_macro_f1": float(f_px[present].mean()), "parcel_macro_f1": float(f_pc[pc.sum(1) > 0].mean()),
           "test_chips": int(len(st["ids"])), "test_parcels": int(pc.sum())}
    logged = r["test_metrics"]["test/F1_Score"]
    print(f"{run}: pixel Macro-F1 {out['pixel_macro_f1']:.4f} (logged {logged:.4f}), parcel {out['parcel_macro_f1']:.4f} "
          f"over {out['test_parcels']} parcels")
    assert abs(out["pixel_macro_f1"] - logged) < 0.005, "the stored predictions miss the logged score"
    if r.get("parcel_metrics"):
        assert abs(out["parcel_macro_f1"] - r["parcel_metrics"]["macro_f1"]) < 0.005, "parcel score differs from the stored one"
        print(f"  stored parcel Macro-F1 {r['parcel_metrics']['macro_f1']:.4f}: matches")
    d = REPO / "results" / HERE.name / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=list(CELLS), required=True)
    main(ap.parse_args().run)
