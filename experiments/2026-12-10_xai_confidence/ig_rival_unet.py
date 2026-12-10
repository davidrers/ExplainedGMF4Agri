"""Integrated Gradients of the predicted species for the baseline's misclassified fields.

    poetry run python experiments/2026-12-10_xai_confidence/ig_rival_unet.py [--chip ID]

The baseline's ``integrated_gradients`` (`experiments/2026-12-03_xai_unet_baseline/blocks_unet.py`) builds its
objective from the first target only (``targets[idx, 0]``) and broadcasts that gradient to every target, so the
second IG target of ``explain_wrong.py --model U`` (``ig[:, 1]``) holds the true species' attributions again; only
its ``ig_f0`` and ``ig_f1`` are the rival's. The source runs passed one target, so they are not affected, nor is
TESSERA's function, which loops over its targets. This pass calls the same function unchanged with the one target it
handles, the rival (predicted) species ``b_idx``, on the fields of each stored chip, and writes
``unet/ig_rival/<chip>.npz`` (``ig``, ``ig_index``, ``ig_f0``, ``ig_f1`` with one target, ``field``, ``b_idx``).
Checks per chip: same fields in the same order, ``ig_f1`` equal to the stored score of ``b_idx``, completeness.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import yaml

from explain_wrong import HERE, OUT, REPO, SUB, modules


def main(only: str | None = None) -> None:
    import torch

    B, C = modules("U")
    cfg = yaml.safe_load((HERE / "experiment.yaml").read_text())["methods"]
    model, mean = C.load_model(), C.load_mean_field()
    sample = pd.read_parquet(HERE / "sample" / "wrong_U.parquet")
    order = json.loads((HERE / "sample" / "chips_U.json").read_text())
    if only:
        order = [only]
    src, out = OUT / SUB["U"] / "explain", OUT / SUB["U"] / "ig_rival"
    out.mkdir(parents=True, exist_ok=True)
    print(f"U rival IG: {len(order)} chips on {model.device} -> {out}", flush=True)
    for j, chip in enumerate(order):
        f = out / f"{chip}.npz"
        if f.exists():
            continue
        t0 = time.time()
        old = np.load(src / f"{chip}.npz")
        data = C.read_chip(chip)
        want = set(sample.loc[sample.chip == chip, "field"])
        fields = [x for x in C.chip_fields(data["mask"], data["parcels"]) if x["field"] in want]
        assert np.array_equal([x["field"] for x in fields], old["field"]), f"{chip}: fields differ from the stored run"
        b_idx = old["b_idx"]
        batch = int(cfg.get("ig_batch", 2))
        for attempt in range(4):
            try:
                ev = C.Evaluator(model, data, fields, "32", int(cfg["net_batch"]))
                res = B.integrated_gradients(ev, mean, b_idx[:, None], int(cfg["ig_steps"]), batch)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                batch = max(1, batch // 2)
                print(f"{chip}: out of GPU memory, retry {attempt + 1} with ig_batch {batch}", flush=True)
                time.sleep(60)
        else:
            print(f"{chip}: skipped after 4 attempts", flush=True)
            continue
        r = np.arange(len(fields))
        f1_err = float(np.abs(res["ig_f1"][:, 0] - old["base"][r, b_idx]).max())
        span = res["ig_f1"][:, 0] - res["ig_f0"][:, 0]
        comp = float(np.median(np.abs(res["ig"][:, 0].sum((1, 2)) - span) / np.maximum(np.abs(span), 1e-6)))
        assert f1_err < 1e-3, f"{chip}: IG end point {f1_err:.2e} away from the stored score of the predicted species"
        tmp = f.with_name(f"{chip}.part.npz")
        np.savez_compressed(tmp, field=old["field"], b_idx=b_idx, **res)
        tmp.replace(f)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"{chip} ({j + 1}/{len(order)}): {len(fields)} fields, {(time.time() - t0) / 60:.1f} min; "
              f"f1 vs stored score {f1_err:.1e}, completeness (median) {comp:.4f}", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", default=None, help="one chip only (a check)")
    main(ap.parse_args().chip)
