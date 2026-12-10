"""Occlusion, SHAP and Integrated Gradients on the misclassified fields, with the chains of the earlier XAI runs.

    poetry run python experiments/2026-12-10_xai_confidence/explain_wrong.py --model T|U [--pilot] [--limit N]

``T`` is TESSERA (`experiments/2026-11-26_xai_tessera_blocks`), ``U`` the PRUE baseline
(`experiments/2026-12-03_xai_unet_baseline`). Their modules are imported unchanged: the model, its embedding
statistics and the mean field are read from the source experiments' results, and the blocks, methods and score are
theirs. One difference: IG is computed for two targets, the field's true species (index 0, as before, so the source
loaders read it unchanged) and its top rival species (index 1, ``b_idx``), which for a misclassified field is the
species the model predicts. Occlusion and SHAP already hold every output.

``--pilot`` explains the first chip of the source sample with the source fields into ``<model>/pilot/`` and asserts
that every stored array equals the source run's (IG: target 0), so the wrapper is shown to reproduce the source
before the long run. Otherwise the chips of ``sample/chips_<model>.json`` go to ``<model>/explain/``; a chip already
written is skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = yaml.safe_load((HERE / "experiment.yaml").read_text())["name"]
OUT = REPO / "results" / NAME / "EE_2021_rev"
SRC = {"T": REPO / "experiments/2026-11-26_xai_tessera_blocks", "U": REPO / "experiments/2026-12-03_xai_unet_baseline"}
SUB = {"T": "tessera", "U": "unet"}
K_CLS = 20


def modules(model: str):
    sys.path[:0] = [str(SRC[model]), str(REPO / "src")]
    if model == "T":
        import blocks as B  # noqa: E402
        import chain as C  # noqa: E402
    else:
        import blocks_unet as B  # noqa: E402
        import chain_unet as C  # noqa: E402
    return B, C


def explain_chip(model_tag, B, C, model, data, fields, mean, cfg, rng, check=False) -> dict:
    """``blocks.explain_chip`` / ``blocks_unet.explain_chip`` with IG for the true species and its top rival."""
    t, t0 = {}, time.time()
    ev = C.Evaluator(model, data, fields, "32", int(cfg["net_batch"]))
    if model_tag == "T":
        base = ev.field_scores(None, emb=ev.base[ev.rows])
        empty = ev.field_scores(ev.same_for_all(np.ones((12, 12), bool), "mean", mean))
    else:
        base = ev.field_scores(None)
        empty = ev.field_scores(ev.same_for_all(np.ones((12, C.NF), bool), "mean", mean))
    a_idx = np.array([K_CLS + model.species_idx[f["cls"]] for f in fields])
    sp = base[:, K_CLS:].copy()
    sp[np.arange(len(fields)), a_idx - K_CLS] = -np.inf
    b_idx = K_CLS + sp.argmax(1)
    res = {"field": np.array([f["field"] for f in fields]), "cls": np.array([f["cls"] for f in fields]),
           "a_idx": a_idx, "b_idx": b_idx, "base": base, "empty": empty,
           "n_pixels": np.array([len(f["pixels"]) for f in fields]),
           "n_interior": np.array([len(f["interior"]) for f in fields])}
    if model_tag == "U":
        res["chip_base"] = ev.chip_scores(data["X"])
    t["setup"] = time.time() - t0
    t0 = time.time()
    res.update(B.occlusion(ev, mean, check))
    t["occlusion"] = time.time() - t0
    t0 = time.time()
    if model_tag == "T":
        res["shap_months"] = B.eb.shap_months(ev, mean, base, empty, int(cfg["shap_permutations"]), rng)[0]
        res["shap_groups"] = B.eb.shap_groups(ev, mean, base, empty)
    else:
        res["shap_months"] = B.shap_months(ev, mean, base, empty, int(cfg["shap_permutations"]), rng)
        res["shap_groups"] = B.shap_groups(ev, mean, base, empty)
    t["shap"] = time.time() - t0
    t0 = time.time()
    res.update(B.integrated_gradients(ev, mean, np.stack([a_idx, b_idx], 1), int(cfg["ig_steps"]),
                                      int(cfg.get("ig_batch", 2))))
    t["ig"] = time.time() - t0
    res["seconds"] = np.array([t[k] for k in t])
    res["seconds_names"] = np.array(list(t))
    return res


def compare_with_source(res: dict, src: Path) -> None:
    old = dict(np.load(src))
    bad = []
    for k, v in old.items():
        if k.startswith("seconds") or k not in res:
            continue
        new = res[k]
        if k.startswith("ig"):
            new, v = new[:, :1], v[:, :1]
        if new.dtype.kind in "US":
            ok, diff = bool((new == v).all()), 0.0
        else:
            ok = new.shape == v.shape and np.allclose(new, v, rtol=1e-3, atol=1e-4)
            diff = float(np.abs(new.astype(float) - v.astype(float)).max()) if new.shape == v.shape else np.inf
        print(f"  {k:14s} {'ok ' if ok else 'BAD'} max |diff| {diff:.2e}", flush=True)
        if not ok:
            bad.append(k)
    assert not bad, f"the wrapper does not reproduce the source run: {bad}"
    print("pilot: every stored array equals the source run's", flush=True)


def run(model_tag: str, limit: int | None, pilot: bool) -> None:
    import torch

    B, C = modules(model_tag)
    cfg = yaml.safe_load((HERE / "experiment.yaml").read_text())
    if model_tag == "T":
        C.ENCODE_BATCH = 16384 if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 40e9 else 65536
    model = C.load_model()                       # statistics and mean field from the source experiment's results
    mean = C.load_mean_field()
    if pilot:
        src_order = json.loads((SRC[model_tag] / "sample" / "chips.json").read_text())
        sample = pd.read_parquet(SRC[model_tag] / "sample" / "fields.parquet")
        order = src_order[:1]
        out = OUT / SUB[model_tag] / "pilot"
    else:
        sample = pd.read_parquet(HERE / "sample" / f"wrong_{model_tag}.parquet")
        order = json.loads((HERE / "sample" / f"chips_{model_tag}.json").read_text())[: limit or None]
        out = OUT / SUB[model_tag] / "explain"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{model_tag}: {len(order)} chips on {model.device} -> {out}", flush=True)
    for j, chip in enumerate(order):
        f = out / f"{chip}.npz"
        if f.exists() and not pilot:
            continue
        t0 = time.time()
        data = C.read_chip(REPO / "data/eurocrops_chips/EE_2021_rev" / "chips", chip) if model_tag == "T" else C.read_chip(chip)
        want = set(sample.loc[sample.chip == chip, "field"])
        fields = [x for x in C.chip_fields(data["mask"], data["parcels"]) if x["field"] in want]
        meth = dict(cfg["methods"])
        for attempt in range(4):                 # the hub GPU may be shared: on running out of memory, wait and retry
            rng = np.random.default_rng(int(chip.split("_")[1]) * 100000 + int(chip.split("_")[2]))
            try:
                res = explain_chip(model_tag, B, C, model, data, fields, mean, meth, rng, check=pilot)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                meth["net_batch"] = max(1, int(meth["net_batch"]) // 2)
                meth["ig_batch"] = max(1, int(meth.get("ig_batch", 2)) // 2)
                print(f"{chip}: out of GPU memory, retry {attempt + 1} with net_batch {meth['net_batch']}, "
                      f"ig_batch {meth['ig_batch']}", flush=True)
                time.sleep(60)
        else:
            print(f"{chip}: skipped after 4 attempts", flush=True)
            continue
        tmp = f.with_name(f"{chip}.part.npz")
        np.savez_compressed(tmp, **res)
        tmp.replace(f)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        secs = ", ".join(f"{k} {v / 60:.1f}" for k, v in zip(res["seconds_names"], res["seconds"]))
        print(f"{chip} ({j + 1}/{len(order)}): {len(fields)} fields, {(time.time() - t0) / 60:.1f} min "
              f"({(time.time() - t0) / max(len(fields), 1):.0f} s per field) [{secs}] checks {json.dumps(B.checks(res))}",
              flush=True)
        if pilot:
            src_res = REPO / "results" / SRC[model_tag].name / "EE_2021_rev" / "explain" / f"{chip}.npz"
            compare_with_source(res, src_res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["T", "U"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    run(args.model, args.limit, args.pilot)
