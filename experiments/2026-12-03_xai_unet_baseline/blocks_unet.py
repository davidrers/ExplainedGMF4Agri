"""Occlusion, SHAP and Integrated Gradients on the U-Net baseline, on the blocks of the TESSERA focused run.

    poetry run python experiments/2026-12-03_xai_unet_baseline/blocks_unet.py [--limit 1] [--pilot]

The fields, the blocks, the score and the reference are those of `experiments/2026-11-26_xai_tessera_blocks`
(`sample/` copied from it). Differences, all forced by the model:

* 14 inputs per month (the atmospheric bands B01 and B09 as well). **Atmospheric** is a ninth property: hidden in its
  windows and on its own, a seventh SHAP player, but not compared with the AUC map (which does not cover it).
* **No drop**: the network has no notion of a missing frame.
* **Whole-chip occlusion** of the 10 windows and 9 properties: a CNN reads well past the field, so the field-scope
  fall is reported as a share of the chip-scope fall.
* **IG** takes the gradient at the input channels directly (no encoder in between); the gradient is converted to raw
  units (divided by each channel's standard deviation) before an index pair is split into its index part.

Writes ``results/<name>/EE_2021_rev/explain/<chip>.npz``; a chip already written is skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import chain_unet as chain  # noqa: E402

MONTHS, FEAT, WINDOWS, NF = chain.MONTHS, chain.FEATURES, chain.WINDOWS, chain.NF
WNAMES = [chain.window_name(w) for w in WINDOWS]
GROUPS = dict(chain.BAND_GROUPS)                                 # the six shared band groups, in TESSERA's order
INDEX_PAIRS = {"NDVI": (FEAT.index("B08"), FEAT.index("B04")), "NDMI": (FEAT.index("B8A"), FEAT.index("B11"))}
PLAYERS = {**GROUPS, "Atmospheric": chain.ATMOSPHERIC}           # the SHAP band-group game: every input in a player
PROPS = list(GROUPS) + list(INDEX_PAIRS) + ["Atmospheric"]
K_CLS = 20


def prop_spec(p: str, months) -> tuple:
    if p in INDEX_PAIRS:
        return ("index", list(months), p)
    return ("cells", chain.cells_of(months, PLAYERS[p]))


def blocks() -> list[tuple[str, str, tuple]]:
    out = [("window", w, ("cells", chain.cells_of(range(a, b)))) for (a, b), w in zip(WINDOWS, WNAMES)]
    out += [("property", p, prop_spec(p, range(12))) for p in PROPS]
    out += [("cell", f"{w} {p}", prop_spec(p, range(a, b))) for (a, b), w in zip(WINDOWS, WNAMES) for p in PROPS]
    return out


def index_swap(X: np.ndarray, months: list[int], ix: str, mean: np.ndarray, check: bool = False) -> np.ndarray:
    """The index of ``months`` set to the mean field's, the sum of its two bands kept (as the TESSERA run)."""
    iN, iR = INDEX_PAIRS[ix]
    X = X.copy()
    m = np.asarray(months)
    v = (mean[m, iN] - mean[m, iR]) / (mean[m, iN] + mean[m, iR])
    S = X[:, m, iN] + X[:, m, iR]
    X[:, m, iN] = S * (1 + v) / 2
    X[:, m, iR] = S * (1 - v) / 2
    if check:
        ok = np.isfinite(S)
        got = (X[:, m, iN] - X[:, m, iR]) / (X[:, m, iN] + X[:, m, iR])
        assert np.allclose(got[ok], np.broadcast_to(v, got.shape)[ok], atol=1e-5), "swapped index differs"
        assert np.allclose((X[:, m, iN] + X[:, m, iR])[ok], S[ok], rtol=1e-6), "pair sum changed"
    return X


def apply_block(X, spec, mean, check=False):
    return chain.apply(X, spec[1], mean) if spec[0] == "cells" else index_swap(X, spec[1], spec[2], mean, check)


def occlusion(ev: chain.Evaluator, mean: np.ndarray, check: bool = False) -> dict:
    B = blocks()
    X = ev.field_input()
    out = {"occl": np.stack([ev.field_scores(apply_block(X, spec, mean, check)) for _, _, spec in B]),
           "occl_kind": np.array([k for k, _, _ in B]), "occl_name": np.array([n for _, n, _ in B])}
    C = [b for b in B if b[0] in ("window", "property")]
    Xc = ev.chip["X"]
    out["occl_chip"] = np.stack([ev.chip_scores(apply_block(Xc, spec, mean)) for _, _, spec in C])
    out["occl_chip_kind"] = np.array([k for k, _, _ in C])
    out["occl_chip_name"] = np.array([n for _, n, _ in C])
    return out


def shap_months(ev, mean, base, empty, n_perm: int, rng) -> np.ndarray:
    """``(N, 12, K + S)``: the months' Shapley values (permutation sampling, antithetic pairs), all 14 inputs a month."""
    perms = []
    for _ in range(n_perm // 2):
        p = rng.permutation(12)
        perms += [p, p[::-1]]
    contrib = np.zeros((len(perms),) + base.shape[:1] + (12, base.shape[1]), np.float32)
    for k, p in enumerate(perms):
        present = np.zeros(12, bool)
        prev = empty
        for j, m in enumerate(p):
            present[m] = True
            if j == 11:
                cur = base
            else:
                cells = np.zeros((12, NF), bool)
                cells[~present] = True
                cur = ev.field_scores(ev.same_for_all(cells, "mean", mean))
            contrib[k, :, m] = cur - prev
            prev = cur
    return contrib.mean(0)


def shap_groups(ev, mean, base, empty) -> np.ndarray:
    """``(N, 7, K + S)``: the exact Shapley values of the six band groups and the atmospheric bands (128 coalitions)."""
    names = list(PLAYERS)
    n = len(names)
    v = {}
    for s in range(2 ** n):
        if s == 2 ** n - 1:
            v[s] = base
        elif s == 0:
            v[s] = empty
        else:
            absent = [f for i, g in enumerate(names) if not s >> i & 1 for f in PLAYERS[g]]
            v[s] = ev.field_scores(ev.same_for_all(chain.cells_of(None, absent), "mean", mean))
    phi = np.zeros(base.shape[:1] + (n, base.shape[1]), np.float32)
    for i in range(n):
        for s in range(2 ** n):
            if s >> i & 1:
                continue
            k = bin(s).count("1")
            phi[:, i] += math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) * (v[s | 1 << i] - v[s])
    return phi


def integrated_gradients(ev: chain.Evaluator, mean: np.ndarray, targets: np.ndarray, steps: int, batch: int) -> dict:
    """IG of ``targets`` ``(N, T)`` from the mean field, at the input channels; index pairs split in raw units."""
    import torch

    m, dev = ev.m, ev.m.device
    x = ev.field_input()
    x0 = np.where(np.isfinite(x), x, m.means).astype(np.float64)      # what the network reads
    xb0 = np.broadcast_to(mean, x.shape).astype(np.float64)
    delta = x0 - xb0
    nt = targets.shape[1]
    G = np.zeros((nt,) + x.shape)
    IDX = np.zeros((nt, len(x), 12, len(INDEX_PAIRS)))
    std = m.stds.astype(np.float64)

    def scores_and_grads(Xp: np.ndarray, want: bool):
        xs = torch.from_numpy(chain.standardise(m, Xp).reshape(len(Xp), -1)).to(dev).requires_grad_(want)
        sc_all = []
        for i0 in range(0, len(ev.fields), batch):
            idx = list(range(i0, min(i0 + batch, len(ev.fields))))
            maps = ev.base.repeat(len(idx), 1, 1, 1).reshape(len(idx), 12 * NF, -1).clone()
            with torch.set_grad_enabled(want):
                for k, i in enumerate(idx):
                    pix = torch.as_tensor(ev.fields[i]["pixels"], device=dev)
                    maps[k][:, pix] = xs[ev.span[i]:ev.span[i + 1]].T
                lp = chain.crop_logp(m, maps.reshape(len(idx), 12 * NF, ev.h, ev.w), "32")
                lp = lp.reshape(len(idx), lp.shape[1], -1)
                sc = torch.stack([chain.field_scores(m, lp[k], ev.fields[i]["interior"]) for k, i in enumerate(idx)])
                sc_all.append(sc.detach())
                if want:
                    obj = sc[torch.arange(len(idx), device=dev), torch.as_tensor(targets[idx, 0], device=dev)].sum()
                    obj.backward()
        sc_all = torch.cat(sc_all).cpu().numpy()
        if not want:
            return sc_all, None
        g = xs.grad.detach().cpu().numpy().astype(np.float64).reshape(len(Xp), 12, NF) / std     # raw units
        return sc_all, g[None]

    f0, _ = scores_and_grads(xb0, False)
    f1, _ = scores_and_grads(x0, False)
    for k in range(steps):
        a = (k + 0.5) / steps
        xk = xb0 + a * delta
        _, gx = scores_and_grads(xk, True)
        G += gx / steps
        for j, (iN, iR) in enumerate(INDEX_PAIRS.values()):
            Nk, Rk = xk[..., iN], xk[..., iR]
            with np.errstate(divide="ignore", invalid="ignore"):
                part = (gx[..., iN] - gx[..., iR]) * (Rk * delta[..., iN] - Nk * delta[..., iR]) / (Nk + Rk)
            IDX[..., j] += np.nan_to_num(part) / steps
    att = delta[None] * G
    n = len(ev.fields)
    per = np.zeros((n, nt, 12, NF), np.float32)
    per_ix = np.zeros((n, nt, 12, len(INDEX_PAIRS)), np.float32)
    for i in range(n):
        a_, b_ = ev.span[i], ev.span[i + 1]
        per[i] = att[:, a_:b_].sum(1)
        per_ix[i] = IDX[:, a_:b_].sum(1)
    take = lambda f: np.take_along_axis(f, targets, 1)                       # noqa: E731
    return {"ig": per, "ig_index": per_ix, "ig_f0": take(f0), "ig_f1": take(f1)}


def explain_chip(model, data, fields, mean, cfg, rng, check: bool = False) -> dict:
    t, t0 = {}, time.time()
    ev = chain.Evaluator(model, data, fields, "32", int(cfg["net_batch"]))
    base = ev.field_scores(None)
    empty = ev.field_scores(ev.same_for_all(np.ones((12, NF), bool), "mean", mean))
    a_idx = np.array([K_CLS + model.species_idx[f["cls"]] for f in fields])
    sp = base[:, K_CLS:].copy()
    sp[np.arange(len(fields)), a_idx - K_CLS] = -np.inf
    res = {"field": np.array([f["field"] for f in fields]), "cls": np.array([f["cls"] for f in fields]),
           "a_idx": a_idx, "b_idx": K_CLS + sp.argmax(1), "base": base, "empty": empty,
           "chip_base": ev.chip_scores(data["X"]),
           "n_pixels": np.array([len(f["pixels"]) for f in fields]),
           "n_interior": np.array([len(f["interior"]) for f in fields])}
    t["setup"] = time.time() - t0
    t0 = time.time()
    res.update(occlusion(ev, mean, check))
    t["occlusion"] = time.time() - t0
    t0 = time.time()
    res["shap_months"] = shap_months(ev, mean, base, empty, int(cfg["shap_permutations"]), rng)
    res["shap_groups"] = shap_groups(ev, mean, base, empty)
    t["shap"] = time.time() - t0
    t0 = time.time()
    res.update(integrated_gradients(ev, mean, a_idx[:, None], int(cfg["ig_steps"]), int(cfg["ig_batch"])))
    t["ig"] = time.time() - t0
    res["seconds"] = np.array([t[k] for k in t])
    res["seconds_names"] = np.array(list(t))
    return res


def checks(res: dict) -> dict:
    n = len(res["field"])
    r, a = np.arange(n), res["a_idx"]
    tot = res["base"][r, a] - res["empty"][r, a]
    span = res["ig_f1"][:, 0] - res["ig_f0"][:, 0]
    return {"shap_months_eff": float(np.abs(res["shap_months"][r, :, a].sum(1) - tot).max()),
            "shap_groups_eff": float(np.abs(res["shap_groups"][r, :, a].sum(1) - tot).max()),
            "ig_completeness_median": float(np.median(np.abs(res["ig"][:, 0].sum((1, 2)) - span)
                                                      / np.maximum(np.abs(span), 1e-6))),
            "ig_f1_vs_base": float(np.abs(res["ig_f1"][:, 0] - res["base"][r, a]).max())}


def run(limit: int | None, pilot: bool) -> None:
    import torch

    cfg = yaml.safe_load((HERE / "experiment.yaml").read_text())
    sample = pd.read_parquet(HERE / "sample" / "fields.parquet")
    order = json.loads((HERE / "sample" / "chips.json").read_text())[: limit or None]
    model = chain.load_model()
    mean = chain.load_mean_field()
    out = chain.results_dir() / ("pilot" if pilot else "explain")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(order)} chips on {model.device}", flush=True)
    for j, chip in enumerate(order):
        f = out / f"{chip}.npz"
        if f.exists():
            continue
        t0 = time.time()
        data = chain.read_chip(chip)
        want = set(sample.loc[sample.chip == chip, "field"])
        fields = [x for x in chain.chip_fields(data["mask"], data["parcels"]) if x["field"] in want]
        meth = dict(cfg["methods"])
        for attempt in range(4):
            rng = np.random.default_rng(int(chip.split("_")[1]) * 100000 + int(chip.split("_")[2]))
            try:
                res = explain_chip(model, data, fields, mean, meth, rng, check=pilot)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                meth["net_batch"] = max(1, int(meth["net_batch"]) // 2)
                meth["ig_batch"] = max(1, int(meth["ig_batch"]) // 2)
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
              f"({(time.time() - t0) / max(len(fields), 1):.0f} s per field) [{secs}] checks {json.dumps(checks(res))}",
              flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    run(1 if args.pilot else args.limit, args.pilot)
