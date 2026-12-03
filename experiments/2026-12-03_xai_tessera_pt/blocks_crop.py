"""Occlusion, SHAP and Integrated Gradients on a crop-only TESSERA model (``XAI_RUN`` = PT or EE), on the blocks of
`experiments/2026-11-26_xai_tessera_blocks`: 10 windows, 6 band groups, NDVI and NDMI (the index swap), 80 cells, and
the windows under drop (TESSERA's missing frame). SHAP: 12 months (16 permutations) and the 6 band groups (exact).
IG from the mean field, 32 steps, the species only, with the index split; the gradient goes to the embedding first,
then through TESSERA chunk by chunk (as the first TESSERA run). The head is per pixel, so only the fields' interior
pixels are encoded (`chain_crop.Evaluator`).

    XAI_RUN=PT poetry run python experiments/2026-12-03_xai_tessera_pt/blocks_crop.py [--pilot]

Writes ``results/<name>/<run>/explain/<chip>.npz``; a chip already written is skipped.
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
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import chain_crop as chain  # noqa: E402
import explain_base as eb  # noqa: E402

MONTHS, FEAT, WINDOWS = chain.MONTHS, chain.FEATURES, chain.WINDOWS
WNAMES = [chain.window_name(w) for w in WINDOWS]
GROUPS = dict(chain.BAND_GROUPS)
INDEX_PAIRS = {"NDVI": (FEAT.index("B08"), FEAT.index("B04")), "NDMI": (FEAT.index("B8A"), FEAT.index("B11"))}
PROPS = list(GROUPS) + list(INDEX_PAIRS)


def blocks() -> list[tuple[str, str, tuple]]:
    out = [("window", w, ("cells", chain.cells_of(range(a, b)), "mean")) for (a, b), w in zip(WINDOWS, WNAMES)]
    out += [("property", g, ("cells", chain.cells_of(None, f), "mean")) for g, f in GROUPS.items()]
    out += [("property", ix, ("index", list(range(12)), ix)) for ix in INDEX_PAIRS]
    for (a, b), w in zip(WINDOWS, WNAMES):
        out += [("cell", f"{w} {g}", ("cells", chain.cells_of(range(a, b), f), "mean")) for g, f in GROUPS.items()]
        out += [("cell", f"{w} {ix}", ("index", list(range(a, b)), ix)) for ix in INDEX_PAIRS]
    out += [("window_drop", w, ("cells", chain.cells_of(range(a, b)), "drop")) for (a, b), w in zip(WINDOWS, WNAMES)]
    return out


def index_swap(X, months, ix, mean, check=False):
    iN, iR = INDEX_PAIRS[ix]
    X = X.copy()
    m = np.asarray(months)
    v = (mean[m, iN] - mean[m, iR]) / (mean[m, iN] + mean[m, iR])
    S = X[:, m, iN] + X[:, m, iR]
    X[:, m, iN] = S * (1 + v) / 2
    X[:, m, iR] = S * (1 - v) / 2
    if check:
        ok = np.isfinite(S) & (S > 0)
        got = (X[:, m, iN] - X[:, m, iR]) / (X[:, m, iN] + X[:, m, iR])
        assert np.allclose(got[ok], np.broadcast_to(v, got.shape)[ok], atol=1e-5), "swapped index differs"
    return X


def apply_block(X, spec, mean, check=False):
    return chain.apply(X, spec[1], spec[2], mean) if spec[0] == "cells" else index_swap(X, spec[1], spec[2], mean, check)


def occlusion(ev, mean, check=False) -> dict:
    B = blocks()
    X = ev.field_input()
    return {"occl": np.stack([ev.field_scores(apply_block(X, spec, mean, check)) for _, _, spec in B]),
            "occl_kind": np.array([k for k, _, _ in B]), "occl_name": np.array([n for _, n, _ in B])}


def integrated_gradients(ev, mean, targets: np.ndarray, steps: int) -> dict:
    import torch

    m, dev = ev.m, ev.m.device
    x = ev.field_input()
    plan, empty = eb.plan_seq(x)
    xb0 = np.broadcast_to(mean, x.shape).astype(np.float64)
    x0 = np.nan_to_num(x, nan=0.0).astype(np.float64)
    delta = x0 - xb0
    G = np.zeros(x.shape)
    IDX = np.zeros((len(x), 12, len(INDEX_PAIRS)))
    tg = torch.as_tensor(targets[:, 0], device=dev)

    def scores_and_grads(Xp, want):
        Xt = torch.from_numpy(Xp.astype(np.float32)).to(dev)
        with torch.no_grad():
            emb = eb.encode_t(m, Xt, plan, empty)
        emb = emb.detach().requires_grad_(want)
        with torch.set_grad_enabled(want):
            lp = chain.head_logp(m, emb)
            sc = torch.stack([chain.rows_scores(m, lp[:, ev.span[i]:ev.span[i + 1]]) for i in range(len(ev.fields))])
            if not want:
                return sc.detach().cpu().numpy(), None
            g_emb = torch.autograd.grad(sc[torch.arange(len(ev.fields), device=dev), tg].sum(), emb)[0]
        gx = np.zeros(Xp.shape)
        for idx_b, b2, b1, src2, src1 in plan:
            for a in range(0, len(idx_b), 4096):
                sel = idx_b[a:a + 4096]
                Xc = torch.from_numpy(Xp[sel].astype(np.float32)).to(dev).requires_grad_(True)
                planc = [(np.arange(len(sel)), b2, b1, None if src2 is None else src2[a:a + 4096],
                          None if src1 is None else src1[a:a + 4096])]
                e = eb.encode_t(m, Xc, planc, empty[sel])
                gx[sel] = torch.autograd.grad(e, Xc, grad_outputs=g_emb[torch.as_tensor(sel, device=dev)])[0].cpu().numpy()
        return sc.detach().cpu().numpy(), gx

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
    att = delta * G
    att[~np.isfinite(x)] = 0.0
    n = len(ev.fields)
    per = np.stack([att[ev.span[i]:ev.span[i + 1]].sum(0) for i in range(n)])[:, None].astype(np.float32)
    per_ix = np.stack([IDX[ev.span[i]:ev.span[i + 1]].sum(0) for i in range(n)])[:, None].astype(np.float32)
    take = lambda f: np.take_along_axis(f, targets, 1)  # noqa: E731
    return {"ig": per, "ig_index": per_ix, "ig_f0": take(f0), "ig_f1": take(f1)}


def explain_chip(model, data, fields, mean, cfg, rng, check=False) -> dict:
    t, t0 = {}, time.time()
    k = len(model.class_names)
    ev = chain.Evaluator(model, data, fields)
    base = ev.field_scores(None)
    empty = ev.field_scores(ev.same_for_all(np.ones((12, 12), bool), "mean", mean))
    a_idx = np.array([k + model.species_idx[f["cls"]] for f in fields])
    sp = base[:, k:].copy()
    sp[np.arange(len(fields)), a_idx - k] = -np.inf
    res = {"field": np.array([f["field"] for f in fields]), "cls": np.array([f["cls"] for f in fields]),
           "a_idx": a_idx, "b_idx": k + sp.argmax(1), "base": base, "empty": empty, "k_classes": np.array(k),
           "n_pixels": np.array([len(f["pixels"]) for f in fields]),
           "n_interior": np.array([len(f["interior"]) for f in fields])}
    t["setup"] = time.time() - t0
    t0 = time.time()
    res.update(occlusion(ev, mean, check))
    t["occlusion"] = time.time() - t0
    t0 = time.time()
    res["shap_months"] = eb.shap_months(ev, mean, base, empty, int(cfg["shap_permutations"]), rng)[0]
    res["shap_groups"] = eb.shap_groups(ev, mean, base, empty)
    t["shap"] = time.time() - t0
    t0 = time.time()
    res.update(integrated_gradients(ev, mean, a_idx[:, None], int(cfg["ig_steps"])))
    t["ig"] = time.time() - t0
    res["seconds"] = np.array([t[x] for x in t])
    res["seconds_names"] = np.array(list(t))
    return res


def checks(res) -> dict:
    n = len(res["field"])
    r, a = np.arange(n), res["a_idx"]
    tot = res["base"][r, a] - res["empty"][r, a]
    span = res["ig_f1"][:, 0] - res["ig_f0"][:, 0]
    return {"shap_months_eff": float(np.abs(res["shap_months"][r, :, a].sum(1) - tot).max()),
            "shap_groups_eff": float(np.abs(res["shap_groups"][r, :, a].sum(1) - tot).max()),
            "ig_completeness_median": float(np.median(np.abs(res["ig"][:, 0].sum((1, 2)) - span) / np.maximum(np.abs(span), 1e-6))),
            "ig_f1_vs_base": float(np.abs(res["ig_f1"][:, 0] - res["base"][r, a]).max())}


def run(limit, pilot) -> None:
    import torch

    cfg = yaml.safe_load((HERE / "experiment.yaml").read_text())["methods"]
    sample = pd.read_parquet(HERE / "sample" / chain.RUN / "fields.parquet")
    order = json.loads((HERE / "sample" / chain.RUN / "chips.json").read_text())[: limit or None]
    model = chain.load_model()
    mean = chain.load_mean_field()
    out = chain.results_dir() / ("pilot" if pilot else "explain")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{chain.RUN}: {len(order)} chips on {model.device}", flush=True)
    for j, chip in enumerate(order):
        f = out / f"{chip}.npz"
        if f.exists():
            continue
        t0 = time.time()
        data = chain.read_chip(chip)
        want = set(sample.loc[sample.chip == chip, "field"])
        fields = [x for x in chain.chip_fields(data["mask"], data["parcels"]) if x["field"] in want]
        rng = np.random.default_rng(int(chip.split("_")[1]) * 100000 + int(chip.split("_")[2]))
        for attempt in range(4):
            try:
                res = explain_chip(model, data, fields, mean, cfg, rng, check=pilot)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                chain.ENCODE_BATCH = max(1024, chain.ENCODE_BATCH // 2)
                print(f"{chip}: out of GPU memory, retry {attempt + 1} with encode batch {chain.ENCODE_BATCH}", flush=True)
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
              f"({(time.time() - t0) / max(len(fields), 1):.0f} s per field) [{secs}] checks {json.dumps(checks(res))}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    run(1 if args.pilot else args.limit, args.pilot)
