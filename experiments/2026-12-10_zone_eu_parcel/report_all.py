"""Every model of the zone/EU experiment in one comparison (REPORT.md, 2 January 2027).

    poetry run python experiments/2026-12-10_zone_eu_parcel/report_all.py --score     # predictions -> scores (about 4 min)
    poetry run python experiments/2026-12-10_zone_eu_parcel/report_all.py             # scores -> figures and tables

Eight models on the same pools, budgets, draws and test parcels: TESSERA, AlphaEarth and the raw bands under the parcel
MLP; TerraMind, THOR, Prithvi, AgriFM and the U-Net under the decoder and parcel classifier, 32 parcels per update
(``p32.yaml`` and ``experiments/2026-12-30_agrifm_zones``). The scores are ``report.py``'s: parcel Macro-F1 over the
species each test zone supports. Nothing of the first grid's patch and U-Net fits is used, except in the appendix table
that compares the two schedules.

Writes ``figures_all/``: ``scores.csv`` (own and EU models), ``transfer.csv`` (zone models on other zones; TESSERA,
AlphaEarth and the raw bands only), ``sizes.csv`` (k = 250 by field size), four figures and ``tables.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import report as rp  # noqa: E402
from report_transfer import GROUP  # noqa: E402

CHIPS = "EU_2021_zones9"
R, X = REPO / "results", "2026-12-10_zone_eu_parcel"
TESS, RAW, AEF, UNET = "tessera_v2_medium", "mlp_raw_s2s1", "mlp_alphaearth_v1", "unet_r18_scratch_s2s1"
PRI, AGR, TM, THOR = "prithvi_eo_v2_600_tl", "agrifm_s2", "terramind_v1_large_s2s1", "thor_v1_large_s2s1"
ROOT = {TESS: X, RAW: X + "_raw", AEF: X + "_aef", UNET: X + "_p32", PRI: X + "_p32", AGR: "2026-12-30_agrifm_zones",
        TM: X + "_p32", THOR: X + "_p32"}
CROSS = {TESS: X + "_cross", RAW: X + "_raw_cross", AEF: X + "_aef_cross"}
ARMS, PATCH = list(ROOT), [PRI, AGR, TM, THOR]
LAB = {TESS: "TESSERA v2", RAW: "Raw bands", AEF: "AlphaEarth", UNET: "U-Net from scratch", PRI: "Prithvi",
       AGR: "AgriFM", TM: "TerraMind", THOR: "THOR"}
COL = {TESS: "#e34948", RAW: "#2a78d6", AEF: "#eda100", UNET: "#4a3aa7"} | {a: "#008300" for a in PATCH}
MARK = {TESS: "o", RAW: "s", AEF: "^", UNET: "D", PRI: "v", AGR: "P", TM: "X", THOR: "<"}
KS = [10, 50, 250]
SIZES = [(0, 100, "< 1 ha"), (100, 300, "1 to 3 ha"), (300, 1000, "3 to 10 ha"), (1000, 10**9, "> 10 ha")]
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


# ---------------------------------------------------------------------------------------------- scores

def _one(job: tuple) -> tuple[list[dict], list[dict]]:
    kind, f, sup, names = job
    f = Path(f)
    r = json.loads((f.parent / "results.json").read_text())
    z = np.load(f)
    zn, ref_all, ids, px = z["zone"], z["ref"].astype(int), z["parcel_id"], z["npix"]
    base = {"arm": r["arm"], "source": r["pool"], "k": int(r["k"]), "draw": int(r["draw"])}
    rows, sizes = [], []
    for rule, key in (rp.RULES if kind == "fit" else {"last": "prob_last"}).items():
        if key not in z.files:
            continue
        pred_all = z[key].astype(np.float32).argmax(1)
        for zone in np.unique(zn):
            s = zn == zone
            ref, pred = ref_all[s], pred_all[s]
            f1 = rp.f1_per_class(ref, pred, len(names))
            o = np.argsort(ids[s])
            rows.append(base | {"grid": kind, "target": int(zone), "rule": rule,
                                "macro_f1": f1[sup[int(zone)]].mean(), "accuracy": (ref == pred).mean(),
                                "n_test": int(s.sum()),
                                "parcels": hashlib.sha256(ids[s][o].tobytes() + ref[o].tobytes()).hexdigest()[:10]}
                        | {f"f1_{n}": f1[c] for c, n in enumerate(names)})
            if kind == "fit" and rule == "last" and base["source"] != "EU" and base["k"] == 250:
                for lo, hi, lab in SIZES:
                    b = (px[s] >= lo) & (px[s] < hi)
                    keep = np.where(np.bincount(ref[b], minlength=len(names)) >= rp.MIN_PARCELS)[0]
                    if len(keep) >= 5:
                        sizes.append(base | {"target": int(zone), "size": lab, "n": int(b.sum()), "species": len(keep),
                                             "macro_f1": rp.f1_per_class(ref[b], pred[b], len(names))[keep].mean()})
    return rows, sizes


def score(out: Path, workers: int) -> None:
    from gfm4agri.pipeline.config import resolve_split

    chips = REPO / "data" / "eurocrops_chips" / CHIPS
    names = [c["name"] for c in json.loads((chips / "manifest.json").read_text())["classes"]]
    sup = rp.supported(chips, resolve_split(chips, None), names)
    jobs = [("fit", f) for a in ARMS for f in sorted((R / ROOT[a] / CHIPS / a).glob("*/k*_draw*/predictions.npz"))]
    jobs += [("cross", f) for a in CROSS for f in sorted((R / CROSS[a] / CHIPS / a).glob("*/k*_draw*/predictions.npz"))]
    jobs += [("first grid", f) for a in [TM, THOR, PRI, UNET]
             for f in sorted((R / X / CHIPS / a).glob("*/k*_draw*/predictions.npz"))]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_one, [(k, str(f), sup, names) for k, f in jobs], chunksize=4))
    d = pd.DataFrame([r for a, _ in res for r in a])
    # the same parcels, with the same labels, in every test of a zone
    assert d.groupby("target").parcels.nunique().max() == 1, "test parcels differ between fits"
    d = d.drop(columns="parcels")
    for c in d.columns:
        if d[c].dtype == float:
            d[c] = d[c].round(5)
    fits = d[d.grid == "fit"]
    assert (fits[fits["rule"] == "last"].groupby("arm").size() == 162).all() and fits.arm.nunique() == len(ARMS)
    d[d.grid != "cross"].to_csv(out / "scores.csv", index=False)
    d[(d.grid == "cross") & (d.source != d.target.astype(str))].to_csv(out / "transfer.csv", index=False)
    pd.DataFrame([r for _, b in res for r in b]).round(5).to_csv(out / "sizes.csv", index=False)


def load(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    a, b, c = (pd.read_csv(out / f, dtype={"source": str}) for f in ("scores.csv", "transfer.csv", "sizes.csv"))
    a["model"] = np.where(a.source == "EU", "EU", "own")
    b["model"] = ["within" if GROUP[s] == GROUP[str(t)] else "between" for s, t in zip(b.source, b.target)]
    return a, b, c


# ---------------------------------------------------------------------------------------------- figures

def _clean(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def _spread(y: list[float], gap: float) -> np.ndarray:
    """Label heights at least ``gap`` apart, in the order of ``y``."""
    o = np.argsort(y)
    v = np.array(y, float)[o]
    for _ in range(200):
        for i in range(len(v) - 1):
            d = gap - (v[i + 1] - v[i])
            if d > 1e-6:
                v[i] -= d / 2
                v[i + 1] += d / 2
    w = np.empty_like(v)
    w[o] = v
    return w


def fig_labels(s: pd.DataFrame, plt, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True)
    for ax, (m, title) in zip(axes, (("own", "Labels from the zone itself"), ("EU", "As many labels from all of Europe"))):
        end = []
        for a in ARMS:
            g = s[(s.arm == a) & (s.model == m)].groupby(["k", "draw"]).macro_f1.mean().groupby("k")
            v = g.mean()
            ax.fill_between(v.index, g.min(), g.max(), color=COL[a], alpha=0.13, lw=0)
            ax.plot(v.index, v, color=COL[a], marker=MARK[a], ms=8, lw=2, mec="white", mew=1)
            end.append(v[250])
        for a, y, t in zip(ARMS, end, _spread(end, 0.019)):
            ax.annotate(f"{LAB[a]}  {y:.2f}", (250, y), (285, t), va="center", fontsize=9, color=INK,
                        arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.6, shrinkA=0, shrinkB=5))
        ax.set_xscale("log")
        ax.set_xticks(KS, KS)
        ax.minorticks_off()
        ax.set_xlim(8.5, 1500)
        ax.set_ylim(0.08, 0.55)
        ax.set_title(title, fontsize=11, loc="left", color=INK)
        ax.set_xlabel("k, labelled parcels per crop")
        _clean(ax)
    axes[0].set_ylabel("parcel Macro-F1, mean over the 9 zones")
    fig.tight_layout()
    fig.savefig(out / "fig1_labels.png", dpi=140)
    plt.close(fig)


def _levels(axes, d: pd.DataFrame, arms: list[str], kinds: list[tuple], note) -> None:
    """One row per model, one marker per kind of label origin, the line between them the cost."""
    for ax, k in zip(axes, KS):
        for i, a in enumerate(arms):
            v = [d[(d.arm == a) & (d.k == k) & (d.model == m)].macro_f1.mean() for m, *_ in kinds]
            ax.plot([min(v), max(v)], [i, i], color=COL[a], lw=2, alpha=0.55, zorder=1)
            for x, (_, _, mk, full) in zip(v, kinds):
                ax.plot(x, i, mk, ms=9, color=COL[a], mfc=COL[a] if full else "white", mew=2, zorder=2)
            ax.text(max(v) + 0.018, i, note(a, k, v), va="center", fontsize=9, color=INK)
        ax.set_title(f"k = {k} per crop", fontsize=11, loc="left", color=INK)
        ax.set_yticks(range(len(arms)), [LAB[a] for a in arms])
        ax.set_ylim(len(arms) - 0.5, -0.5)
        ax.set_xlabel("parcel Macro-F1")
        _clean(ax, "x")


def _legend(fig, kinds) -> None:
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], marker=mk, ls="", ms=9, color=MUTED, mfc=MUTED if full else "white", mew=2,
                               label=lab) for _, lab, mk, full in kinds],
               loc="lower center", ncol=len(kinds), frameon=False, fontsize=9.5)


def fig_origin(s: pd.DataFrame, plt, out: Path) -> None:
    kinds = [("own", "labels from the zone itself", "o", True), ("EU", "as many from all of Europe", "o", False)]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True, sharex=True)
    _levels(axes, s, ARMS, kinds, lambda a, k, v: f"{v[1] - v[0]:+.3f}")
    axes[0].set_xlim(0.08, 0.62)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _legend(fig, kinds)
    fig.savefig(out / "fig2_origin.png", dpi=140)
    plt.close(fig)


def fig_sizes(z: pd.DataFrame, plt, out: Path) -> None:
    t = size_table(z)
    d = t.sub(t.loc[RAW], axis=1)
    fig, ax = plt.subplots(figsize=(8.6, 5))
    x = np.arange(len(SIZES))
    arms = [a for a in ARMS if a != RAW]
    ax.axhline(0, color=COL[RAW], lw=2)
    ax.text(-0.08, 0.006, "Raw bands", fontsize=9, color=INK)
    for a in arms:
        ax.plot(x, d.loc[a], color=COL[a], marker=MARK[a], ms=8, lw=2, mec="white", mew=1)
    for a, y, h in zip(arms, d.loc[arms].iloc[:, -1], _spread(list(d.loc[arms].iloc[:, -1]), 0.0125)):
        ax.annotate(f"{LAB[a]}  {y:+.2f}", (3, y), (3.16, h), va="center", fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.6, shrinkA=0, shrinkB=5))
    ax.set_xticks(x, [b[2] for b in SIZES])
    ax.set_xlim(-0.15, 4.1)
    ax.set_xlabel("field size")
    ax.set_ylabel("parcel Macro-F1 minus the raw bands'")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(out / "fig3_field_size.png", dpi=140)
    plt.close(fig)


def fig_climate(s: pd.DataFrame, t: pd.DataFrame, plt, out: Path) -> None:
    kinds = [("own", "the zone itself", "o", True), ("within", "another zone, same climate group", "D", False),
             ("between", "a zone of another climate group", "s", False)]
    d = pd.concat([s, t])
    loss = losses(s, t)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 2.9), sharey=True, sharex=True)
    _levels(axes, d, [TESS, RAW, AEF], kinds, lambda a, k, v: f"-{100 * loss.loc[(a, k), 'between']:.0f} %")
    axes[0].set_xlim(0.14, 0.62)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    _legend(fig, kinds)
    fig.savefig(out / "fig4_climate.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- tables

def size_table(z: pd.DataFrame) -> pd.DataFrame:
    """Own models at k = 250 by field size, over the zones that hold at least 5 species in every size class."""
    n = z.groupby("target")["size"].nunique()
    z = z[z.target.isin(n[n == len(SIZES)].index)]
    return z.groupby(["arm", "size"]).macro_f1.mean().unstack()[[b[2] for b in SIZES]].reindex(ARMS)


def losses(s: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Mean over zone pairs of 1 - score / the target zone's own model's score, each on the mean of the 3 draws."""
    own = s[s.model == "own"].groupby(["arm", "k", "target"]).macro_f1.mean()
    d = pd.concat([s[s.model == "EU"], t]).groupby(["arm", "k", "model", "source", "target"]).macro_f1.mean().reset_index()
    d["loss"] = 1 - d.macro_f1 / [own[(a, k, z)] for a, k, z in zip(d.arm, d.k, d.target)]
    return d.groupby(["arm", "k", "model"]).loss.mean().unstack()


def _md(rows: list[dict]) -> list[str]:
    h = list(rows[0])
    return ["| " + " | ".join(map(str, h)) + " |", "|" + "---|" * len(h)] + [
        "| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()) + " |" for r in rows] + [""]


def tables(s: pd.DataFrame, t: pd.DataFrame, z: pd.DataFrame, val: pd.DataFrame, first: pd.DataFrame, out: Path) -> None:
    mean = lambda d: d.groupby(["arm", "model", "k"]).macro_f1.mean()  # noqa: E731
    m, mv, mf = mean(s), mean(val), mean(first)
    oa = s.groupby(["arm", "model", "k"]).accuracy.mean()
    names = [c for c in s.columns if c.startswith("f1_")]
    L = ["# Tables of REPORT.md, all models", "",
         "Parcel Macro-F1 over each zone's supported species, last state, mean over 9 zones and 3 draws unless said.", ""]
    L += ["## Scores", ""] + _md([{"model": LAB[a]} | {f"{w}, k = {k}": m[a, w, k] for w in ("own", "EU") for k in KS}
                                   for a in ARMS])
    L += ["## Overall accuracy", ""] + _md([{"model": LAB[a]} | {f"{w}, k = {k}": oa[a, w, k] for w in ("own", "EU")
                                                                   for k in KS} for a in ARMS])
    p = s.pivot_table(index=["model", "k", "draw", "target"], columns="arm", values="macro_f1")
    for ref in (RAW, UNET):
        c = p.gt(p[ref], axis=0).groupby(["model", "k"]).sum()
        L += [f"## Comparisons won against {LAB[ref]}, of 27 (9 zones x 3 draws)", ""]
        L += _md([{"model": LAB[a]} | {f"{w}, k = {k}": int(c.loc[(w, k), a]) for w in ("own", "EU") for k in KS}
                  for a in ARMS if a != ref])
    L += ["## Labels per crop at which the raw bands reach the model's score (own labels, mean curve, log-linear in k)", ""]
    c = np.array([m[RAW, "own", k] for k in KS])
    show = lambda v: "> 250" if np.isinf(v) else f"< {-v:.0f}" if v < 0 else f"{v:.0f}"  # noqa: E731
    L += _md([{"model": LAB[a]} | {f"k = {k}": show(rp.kstar(np.array(KS), c, m[a, "own", k])) for k in KS}
              for a in ARMS if a != RAW])
    g = s.pivot_table(index=["arm", "k", "draw", "target"], columns="model", values="macro_f1")
    g = g.own - g.EU
    gd = g.groupby(["arm", "k", "draw"]).mean()
    lo = losses(s, t)
    L += ["## Own minus EU: mean (lowest to highest draw); relative loss; own ahead, of 27", ""]
    L += _md([{"model": LAB[a]} | {f"k = {k}": f"{gd[a, k].mean():.3f} ({gd[a, k].min():.3f} to {gd[a, k].max():.3f}); "
                                               f"{lo.loc[(a, k), 'EU']:.2f}; {(g[a, k] > 0).sum()}" for k in KS}
              for a in ARMS])
    L += ["## Own models in each zone", ""]
    q = s[s.model == "own"].groupby(["k", "target", "arm"]).macro_f1.mean()
    L += _md([{"k": k, "zone": zz} | {LAB[a]: q[k, zz, a] for a in ARMS} for k in KS for zz in sorted(s.target.unique())])
    L += ["## Other climates: score (relative loss)", ""]
    mt = mean(t)
    L += _md([{"model": LAB[a], "k": k, "own": m[a, "own", k]} |
              {n: f"{mt[a, n, k]:.3f} ({lo.loc[(a, k), n]:.2f})" for n in ("within", "between")}
              for a in CROSS for k in KS])
    t4 = t[(t.source != "24") & (t.target != 24)]
    l4 = losses(s[s.target != 24], t4)
    L += ["## The same without zone 24: relative loss", ""]
    L += _md([{"model": LAB[a], "k": k} | {n: float(l4.loc[(a, k), n]) for n in ("within", "between")}
              for a in CROSS for k in KS])
    st = size_table(z)
    L += ["## Own models at k = 250 by field size", ""]
    L += _md([{"model": LAB[a]} | {c: float(st.loc[a, c]) for c in st.columns} for a in ARMS])
    n = z[z.arm == RAW].groupby(["size", "target"]).n.first().unstack()
    full = n.columns[n.notna().all()]
    L += [f"Zones {', '.join(map(str, full))} (at least 5 species with 30 parcels in every class); test parcels: "
          + ", ".join(f"{b[2]} {int(n.loc[b[2], full].sum()):,}" for b in SIZES) + ".", ""]
    sp = s[s.k == 250].copy()
    sp.loc[sp.target == 11, "f1_rapeseed"] = np.nan
    for w in ("own", "EU"):
        v = sp[sp.model == w].groupby("arm")[names].mean()
        L += [f"## F1 per crop at k = 250, {w} labels", ""]
        L += _md([{"model": LAB[a]} | {n[3:]: float(v.loc[a, n]) for n in names} for a in ARMS])
    L += ["## The state of lowest validation loss (the check)", ""]
    L += _md([{"model": LAB[a]} | {f"{w}, k = {k}": mv[a, w, k] for w in ("own", "EU") for k in KS} for a in ARMS])
    L += ["## First grid (4 chips per update) against the rerun (32 parcels per update)", ""]
    L += _md([{"model": LAB[a]} | {f"{w}, k = {k}": f"{mf[a, w, k]:.3f} / {m[a, w, k]:.3f}" for w in ("own", "EU")
                                   for k in KS} for a in (UNET, PRI, TM, THOR)])
    L += ["## Final training loss (mean / highest), median update of the validation-chosen state, hours per fit", ""]
    L += _md(fits())
    (out / "tables.md").write_text("\n".join(L) + "\n")


def fits() -> list[dict]:
    rows = []
    for a in ARMS:
        r = [json.loads(f.read_text()) for f in (R / ROOT[a] / CHIPS / a).glob("*/k*_draw*/results.json")]
        row = {"model": LAB[a], "trained weights": f"{r[0].get('trainable_params', 0):,}"}
        for k in KS:
            q = [x for x in r if x["k"] == k]
            tl = [[h["train_loss"] for h in x["history"] if "train_loss" in h][-1] for x in q]
            row[f"k = {k}"] = (f"{np.mean(tl):.3f} / {np.max(tl):.3f}; {np.median([x['val_chosen_step'] for x in q]):.0f}; "
                               f"{np.mean([x['fit_seconds'] for x in q]) / 3600:.2f} h")
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = HERE / "figures_all"
    out.mkdir(exist_ok=True)
    if args.score:
        return score(out, args.workers)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a, t, z = load(out)
    last = a["rule"] == "last"
    s, val, first = a[(a.grid == "fit") & last], a[(a.grid == "fit") & ~last], a[(a.grid == "first grid") & last]
    fig_labels(s, plt, out)
    fig_origin(s, plt, out)
    fig_sizes(z, plt, out)
    fig_climate(s, t, plt, out)
    tables(s, t, z, val, first, out)


if __name__ == "__main__":
    main()
