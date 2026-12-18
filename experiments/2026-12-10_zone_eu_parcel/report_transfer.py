"""Figures and tables of REPORT.md (18 December 2026): cross-zone transfer and the zone models against the EU model.

    poetry run python experiments/2026-12-10_zone_eu_parcel/crosszone.py --chips data/eurocrops_chips/EU_2021_zones9 \
        --arm tessera_v2_medium                                       # zone models on every zone, no refit
    poetry run python experiments/2026-12-10_zone_eu_parcel/crosszone.py --chips data/eurocrops_chips/EU_2021_zones9 \
        --arm unet_r18_scratch_s2s1 --k 10
    poetry run python experiments/2026-12-10_zone_eu_parcel/report_transfer.py --chips EU_2021_zones9

Reads the grid's predictions (the EU model on every zone, each zone model on its own zone) and the cross-zone pass
(each zone model on the other 8 zones), and scores every (model, test set) pair:

* **score:** parcel Macro-F1 over the test zone's supported species (decision 11), as ``report.py`` scores the grid;
  parcel overall accuracy beside it. A zone model's home score is the grid's (the cross pass reproduces it on at
  least 99.97 % of the parcels, ``check`` table);
* **the EU test set:** the 9 zones' test parcels pooled, Macro-F1 over the 9 species; zone 21 holds half its parcels;
* **loss** (decision 15 of the transfer plan): 1 - score on zone Z / Z's own model's score at the same k, on the means
  over the 3 draws, with the absolute drop beside it; negative when the foreign model does better;
* **climate groups** of GAEZ v5: subtropical 11 to 15, temperate 17 to 21, cold 24.

Writes ``figures_transfer/``: ``fig1_matrix.png``, ``fig2_within_between.png``, ``fig3_tessera_unet.png``,
``fig4_eu_vs_zone.png``, ``fig5_eu_testset.png``, ``fig6_species.png``, ``figA_unet_matrix.png``, ``scores.csv``
and ``tables.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import draw as dr  # noqa: E402
import report as rp  # noqa: E402

EXPERIMENT = "2026-12-10_zone_eu_parcel"
ARMS = {"tessera_v2_medium": ("TESSERA v2", "#d62728"), "unet_r18_scratch_s2s1": ("U-Net (scratch)", "#7f7f7f")}
TESS, UNET = "tessera_v2_medium", "unet_r18_scratch_s2s1"
ZONES = [str(z) for z in dr.ZONES]
SOURCES = ZONES + ["EU"]
GROUP = {"11": "subtropical", "12": "subtropical", "13": "subtropical", "14": "subtropical", "15": "subtropical",
         "17": "temperate", "20": "temperate", "21": "temperate", "24": "cold"}
GROUPS = ["subtropical", "temperate", "cold"]
ZONE_LABEL = {"11": "11 PT ES", "12": "12 IT FR", "13": "13 ES", "14": "14 ES IT", "15": "15 FR IT", "17": "17 BG",
              "20": "20 CZ DE SK", "21": "21 (16 countries)", "24": "24 FI SE"}
KIND_COL = {"within group": "#1b9e77", "between groups": "#d95f02", "EU model": "#7570b3"}
GROUP_COL = {"subtropical": "#e6ab02", "temperate": "#66a61e", "cold": "#1f78b4"}
ALL = "all"


# --------------------------------------------------------------------------------------------- scores

def _score(z: np.lib.npyio.NpzFile, sel: np.ndarray, keep: list[int], n: int) -> dict:
    ref = z["ref"][sel].astype(int)
    pred = z["prob_last"][sel].astype(np.float32).argmax(1)
    f1 = rp.f1_per_class(ref, pred, n)
    return {"macro_f1": float(f1[keep].mean()), "accuracy": float((ref == pred).mean()), "n_test": int(sel.sum()),
            "f1": f1}


def score_all(root: Path, cross: Path, sup: dict, names: list[str]) -> pd.DataFrame:
    """One row per (arm, source model, k, draw, test set); test set is a zone or ``all`` (the EU test set)."""
    n = len(names)
    rows = []

    def add(arm, source, k, d, target, s):
        rows.append({"arm": arm, "source": source, "k": k, "draw": d, "target": target,
                     **{x: s[x] for x in ("macro_f1", "accuracy", "n_test")},
                     **{f"f1_{names[c]}": float(s["f1"][c]) for c in range(n)}})

    for arm in ARMS:
        for f in sorted((root / arm).glob("*/k*_draw*/predictions.npz")):
            r = json.loads((f.parent / "results.json").read_text())
            source, k, d = r["pool"], int(r["k"]), int(r["draw"])
            z = np.load(f)
            for zone in np.unique(z["zone"]):
                add(arm, source, k, d, str(int(zone)), _score(z, z["zone"] == zone, sup[int(zone)], n))
            if source == "EU":
                add(arm, source, k, d, ALL, _score(z, np.ones(len(z["zone"]), bool), list(range(n)), n))
        for f in sorted((cross / arm).glob("*/k*_draw*/predictions.npz")):
            r = json.loads((f.parent / "results.json").read_text())
            source, k, d = r["pool"], int(r["k"]), int(r["draw"])
            z = np.load(f)
            for zone in np.unique(z["zone"]):
                if str(int(zone)) != source:                # the home score is the grid's
                    add(arm, source, k, d, str(int(zone)), _score(z, z["zone"] == zone, sup[int(zone)], n))
            add(arm, source, k, d, ALL, _score(z, np.ones(len(z["zone"]), bool), list(range(n)), n))
    return pd.DataFrame(rows)


def means(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over draws per (arm, source, k, target), with the target's own model's score, the loss and the drop."""
    num = [c for c in df.columns if c in ("macro_f1", "accuracy") or c.startswith("f1_")]
    m = df.groupby(["arm", "source", "k", "target"])[num].mean().reset_index()
    m["n_draws"] = df.groupby(["arm", "source", "k", "target"]).size().values
    home = m[m.source == m.target].set_index(["arm", "k", "target"])
    for c in num:
        m[f"home_{c}"] = [home[c].get((a, k, t), np.nan) for a, k, t in zip(m.arm, m.k, m.target)]
    m["loss"] = 1 - m.macro_f1 / m.home_macro_f1
    m["drop"] = m.home_macro_f1 - m.macro_f1
    m["kind"] = [("home" if s == t else "EU model" if s == "EU" else
                  "within group" if GROUP[s] == GROUP[t] else "between groups") if t != ALL else ALL
                 for s, t in zip(m.source, m.target)]
    return m


def cross_complete(df: pd.DataFrame, arm: str, k: int) -> bool:
    d = df[(df.arm == arm) & (df.k == k) & (df.source != "EU") & (df.target != ALL)]
    return len(d[d.source != d.target]) == 72 * 3


# --------------------------------------------------------------------------------------------- figures

def _matrix_panel(ax, m: pd.DataFrame, arm: str, k: int, norm, cmap, value: str = "macro_f1"):
    d = m[(m.arm == arm) & (m.k == k) & (m.target != ALL)]
    loss = d.pivot(index="source", columns="target", values="loss").reindex(index=SOURCES, columns=ZONES)
    val = d.pivot(index="source", columns="target", values=value).reindex(index=SOURCES, columns=ZONES)
    im = ax.imshow(loss.values, cmap=cmap, norm=norm, aspect="auto")
    for i, s in enumerate(SOURCES):
        for j, t in enumerate(ZONES):
            v = val.loc[s, t]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    fontweight="bold" if s == t else "normal",
                    color="white" if (loss.loc[s, t] > 0.42 or loss.loc[s, t] < -0.17) else "black")
            if s == t:
                ax.add_patch(__import__("matplotlib").patches.Rectangle((j - .5, i - .5), 1, 1, fill=False, lw=1.4,
                                                                         ec="black"))
    for b in (4.5, 7.5):
        ax.axvline(b, color="black", lw=0.8)
        ax.axhline(b, color="black", lw=0.8, xmax=1)
    ax.axhline(8.5, color="black", lw=2.2)
    for x, g in ((2, "subtropical"), (6, "temperate"), (8, "cold")):
        ax.text(x, -0.62, g, ha="center", va="bottom", fontsize=8, style="italic")
    ax.set_xticks(range(9), ZONES)
    ax.set_yticks(range(10), [f"zone {s}" if s != "EU" else "EU model" for s in SOURCES])
    ax.set_xlabel("tested on zone")
    ax.tick_params(length=0)
    return im


def fig_matrix(m: pd.DataFrame, arm: str, ks: list[int], out: Path, fname: str, title: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    norm = TwoSlopeNorm(vmin=-0.3, vcenter=0.0, vmax=0.6)
    fig, axes = plt.subplots(1, len(ks), figsize=(5.6 * len(ks) + 1.2, 5.6), squeeze=False)
    for ax, k in zip(axes[0], ks):
        im = _matrix_panel(ax, m, arm, k, norm, "RdBu_r")
        ax.set_title(f"k = {k} parcels per species", pad=16)
        if ax is not axes[0][0]:
            ax.set_yticklabels([])
    axes[0][0].set_ylabel("trained on")
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cb.set_label("loss = 1 - score / target zone's own model\n(red: worse than the own model, blue: better)")
    fig.suptitle(title, fontsize=11, x=0.45, y=1.03)
    fig.savefig(out / fname, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_within_between(m: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    d = m[(m.arm == TESS) & m.kind.isin(KIND_COL)]
    ks = sorted(d.k.unique())
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, k in enumerate(ks):
        for j, (kind, col) in enumerate(KIND_COL.items()):
            v = d[(d.k == k) & (d.kind == kind)].loss.values
            x = i + (j - 1) * 0.27
            ax.scatter(x + rng.uniform(-0.07, 0.07, len(v)), v, s=14, color=col, alpha=0.55, lw=0,
                       label=f"{kind} ({len(v)} pairs)" if i == 0 else None)
            ax.plot([x - 0.1, x + 0.1], [v.mean()] * 2, color="black", lw=2.2)
            ax.text(x, v.mean() + 0.025, f"{v.mean():.2f}", ha="center", fontsize=8)
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set_xticks(range(len(ks)), [f"k = {k}" for k in ks])
    ax.set_ylabel("loss = 1 - score / target zone's own model")
    ax.set_title("TESSERA v2: what a model loses outside its zone (black bar: mean)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig2_within_between.png", dpi=130)
    plt.close(fig)


def fig_tessera_unet(m: pd.DataFrame, out: Path, k: int = 10) -> None:
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.15, 1]})
    for arm, (lab, col) in ARMS.items():
        d = m[(m.arm == arm) & (m.k == k) & m.kind.isin(["within group", "between groups"])]
        for kind, mk in (("within group", "o"), ("between groups", "^")):
            s = d[d.kind == kind]
            a1.scatter(s.home_macro_f1, s.macro_f1, marker=mk, s=22, color=col, alpha=0.65,
                       facecolor=col if kind == "within group" else "none", label=f"{lab}, {kind}")
        b = np.polyfit(d.home_macro_f1, d.macro_f1, 1)
        xs = np.linspace(d.home_macro_f1.min(), d.home_macro_f1.max(), 10)
        a1.plot(xs, np.polyval(b, xs), color=col, lw=1.6)
    lim = [0.0, 0.62]
    a1.plot(lim, lim, color="black", ls="--", lw=0.8)
    a1.text(0.45, 0.47, "1:1, nothing lost", rotation=38, fontsize=8)
    a1.set_xlim(lim)
    a1.set_ylim(lim)
    a1.set_xlabel("target zone's own model (parcel Macro-F1)")
    a1.set_ylabel("foreign zone model on the target zone")
    a1.set_title(f"(a) score abroad against home score, k = {k}; one point per zone pair", fontsize=9.5)
    a1.legend(fontsize=7.5, frameon=False, loc="upper left")
    kinds = ["within group", "between groups", "EU model"]
    w = 0.38
    for i, (arm, (lab, col)) in enumerate(ARMS.items()):
        v = [m[(m.arm == arm) & (m.k == k) & (m.kind == kd)].loss.mean() for kd in kinds]
        xs = np.arange(len(kinds)) + (i - 0.5) * w
        a2.bar(xs, v, w, color=col, label=lab)
        for x, y in zip(xs, v):
            a2.text(x, y + 0.008, f"{y:.2f}", ha="center", fontsize=8)
    a2.set_xticks(range(len(kinds)), kinds)
    a2.set_ylabel("mean loss = 1 - score / target zone's own model")
    a2.set_title(f"(b) mean loss, k = {k}", fontsize=9.5)
    a2.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig3_tessera_unet.png", dpi=130)
    plt.close(fig)


def fig_eu_vs_zone(m: pd.DataFrame, share: pd.DataFrame, out: Path, raw: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    ks = sorted(m[m.arm == TESS].k.unique())
    sh = share[share.k == 250].set_index(share[share.k == 250].zone.astype(str)).share
    order = sorted(ZONES, key=lambda z: sh[z])
    fig, axes = plt.subplots(1, len(ks), figsize=(4.4 * len(ks) + 1.5, 5.0), sharey=True)
    r = raw[(raw.arm == TESS) & (raw.target != ALL)]
    for ax, k in zip(axes, ks):
        for i, z in enumerate(order):
            zm = r[(r.k == k) & (r.source == z) & (r.target == z)].macro_f1
            em = r[(r.k == k) & (r.source == "EU") & (r.target == z)].macro_f1
            col = "#b2182b" if em.mean() < zm.mean() else "#2166ac"
            ax.plot([zm.mean(), em.mean()], [i, i], color=col, lw=2.4, alpha=0.7)
            ax.errorbar(zm.mean(), i, xerr=[[zm.mean() - zm.min()], [zm.max() - zm.mean()]], fmt="o", color="black",
                        ms=6, capsize=2, lw=0.8, label="zone's own model" if i == 0 else None)
            ax.errorbar(em.mean(), i, xerr=[[em.mean() - em.min()], [em.max() - em.mean()]], fmt="D",
                        color=KIND_COL["EU model"], ms=6, capsize=2, lw=0.8, label="EU model" if i == 0 else None)
        ax.set_title(f"k = {k} parcels per species", fontsize=10)
        ax.set_xlabel("parcel Macro-F1 on the zone (bars: range over 3 draws)")
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(range(len(order)), [f"zone {ZONE_LABEL[z]}  ({100 * sh[z]:.0f} %)" for z in order])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.01))
    fig.suptitle("TESSERA v2: each zone's own model against the EU model on that zone; red line: EU model lower. "
                 "In brackets: the zone's share of the EU model's labels", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "fig4_eu_vs_zone.png", dpi=130)
    plt.close(fig)


def fig_eu_testset(m: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    d = m[m.arm == TESS]
    ks = sorted(d.k.unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(4.3 * len(ks) + 1.4, 4.9), sharey=True)
    for ax, k in zip(axes, ks):
        pooled = d[(d.k == k) & (d.target == ALL)].set_index("source").macro_f1.reindex(SOURCES)
        mean = d[(d.k == k) & (d.target != ALL)].groupby("source").macro_f1.mean().reindex(SOURCES)
        ys = np.arange(len(SOURCES))[::-1]
        cols = [GROUP_COL[GROUP[s]] if s != "EU" else KIND_COL["EU model"] for s in SOURCES]
        ax.barh(ys, pooled.values, color=cols, alpha=0.85)
        ax.scatter(mean.values, ys, color="black", s=18, zorder=3, label="mean over the 9 zones")
        ax.axvline(pooled["EU"], color=KIND_COL["EU model"], ls="--", lw=1)
        for y, v in zip(ys, pooled.values):
            ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=7.5)
        ax.set_title(f"k = {k} parcels per species", fontsize=10)
        ax.set_xlabel("parcel Macro-F1")
        ax.set_xlim(0, max(0.65, pooled.max() + 0.08))
    axes[0].set_yticks(np.arange(len(SOURCES))[::-1], [f"zone {s} model" if s != "EU" else "EU model"
                                                         for s in SOURCES])
    from matplotlib.patches import Patch

    h, l = axes[0].get_legend_handles_labels()
    h, l = [Patch(color="#999999")] + h, ["bar: EU test set (all zones' test parcels pooled)"] + l
    fig.legend(h, l, fontsize=8.5, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.01))
    fig.suptitle("TESSERA v2: every model on all of Europe's test parcels. Bars coloured by the training zone's "
                 "climate group (yellow subtropical, green temperate, blue cold); dashed line: the EU model",
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "fig5_eu_testset.png", dpi=130)
    plt.close(fig)


def species_table(m: pd.DataFrame, names: list[str], sup: dict, arm: str = TESS) -> pd.DataFrame:
    """Per species, k and kind: mean of (F1 on the target - target's own model's F1) over pairs that support it."""
    rows = []
    d = m[(m.arm == arm) & m.kind.isin(KIND_COL)]
    for (k, kind), g in d.groupby(["k", "kind"]):
        for c, nm in enumerate(names):
            s = g[[c in sup[int(t)] for t in g.target]]
            rows.append({"k": k, "kind": kind, "species": nm, "diff": float((s[f"f1_{nm}"] - s[f"home_f1_{nm}"]).mean()),
                         "home": float(s[f"home_f1_{nm}"].mean()), "pairs": len(s)})
    return pd.DataFrame(rows)


def fig_species(sp: pd.DataFrame, names: list[str], out: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    ks = sorted(sp.k.unique())
    kinds = list(KIND_COL)
    cols = [(k, kd) for k in ks for kd in kinds]
    v = np.array([[sp[(sp.k == k) & (sp.kind == kd) & (sp.species == nm)]["diff"].iloc[0] for k, kd in cols]
                  for nm in names])
    fig, ax = plt.subplots(figsize=(11, 4.8))
    im = ax.imshow(v, cmap="RdBu", norm=TwoSlopeNorm(vmin=-0.35, vcenter=0, vmax=0.2), aspect="auto")
    for i in range(len(names)):
        for j in range(len(cols)):
            ax.text(j, i, f"{v[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v[i, j] < -0.25 else "black")
    for b in (2.5, 5.5):
        ax.axvline(b, color="black", lw=1.5)
    ax.set_xticks(range(len(cols)), [kd.replace(" ", "\n") for _, kd in cols], fontsize=8)
    for i, k in enumerate(ks):
        ax.text(1 + 3 * i, -0.62, f"k = {k}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(names)), [n.replace("_", " ") for n in names])
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("F1 abroad - F1 of the target's own model")
    ax.set_title("TESSERA v2: which crops travel (mean over zone pairs and draws; red: lost, blue: gained)",
                 fontsize=10, pad=26)
    fig.tight_layout()
    fig.savefig(out / "fig6_species.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- tables

def _md(df: pd.DataFrame, fmt: str = "{:.3f}") -> list[str]:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r.values) + " |")
    return out


def _kstar_str(v: float) -> str:
    return "<10" if v < 0 else ">250" if np.isinf(v) else f"{v:.0f}"


def tables(m: pd.DataFrame, raw: pd.DataFrame, sp: pd.DataFrame, share: pd.DataFrame, checks: pd.DataFrame,
           out: Path) -> None:
    L = ["# Tables of REPORT.md (cross-zone transfer and zone against EU)", "",
         "Parcel Macro-F1 over each test zone's supported species, last state, mean of 3 draws. Loss (decision 15) = "
         "1 - score / the target zone's own model's score at the same k. `all`: the EU test set (9 zones pooled, "
         "Macro-F1 over 9 species).", ""]
    for arm in ARMS:
        for k in sorted(m[m.arm == arm].k.unique()):
            if not cross_complete(raw, arm, k):
                continue
            d = m[(m.arm == arm) & (m.k == k)]
            t = d.pivot(index="source", columns="target", values="macro_f1").reindex(index=SOURCES,
                                                                                    columns=ZONES + [ALL])
            t["mean over zones"] = d[d.target != ALL].groupby("source").macro_f1.mean().reindex(SOURCES)
            L += [f"## {ARMS[arm][0]}, k = {k}: Macro-F1 (rows: trained on; columns: tested on)", ""]
            L += _md(t.reset_index().rename(columns={"source": "trained on"}))
            lo = d[d.target != ALL].pivot(index="source", columns="target", values="loss").reindex(index=SOURCES,
                                                                                                  columns=ZONES)
            L += ["", f"## {ARMS[arm][0]}, k = {k}: loss", ""]
            L += _md(lo.reset_index().rename(columns={"source": "trained on"}), "{:+.2f}")
            oa = d[d.target != ALL].pivot(index="source", columns="target", values="accuracy").reindex(
                index=SOURCES, columns=ZONES)
            L += ["", f"## {ARMS[arm][0]}, k = {k}: parcel overall accuracy", ""]
            L += _md(oa.reset_index().rename(columns={"source": "trained on"}))
            L += [""]
    # within / between
    L += ["## Mean loss and absolute drop by kind of model", ""]
    rows = []
    for arm in ARMS:
        for k in sorted(m[m.arm == arm].k.unique()):
            if not cross_complete(raw, arm, k):
                continue
            for kind in KIND_COL:
                s = m[(m.arm == arm) & (m.k == k) & (m.kind == kind)]
                rows.append({"arm": ARMS[arm][0], "k": k, "kind": kind, "pairs": len(s), "loss": s.loss.mean(),
                             "drop": s["drop"].mean(), "median loss": s.loss.median(),
                             "pairs better than home": int((s.loss < 0).sum())})
    L += _md(pd.DataFrame(rows))
    L += ["", "## Mean loss by climate group pair (TESSERA)", ""]
    d = m[(m.arm == TESS) & m.kind.isin(["within group", "between groups"])].copy()
    d["pair"] = [f"{GROUP[s]} -> {GROUP[t]}" for s, t in zip(d.source, d.target)]
    g = d.groupby(["pair", "k"]).agg(loss=("loss", "mean"), drop=("drop", "mean"), n=("loss", "size")).reset_index()
    L += _md(g.pivot(index="pair", columns="k", values="loss").reset_index(), "{:+.2f}")
    L += ["", "Pairs per group pair: " + ", ".join(f"{p}: {n}" for p, n in g[g.k == g.k.min()][["pair", "n"]].values)]
    # robustness of the within / between contrast: zone 24 lies only in between-group pairs and is the weakest zone
    L += ["", "## The within / between contrast without zone 24, and paired by source and by target", "",
          "Zone 24 is the only cold zone, so all 16 of its pairs are between groups. Without it: 26 within-group and "
          "30 between-group pairs. 'By source': for each source zone 11 to 21, its mean between-group loss minus its "
          "mean within-group loss (removes how good a source model is); 'by target' likewise per target zone.", ""]
    rows = []
    for arm in ARMS:
        for k in sorted(m[m.arm == arm].k.unique()):
            if not cross_complete(raw, arm, k):
                continue
            d = m[(m.arm == arm) & (m.k == k) & m.kind.isin(["within group", "between groups"])
                  & (m.source != "24") & (m.target != "24")]
            w, b = d[d.kind == "within group"], d[d.kind == "between groups"]
            r = {"arm": ARMS[arm][0], "k": k, "within: loss / drop": f"{w.loss.mean():.3f} / {w['drop'].mean():.3f}",
                 "between: loss / drop": f"{b.loss.mean():.3f} / {b['drop'].mean():.3f}",
                 "ratio of losses": f"{b.loss.mean() / w.loss.mean():.2f}"}
            for by in ("source", "target"):
                g2 = d.groupby([by, "kind"]).loss.mean().unstack()
                diff = g2["between groups"] - g2["within group"]
                r[f"by {by}: between > within"] = f"{int((diff > 0).sum())} of {len(diff)} ({diff.mean():+.3f})"
            rows.append(r)
    L += _md(pd.DataFrame(rows))
    L += ["", "## Mean loss abroad of each source zone model against the EU model's loss (TESSERA)", ""]
    src = m[(m.arm == TESS) & m.kind.isin(["within group", "between groups"])].pivot_table(
        index="source", columns="k", values="loss")
    src.loc["EU"] = m[(m.arm == TESS) & (m.kind == "EU model")].groupby("k").loss.mean()
    L += _md(src.reindex(SOURCES).reset_index().rename(columns={"source": "model"}), "{:.3f}")
    # best foreign
    L += ["", "## Best foreign zone model per zone (TESSERA), and what it is worth in local labels", "",
          "k*: the foreign model's score read off the target zone's own curve over k (log-linear between 10, 50, 250).",
          ""]
    home = m[(m.arm == TESS) & (m.kind == "home")]
    rows = []
    for z in ZONES:
        curve = home[home.target == z].sort_values("k")
        r = {"zone": z}
        for k in (50, 250):
            f = m[(m.arm == TESS) & (m.k == k) & (m.target == z) & m.kind.isin(["within group", "between groups"])]
            b = f.loc[f.macro_f1.idxmax()]
            ks_ = rp.kstar(curve.k.values, curve.macro_f1.values, b.macro_f1)
            r[f"k = {k}: own"] = f"{b.home_macro_f1:.3f}"
            r[f"k = {k}: best foreign"] = f"zone {b.source} {b.macro_f1:.3f} ({b.loss:+.2f})"
            r[f"k = {k}: k*"] = _kstar_str(ks_)
        rows.append(r)
    L += _md(pd.DataFrame(rows))
    # EU vs zone
    L += ["", "## Zone model against the EU model on each zone (TESSERA)", "",
          "Each cell: the zone's own model / the EU model on the zone (the EU model's loss).", ""]
    sh = share[share.k == 250].set_index(share[share.k == 250].zone.astype(str)).share
    rows = []
    for z in ZONES:
        r = {"zone": z, "share of EU sample": f"{100 * sh[z]:.1f} %"}
        for k in (10, 50, 250):
            e = m[(m.arm == TESS) & (m.k == k) & (m.source == "EU") & (m.target == z)].iloc[0]
            r[f"k = {k}"] = f"{e.home_macro_f1:.3f} / {e.macro_f1:.3f} ({e.loss:+.2f})"
        rows.append(r)
    L += _md(pd.DataFrame(rows))
    # EU test set
    L += ["", "## Every model on the EU test set (pooled) and the mean over the 9 zones", ""]
    for arm in ARMS:
        rows = []
        for s in SOURCES:
            r = {"model": f"zone {s}" if s != "EU" else "EU"}
            for k in sorted(m[m.arm == arm].k.unique()):
                if not cross_complete(raw, arm, k):
                    continue
                p = m[(m.arm == arm) & (m.k == k) & (m.source == s) & (m.target == ALL)]
                mz = m[(m.arm == arm) & (m.k == k) & (m.source == s) & (m.target != ALL)].macro_f1.mean()
                sd = raw[(raw.arm == arm) & (raw.k == k) & (raw.source == s) & (raw.target == ALL)].macro_f1.std()
                r[f"k = {k}: pooled (sd)"] = f"{p.macro_f1.iloc[0]:.3f} ({sd:.3f})"
                r[f"k = {k}: mean of zones"] = f"{mz:.3f}"
            rows.append(r)
        L += [f"### {ARMS[arm][0]}", ""] + _md(pd.DataFrame(rows)) + [""]
    # species
    L += ["## Per species: F1 abroad minus the target's own model's F1 (TESSERA)", ""]
    t = sp.pivot_table(index="species", columns=["k", "kind"], values="diff")
    t.columns = [f"k={k} {kd}" for k, kd in t.columns]
    L += _md(t.reset_index(), "{:+.3f}")
    L += ["", "## Check: the cross pass reproduces the grid's home predictions", ""]
    L += _md(checks.groupby("arm").agg(models=("same_class", "size"), min_same=("same_class", "min"),
                                       max_changed=("changed", "max")).reset_index(), "{:.5f}")
    (out / "tables.md").write_text("\n".join(L) + "\n")


def load_checks(cross: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(cross.glob("*/*/k*_draw*/results.json")):
        r = json.loads(f.read_text())
        rows.append({"arm": r["arm"], "pool": r["pool"], "k": r["k"], "draw": r["draw"], **r["home_check"]})
    return pd.DataFrame(rows)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from gfm4agri.pipeline.config import resolve_split
    from report_tessera_unet import eu_share

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chips", default="EU_2021_zones9")
    p.add_argument("--out", default="figures_transfer")
    args = p.parse_args()
    chips = REPO / "data" / "eurocrops_chips" / args.chips
    split_dir = resolve_split(chips, None)
    names = [c["name"] for c in json.loads((chips / "manifest.json").read_text())["classes"]]
    sup = rp.supported(chips, split_dir, names)
    root = REPO / "results" / EXPERIMENT / args.chips
    cross = REPO / "results" / f"{EXPERIMENT}_cross" / args.chips
    out = HERE / args.out
    out.mkdir(exist_ok=True)
    raw = score_all(root, cross, sup, names)
    raw.to_csv(out / "scores.csv", index=False)
    m = means(raw)
    share = eu_share(split_dir)
    sp = species_table(m, names, sup)
    fig_matrix(m, TESS, [10, 50, 250], out, "fig1_matrix.png",
               "TESSERA v2: every zone model and the EU model on every zone. Number: parcel Macro-F1; colour: loss "
               "against the target zone's own model (framed diagonal)")
    fig_within_between(m, out)
    if cross_complete(raw, UNET, 10):
        fig_tessera_unet(m, out)
        fig_matrix(m, UNET, [10], out, "figA_unet_matrix.png", "U-Net from scratch: every zone model and the EU "
                   "model on every zone")
    fig_eu_vs_zone(m, share, out, raw)
    fig_eu_testset(m, out)
    fig_species(sp, names, out)
    tables(m, raw, sp, share, load_checks(cross), out)
    print(f"{len(raw)} scores; figures and tables in {out}")


if __name__ == "__main__":
    main()
