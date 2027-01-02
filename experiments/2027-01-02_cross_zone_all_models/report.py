"""Figures and tables of REPORT.md: the graphs of the TESSERA report of 22 December 2026 with all eight models.

    poetry run python experiments/2027-01-02_cross_zone_all_models/report.py --score    # predictions -> scores (a minute)
    poetry run python experiments/2027-01-02_cross_zone_all_models/report.py            # scores -> figures and tables

Scores are ``experiments/2026-12-10_zone_eu_parcel/report_all.py``'s: parcel Macro-F1 over the crops each test zone
supports, last state. The own and EU models' scores are read from its ``figures_all/scores.csv``; the zone models on other
zones, and every model on all of Europe's test parcels, are scored here. Loss = 1 - score / the score of the tested
zone's own model of the same kind and k, on the means of the 3 draws.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
Z = REPO / "experiments" / "2026-12-10_zone_eu_parcel"
sys.path[:0] = [str(Z), str(REPO / "src")]

import report as rp  # noqa: E402
import report_all as ra  # noqa: E402
from report_all import AEF, AGR, CHIPS, COL, GRID, INK, LAB, MUTED, PRI, R, RAW, ROOT, TESS, THOR, TM, UNET  # noqa: E402
from report_transfer import GROUP, ZONE_LABEL  # noqa: E402

NEW = "2027-01-02_cross_zone_all_models"
CROSS = ra.CROSS | {a: NEW for a in (UNET, PRI, AGR, TM, THOR)}
ARMS = [TESS, AEF, PRI, AGR, TM, THOR, RAW, UNET]                 # foundation models first, then the two without one
ZONES = ["11", "12", "13", "14", "15", "17", "20", "21", "24"]
SOURCES = ZONES + ["EU"]
K, KS = 250, [10, 50, 250]
EUC, BAD, GOOD = "#1baf7a", "#c0392b", "#2a78d6"


# ---------------------------------------------------------------------------------------------- scores

def _one(job: tuple) -> list[dict]:
    f, sup, names = Path(job[0]), job[1], job[2]
    r = json.loads((f.parent / "results.json").read_text())
    z = np.load(f)
    zn, ref, pred = z["zone"], z["ref"].astype(int), z["prob_last"].astype(np.float32).argmax(1)
    base = {"arm": r["arm"], "source": str(r["pool"]), "k": int(r["k"]), "draw": int(r["draw"])}
    rows = []
    for t in [*np.unique(zn), "all"]:
        s = np.ones(len(zn), bool) if t == "all" else zn == t
        f1 = rp.f1_per_class(ref[s], pred[s], len(names))
        keep = list(range(len(names))) if t == "all" else sup[int(t)]
        rows.append(base | {"target": str(t), "macro_f1": f1[keep].mean(), "n_test": int(s.sum())}
                    | {f"f1_{n}": f1[c] for c, n in enumerate(names)})
    return rows


def score(out: Path, workers: int) -> None:
    from gfm4agri.pipeline.config import resolve_split

    chips = REPO / "data" / "eurocrops_chips" / CHIPS
    names = [c["name"] for c in json.loads((chips / "manifest.json").read_text())["classes"]]
    sup = rp.supported(chips, resolve_split(chips, None), names)
    files = []
    for a in ARMS:
        c = sorted((R / CROSS[a] / CHIPS / a).glob(f"*/k{K}_draw*/predictions.npz"))
        e = sorted((R / ROOT[a] / CHIPS / a).glob(f"EU/k{K}_draw*/predictions.npz"))
        if len(c) != 27 or len(e) != 3:
            print(f"{LAB[a]}: {len(c)} of 27 zone models tested, left out")
            continue
        files += c + e
    with ProcessPoolExecutor(workers) as ex:
        d = pd.DataFrame([r for rows in ex.map(_one, [(str(f), sup, names) for f in files]) for r in rows])
    assert (d.groupby("target").n_test.nunique() == 1).all(), "the models were tested on different parcels"
    grid = pd.read_csv(Z / "figures_all" / "scores.csv", dtype={"source": str})
    grid = grid[(grid.grid == "fit") & (grid["rule"] == "last")]
    # the own and EU models: the scores of the earlier report, which the new ones must reproduce
    key = ["arm", "source", "k", "draw", "target"]
    g = grid.assign(target=grid.target.astype(str)).set_index(key).macro_f1
    mine = d[d.target != "all"].set_index(key).macro_f1
    both = mine.index.intersection(g.index)
    diff = (mine[both] - g[both]).abs()
    eu = both.get_level_values("source") == "EU"
    print(f"against the earlier report: EU models, {eu.sum()} scores, largest difference {diff[eu].max():.6f}; zone "
          f"models at home, {(~eu).sum()} scores, largest difference {diff[~eu].max():.6f}")
    assert diff[eu].max() < 2e-5 and diff[~eu].max() < 0.005
    home = d.source == d.target
    d.loc[home, "macro_f1"] = [g[tuple(x)] for x in d.loc[home, key].values]      # the home score is the grid's
    d.round(5).to_csv(out / "scores.csv", index=False)


def load(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``m``: mean of the draws per model, source and target at k = 250; ``g``: own and EU scores, every k and draw."""
    d = pd.read_csv(out / "scores.csv", dtype={"source": str, "target": str})
    num = [c for c in d.columns if c == "macro_f1" or c.startswith("f1_")]
    m = d.groupby(["arm", "source", "target"])[num].mean().reset_index()
    own = m[m.source == m.target].set_index(["arm", "target"])
    for c in num:
        m["own_" + c] = [own[c].get((a, t), np.nan) for a, t in zip(m.arm, m.target)]
    m["drop"] = m.own_macro_f1 - m.macro_f1
    m["loss"] = m["drop"] / m.own_macro_f1
    m["kind"] = ["all" if t == "all" else "own" if s == t else "EU" if s == "EU" else
                 "within" if GROUP[s] == GROUP[t] else "between" for s, t in zip(m.source, m.target)]
    g = pd.read_csv(Z / "figures_all" / "scores.csv", dtype={"source": str})
    g = g[(g.grid == "fit") & (g["rule"] == "last")].copy()
    g["target"] = g.target.astype(str)
    g["model"] = np.where(g.source == "EU", "EU", "own")
    return m, g, d


# ---------------------------------------------------------------------------------------------- figures

def _clean(ax, axis: str) -> None:
    ax.grid(axis=axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def fig_abroad(m: pd.DataFrame, arms: list[str], plt, out: Path) -> None:
    """Each model's zone models on other zones against the tested zone's own model, the U-Net behind in grey."""
    from matplotlib.lines import Line2D

    x = m[m.kind.isin(["within", "between"])]
    others = [a for a in arms if a != UNET]
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.9), sharex=True, sharey=True)
    for ax, a in zip(axes.flat, others):
        for arm, col, z in ((UNET, "#9a9a9a", 1), (a, COL[a], 2)):
            d = x[x.arm == arm]
            if d.empty:
                continue
            for kind, mk in (("within", "o"), ("between", "^")):
                s = d[d.kind == kind]
                ax.scatter(s.own_macro_f1, s.macro_f1, marker=mk, s=26, color=col, alpha=0.75, zorder=z,
                           facecolor=col if kind == "within" else "none", lw=1)
            b = np.polyfit(d.own_macro_f1, d.macro_f1, 1)
            xs = np.array([d.own_macro_f1.min(), d.own_macro_f1.max()])
            ax.plot(xs, np.polyval(b, xs), color=col, lw=2, zorder=z + 2)
        ax.plot([0, 0.75], [0, 0.75], color=INK, ls="--", lw=0.8)
        r = {(arm, kd): x[(x.arm == arm) & (x.kind == kd)].loss.mean() for arm in (a, UNET) for kd in ("within", "between")}
        ax.text(0.03, 0.97, f"loses {100 * r[a, 'within']:.0f} % in the same climate group,\n{100 * r[a, 'between']:.0f} % in "
                            f"another one", transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
        ax.set_title(LAB[a], fontsize=11, loc="left", color=INK, fontweight="bold")
        ax.set_xlim(0.0, 0.72)
        ax.set_ylim(0.0, 0.72)
        ax.set_aspect("equal")
        _clean(ax, "both")
    last = axes.flat[len(others)]
    for ax in axes.flat[len(others):]:
        ax.axis("off")
    u = x[x.arm == UNET].groupby("kind").loss.mean() if UNET in arms else None
    last.legend(handles=[Line2D([], [], marker="o", ls="", color=MUTED, label="same climate group (26 zone pairs)"),
                         Line2D([], [], marker="^", ls="", color=MUTED, mfc="none", label="another climate group (46 pairs)"),
                         Line2D([], [], color=MUTED, lw=2, label="fitted line"),
                         Line2D([], [], color=INK, ls="--", lw=0.8, label="nothing lost"),
                         Line2D([], [], marker="s", ls="", color="#9a9a9a", ms=8,
                                label="grey in every panel: U-Net from scratch" + (
                                    f"\n(loses {100 * u['within']:.0f} % and {100 * u['between']:.0f} %)" if u is not None else ""))],
                loc="center left", frameon=False, fontsize=9.5, labelspacing=1.1)
    for ax in axes[:, 0]:
        ax.set_ylabel("score of a model from another zone")
    for ax in [*axes[1, :3], axes[0, 3]]:
        ax.set_xlabel("score of the tested zone's own model")
        ax.tick_params(labelbottom=True)
    fig.tight_layout()
    fig.savefig(out / "fig1_abroad_against_home.png", dpi=140)
    plt.close(fig)


def fig_loss(m: pd.DataFrame, arms: list[str], plt, out: Path) -> None:
    """Mean loss by kind of label origin: as a share of the own model's score, and in Macro-F1."""
    kinds = [("within", "another zone, same climate group"), ("between", "a zone of another climate group"),
             ("EU", "all of Europe")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharey=True, sharex="row")
    for row, (c, lab) in enumerate((("loss", "share of the own model's score lost"), ("drop", "Macro-F1 lost"))):
        for ax, (kd, title) in zip(axes[row], kinds):
            v = m[m.kind == kd].groupby("arm")[c].mean().reindex(arms)
            ax.barh(range(len(arms)), v, color=[COL[a] for a in arms], height=0.68)
            for i, y in enumerate(v):
                ax.text(y + 0.01 * (1 if c == "loss" else 0.35), i, f"{100 * y:.0f} %" if c == "loss" else f"{y:.3f}",
                        va="center", fontsize=9, color=INK)
            ax.set_yticks(range(len(arms)), [LAB[a] for a in arms])
            ax.set_ylim(len(arms) - 0.5, -0.5)
            ax.axhline(5.5, color=MUTED, lw=0.8, ls=":")
            if row == 0:
                ax.set_title(f"Labels from {title}", fontsize=10.5, loc="left", color=INK)
                ax.xaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f} %")
            ax.set_xlabel(lab)
            _clean(ax, "x")
        axes[row][0].set_xlim(0, 1.16 * m[m.kind.isin(["within", "between", "EU"])].groupby(["arm", "kind"])[c].mean().max())
    fig.tight_layout()
    fig.savefig(out / "fig2_mean_loss.png", dpi=140)
    plt.close(fig)


def zone_order(share: pd.Series) -> list[str]:
    return sorted(ZONES, key=lambda z: -share[z])


def fig_own_eu(g: pd.DataFrame, share: pd.Series, k: int, plt, out: Path, fname: str) -> None:
    """One panel per model, one row per zone: the zone's own model and the EU model on that zone."""
    from matplotlib.lines import Line2D

    order = zone_order(share)
    fig, axes = plt.subplots(2, 4, figsize=(16, 9), sharex=True, sharey=True)
    for ax, a in zip(axes.flat, ARMS):
        d = g[(g.arm == a) & (g.k == k)]
        gaps = []
        for i, z in enumerate(order):
            o, e = (d[(d.model == w) & (d.target == z)].macro_f1 for w in ("own", "EU"))
            gaps.append(e.mean() - o.mean())
            ax.plot([o.mean(), e.mean()], [i, i], color=BAD if e.mean() < o.mean() else GOOD, lw=3, alpha=0.55, zorder=1)
            for v, mk, c in ((o, "o", INK), (e, "D", EUC)):
                ax.plot([v.min(), v.max()], [i, i], color=c, lw=0.9, zorder=2)
                ax.plot(v.mean(), i, mk, color=c, ms=7, mec="white", mew=0.8, zorder=3)
            ax.text(0.85, i, f"{gaps[-1]:+.2f}", va="center", ha="right", fontsize=9, color=INK)
        ax.set_title(f"{LAB[a]}  ", fontsize=11, loc="left", color=INK, fontweight="bold")
        ax.set_title(f"mean {np.mean(gaps):+.3f}", fontsize=9.5, loc="right", color=INK)
        ax.set_yticks(range(len(order)), [f"{ZONE_LABEL[z]}  ({100 * share[z]:.0f} %)" for z in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlim(0, 0.86)
        _clean(ax, "x")
    for ax in axes[1]:
        ax.set_xlabel("parcel Macro-F1 on the zone")
    for ax in axes[:, 0]:
        ax.set_ylabel("tested zone (its share of the EU labels)")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.legend(handles=[Line2D([], [], marker="o", color=INK, lw=0.9, ms=7, label="labels from the zone itself"),
                        Line2D([], [], marker="D", color=EUC, lw=0.9, ms=7, label="as many labels from all of Europe"),
                        Line2D([], [], color=BAD, lw=3, alpha=0.55, label="Europe's labels are worse"),
                        Line2D([], [], color=GOOD, lw=3, alpha=0.55, label="Europe's labels are better"),
                        Line2D([], [], color=MUTED, lw=0.9, label="thin line: range of the 3 draws")],
               loc="lower center", ncol=5, frameon=False, fontsize=9.5)
    fig.savefig(out / fname, dpi=130)
    plt.close(fig)


def gap_table(g: pd.DataFrame) -> pd.DataFrame:
    t = g.groupby(["k", "arm", "target", "model"]).macro_f1.mean().unstack()
    return (t.EU - t.own).unstack("target")[ZONES]


def fig_heat(g: pd.DataFrame, share: pd.Series, plt, out: Path) -> None:
    from matplotlib.colors import TwoSlopeNorm

    order, t = zone_order(share), gap_table(g)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), sharey=True)
    for ax, k in zip(axes, KS):
        v = t.loc[k].reindex(ARMS)[order]
        v = np.column_stack([v.values, v.mean(axis=1)])
        im = ax.imshow(v, cmap="RdBu", norm=TwoSlopeNorm(vmin=-0.3, vcenter=0, vmax=0.3), aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j, i, f"{v[i, j]:+.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if abs(v[i, j]) > 0.19 else INK, fontweight="bold" if j == len(order) else None)
        ax.axvline(len(order) - 0.5, color=INK, lw=1.5)
        ax.axhline(5.5, color=INK, lw=0.8, ls=":")
        ax.set_xticks(range(len(order) + 1), [f"{z}\n{100 * share[z]:.0f} %" for z in order] + ["mean"], fontsize=9)
        ax.set_yticks(range(len(ARMS)), [LAB[a] for a in ARMS])
        ax.tick_params(length=0, colors=INK)
        ax.set_title(f"k = {k} parcels per crop", fontsize=11, loc="left", color=INK)
        ax.set_xlabel("tested zone, and its share of the EU labels")
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    cb = fig.colorbar(im, cax=fig.add_axes((0.94, 0.16, 0.011, 0.72)))
    cb.set_label("EU model minus own model (Macro-F1)")
    fig.savefig(out / "fig4_own_eu_by_zone_and_k.png", dpi=130)
    plt.close(fig)


def fig_matrix(m: pd.DataFrame, arms: list[str], plt, out: Path) -> None:
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(2, 4, figsize=(20, 10.4), sharex=True, sharey=True)
    for ax, a in zip(axes.flat, arms):
        d = m[(m.arm == a) & (m.target != "all")]
        lo, v = (d.pivot(index="source", columns="target", values=c).reindex(index=SOURCES, columns=ZONES).values
                 for c in ("loss", "macro_f1"))
        im = ax.imshow(lo, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-0.3, vcenter=0, vmax=0.7), aspect="auto")
        for i in range(10):
            for j in range(9):
                ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        fontweight="bold" if i == j else None, color="white" if lo[i, j] > 0.45 or lo[i, j] < -0.2 else INK)
            if i < 9:
                ax.add_patch(Rectangle((i - .5, i - .5), 1, 1, fill=False, lw=1.4, ec=INK))
        for b in (4.5, 7.5):
            ax.axvline(b, color=INK, lw=0.8)
            ax.axhline(b, color=INK, lw=0.8)
        ax.axhline(8.5, color=INK, lw=2.2)
        ax.set_title(LAB[a], fontsize=12, loc="left", color=INK, fontweight="bold")
        ax.set_xticks(range(9), ZONES)
        ax.set_yticks(range(10), [f"zone {s}" if s != "EU" else "EU model" for s in SOURCES])
        ax.tick_params(length=0)
    for ax in axes.flat[len(arms):]:
        ax.axis("off")
    for ax in axes[1]:
        ax.set_xlabel("tested on zone")
    for ax in axes[:, 0]:
        ax.set_ylabel("trained on")
    fig.tight_layout(rect=(0, 0, 0.94, 1))
    cb = fig.colorbar(im, cax=fig.add_axes((0.95, 0.2, 0.01, 0.6)))
    cb.set_label("share of the own model's score lost (blue: better than the own model)")
    fig.savefig(out / "fig5_matrix.png", dpi=120)
    plt.close(fig)


def fig_europe(m: pd.DataFrame, arms: list[str], plt, out: Path) -> None:
    d = m[m.target == "all"]
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.4), sharex=True, sharey=True)
    gc = {"subtropical": "#eda100", "temperate": "#008300", "cold": "#2a78d6"}
    for ax, a in zip(axes.flat, arms):
        v = d[d.arm == a].set_index("source").macro_f1.reindex(SOURCES)
        ax.barh(range(10), v, color=[gc[GROUP[s]] if s != "EU" else INK for s in SOURCES], height=0.7)
        ax.axvline(v["EU"], color=INK, ls="--", lw=0.9)
        for i, y in enumerate(v):
            ax.text(y + 0.008, i, f"{y:.2f}", va="center", fontsize=8.5, color=INK)
        ax.set_title(LAB[a], fontsize=11, loc="left", color=INK, fontweight="bold")
        ax.set_yticks(range(10), [f"zone {s}" if s != "EU" else "EU model" for s in SOURCES])
        ax.set_ylim(9.5, -0.5)
        ax.set_xlim(0, 0.64)
        _clean(ax, "x")
    for ax in axes.flat[len(arms):]:
        ax.axis("off")
    for ax in axes[1]:
        ax.set_xlabel("parcel Macro-F1, all of Europe")
    from matplotlib.patches import Patch

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles=[Patch(color=c, label=f"trained on a {n} zone") for n, c in gc.items()] +
               [Patch(color=INK, label="EU model (dashed line)")], loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.savefig(out / "fig6_all_of_europe.png", dpi=130)
    plt.close(fig)


def species(m: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    """Per model, crop and kind: mean F1 change against the tested zone's own model (rapeseed not in zone 11)."""
    names = [c[3:] for c in m.columns if c.startswith("f1_")]
    rows = []
    for (a, kd), d in m[m.kind.isin(["within", "between", "EU"])].groupby(["arm", "kind"]):
        for n in names:
            s = d[d.target != "11"] if n == "rapeseed" else d
            rows.append({"arm": a, "kind": kd, "crop": n, "diff": (s[f"f1_{n}"] - s[f"own_f1_{n}"]).mean(),
                         "own": s[f"own_f1_{n}"].mean()})
    return pd.DataFrame(rows)


def fig_species(sp: pd.DataFrame, arms: list[str], plt, out: Path) -> None:
    from matplotlib.colors import TwoSlopeNorm

    names = list(dict.fromkeys(sp.crop))
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), sharey=True)
    for ax, (kd, title) in zip(axes, (("within", "another zone, same climate group"),
                                      ("between", "a zone of another climate group"), ("EU", "all of Europe"))):
        v = sp[sp.kind == kd].pivot(index="arm", columns="crop", values="diff").reindex(index=arms, columns=names).values
        im = ax.imshow(v, cmap="RdBu", norm=TwoSlopeNorm(vmin=-0.35, vcenter=0, vmax=0.35), aspect="auto")
        for i in range(len(arms)):
            for j in range(len(names)):
                ax.text(j, i, f"{v[i, j]:+.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if abs(v[i, j]) > 0.22 else INK)
        ax.set_xticks(range(len(names)), [n.replace("_", " ") for n in names], rotation=35, ha="right", fontsize=9)
        ax.set_yticks(range(len(arms)), [LAB[a] for a in arms])
        ax.tick_params(length=0)
        ax.axhline(5.5, color=INK, lw=0.8, ls=":")
        ax.set_title(f"Labels from {title}", fontsize=10.5, loc="left", color=INK)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    cb = fig.colorbar(im, cax=fig.add_axes((0.94, 0.25, 0.011, 0.62)))
    cb.set_label("F1 change against the own model")
    fig.savefig(out / "fig7_crops.png", dpi=130)
    plt.close(fig)


def fig_curves(g: pd.DataFrame, share: pd.Series, plt, out: Path) -> None:
    order = zone_order(share)
    fig, axes = plt.subplots(len(ARMS), len(ZONES), figsize=(17, 15), sharex=True, sharey=True)
    for i, a in enumerate(ARMS):
        for j, z in enumerate(order):
            ax, d = axes[i, j], g[(g.arm == a) & (g.target == z)]
            for w, ls, mk in (("own", "-", "o"), ("EU", "--", "D")):
                v = d[d.model == w].groupby("k").macro_f1
                ax.fill_between(KS, v.min(), v.max(), color=COL[a], alpha=0.13, lw=0)
                ax.plot(KS, v.mean(), color=COL[a], ls=ls, marker=mk, ms=4.5, lw=1.6, mfc=COL[a] if w == "own" else "white")
            ax.set_xscale("log")
            ax.set_xticks(KS, KS, fontsize=8)
            ax.minorticks_off()
            ax.set_ylim(0, 0.72)
            _clean(ax, "y")
            if i == 0:
                ax.set_title(f"zone {ZONE_LABEL[z]}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(LAB[a], fontsize=10, color=INK, fontweight="bold")
            if i == len(ARMS) - 1:
                ax.set_xlabel("k", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "figA_curves.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- tables

def tables(m: pd.DataFrame, g: pd.DataFrame, d: pd.DataFrame, sp: pd.DataFrame, share: pd.Series, arms: list[str],
           out: Path) -> None:
    md = ra._md
    x = m[m.kind.isin(["within", "between", "EU"])]
    L = ["# Tables of REPORT.md", "", "Parcel Macro-F1 over each tested zone's supported crops, mean of 3 draws, k = 250 "
         "unless said. Loss = share of the tested zone's own model's score.", "", "## Labels from elsewhere, k = 250", ""]
    own = m[m.kind == "own"].groupby("arm").macro_f1.mean()
    q = x.groupby(["arm", "kind"])[["macro_f1", "drop", "loss"]].mean()
    L += md([{"model": LAB[a], "own": float(own[a])} | {
        n: f"{q.loc[(a, kd), 'macro_f1']:.3f} (-{q.loc[(a, kd), 'drop']:.3f}; {100 * q.loc[(a, kd), 'loss']:.0f} %)"
        for kd, n in (("within", "same climate group"), ("between", "another climate group"), ("EU", "all of Europe"))}
        for a in arms])
    y = x[(x.source != "24") & (x.target != "24")].groupby(["arm", "kind"])[["drop", "loss"]].mean()
    L += ["## The same without zone 24 (30 pairs between groups)", ""]
    L += md([{"model": LAB[a]} | {n: f"-{y.loc[(a, kd), 'drop']:.3f}; {100 * y.loc[(a, kd), 'loss']:.0f} %" for kd, n in
                                  (("within", "same climate group"), ("between", "another climate group"),
                                   ("EU", "all of Europe"))} for a in arms])
    # by draw
    o = d[d.source == d.target].set_index(["arm", "draw", "target"]).macro_f1
    e = d[(d.target != "all") & (d.source != d.target)].copy()
    e["loss"] = 1 - e.macro_f1 / [o[a, r, t] for a, r, t in zip(e.arm, e.draw, e.target)]
    e["kind"] = ["EU" if s == "EU" else "within" if GROUP[s] == GROUP[t] else "between" for s, t in zip(e.source, e.target)]
    e = e.groupby(["arm", "kind", "draw"]).loss.mean()
    L += ["## Mean loss in each draw, lowest to highest (each draw against its own models)", ""]
    L += md([{"model": LAB[a]} | {kd: f"{100 * e[a, kd].min():.0f} to {100 * e[a, kd].max():.0f} %" for kd in
                                  ("within", "between", "EU")} for a in arms])
    L += ["## Zone pairs in which the model loses less than another one, of 26 / 46 / 9", ""]
    for c, n in (("loss", "share of the score"), ("drop", "Macro-F1")):
        p = x.pivot_table(index=["kind", "source", "target"], columns="arm", values=c)
        L += [f"By {n}:", ""] + md([{"model": LAB[a]} | {f"than {LAB[b]}": " / ".join(
            str(int((p.loc[kd, a] < p.loc[kd, b]).sum())) for kd in ("within", "between", "EU")) if a != b else ""
            for b in (UNET, RAW) if b in arms} for a in arms])
    L += ["## Zone pairs in which a model from another zone beats the own one, of 72; scores abroad above the U-Net's and "
          "the raw bands', of 72", ""]
    p = x[x.kind != "EU"].pivot_table(index=["source", "target"], columns="arm", values="macro_f1")
    L += md([{"model": LAB[a], "beats the own model": int((x[(x.arm == a) & (x.kind != "EU")].loss < 0).sum())} | {
        f"above {LAB[b]}": int((p[a] > p[b]).sum()) if a != b else "" for b in (UNET, RAW) if b in arms} for a in arms])
    t = m[m.kind != "all"].copy()
    t["pair"] = [f"{GROUP.get(s, 'EU')} to {GROUP[z]}" if s != "EU" else "EU" for s, z in zip(t.source, t.target)]
    t = t[t.kind.isin(["within", "between"])].groupby(["pair", "arm"]).loss.mean().unstack()
    L += ["## Loss by climate group, trained on to tested on", ""]
    L += md([{"pair": i} | {LAB[a]: f"{100 * r[a]:.0f} %" for a in arms} for i, r in t.iterrows()])
    gt = gap_table(g)
    sc = g.groupby(["k", "arm", "target", "model"]).macro_f1.mean()
    for k in KS:
        L += [f"## Own model / EU model in each zone, k = {k} (difference)", ""]
        L += md([{"zone": ZONE_LABEL[z], "share of EU labels": f"{100 * share[z]:.0f} %"} | {
            LAB[a]: f"{sc[k, a, z, 'own']:.3f} / {sc[k, a, z, 'EU']:.3f} ({gt.loc[(k, a), z]:+.3f})" for a in ARMS}
            for z in zone_order(share)])
    from scipy.stats import spearmanr

    gg = g.pivot_table(index=["arm", "k", "draw", "target"], columns="model", values="macro_f1")
    L += ["## Own model ahead of the EU model: zones of 9 (zone and draw, of 27); rank correlation of the difference with "
          "the zone's share of the EU labels", ""]
    L += md([{"model": LAB[a]} | {f"k = {k}": f"{int((gt.loc[(k, a)] < 0).sum())} ({int((gg.own > gg.EU)[a, k].sum())}); "
                                             f"{spearmanr(gt.loc[(k, a)][ZONES], [share[z] for z in ZONES])[0]:+.2f}"
                                  for k in KS} for a in ARMS])
    v = m[m.target == "all"].pivot(index="source", columns="arm", values="macro_f1").reindex(SOURCES)
    L += ["## All of Europe's test parcels together", ""]
    L += md([{"trained on": f"zone {s}" if s != "EU" else "EU"} | {LAB[a]: float(v.loc[s, a]) for a in arms} for s in SOURCES])
    L += ["## The best model from another zone", ""]
    b = x[x.kind != "EU"]
    L += md([{"tested zone": z} | {LAB[a]: (lambda r: f"{r.source}: {r.macro_f1:.3f} ({r['drop']:+.3f})")(
        b[(b.arm == a) & (b.target == z)].set_index("source", drop=False).sort_values("macro_f1").iloc[-1]) for a in arms}
        for z in ZONES])
    for kd in ("within", "between", "EU"):
        s = sp[sp.kind == kd].pivot(index="arm", columns="crop", values="diff")
        L += [f"## F1 change per crop, {kd}", ""]
        L += md([{"model": LAB[a]} | {c.replace('_', ' '): f"{s.loc[a, c]:+.3f}" for c in dict.fromkeys(sp.crop)} for a in arms])
    L += ["## The check: the reloaded models on their home zone", ""]
    rows = []
    for a in arms:
        h = [json.loads(f.read_text())["home_check"] for f in (R / CROSS[a] / CHIPS / a).glob(f"*/k{K}_draw*/results.json")]
        rows.append({"model": LAB[a], "models": len(h), "lowest share with the same class": f"{min(q['same_class'] for q in h):.5f}",
                     "most parcels changed": max(q["changed"] for q in h)})
    L += md(rows)
    (out / "tables.md").write_text("\n".join(L) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--score", action="store_true")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", type=Path, default=HERE / "figures")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.score:
        return score(args.out, args.workers)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m, g, d = load(args.out)
    arms = [a for a in ARMS if a in set(m.arm)]
    s = pd.read_csv(Z / "figures_tessera_unet" / "eu_share.csv")
    share = s[s.k == K].set_index(s[s.k == K].zone.astype(str)).share
    sp = species(m, arms)
    fig_own_eu(g, share, K, plt, args.out, "fig3_own_eu_by_zone.png")
    for k in (10, 50):
        fig_own_eu(g, share, k, plt, args.out, f"figA_own_eu_k{k}.png")
    fig_heat(g, share, plt, args.out)
    fig_curves(g, share, plt, args.out)
    fig_abroad(m, arms, plt, args.out)
    fig_loss(m, arms, plt, args.out)
    fig_matrix(m, arms, plt, args.out)
    fig_europe(m, arms, plt, args.out)
    fig_species(sp, arms, plt, args.out)
    tables(m, g, d, sp, share, arms, args.out)


if __name__ == "__main__":
    main()
