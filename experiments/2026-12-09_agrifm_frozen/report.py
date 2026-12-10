"""Figures and tables of the AgriFM experiment, for its REPORT.md.

Reads ``results/2026-12-09_agrifm_frozen/<chip set>/`` as the K-shot runner writes it, on the hub or pulled back from
the cluster, refreshes its ``summary.csv``, and sets beside it the main workflow's cells at K = 100 %, draw 0, seed 0
from ``results/kshot/<chip set>/`` (read only; that folder's ``summary.csv`` is not touched). It writes into
``figures/`` beside this file:

* ``macro_f1.png``: test Macro-F1 per pixel and per parcel of every arm at K = 100 %;
* ``validation_curves.png``: validation loss and Macro-F1 per epoch, per arm, with the epochs the checkpoint
  criterion kept;
* ``per_class_f1.png``: per-class test F1 per pixel of every arm, classes by training parcels;
* ``per_class_diff.png``: per-class test F1 of AgriFM minus each of the token-grid arms and the baseline, on a
  colour scale clipped at +-0.25 so that one large difference does not wash out the rest (values written in);
* ``tables.md``: the tables of REPORT.md in Markdown, also printed.

    poetry run python experiments/2026-12-09_agrifm_frozen/report.py --chips EE_2021_rev
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(REPO / "src")]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

#: Arm -> (short label, categorical slot 1 to 8). The legend follows this order and the colour follows the slot,
#: so an arm keeps its colour in every figure. Arms in the results but not here take the next free slots.
ARMS: dict[str, tuple[str, int]] = {
    "agrifm_s2": ("AgriFM, S2", 1),
    "terramind_v1_large_s2s1": ("TerraMind v1 L, S2+S1", 2),
    "thor_v1_large_s2s1": ("THOR v1 L, S2+S1", 3),
    "prithvi_eo_v2_600_tl": ("Prithvi-EO-2.0 600M TL", 4),
    "tessera_v2_medium": ("TESSERA v2 + MLP", 5),
    "alphaearth_v1": ("AlphaEarth + MLP", 6),
    "unet_r18_scratch_s2s1": ("U-Net from scratch", 7),
}
#: The main workflow's results the experiment is read against, and the cell it shares with it.
REFERENCE = "kshot"
REFERENCE_CELL = "P100_draw0_seed0"
#: The arms this experiment fits itself; every other arm is read from the reference.
EXPERIMENT_ARMS = {"agrifm_s2"}
#: Differences shown, as (label, arm a, arm b) for a minus b. The two arms must share draws and seeds.
PAIRS: list[tuple[str, str, str]] = [
    ("AgriFM - TerraMind", "agrifm_s2", "terramind_v1_large_s2s1"),
    ("AgriFM - THOR", "agrifm_s2", "thor_v1_large_s2s1"),
    ("AgriFM - Prithvi", "agrifm_s2", "prithvi_eo_v2_600_tl"),
    ("AgriFM - U-Net", "agrifm_s2", "unet_r18_scratch_s2s1"),
]

# The reference palette of the dataviz method: categorical slots in their validated order (the first three pass
# every check all-pairs on the light surface), chart chrome, and a blue to red diverging ramp with a grey midpoint.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MARKERS = ["o", "s", "D", "^", "v", "h", "P", "X"]
SURFACE, INK, INK_2, MUTED, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
DIVERGING = LinearSegmentedColormap.from_list("gain", ["#e34948", "#f0efec", "#2a78d6"])
SEQUENTIAL = LinearSegmentedColormap.from_list("level", ["#cde2fb", "#2a78d6", "#0d366b"])
#: Every fit is also scored per parcel, by a majority vote of its pixels (protocol D28), and reported beside the
#: pixel metrics.
METRICS = [("macro_f1", "Test Macro-F1"), ("miou", "Test mIoU"), ("parcel_macro_f1", "Test Macro-F1 per parcel")]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "font.size": 9.5, "legend.frameon": False, "legend.labelcolor": INK,
})


# ---------------------------------------------------------------------------------------------------------- data

def load(out: Path, cell: str = "P*_draw*_seed*", reference: bool = False
         ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """The summary (one row per fit), per-class test F1 (long), validation curves (long) and run facts. A
    ``reference`` folder is read without its ``summary.csv`` being rewritten."""
    from gfm4agri.benchmark.evaluation import f1_from_iou
    from gfm4agri.pipeline.runner import _row, summarise

    paths = sorted(out.glob(f"*/{cell}/results.json"))
    df = pd.DataFrame([_row(p) for p in paths]) if reference else summarise(out)
    classes, curves, support = [], [], {}
    facts = {"split": None, "chips": None, "commits": set(), "machines": set()}
    for path in paths:
        r = json.loads(path.read_text())
        key = {"arm": r["run"], "pct": r["label_budget"]["pct"], "draw": r["label_budget"]["draw_seed"],
               "seed": r["seed"]}
        for c in r["class_names"]:
            iou = r["test_metrics"].get(f"test/IoU_{c}")
            if iou is not None:
                classes.append({**key, "cls": c, "f1": f1_from_iou(iou)})
        if key["pct"] == df["pct"].max():
            support = {c: v["drawn"] for c, v in (r["label_budget"].get("support") or {}).items()}
        logs = sorted(path.parent.glob("logs/version_*/metrics.csv"))
        if logs:
            m = pd.read_csv(logs[-1])
            for col, name in (("val/loss", "val_loss"), ("val/F1_Score", "val_f1")):
                if col in m:
                    v = m.dropna(subset=[col]).groupby("epoch")[col].last()
                    curves += [{**key, "metric": name, "epoch": int(e), "value": float(x)} for e, x in v.items()]
        sp = r.get("split_protocol", {})
        facts["split"], facts["chips"] = sp.get("split"), sp.get("chips")
        prov = r.get("provenance", {})
        facts["commits"].add((prov.get("git_commit") or "")[:8])
        facts["machines"].add(prov.get("machine"))
    facts["support"] = support
    return df, pd.DataFrame(classes), pd.DataFrame(curves), facts


def arm_styles(arms: list[str]) -> dict[str, tuple[str, str, str]]:
    """Arm -> (label, colour, marker), in the legend order: ARMS first, then the rest."""
    order = [a for a in ARMS if a in arms] + sorted(set(arms) - set(ARMS))
    used = {slot for a, (_, slot) in ARMS.items() if a in arms}
    free = iter(s for s in range(1, len(SLOTS) + 1) if s not in used)
    out = {}
    for a in order:
        label, slot = ARMS.get(a, (a, None))
        slot = slot or next(free)
        out[a] = (label, SLOTS[slot - 1], MARKERS[slot - 1])
    return out


def paired(df: pd.DataFrame, a: str, b: str, metric: str) -> pd.Series:
    """``metric`` of ``a`` minus ``b``, fit by fit on the same budget, draw and seed."""
    piv = df.pivot_table(index=["pct", "draw", "seed"], columns="arm", values=metric)
    return (piv[a] - piv[b]).dropna() if a in piv and b in piv else pd.Series(dtype=float)


def pretty(cls: str) -> str:
    return cls.replace("_", " ")


# ------------------------------------------------------------------------------------------------------- figures

def _budget_axis(ax, budgets: list[float]) -> None:
    ax.set_xscale("log")
    ax.set_xticks(budgets, [f"{b:g}" for b in budgets])
    ax.minorticks_off()
    ax.set_xlabel("K, % of trainable parcels per class")


def _end_labels(ax, items: list[tuple[float, float, str, str]], gap: float) -> None:
    """Direct labels right of the line ends, pushed apart by at least ``gap`` in data units."""
    items = sorted(items, key=lambda t: t[1])
    ys = []
    for _, y, _, _ in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    shift = max(0.0, ys[-1] - ax.get_ylim()[1] + gap / 2) if ys else 0.0
    for (x, _, text, colour), y in zip(items, ys, strict=True):
        ax.plot([x * 1.03, x * 1.12], [y - shift, y - shift], color=colour, lw=2, clip_on=False)
        ax.annotate(text, (x * 1.14, y - shift), va="center", fontsize=9, color=INK, annotation_clip=False)


def fig_kshot(df: pd.DataFrame, styles: dict, path: Path) -> None:
    budgets = sorted(df["pct"].unique())
    fig, axes = plt.subplots(1, len(METRICS), figsize=(5.5 * len(METRICS), 4.4))
    n = len(styles)
    for ax, (metric, title) in zip(axes, METRICS, strict=True):
        ends = []
        for i, (arm, (label, colour, marker)) in enumerate(styles.items()):
            g = df[df["arm"] == arm]
            mean = g.groupby("pct")[metric].mean()
            jitter = np.exp((i - (n - 1) / 2) * 0.035)
            ax.scatter(g["pct"] * jitter, g[metric], s=16, color=colour, alpha=0.45, lw=0, zorder=2)
            ax.plot(mean.index, mean.values, color=colour, lw=2, marker=marker, ms=7, mec=SURFACE, mew=1.5,
                    zorder=3, label=label)
            ends.append((mean.index[-1], mean.values[-1], label, colour))
        _budget_axis(ax, budgets)
        ax.set_xlim(min(budgets) / 1.3, max(budgets) * 1.3)
        ax.set_title(title)
        lo, hi = ax.get_ylim()
        _end_labels(ax, [(max(budgets) * 1.3, y, t, c) for _, y, t, c in ends], gap=(hi - lo) * 0.07)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=min(n, 4), bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.02, "Lines: mean over draws and seeds. Dots: single fits.", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 0.9, 0.93))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_bars(df: pd.DataFrame, styles: dict, path: Path) -> None:
    """Test Macro-F1 per pixel and per parcel at K = 100 %, one bar per arm, AgriFM first."""
    d = df[df["pct"] == 100].groupby("arm")[["macro_f1", "parcel_macro_f1"]].mean()
    arms = [a for a in styles if a in d.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(arms) + 1.6), sharey=True)
    for ax, (metric, title) in zip(axes, (("macro_f1", "Test Macro-F1 per pixel"),
                                          ("parcel_macro_f1", "Test Macro-F1 per parcel")), strict=True):
        y = np.arange(len(arms))[::-1]
        vals = [d.loc[a, metric] for a in arms]
        ax.barh(y, vals, color=[styles[a][1] for a in arms], height=0.62)
        for yi, v in zip(y, vals, strict=True):
            if np.isfinite(v):
                ax.annotate(f"{v:.3f}", (v + 0.005, yi), va="center", fontsize=9, color=INK)
        ax.set_yticks(y, [styles[a][0] for a in arms])
        ax.set_xlim(0, max(v for v in vals if np.isfinite(v)) * 1.15)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_title(title)
    fig.text(0.01, -0.02, "K = 100 %, draw 0, seed 0, 45 epochs, checkpoint of lowest validation loss. "
             "Every arm but AgriFM from the main workflow's grid (results/kshot).", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_paired(df: pd.DataFrame, path: Path, metric: str = "macro_f1") -> None:
    budgets = sorted(df["pct"].unique(), reverse=True)
    fig, axes = plt.subplots(1, len(PAIRS), figsize=(3.4 * len(PAIRS) + 0.8, 3.9), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (label, a, b) in zip(axes[0], PAIRS, strict=True):
        d = paired(df, a, b, metric)
        for i, k in enumerate(budgets):
            v = d.xs(k, level="pct") if k in d.index.get_level_values("pct") else pd.Series(dtype=float)
            if v.empty:
                continue
            x = i + rng.uniform(-0.12, 0.12, len(v))
            ax.scatter(x, v, s=40, color=INK_2, alpha=0.75, lw=1.5, edgecolor=SURFACE, zorder=3)
            ax.hlines(v.mean(), i - 0.22, i + 0.22, color=INK, lw=2, zorder=4)
            ax.annotate(f"{v.mean():+.3f}", (i + 0.24, v.mean()), va="center", fontsize=8.5, color=INK)
        ax.axhline(0, color=BASELINE, lw=1.2, zorder=1)
        ax.set_xticks(range(len(budgets)), [f"K = {k:g} %" for k in budgets])
        ax.set_xlim(-0.6, len(budgets) - 0.2)
        ax.grid(axis="x", visible=False)
        ax.set_title(label)
    axes[0][0].set_ylabel(f"Difference in {dict(METRICS)[metric]}")
    fig.text(0.01, -0.03, "Dots: one draw and seed, both arms fit on the same parcels. Bar and value: the mean.",
             color=MUTED, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_validation(df: pd.DataFrame, curves: pd.DataFrame, styles: dict, path: Path) -> None:
    budgets = sorted(df["pct"].unique(), reverse=True)
    fig, axes = plt.subplots(len(budgets), 2, figsize=(10, 2.6 * len(budgets) + 0.6), sharex=True, squeeze=False)
    for row, k in zip(axes, budgets, strict=True):
        for ax, (metric, title) in zip(row, (("val_loss", "Validation loss"), ("val_f1", "Validation Macro-F1")), strict=True):
            for arm, (label, colour, marker) in styles.items():
                c = curves[(curves["arm"] == arm) & (curves["pct"] == k) & (curves["metric"] == metric)]
                if c.empty:
                    continue
                mean = c.groupby("epoch")["value"].mean()
                ax.plot(mean.index, mean.values, color=colour, lw=2, label=label, zorder=2)
                kept = df[(df["arm"] == arm) & (df["pct"] == k)]["ckpt_epoch"].dropna().astype(int)
                kept = kept[kept.isin(mean.index)]
                ax.scatter(kept, mean.loc[kept], s=46, marker=marker, color=colour, edgecolor=SURFACE, lw=1.5,
                           zorder=3)
            ax.set_title(f"{title}, K = {k:g} %")
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=min(len(styles), 4),
               bbox_to_anchor=(0.5, 0.04))
    fig.text(0.01, 0.0, "Lines: mean over draws and seeds. Markers: the epoch of lowest validation loss of each "
             "fit, the checkpoint tested.", color=MUTED, fontsize=8.5)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _heat(ax, data: pd.DataFrame, cmap, vmin: float, vmax: float, fmt: str):
    """A heatmap with its values written in; NaN cells stay blank with a dash."""
    cmap = cmap.copy()
    cmap.set_bad(SURFACE)
    im = ax.imshow(np.ma.masked_invalid(data.values), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(data.values):
        if not np.isfinite(v):
            ax.text(j, i, "-", ha="center", va="center", fontsize=7.5, color=MUTED)
            continue
        # White text on the dark end of the scale: both ends of a diverging one, the top of a sequential one.
        t = (v - vmin) / (vmax - vmin)
        dark = abs(2 * t - 1) > 0.6 if vmin < 0 < vmax else t > 0.55
        v = v if abs(v) >= 0.005 else 0.0          # no "-0.00"
        ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=7.5, color=SURFACE if dark else INK)
    ax.set_xticks(range(data.shape[1]), data.columns)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return im


def fig_per_class(classes: pd.DataFrame, styles: dict, support: dict, path: Path) -> None:
    order = sorted(classes["cls"].unique(), key=lambda c: -support.get(c, 0))
    budgets = sorted(classes["pct"].unique(), reverse=True)
    mean = classes.groupby(["arm", "cls", "pct"])["f1"].mean()
    if PAIRS:
        # A class with F1 zero in both arms has no difference to show: it is left blank.
        panels = [(label, (mean[a] - mean[b]).where((mean[a] >= 0.005) | (mean[b] >= 0.005)).unstack("pct"))
                  for label, a, b in PAIRS]
        lim = max(np.nanmax(np.abs(p.values)) for _, p in panels)
        cmap, vmin, vmax, fmt, cbar = DIVERGING, -lim, lim, "+.2f", "Difference in test F1"
    else:
        panels = [(styles[a][0], mean[a].unstack("pct")) for a in styles if a in mean.index.get_level_values(0)]
        cmap, vmin, vmax, fmt, cbar = SEQUENTIAL, 0.0, 1.0, ".2f", "Test F1"
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels) + 3.4, 0.3 * len(order) + 1.6),
                             sharey=True, squeeze=False)
    for ax, (label, p) in zip(axes[0], panels, strict=True):
        p = p.reindex(index=order, columns=budgets)
        p.columns = [f"{k:g} %" for k in budgets]
        im = _heat(ax, p, cmap, vmin, vmax, fmt)
        ax.set_title(label)
    axes[0][0].set_yticks(range(len(order)),
                          [f"{pretty(c)} ({support[c]:,})" if c in support else pretty(c) for c in order])
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.6, label=cbar)
    fig.text(0.01, 0.0, "Mean over draws and seeds. Classes by training parcels at the largest K, in brackets; "
             "columns are K." + (" Dash: F1 zero in both arms." if PAIRS else ""), color=MUTED, fontsize=8.5)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_per_class_arms(classes: pd.DataFrame, styles: dict, support: dict, path: Path, k: float = 100) -> None:
    """Per-class test F1 per pixel at budget ``k``, one column per arm."""
    order = sorted(classes["cls"].unique(), key=lambda c: -support.get(c, 0))
    mean = classes[classes["pct"] == k].groupby(["cls", "arm"])["f1"].mean().unstack("arm")
    arms = [a for a in styles if a in mean.columns]
    data = mean.reindex(index=order, columns=arms)
    data.columns = [styles[a][0].replace(", ", ",\n").replace(" + ", "\n+ ") for a in arms]
    fig, ax = plt.subplots(figsize=(1.15 * len(arms) + 4.2, 0.3 * len(order) + 1.9))
    im = _heat(ax, data, SEQUENTIAL, 0.0, 1.0, ".2f")
    ax.set_yticks(range(len(order)), [f"{pretty(c)} ({support[c]:,})" if c in support else pretty(c) for c in order])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labelsize=8.5)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Test F1 per pixel")
    fig.text(0.01, 0.0, f"K = {k:g} %, draw 0, seed 0. Classes by training parcels, in brackets.",
             color=MUTED, fontsize=8.5)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_per_class_diff(classes: pd.DataFrame, support: dict, path: Path, k: float = 100, clip: float = 0.25) -> None:
    """Per-class test F1 of the first arm of each pair minus the second at budget ``k``, one column per pair. The
    colour saturates at +-``clip``; the value written in each cell is not clipped."""
    order = sorted(classes["cls"].unique(), key=lambda c: -support.get(c, 0))
    mean = classes[classes["pct"] == k].groupby(["cls", "arm"])["f1"].mean().unstack("arm")
    cols = {}
    for label, a, b in PAIRS:
        both_zero = (mean[a] < 0.005) & (mean[b] < 0.005)
        cols[label.replace(" - ", "\nminus ")] = (mean[a] - mean[b]).where(~both_zero)
    data = pd.DataFrame(cols).reindex(order)
    fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 4.6, 0.3 * len(order) + 1.9))
    im = _heat(ax, data, DIVERGING, -clip, clip, "+.2f")
    ax.set_yticks(range(len(order)), [f"{pretty(c)} ({support[c]:,})" if c in support else pretty(c) for c in order])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labelsize=8.5)
    fig.colorbar(im, ax=ax, shrink=0.6, extend="both", label="Difference in test F1 per pixel")
    fig.text(0.01, 0.0, f"K = {k:g} %, draw 0, seed 0. Colour clipped at +-{clip:g}; the values are not. "
             "Dash: F1 zero in both arms.", color=MUTED, fontsize=8.5)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------------------------------------------------- tables

def checkpoint_gap(df: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    """Per fit, validation Macro-F1 at the checkpoint kept (lowest validation loss), at its best epoch and at the
    last epoch: how much the checkpoint criterion leaves on the table."""
    rows = []
    for (arm, pct, draw, seed), g in curves[curves["metric"] == "val_f1"].groupby(["arm", "pct", "draw", "seed"]):
        s = g.set_index("epoch")["value"]
        ck = df[(df["arm"] == arm) & (df["pct"] == pct) & (df["draw"] == draw) & (df["seed"] == seed)]["ckpt_epoch"]
        if ck.empty or pd.isna(ck.iloc[0]) or int(ck.iloc[0]) not in s.index:
            continue
        rows.append({"arm": arm, "pct": pct, "ckpt": s[int(ck.iloc[0])], "best": s.max(), "last": s[s.index.max()]})
    return pd.DataFrame(rows)


def tables(df: pd.DataFrame, styles: dict, facts: dict, curves: pd.DataFrame | None = None) -> str:
    budgets = sorted(df["pct"].unique(), reverse=True)
    head = "| Arm | " + " | ".join(f"K = {k:g} %" for k in budgets) + " |\n|---|" + "---|" * len(budgets) + "\n"
    out = []
    for metric, title in METRICS:
        rows = []
        for arm, (label, _, _) in styles.items():
            g = df[df["arm"] == arm].groupby("pct")[metric]
            m, s, n = g.mean(), g.std(), g.count()
            rows.append(f"| {label} | " + " | ".join(
                f"{m[k]:.3f} +- {s[k]:.3f} ({n[k]})" if n.get(k, 0) > 1 else
                (f"{m[k]:.3f}" if k in m else "") for k in budgets) + " |")
        one = df.groupby(["arm", "pct"])[metric].count().max() <= 1
        out.append(f"**{title}**" + (", one fit per cell" if one else ", mean +- standard deviation (fits)")
                   + f"\n\n{head}" + "\n".join(rows))
    if PAIRS:
        rows = []
        for label, a, b in PAIRS:
            d = paired(df, a, b, "macro_f1")
            cells = []
            for k in budgets:
                v = d.xs(k, level="pct") if k in d.index.get_level_values("pct") else pd.Series(dtype=float)
                cells.append(f"{v.mean():+.3f} +- {v.std():.3f} ({(v > 0).sum()}/{len(v)})" if len(v) > 1 else
                             (f"{v.iloc[0]:+.3f}" if len(v) else ""))
            rows.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("**Difference in test Macro-F1**, first arm minus second, same draw and seed\n\n"
                   + head.replace("| Arm |", "| Pair |") + "\n".join(rows))
    rows = []
    for arm, (label, _, _) in styles.items():
        cells = []
        for k in budgets:
            g = df[(df["arm"] == arm) & (df["pct"] == k)].sort_values(["draw", "seed"])
            cells.append(", ".join(str(int(e)) for e in g["ckpt_epoch"].dropna()) + " / "
                         + ", ".join(str(int(e)) for e in g["best_val_f1_epoch"].dropna()))
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append("**Epochs**, per fit: the checkpoint (lowest validation loss) / the highest validation Macro-F1\n\n"
               + head + "\n".join(rows))
    gap = checkpoint_gap(df, curves) if curves is not None and not curves.empty else pd.DataFrame()
    if not gap.empty:
        m = gap.groupby(["arm", "pct"])[["ckpt", "best", "last"]].mean()
        rows = []
        for arm, (label, _, _) in styles.items():
            rows.append(f"| {label} | " + " | ".join(
                f"{m.loc[(arm, k), 'ckpt']:.3f} / {m.loc[(arm, k), 'best']:.3f} / {m.loc[(arm, k), 'last']:.3f}"
                if (arm, k) in m.index else "" for k in budgets) + " |")
        out.append("**Validation Macro-F1** at the checkpoint / the best epoch / the last epoch, mean over fits\n\n"
                   + head + "\n".join(rows))
    budget = df.groupby("pct")[["train_chips", "parcels"]].first().sort_index(ascending=False)
    chips = facts.get("chips") or {}
    out.append("**Run**\n\n"
               f"* Split {facts.get('split')}: {chips.get('training')} training, {chips.get('validation')} "
               f"validation, {chips.get('test')} test chips.\n"
               + "".join(f"* K = {k:g} %: {int(r.train_chips)} training chips, {int(r.parcels):,} parcels "
                         "(draw 0).\n" for k, r in budget.iterrows())
               + "".join(f"* {label}: {len(g)} fit(s), {g['fit_h'].sum():.2f} GPU hours"
                         f"; commit {', '.join(sorted(str(c)[:8] for c in g['git_commit'].dropna().unique()))}.\n"
                         for label, g in (("This experiment", df[df["arm"].isin(EXPERIMENT_ARMS)]),
                                          ("Reference cells (results/kshot)", df[~df["arm"].isin(EXPERIMENT_ARMS)]))
                         if len(g))
               + f"* In all {len(df)} fits, {df['fit_h'].sum():.1f} GPU hours of fitting; machines "
               f"{', '.join(sorted(m for m in facts['machines'] if m))}; commits "
               f"{', '.join(sorted(c for c in facts['commits'] if c))}.")
    return "\n\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chips", required=True, help="the chip set's name, e.g. EE_2021_mini")
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    args = ap.parse_args()

    from gfm4agri.pipeline.config import load_experiment

    name = load_experiment(HERE / "experiment.yaml")["name"]
    results = REPO / "results" / name / args.chips
    df, classes, curves, facts = load(results)
    if df.empty:
        raise SystemExit(f"no finished fits in {results}")
    ref = REPO / "results" / REFERENCE / args.chips
    if ref.is_dir():
        rdf, rclasses, rcurves, rfacts = load(ref, cell=REFERENCE_CELL, reference=True)
        df = pd.concat([df, rdf], ignore_index=True)
        classes = pd.concat([classes, rclasses], ignore_index=True)
        curves = pd.concat([curves, rcurves], ignore_index=True)
        facts["machines"] |= rfacts["machines"]
        facts["commits"] |= rfacts["commits"]
    styles = arm_styles(sorted(df["arm"].unique()))
    args.out.mkdir(parents=True, exist_ok=True)
    fig_bars(df, styles, args.out / "macro_f1.png")
    if not curves.empty:
        fig_validation(df, curves, styles, args.out / "validation_curves.png")
    present = set(classes["arm"]) if not classes.empty else set()
    PAIRS[:] = [p for p in PAIRS if p[1] in present and p[2] in present]
    if not classes.empty:
        fig_per_class_arms(classes, styles, facts["support"], args.out / "per_class_f1.png")
        if PAIRS:
            fig_per_class_diff(classes, facts["support"], args.out / "per_class_diff.png")
    text = tables(df, styles, facts, curves)
    (args.out / "tables.md").write_text(text)
    print(text)
    print(f"figures and tables in {args.out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
