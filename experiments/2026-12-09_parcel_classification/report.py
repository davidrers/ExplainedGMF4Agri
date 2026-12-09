"""Figures and tables of the parcel classification experiment, for its REPORT.md.

Reads ``results/2026-12-09_parcel_classification/<chip set>/`` and, for the same chip set, the crop-only workflow's
cells (``results/kshot/<chip set>/``, seed 0, majority vote per parcel) and the two-head workflow's
(``results/2026-11-09_borders_all_arms/<chip set>/``). Writes into ``figures/`` beside this file:

* ``parcel_by_k.png``: parcel Macro-F1 against K per arm, the classification head (every seed and their mean) beside
  the crop-only majority vote;
* ``difference.png``: classification head minus crop-only vote per arm and K (seed 0, and the seed range);
* ``ranking.png``: the classification head of every arm in one panel, mean and range over the seeds;
* ``size_bins.png``: parcel Macro-F1 by parcel size, classification head (seed 0) against crop-only vote, at
  K = 100 and 5 %;
* ``per_class_difference.png``: per-class F1, classification head minus crop-only vote, seed 0, per K;
* ``validation_curves.png``: validation loss and Macro-F1 per epoch (seed 0), with the checkpoint epochs;
* ``tables.md``: the tables of REPORT.md.

    poetry run python experiments/2026-12-09_parcel_classification/report.py --chips EE_2021_rev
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

NAME = "2026-12-09_parcel_classification"
#: Arm -> (label, colour slot, crop-only arm, two-head arm).
ARMS = {
    "terramind_v1_large_s2s1": ("TerraMind v1 L", 0, "terramind_v1_large_s2s1", "terramind_v1_large_s2s1"),
    "thor_v1_large_s2s1": ("THOR v1 L", 1, "thor_v1_large_s2s1", "thor_v1_large_s2s1"),
    "prithvi_eo_v2_600_tl": ("Prithvi-EO-2.0 600M", 2, "prithvi_eo_v2_600_tl", "prithvi_eo_v2_600_tl"),
    "tessera_v2_medium": ("TESSERA v2 M", 3, "tessera_v2_medium", "tessera_v2_medium"),
    "alphaearth_v1": ("AlphaEarth v1", 4, "alphaearth_v1", "alphaearth_v1"),
    "mlp_raw_s2s1": ("Raw S2 + S1 (baseline)", 6, "unet_r18_scratch_s2s1", "unet_b7_s2s1"),
}
KS = [5, 20, 100]
#: Parcel size bins on the pixels a parcel has in the test chips (1 px = 0.01 ha).
SIZE_BINS = [(0, 50, "< 0.5 ha"), (50, 100, "0.5-1 ha"), (100, 200, "1-2 ha"), (200, 500, "2-5 ha"),
             (500, 10 ** 9, "> 5 ha")]

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MARKERS = ["o", "s", "D", "^", "v", "h", "P", "X"]
SURFACE, INK, INK_2, MUTED, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
DIVERGING = LinearSegmentedColormap.from_list("gain", ["#e34948", "#f0efec", "#2a78d6"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "font.size": 9.5, "legend.frameon": False, "legend.labelcolor": INK,
})


# ---------------------------------------------------------------------------------------------------------- data

def load(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One row per fit of this experiment, its validation curves (long), and the per-class F1 per fit."""
    rows, curves, per_class = [], [], {}
    for f in sorted(out.glob("*/P*_draw*_seed*/results.json")):
        r = json.loads(f.read_text())
        m = r["parcel_metrics"]
        key = (r["run"], r["label_budget"]["pct"], r["seed"])
        rows.append({"arm": r["run"], "pct": r["label_budget"]["pct"], "seed": r["seed"],
                     "macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "kappa": m["kappa"],
                     "n_test": m["n_parcels"], "n_train": r["n_parcels"]["train_drawn"],
                     "best_epoch": r["best_epoch"], "best_val_macro_f1": r["best_val_macro_f1"],
                     "params": r["params"], "fit_s": r["fit_seconds"], "cell": str(f.parent)})
        per_class[key] = m["per_class_f1"]
        for h in r["history"]:
            curves.append({"arm": r["run"], "pct": r["label_budget"]["pct"], "seed": r["seed"], **h})
    return pd.DataFrame(rows), pd.DataFrame(curves), per_class


def reference(root: Path, arm: str, pct) -> dict | None:
    f = root / arm / f"P{pct:g}_draw0_seed0" / "results.json"
    return json.loads(f.read_text()) if f.exists() else None


def crop_only_votes(chips: Path, cell: Path, class_names: list[str], cache: Path) -> pd.DataFrame | None:
    """The crop-only fit's majority vote per test parcel (``parcel_id``, ``ref``, ``pred``), cached."""
    from gfm4agri.benchmark.parcel_metrics import chip_votes, pool_votes, read_parcels

    if cache.exists():
        return pd.read_parquet(cache)
    pred_f = cell / "predictions_test.npz"
    if not pred_f.exists():
        return None
    d = np.load(pred_f)
    n = len(class_names)
    parts = [chip_votes(p, m, read_parcels(chips / "chips", str(c)), n)
             for c, p, m in zip(d["ids"], d["pred"], d["mask"], strict=True)]
    ids, votes, ref = pool_votes(parts, n)
    df = pd.DataFrame({"parcel_id": ids, "ref": ref, "pred": votes.argmax(1)})
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


def macro_f1(ref: np.ndarray, pred: np.ndarray, n: int) -> float:
    cm = np.bincount(ref * n + pred, minlength=n * n).reshape(n, n).astype(float)
    tp = np.diag(cm)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    present = denom > 0
    return float(np.mean(2 * tp[present] / denom[present])) if present.any() else float("nan")


# ------------------------------------------------------------------------------------------------------- figures

def _style(arm: str) -> dict:
    lab, slot = ARMS[arm][0], ARMS[arm][1]
    return {"color": SLOTS[slot], "marker": MARKERS[slot], "label": lab}


def fig_by_k(df: pd.DataFrame, refs: pd.DataFrame, path: Path) -> None:
    arms = [a for a in ARMS if a in set(df["arm"])]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharey=True)
    for ax, arm in zip(axes.ravel(), arms):
        s = _style(arm)
        d = df[df["arm"] == arm]
        m = d.groupby("pct")["macro_f1"].mean().reindex(KS)
        ax.plot(range(3), m.values, color=s["color"], marker=s["marker"], lw=2, label="classification head")
        for _, r in d.iterrows():
            ax.scatter(KS.index(r["pct"]), r["macro_f1"], color=s["color"], s=12, alpha=0.5, zorder=3)
        rr = refs[refs["arm"] == arm].set_index("pct").reindex(KS)
        ax.plot(range(3), rr["crop_only"].values, color=INK_2, ls="--", marker="o", mfc="white", lw=1.4,
                label="crop-only, majority vote")
        ax.set_title(s["label"])
        ax.set_xticks(range(3), [f"{k} %" for k in KS])
        ax.legend(loc="lower right", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Test Macro-F1 per parcel")
    fig.suptitle("One prediction per parcel against segmentation and a majority vote", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_difference(df: pd.DataFrame, refs: pd.DataFrame, path: Path) -> None:
    arms = [a for a in ARMS if a in set(df["arm"])]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.26
    shades = {5: 0.45, 20: 0.7, 100: 1.0}
    for i, arm in enumerate(arms):
        d = df[df["arm"] == arm]
        for j, k in enumerate(KS):
            ref = refs[(refs["arm"] == arm) & (refs["pct"] == k)]["crop_only"]
            if ref.empty or np.isnan(ref.iloc[0]):
                continue
            dd = d[d["pct"] == k].set_index("seed")["macro_f1"] - ref.iloc[0]
            if dd.empty:
                continue
            x = i + (j - 1) * w
            v0 = dd.get(0, dd.mean())
            ax.bar(x, v0, w * 0.9, color=SLOTS[ARMS[arm][1]], alpha=shades[k])
            ax.plot([x, x], [dd.min(), dd.max()], color=INK, lw=1)
    ax.axhline(0, color=INK_2, lw=1)
    ax.set_xticks(range(len(arms)), [ARMS[a][0] for a in arms], fontsize=8.5)
    ax.set_ylabel("Classification minus vote\n(parcel Macro-F1)")
    ax.set_title("Per arm, bars left to right K = 5, 20, 100 %: seed 0, line the range over seeds 0 to 2")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ranking(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for arm in [a for a in ARMS if a in set(df["arm"])]:
        s = _style(arm)
        g = df[df["arm"] == arm].groupby("pct")["macro_f1"]
        m, lo, hi = (g.mean().reindex(KS), g.min().reindex(KS), g.max().reindex(KS))
        ax.plot(range(3), m.values, color=s["color"], marker=s["marker"], lw=2, label=s["label"])
        ax.fill_between(range(3), lo.values, hi.values, color=s["color"], alpha=0.15, lw=0)
    ax.set_xticks(range(3), [f"{k} %" for k in KS])
    ax.set_xlabel("Label budget K")
    ax.set_ylabel("Test Macro-F1 per parcel")
    ax.set_title("Every arm under the same classification head")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_size_bins(sizes: pd.DataFrame, path: Path) -> None:
    arms = [a for a in ARMS if a in set(sizes["arm"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, k in zip(axes, [100, 5]):
        d = sizes[sizes["pct"] == k]
        for arm in arms:
            s = _style(arm)
            e = d[d["arm"] == arm].set_index("bin").reindex([b[2] for b in SIZE_BINS])
            ax.plot(range(len(SIZE_BINS)), e["head"].values, color=s["color"], marker=s["marker"], lw=2,
                    label=s["label"])
            ax.plot(range(len(SIZE_BINS)), e["vote"].values, color=s["color"], ls="--", lw=1.2, alpha=0.8)
        ax.set_xticks(range(len(SIZE_BINS)), [b[2] for b in SIZE_BINS], fontsize=8.5)
        ax.set_title(f"K = {k} %: solid classification head, dashed crop-only vote")
        ax.set_xlabel("Parcel area in the test chips")
    axes[0].set_ylabel("Test Macro-F1 per parcel")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_per_class(per_class: dict, refs_pc: dict, class_names: list[str], path: Path) -> None:
    arms = [a for a in ARMS if any(k[0] == a for k in per_class)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), sharey=True)
    for ax, k in zip(axes, KS):
        mat = np.full((len(class_names), len(arms)), np.nan)
        for j, arm in enumerate(arms):
            a, b = per_class.get((arm, k, 0)), refs_pc.get((arm, k))
            if a is None or b is None:
                continue
            for i, c in enumerate(class_names):
                if a.get(c) is not None and b.get(c) is not None:
                    mat[i, j] = a[c] - b[c]
        im = ax.imshow(mat, cmap=DIVERGING, vmin=-0.4, vmax=0.4, aspect="auto")
        ax.set_xticks(range(len(arms)), [ARMS[a][0] for a in arms], rotation=60, ha="right", fontsize=8)
        ax.set_title(f"K = {k} %")
        ax.grid(False)
    axes[0].set_yticks(range(len(class_names)), class_names, fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.6, label="F1, classification head minus crop-only vote")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_curves(curves: pd.DataFrame, df: pd.DataFrame, path: Path) -> None:
    c0 = curves[curves["seed"] == 0]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for j, k in enumerate(KS):
        for arm in [a for a in ARMS if a in set(c0["arm"])]:
            s = _style(arm)
            d = c0[(c0["arm"] == arm) & (c0["pct"] == k)]
            axes[0, j].plot(d["epoch"], d["val_loss"], color=s["color"], lw=1.5, label=s["label"])
            axes[1, j].plot(d["epoch"], d["val_macro_f1"], color=s["color"], lw=1.5)
            b = df[(df["arm"] == arm) & (df["pct"] == k) & (df["seed"] == 0)]["best_epoch"]
            if not b.empty:
                e = int(b.iloc[0])
                row = d[d["epoch"] == e]
                axes[1, j].scatter(e, row["val_macro_f1"], color=s["color"], s=25, zorder=3, edgecolor="white")
        axes[0, j].set_title(f"K = {k} %")
        axes[1, j].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Validation loss")
    axes[1, 0].set_ylabel("Validation Macro-F1 per parcel\n(dot: checkpoint)")
    axes[0, 2].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--chips", default="EE_2021_rev")
    args = p.parse_args()
    chips = REPO / "data" / "eurocrops_chips" / args.chips
    out = REPO / "results" / NAME / args.chips
    figs = HERE / "figures"
    figs.mkdir(exist_ok=True)
    df, curves, per_class = load(out)
    if df.empty:
        raise SystemExit(f"no finished cells under {out}")
    crop_root, two_root = REPO / "results" / "kshot" / args.chips, REPO / "results" / "2026-11-09_borders_all_arms" / args.chips
    class_names = json.loads(next(out.glob("*/P*/results.json")).read_text())["class_names"]

    ref_rows, refs_pc = [], {}
    for arm, (_, _, co, th) in ARMS.items():
        for k in KS:
            a, b = reference(crop_root, co, k), reference(two_root, th, k)
            ref_rows.append({"arm": arm, "pct": k,
                             "crop_only": a["parcel_metrics"]["macro_f1"] if a else np.nan,
                             "crop_only_acc": a["parcel_metrics"]["accuracy"] if a else np.nan,
                             "crop_only_kappa": a["parcel_metrics"]["kappa"] if a else np.nan,
                             "crop_only_n": a["parcel_metrics"]["n_parcels"] if a else np.nan,
                             "crop_only_pixel": a["test_metrics"].get("test/Multiclass_F1_Score",
                                                                      a["test_metrics"].get("macro_f1"))
                             if a and "test_metrics" in a else np.nan,
                             "two_head": b["parcel_metrics"]["macro_f1"] if b else np.nan})
            if a:
                refs_pc[(arm, k)] = a["parcel_metrics"]["per_class_f1"]
    refs = pd.DataFrame(ref_rows)

    fig_by_k(df, refs, figs / "parcel_by_k.png")
    fig_difference(df, refs, figs / "difference.png")
    fig_ranking(df, figs / "ranking.png")
    fig_per_class(per_class, refs_pc, class_names, figs / "per_class_difference.png")
    fig_curves(curves, df, figs / "validation_curves.png")

    # parcel size: the head's seed-0 predictions against the crop-only vote, on the parcels both scored
    size_rows, overlap = [], []
    n = len(class_names)
    for arm, (_, _, co, _) in ARMS.items():
        for k in (100, 5):
            cell = out / arm / f"P{k}_draw0_seed0"
            if not (cell / "predictions_test.npz").exists():
                continue
            h = np.load(cell / "predictions_test.npz")
            head = pd.DataFrame({"parcel_id": h["parcel_id"], "ref": h["ref"], "head": h["pred"].astype(int),
                                 "npix": h["npix"]})
            vote = crop_only_votes(chips, crop_root / co / f"P{k}_draw0_seed0", class_names,
                                   out / "_reference_votes" / f"{co}_P{k}.parquet")
            if vote is None:
                continue
            j = head.merge(vote.rename(columns={"ref": "ref_vote", "pred": "vote"}), on="parcel_id", how="outer",
                           indicator=True)
            overlap.append({"arm": arm, "pct": k, "head_only": int((j["_merge"] == "left_only").sum()),
                            "vote_only": int((j["_merge"] == "right_only").sum()),
                            "both": int((j["_merge"] == "both").sum()),
                            "ref_agree": bool((j.loc[j["_merge"] == "both", "ref"]
                                               == j.loc[j["_merge"] == "both", "ref_vote"]).all())})
            j = j[j["_merge"] == "both"]
            for lo, hi, lab in SIZE_BINS:
                b = j[(j["npix"] >= lo) & (j["npix"] < hi)]
                size_rows.append({"arm": arm, "pct": k, "bin": lab, "parcels": len(b),
                                  "head": macro_f1(b["ref"].to_numpy(int), b["head"].to_numpy(int), n),
                                  "vote": macro_f1(b["ref"].to_numpy(int), b["vote"].to_numpy(int), n)})
    sizes = pd.DataFrame(size_rows)
    if not sizes.empty:
        fig_size_bins(sizes, figs / "size_bins.png")

    # tables
    g = df.groupby(["arm", "pct"])
    agg = g.agg(mean=("macro_f1", "mean"), lo=("macro_f1", "min"), hi=("macro_f1", "max"),
                acc=("accuracy", "mean"), kappa=("kappa", "mean"), n_test=("n_test", "first"),
                n_train=("n_train", "first"), epoch=("best_epoch", lambda s: "/".join(str(int(v)) for v in s)),
                fit_s=("fit_s", "mean"), params=("params", "first")).reset_index()
    seed0 = df[df["seed"] == 0].set_index(["arm", "pct"])["macro_f1"]
    agg = agg.merge(refs, on=["arm", "pct"], how="left")
    lines = ["# Tables, parcel classification", "",
             "## Test Macro-F1 per parcel: classification head (mean of seeds 0 to 2, range) against the crop-only "
             "majority vote (seed 0) and the two-head workflow's crop head (seed 0)", "",
             "| Arm | K | Head, mean (range) | Head, seed 0 | Crop-only vote | Head seed 0 minus vote | Two-head vote |",
             "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for k in [100, 20, 5]:
            r = agg[(agg["arm"] == arm) & (agg["pct"] == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            s0 = seed0.get((arm, k), np.nan)
            lines.append(f"| {ARMS[arm][0]} | {k} % | {r['mean']:.3f} ({r['lo']:.3f} to {r['hi']:.3f}) | {s0:.3f} | "
                         f"{r['crop_only']:.3f} | {s0 - r['crop_only']:+.3f} | {r['two_head']:.3f} |")
    lines += ["", "## Accuracy and kappa per parcel (head: mean of seeds; crop-only: seed 0)", "",
              "| Arm | K | Head accuracy | Vote accuracy | Head kappa | Vote kappa |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        for k in [100, 20, 5]:
            r = agg[(agg["arm"] == arm) & (agg["pct"] == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            lines.append(f"| {ARMS[arm][0]} | {k} % | {r['acc']:.3f} | {r['crop_only_acc']:.3f} | {r['kappa']:.3f} | "
                         f"{r['crop_only_kappa']:.3f} |")
    lines += ["", "## Fits: training and test parcels, checkpoint epochs (seeds 0/1/2), mean fit time, head size", "",
              "| Arm | K | Training parcels | Test parcels (crop-only) | Checkpoint epochs | Fit (s) | Parameters |",
              "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for k in [100, 20, 5]:
            r = agg[(agg["arm"] == arm) & (agg["pct"] == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            lines.append(f"| {ARMS[arm][0]} | {k} % | {int(r['n_train'])} | {int(r['n_test'])} "
                         f"({r['crop_only_n']:.0f}) | {r['epoch']} | {r['fit_s']:.0f} | {r['params'] / 1e6:.2f} M |")
    if not sizes.empty:
        lines += ["", "## Macro-F1 per parcel by parcel size, seed 0: head / vote", "",
                  "| Arm | K | " + " | ".join(b[2] for b in SIZE_BINS) + " |", "|---|---|" + "---|" * len(SIZE_BINS)]
        for arm in ARMS:
            for k in (100, 5):
                e = sizes[(sizes["arm"] == arm) & (sizes["pct"] == k)].set_index("bin")
                if e.empty:
                    continue
                cells = [f"{e.loc[b[2], 'head']:.3f} / {e.loc[b[2], 'vote']:.3f}" for b in SIZE_BINS]
                lines.append(f"| {ARMS[arm][0]} | {k} % | " + " | ".join(cells) + " |")
        cnt = sizes[(sizes["arm"] == "tessera_v2_medium") & (sizes["pct"] == 100)]
        if not cnt.empty:
            lines += ["", "Parcels per bin: " + ", ".join(f"{r['bin']} {r['parcels']}" for _, r in cnt.iterrows())]
        lines += ["", "Parcel sets, head against crop-only vote: "
                  + "; ".join(f"{o['arm']} {o['pct']} %: both {o['both']}, head only {o['head_only']}, vote only "
                              f"{o['vote_only']}, same reference {o['ref_agree']}" for o in overlap)]
    (figs / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
