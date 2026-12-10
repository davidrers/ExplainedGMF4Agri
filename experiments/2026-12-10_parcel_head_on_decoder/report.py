"""Figures and tables of the parcel-head-on-decoder experiment, for its REPORT.md.

Reads ``results/2026-12-10_parcel_head_on_decoder/<chip set>/`` (seed 0) and, for the same chip set:

* the crop-only workflow (``results/kshot/<chip set>/``, seed 0): its majority vote per parcel, the reference;
* the earlier parcel experiment (``results/2026-12-09_parcel_classification/<chip set>/``): the same parcel head
  without a decoder (seed 0 and the mean of seeds 0 to 2), and the 10 m arms, whose crop-only pipeline has no decoder,
  so that run is their "same pipeline, new head";
* the two-head workflow (``results/2026-11-09_borders_all_arms/<chip set>/``, seed 0).

Writes into ``figures/`` beside this file: ``by_k.png``, ``difference.png``, ``ranking.png``, ``size_bins.png``,
``per_class_difference.png``, ``validation_curves.png`` and ``tables.md``.

    poetry run python experiments/2026-12-10_parcel_head_on_decoder/report.py --chips EE_2021_rev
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

NAME = "2026-12-10_parcel_head_on_decoder"
EARLIER = "2026-12-09_parcel_classification"
#: Arm of this run -> (label, colour slot, crop-only arm, earlier parcel arm without decoder, two-head arm).
ARMS = {
    "terramind_v1_large_s2s1": ("TerraMind v1 L", 0, "terramind_v1_large_s2s1", "terramind_v1_large_s2s1",
                                "terramind_v1_large_s2s1"),
    "thor_v1_large_s2s1": ("THOR v1 L", 1, "thor_v1_large_s2s1", "thor_v1_large_s2s1", "thor_v1_large_s2s1"),
    "prithvi_eo_v2_600_tl": ("Prithvi-EO-2.0 600M", 2, "prithvi_eo_v2_600_tl", "prithvi_eo_v2_600_tl",
                             "prithvi_eo_v2_600_tl"),
    "unet_r18_scratch_s2s1": ("U-Net from scratch (baseline)", 6, "unet_r18_scratch_s2s1", "mlp_raw_s2s1",
                              "unet_b7_s2s1"),
}
#: The 10 m arms, from the earlier run (their crop-only pipeline has no decoder).
TEN_M = {"tessera_v2_medium": ("TESSERA v2 M (earlier run)", 3), "alphaearth_v1": ("AlphaEarth v1 (earlier run)", 4)}
KS = [5, 20, 100]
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

def load(out: Path, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, curves, per_class = [], [], {}
    for f in sorted(out.glob(f"*/P*_draw0_seed{seed}/results.json")):
        r = json.loads(f.read_text())
        m, k = r["parcel_metrics"], r["label_budget"]["pct"]
        rows.append({"arm": r["run"], "pct": k, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                     "kappa": m["kappa"], "n_test": m["n_parcels"], "n_train": r["n_parcels"]["train_drawn"],
                     "best_epoch": r["best_epoch"], "best_val_macro_f1": r["best_val_macro_f1"],
                     "trainable": r["params"]["trainable_total"], "fit_h": r["fit_seconds"] / 3600,
                     "attempt": r.get("attempt", 1)})
        per_class[(r["run"], k)] = m["per_class_f1"]
        for h in r["history"]:
            curves.append({"arm": r["run"], "pct": k, **h})
    return pd.DataFrame(rows), pd.DataFrame(curves), per_class


def results(root: Path, arm: str, pct, seed: int = 0) -> dict | None:
    f = root / arm / f"P{pct:g}_draw0_seed{seed}" / "results.json"
    return json.loads(f.read_text()) if f.exists() else None


def crop_only_votes(chips: Path, cell: Path, class_names: list[str], caches: list[Path]) -> pd.DataFrame | None:
    """The crop-only fit's majority vote per test parcel, from the first cache found, else computed into the last."""
    from gfm4agri.benchmark.parcel_metrics import chip_votes, pool_votes, read_parcels

    for c in caches:
        if c.exists():
            return pd.read_parquet(c)
    pred_f = cell / "predictions_test.npz"
    if not pred_f.exists():
        return None
    d = np.load(pred_f)
    n = len(class_names)
    parts = [chip_votes(p, m, read_parcels(chips / "chips", str(c)), n)
             for c, p, m in zip(d["ids"], d["pred"], d["mask"], strict=True)]
    ids, votes, ref = pool_votes(parts, n)
    df = pd.DataFrame({"parcel_id": ids, "ref": ref, "pred": votes.argmax(1)})
    caches[-1].parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(caches[-1])
    return df


def macro_f1(ref: np.ndarray, pred: np.ndarray, n: int) -> float:
    cm = np.bincount(ref * n + pred, minlength=n * n).reshape(n, n).astype(float)
    tp = np.diag(cm)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    present = denom > 0
    return float(np.mean(2 * tp[present] / denom[present])) if present.any() else float("nan")


# ------------------------------------------------------------------------------------------------------- figures

def _style(arm: str) -> dict:
    lab, slot = (ARMS[arm][0], ARMS[arm][1]) if arm in ARMS else TEN_M[arm]
    return {"color": SLOTS[slot], "marker": MARKERS[slot], "label": lab}


def fig_by_k(df: pd.DataFrame, refs: pd.DataFrame, path: Path) -> None:
    arms = [a for a in ARMS if a in set(df["arm"])]
    fig, axes = plt.subplots(1, len(arms), figsize=(3.1 * len(arms), 3.6), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        s = _style(arm)
        m = df[df["arm"] == arm].set_index("pct")["macro_f1"].reindex(KS)
        rr = refs[refs["arm"] == arm].set_index("pct").reindex(KS)
        ax.plot(range(3), m.values, color=s["color"], marker=s["marker"], lw=2.2, label="decoder + parcel head")
        ax.plot(range(3), rr["crop_only"].values, color=INK_2, ls="--", marker="o", mfc="white", lw=1.4,
                label="crop-only, majority vote")
        ax.plot(range(3), rr["no_decoder_mean"].values, color=MUTED, ls=":", marker="x", lw=1.4,
                label="parcel head, no decoder" if arm != "unet_r18_scratch_s2s1" else "raw-band parcel MLP")
        ax.set_title(s["label"], fontsize=10)
        ax.set_xticks(range(3), [f"{k} %" for k in KS])
        ax.legend(loc="lower right", fontsize=7.5)
    axes[0, 0].set_ylabel("Test Macro-F1 per parcel")
    fig.suptitle("Same decoder, parcel head: against the crop-only vote and the parcel head without a decoder",
                 x=0.01, ha="left", color=INK, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_difference(df: pd.DataFrame, refs: pd.DataFrame, path: Path) -> None:
    arms = [a for a in ARMS if a in set(df["arm"])]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w, shades = 0.26, {5: 0.45, 20: 0.7, 100: 1.0}
    for i, arm in enumerate(arms):
        for j, k in enumerate(KS):
            h = df[(df["arm"] == arm) & (df["pct"] == k)]["macro_f1"]
            v = refs[(refs["arm"] == arm) & (refs["pct"] == k)]["crop_only"]
            if h.empty or v.empty or np.isnan(v.iloc[0]):
                continue
            d = h.iloc[0] - v.iloc[0]
            x = i + (j - 1) * w
            ax.bar(x, d, w * 0.9, color=SLOTS[ARMS[arm][1]], alpha=shades[k])
            ax.text(x, d + (0.004 if d >= 0 else -0.004), f"{d:+.3f}", ha="center", va="bottom" if d >= 0 else "top",
                    fontsize=7, color=INK_2)
    ax.axhline(0, color=INK_2, lw=1)
    ax.set_xticks(range(len(arms)), [ARMS[a][0] for a in arms], fontsize=8.5)
    ax.set_ylabel("Parcel head minus vote\n(parcel Macro-F1)")
    ax.set_title("Per arm, bars left to right K = 5, 20, 100 %; seed 0 of both")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ranking(df: pd.DataFrame, ten: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    for arm in [a for a in ARMS if a in set(df["arm"])]:
        s = _style(arm)
        m = df[df["arm"] == arm].set_index("pct")["macro_f1"].reindex(KS)
        ax.plot(range(3), m.values, color=s["color"], marker=s["marker"], lw=2, label=s["label"])
    for arm in [a for a in TEN_M if a in set(ten["arm"])]:
        s = _style(arm)
        m = ten[ten["arm"] == arm].set_index("pct")["macro_f1"].reindex(KS)
        ax.plot(range(3), m.values, color=s["color"], marker=s["marker"], lw=1.6, ls="--", label=s["label"])
    ax.set_xticks(range(3), [f"{k} %" for k in KS])
    ax.set_xlabel("Label budget K")
    ax.set_ylabel("Test Macro-F1 per parcel")
    ax.set_title("Every arm's crop-only pipeline with a parcel head (seed 0)")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_size_bins(sizes: pd.DataFrame, path: Path) -> None:
    arms = [a for a in list(ARMS) + list(TEN_M) if a in set(sizes["arm"])]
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
        ax.set_title(f"K = {k} %: solid parcel head, dashed crop-only vote")
        ax.set_xlabel("Parcel area in the test chips")
    axes[0].set_ylabel("Test Macro-F1 per parcel")
    axes[1].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_per_class(per_class: dict, refs_pc: dict, class_names: list[str], path: Path) -> None:
    arms = [a for a in ARMS if any(k[0] == a for k in per_class)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 6), sharey=True)
    for ax, k in zip(axes, KS):
        mat = np.full((len(class_names), len(arms)), np.nan)
        for j, arm in enumerate(arms):
            a, b = per_class.get((arm, k)), refs_pc.get((arm, k))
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
    fig.colorbar(im, ax=axes, shrink=0.6, label="F1, parcel head minus crop-only vote")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_curves(curves: pd.DataFrame, df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for j, k in enumerate(KS):
        for arm in [a for a in ARMS if a in set(curves["arm"])]:
            s = _style(arm)
            d = curves[(curves["arm"] == arm) & (curves["pct"] == k)].dropna(subset=["val_loss"])
            axes[0, j].plot(d["epoch"], d["val_loss"], color=s["color"], lw=1.5, label=s["label"])
            axes[1, j].plot(d["epoch"], d["val_macro_f1"], color=s["color"], lw=1.5)
            b = df[(df["arm"] == arm) & (df["pct"] == k)]["best_epoch"]
            if not b.empty and pd.notna(b.iloc[0]):
                row = d[d["epoch"] == int(b.iloc[0])]
                axes[1, j].scatter(row["epoch"], row["val_macro_f1"], color=s["color"], s=25, zorder=3,
                                   edgecolor="white")
        axes[0, j].set_title(f"K = {k} %")
        axes[1, j].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Validation loss per parcel")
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
    earlier = REPO / "results" / EARLIER / args.chips
    crop_root = REPO / "results" / "kshot" / args.chips
    two_root = REPO / "results" / "2026-11-09_borders_all_arms" / args.chips
    figs = HERE / "figures"
    figs.mkdir(exist_ok=True)
    df, curves, per_class = load(out)
    if df.empty:
        raise SystemExit(f"no finished cells under {out}")
    class_names = json.loads(next(out.glob("*/P*/results.json")).read_text())["class_names"]

    ref_rows, refs_pc = [], {}
    for arm, (_, _, co, nd, th) in ARMS.items():
        for k in KS:
            a, b = results(crop_root, co, k), results(two_root, th, k)
            nds = [results(earlier, nd, k, s) for s in (0, 1, 2)]
            nds = [x["parcel_metrics"]["macro_f1"] for x in nds if x]
            ref_rows.append({"arm": arm, "pct": k,
                             "crop_only": a["parcel_metrics"]["macro_f1"] if a else np.nan,
                             "crop_only_acc": a["parcel_metrics"]["accuracy"] if a else np.nan,
                             "crop_only_kappa": a["parcel_metrics"]["kappa"] if a else np.nan,
                             "crop_only_n": a["parcel_metrics"]["n_parcels"] if a else np.nan,
                             "no_decoder_seed0": nds[0] if nds else np.nan,
                             "no_decoder_mean": float(np.mean(nds)) if nds else np.nan,
                             "two_head": b["parcel_metrics"]["macro_f1"] if b else np.nan})
            if a:
                refs_pc[(arm, k)] = a["parcel_metrics"]["per_class_f1"]
    refs = pd.DataFrame(ref_rows)
    ten = pd.DataFrame([{"arm": a, "pct": k, "macro_f1": r["parcel_metrics"]["macro_f1"],
                         "vote": (results(crop_root, a, k) or {}).get("parcel_metrics", {}).get("macro_f1", np.nan)}
                        for a in TEN_M for k in KS if (r := results(earlier, a, k))])

    fig_by_k(df, refs, figs / "by_k.png")
    fig_difference(df, refs, figs / "difference.png")
    fig_ranking(df, ten, figs / "ranking.png")
    fig_per_class(per_class, refs_pc, class_names, figs / "per_class_difference.png")
    fig_curves(curves, df, figs / "validation_curves.png")

    size_rows, overlap = [], []
    n = len(class_names)
    pairs = [(a, out / a, v[2]) for a, v in ARMS.items()] + [(a, earlier / a, a) for a in TEN_M]
    for arm, root, co in pairs:
        for k in (100, 5):
            cell = root / f"P{k}_draw0_seed0"
            if not (cell / "predictions_test.npz").exists():
                continue
            h = np.load(cell / "predictions_test.npz")
            head = pd.DataFrame({"parcel_id": h["parcel_id"], "ref": h["ref"], "head": h["pred"].astype(int),
                                 "npix": h["npix"]})
            vote = crop_only_votes(chips, crop_root / co / f"P{k}_draw0_seed0", class_names,
                                   [earlier / "_reference_votes" / f"{co}_P{k}.parquet",
                                    out / "_reference_votes" / f"{co}_P{k}.parquet"])
            if vote is None:
                continue
            j = head.merge(vote.rename(columns={"ref": "ref_vote", "pred": "vote"}), on="parcel_id", how="outer",
                           indicator=True)
            both = j["_merge"] == "both"
            overlap.append({"arm": arm, "pct": k, "head_only": int((j["_merge"] == "left_only").sum()),
                            "vote_only": int((j["_merge"] == "right_only").sum()), "both": int(both.sum()),
                            "ref_agree": bool((j.loc[both, "ref"] == j.loc[both, "ref_vote"]).all())})
            j = j[both]
            for lo, hi, lab in SIZE_BINS:
                b = j[(j["npix"] >= lo) & (j["npix"] < hi)]
                size_rows.append({"arm": arm, "pct": k, "bin": lab, "parcels": len(b),
                                  "head": macro_f1(b["ref"].to_numpy(int), b["head"].to_numpy(int), n),
                                  "vote": macro_f1(b["ref"].to_numpy(int), b["vote"].to_numpy(int), n)})
    sizes = pd.DataFrame(size_rows)
    if not sizes.empty:
        fig_size_bins(sizes, figs / "size_bins.png")

    agg = df.merge(refs, on=["arm", "pct"], how="left")
    lines = ["# Tables, parcel head on the crop-only decoder", "",
             "## Test Macro-F1 per parcel, seed 0: the crop-only model with a parcel head, against the crop-only "
             "majority vote, the parcel head without a decoder (earlier run: seed 0, and the mean of seeds 0 to 2) "
             "and the two-head workflow's crop vote", "",
             "| Arm | K | Decoder + parcel head | Crop-only vote | Minus vote | No decoder, seed 0 (mean) | "
             "Minus no decoder, seed 0 | Two-head vote |",
             "|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for k in [100, 20, 5]:
            r = agg[(agg["arm"] == arm) & (agg["pct"] == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            lines.append(f"| {ARMS[arm][0]} | {k} % | {r['macro_f1']:.3f} | {r['crop_only']:.3f} | "
                         f"{r['macro_f1'] - r['crop_only']:+.3f} | {r['no_decoder_seed0']:.3f} "
                         f"({r['no_decoder_mean']:.3f}) | {r['macro_f1'] - r['no_decoder_seed0']:+.3f} | "
                         f"{r['two_head']:.3f} |")
    lines += ["", "For the U-Net row the \"no decoder\" columns hold the earlier run's parcel MLP on raw S2 + S1 means "
              "(the same bands, no network), not a U-Net without its decoder."]
    if not ten.empty:
        lines += ["", "The 10 m arms (earlier run, seed 0; their crop-only pipeline has no decoder): "
                  + "; ".join(f"{TEN_M[a][0].split(' (')[0]} K = {k} %: {r['macro_f1']:.3f} (vote {r['vote']:.3f})"
                              for a in TEN_M for k in [100, 20, 5]
                              for _, r in ten[(ten["arm"] == a) & (ten["pct"] == k)].iterrows())]
    lines += ["", "## Accuracy and kappa per parcel, seed 0", "",
              "| Arm | K | Head accuracy | Vote accuracy | Head kappa | Vote kappa |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        for k in [100, 20, 5]:
            r = agg[(agg["arm"] == arm) & (agg["pct"] == k)]
            if not r.empty:
                r = r.iloc[0]
                lines.append(f"| {ARMS[arm][0]} | {k} % | {r['accuracy']:.3f} | {r['crop_only_acc']:.3f} | "
                             f"{r['kappa']:.3f} | {r['crop_only_kappa']:.3f} |")
    lines += ["", "## Fits", "",
              "| Arm | K | Training parcels | Test parcels (crop-only) | Checkpoint epoch | Validation F1 there | "
              "Trainable | Fit (h) | Attempt |", "|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for k in [100, 20, 5]:
            r = agg[(agg["arm"] == arm) & (agg["pct"] == k)]
            if not r.empty:
                r = r.iloc[0]
                lines.append(f"| {ARMS[arm][0]} | {k} % | {int(r['n_train'])} | {int(r['n_test'])} "
                             f"({r['crop_only_n']:.0f}) | {r['best_epoch']} | {r['best_val_macro_f1']:.3f} | "
                             f"{r['trainable'] / 1e6:.2f} M | {r['fit_h']:.2f} | {r['attempt']} |")
    if not sizes.empty:
        lines += ["", "## Macro-F1 per parcel by parcel size, seed 0: head / vote", "",
                  "| Arm | K | " + " | ".join(b[2] for b in SIZE_BINS) + " |", "|---|---|" + "---|" * len(SIZE_BINS)]
        for arm in list(ARMS) + list(TEN_M):
            for k in (100, 5):
                e = sizes[(sizes["arm"] == arm) & (sizes["pct"] == k)].set_index("bin")
                if not e.empty:
                    cells = [f"{e.loc[b[2], 'head']:.3f} / {e.loc[b[2], 'vote']:.3f}" for b in SIZE_BINS]
                    lines.append(f"| {_style(arm)['label']} | {k} % | " + " | ".join(cells) + " |")
        cnt = sizes[(sizes["arm"] == next(iter(ARMS))) & (sizes["pct"] == 100)]
        if not cnt.empty:
            lines += ["", "Parcels per bin: " + ", ".join(f"{r['bin']} {r['parcels']}" for _, r in cnt.iterrows())]
        lines += ["", "Parcel sets, head against crop-only vote: "
                  + "; ".join(f"{o['arm']} {o['pct']} %: both {o['both']}, head only {o['head_only']}, vote only "
                              f"{o['vote_only']}, same reference {o['ref_agree']}" for o in overlap)]
    (figs / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
