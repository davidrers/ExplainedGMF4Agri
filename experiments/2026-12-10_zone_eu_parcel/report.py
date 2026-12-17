"""Figures and tables of the first paper runs: each zone's own model against the EU model, per arm and budget.

    poetry run python experiments/2026-12-10_zone_eu_parcel/report.py --chips EU_2021_zones9 [--experiment <name>] \
        [--arms tessera_v2_medium unet_r18_scratch_s2s1 --out figures_tessera_unet]

Reads every cell's ``predictions.npz`` and scores it again per test zone:

* **headline: parcel Macro-F1 over the zone's supported species** (decision 11): a species counts in zone Z when Z's
  test set holds at least 30 of its parcels in at least 5 blocks (every pool holds at least 30 of each species, so the
  source side never removes one). Per-class F1 is computed over all of Z's test parcels; the mean runs over the
  supported species;
* parcel overall accuracy beside it, over all test parcels;
* both for the last state (the result) and the validation-chosen state (the check).

Writes into ``figures/``: ``curves_<rule>.png`` (Macro-F1 against k per zone, zone model solid and EU model dashed),
``paired_diff.png`` (EU minus zone model per draw, every arm and budget), ``kstar.png`` (the EU model's score read
off the zone model's curve, as local labels), ``valcheck.png`` (validation-chosen against last), ``per_class.png``
(per-species F1 of both models at k = 50), and ``tables.md``.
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

ARMS = {  # short label, colour
    "terramind_v1_large_s2s1": ("TerraMind", "#1f77b4"),
    "thor_v1_large_s2s1": ("THOR", "#9467bd"),
    "prithvi_eo_v2_600_tl": ("Prithvi", "#2ca02c"),
    "tessera_v2_medium": ("TESSERA v2", "#d62728"),
    "unet_r18_scratch_s2s1": ("U-Net (scratch)", "#7f7f7f"),
}
RULES = {"last": "prob_last", "val_chosen": "prob_val"}
MIN_PARCELS, MIN_BLOCKS = 30, 5


def supported(chips: Path, split_dir: Path, names: list[str]) -> dict[int, list[int]]:
    """Per zone, the species with at least 30 test parcels in at least 5 blocks (decision 11, target side)."""
    cp = pd.read_parquet(chips / "chip_parcels.parquet")
    cells = pd.read_csv(split_dir / "chips.csv", usecols=["chip_id", "bx", "by", "split", "zone"])
    t = cp.merge(cells[cells.split == "test"], on="chip_id")
    out = {}
    for z, tz in t.groupby("zone"):
        major = tz.sort_values("pixels").drop_duplicates("parcel_id", keep="last")
        g = major.groupby("class_index").agg(n=("parcel_id", "nunique"),
                                             blocks=("bx", lambda s: len(set(zip(s, major.loc[s.index, "by"])))))
        out[int(z)] = sorted(int(c) for c, r in g.iterrows() if r.n >= MIN_PARCELS and r.blocks >= MIN_BLOCKS)
        if not out[int(z)]:      # only on a pilot chip set, with one test block per zone
            out[int(z)] = sorted(int(c) for c in g.index)
            print(f"warning: zone {z} supports no species; scored over the {len(out[int(z)])} it holds")
    return out


def f1_per_class(ref: np.ndarray, pred: np.ndarray, n: int) -> np.ndarray:
    f1 = np.zeros(n)
    for c in range(n):
        tp = np.sum((pred == c) & (ref == c))
        fp = np.sum((pred == c) & (ref != c))
        fn = np.sum((pred != c) & (ref == c))
        f1[c] = 2 * tp / max(2 * tp + fp + fn, 1)
    return f1


def score_table(root: Path, sup: dict, names: list[str], arms: list[str] | None = None) -> pd.DataFrame:
    rows = []
    files = [f for a in (arms or ["*"]) for f in sorted(root.glob(f"{a}/*/k*_draw*/predictions.npz"))]
    for f in files:
        r = json.loads((f.parent / "results.json").read_text())
        z = np.load(f)
        for rule, key in RULES.items():
            if key not in z.files:
                continue
            for zone in np.unique(z["zone"]):
                s = z["zone"] == zone
                ref, pred = z["ref"][s].astype(int), z[key][s].astype(np.float32).argmax(1)
                f1 = f1_per_class(ref, pred, len(names))
                keep = sup[int(zone)]
                rows.append({"arm": r["arm"], "pool": r["pool"], "model": "zone" if r["pool"] != "EU" else "EU",
                             "k": int(r["k"]), "draw": int(r["draw"]), "zone": int(zone), "rule": rule,
                             "macro_f1": float(f1[keep].mean()), "accuracy": float((ref == pred).mean()),
                             "n_test": int(s.sum()), **{f"f1_{names[c]}": float(f1[c]) for c in range(len(names))}})
    return pd.DataFrame(rows)


def kstar(k_grid: np.ndarray, curve: np.ndarray, score: float) -> float:
    """The budget at which the zone model's curve (log-linear in k between the budgets) reaches ``score``; below the
    smallest budget or above the largest it is reported as the bound (``<10``, ``>250`` as -10 and +inf)."""
    order = np.argsort(k_grid)
    kg, cv = np.asarray(k_grid)[order].astype(float), np.maximum.accumulate(np.asarray(curve)[order])
    if score <= cv[0]:
        return -kg[0]
    if score > cv[-1]:
        return np.inf
    i = int(np.searchsorted(cv, score))
    lo, hi = np.log(kg[i - 1]), np.log(kg[i])
    w = (score - cv[i - 1]) / max(cv[i] - cv[i - 1], 1e-9)
    return float(np.exp(lo + w * (hi - lo)))


def figures(df: pd.DataFrame, out: Path, names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    arms = [a for a in ARMS if a in set(df.arm)]
    zones = sorted(df.zone.unique())
    ks = sorted(df.k.unique())
    home = df[(df.model == "zone") & (df.pool == df.zone.astype(str))]
    eu = df[df.model == "EU"]

    for rule in RULES:
        n = len(zones)
        cols = min(3, n)
        rows_ = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows_, cols, figsize=(5 * cols, 3.6 * rows_), squeeze=False, sharey=True)
        for ax, z in zip(axes.flat, zones):
            for a in arms:
                lab, col = ARMS[a]
                for d, ls, mk in ((home, "-", "o"), (eu, "--", "s")):
                    s = d[(d.arm == a) & (d.zone == z) & (d.rule == rule)].groupby("k").macro_f1
                    if s.ngroups:
                        m, lo, hi = s.mean(), s.min(), s.max()
                        ax.plot(m.index, m.values, ls, marker=mk, color=col, ms=4,
                                label=f"{lab} {'zone' if d is home else 'EU'}")
                        ax.fill_between(m.index, lo.values, hi.values, color=col, alpha=0.08)
            ax.set_xscale("log")
            ax.set_xlim(min(ks) / 1.5, max(ks) * 1.5)
            ax.set_xticks(ks)
            ax.set_xticklabels(ks)
            ax.minorticks_off()
            ax.set_title(f"zone {z}")
            ax.grid(alpha=0.3)
        for ax in axes.flat[len(zones):]:
            ax.axis("off")
        for ax in axes[:, 0]:
            ax.set_ylabel("parcel Macro-F1 (supported species)")
        for ax in axes[-1]:
            ax.set_xlabel("k parcels per species")
        h, lab = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=min(5, len(lab)), fontsize=8, bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(f"Zone model (solid) and EU model (dashed) on each zone's test parcels; mean and range of 3 draws "
                     f"({'last state' if rule == 'last' else 'validation-chosen state'})")
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        fig.savefig(out / f"curves_{rule}.png", dpi=110)
        plt.close(fig)

    # paired differences, last state
    pair = paired(df, "last")
    if not pair.empty:
        fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4), sharey=True, squeeze=False)
        for ax, k in zip(axes[0], ks):
            for i, a in enumerate(arms):
                p = pair[(pair.arm == a) & (pair.k == k)]
                x = i + np.linspace(-0.3, 0.3, len(zones))[np.searchsorted(zones, p.zone)]
                ax.scatter(x, p["diff"], s=14, color=ARMS[a][1], alpha=0.8)
                ax.hlines(p["diff"].mean(), i - 0.35, i + 0.35, color=ARMS[a][1], lw=2)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xticks(range(len(arms)))
            ax.set_xticklabels([ARMS[a][0] for a in arms], rotation=30, ha="right")
            ax.set_title(f"k = {k}")
            ax.grid(axis="y", alpha=0.3)
        axes[0][0].set_ylabel("EU model minus zone model, parcel Macro-F1")
        fig.suptitle("Paired by zone and draw (dots: zones 11 to 24 left to right, 3 draws each; bar: mean)")
        fig.tight_layout()
        fig.savefig(out / "paired_diff.png", dpi=110)
        plt.close(fig)

    # k*
    ksr = kstar_table(df, "last")
    if not ksr.empty:
        fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4), sharey=True, squeeze=False)
        for ax, k in zip(axes[0], ks):
            for i, a in enumerate(arms):
                p = ksr[(ksr.arm == a) & (ksr.k == k)]
                v = p.kstar.replace(np.inf, 1000.0).abs()
                ax.scatter(i + np.linspace(-0.3, 0.3, len(p)), v, s=16, color=ARMS[a][1])
            ax.axhline(k, color="k", lw=0.8, ls=":")
            ax.set_yscale("log")
            ax.set_xticks(range(len(arms)))
            ax.set_xticklabels([ARMS[a][0] for a in arms], rotation=30, ha="right")
            ax.set_title(f"EU model at k = {k}")
            ax.grid(axis="y", alpha=0.3)
        axes[0][0].set_ylabel("k* (zone labels worth the EU model)")
        fig.suptitle("The EU model's score read off the zone model's curve; dotted: the EU model's own k; "
                     "10 = at or below k = 10, 1000 = above k = 250")
        fig.tight_layout()
        fig.savefig(out / "kstar.png", dpi=110)
        plt.close(fig)

    # validation check
    w = df.pivot_table(index=["arm", "pool", "k", "draw", "zone"], columns="rule", values="macro_f1").dropna()
    if not w.empty and "val_chosen" in w:
        fig, ax = plt.subplots(figsize=(5, 5))
        for a in arms:
            s = w.xs(a, level="arm")
            ax.scatter(s["last"], s["val_chosen"], s=8, color=ARMS[a][1], label=ARMS[a][0], alpha=0.7)
        lim = [0, max(w.max().max(), 0.1) * 1.05]
        ax.plot(lim, lim, "k", lw=0.8)
        ax.set_xlabel("last state")
        ax.set_ylabel("validation-chosen state")
        ax.legend(fontsize=8)
        ax.set_title("The validation check, parcel Macro-F1 per fit and zone")
        fig.tight_layout()
        fig.savefig(out / "valcheck.png", dpi=110)
        plt.close(fig)

    # per class at the middle budget
    k_mid = ks[len(ks) // 2]
    pc = df[(df.rule == "last") & (df.k == k_mid)]
    if not pc.empty:
        fig, axes = plt.subplots(1, len(arms), figsize=(4 * len(arms), 4), sharey=True, squeeze=False)
        for ax, a in zip(axes[0], arms):
            for d, lab, off in ((pc[(pc.model == "zone") & (pc.pool == pc.zone.astype(str))], "zone", -0.2),
                                (pc[pc.model == "EU"], "EU", 0.2)):
                m = d[d.arm == a][[f"f1_{n}" for n in names]].mean()
                ax.bar(np.arange(len(names)) + off, m.values, width=0.4, label=lab,
                       color=ARMS[a][1], alpha=1.0 if lab == "zone" else 0.45)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
            ax.set_title(ARMS[a][0])
            ax.legend(fontsize=8)
        axes[0][0].set_ylabel(f"F1 at k = {k_mid}, mean over zones and draws")
        fig.tight_layout()
        fig.savefig(out / "per_class.png", dpi=110)
        plt.close(fig)


def paired(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    d = df[df.rule == rule]
    home = d[(d.model == "zone") & (d.pool == d.zone.astype(str))].set_index(["arm", "k", "draw", "zone"]).macro_f1
    eu = d[d.model == "EU"].set_index(["arm", "k", "draw", "zone"]).macro_f1
    j = pd.concat([home.rename("zone_model"), eu.rename("eu_model")], axis=1).dropna()
    return j.assign(diff=j.eu_model - j.zone_model).reset_index()


def kstar_table(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    d = df[df.rule == rule]
    home = d[(d.model == "zone") & (d.pool == d.zone.astype(str))]
    eu = d[d.model == "EU"]
    rows = []
    for (a, z), h in home.groupby(["arm", "zone"]):
        curve = h.groupby("k").macro_f1.mean()
        if len(curve) < 2:
            continue
        for k, s in eu[(eu.arm == a) & (eu.zone == z)].groupby("k").macro_f1:
            rows.append({"arm": a, "zone": z, "k": k, "eu": s.mean(),
                         "kstar": kstar(curve.index.to_numpy(), curve.to_numpy(), s.mean())})
    return pd.DataFrame(rows)


def tables(df: pd.DataFrame, sup: dict, names: list[str], out: Path) -> None:
    lines = ["# Tables", "", "Parcel Macro-F1 over each zone's supported species (decision 11), mean of the draws, "
             "last state; overall accuracy in the second table.", ""]
    lines += ["Supported species per zone: " + "; ".join(f"{z}: {len(s)}" + ("" if len(s) == len(names) else
              f" (without {', '.join(n for c, n in enumerate(names) if c not in s)})") for z, s in sup.items()), ""]
    d = df[df.rule == "last"]
    for metric in ("macro_f1", "accuracy"):
        for k in sorted(d.k.unique()):
            lines += [f"## {metric}, k = {k}", "", "| Arm | " + " | ".join(f"z{z} zone / EU" for z in sorted(d.zone.unique()))
                      + " | mean diff |", "|---|" + "---|" * (d.zone.nunique() + 1)]
            for a in [a for a in ARMS if a in set(d.arm)]:
                cells, diffs = [], []
                for z in sorted(d.zone.unique()):
                    h = d[(d.arm == a) & (d.k == k) & (d.zone == z) & (d.pool == str(z))][metric].mean()
                    e = d[(d.arm == a) & (d.k == k) & (d.zone == z) & (d.model == "EU")][metric].mean()
                    cells.append(f"{h:.3f} / {e:.3f}")
                    if np.isfinite(h) and np.isfinite(e):
                        diffs.append(e - h)
                tail = f" | {np.mean(diffs):+.3f} |" if diffs else " | |"
                lines.append(f"| {ARMS[a][0]} | " + " | ".join(cells) + tail)
            lines.append("")
    (out / "tables.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", default="EU_2021_zones9")
    ap.add_argument("--experiment", default="2026-12-10_zone_eu_parcel")
    ap.add_argument("--arms", nargs="*", help="arm names to score (default: all)")
    ap.add_argument("--out", help="figures folder name inside the experiment (default: figures)")
    args = ap.parse_args()
    from gfm4agri.pipeline.config import resolve_split

    chips = REPO / "data" / "eurocrops_chips" / args.chips
    split_dir = resolve_split(chips)
    names = [c["name"] for c in json.loads((chips / "manifest.json").read_text())["classes"]]
    sup = supported(chips, split_dir, names)
    root = REPO / "results" / args.experiment / args.chips
    df = score_table(root, sup, names, args.arms)
    if df.empty:
        raise SystemExit(f"no predictions under {root}")
    out = HERE / (args.out or ("figures" if not args.chips.endswith("_mini") else "figures_mini"))
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scores.csv", index=False)
    figures(df, out, names)
    tables(df, sup, names, out)
    pair = paired(df, "last")
    if not pair.empty:
        print(pair.groupby(["arm", "k"])["diff"].agg(["mean", "min", "max", "count"]).round(3).to_string())
    print(f"{len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
