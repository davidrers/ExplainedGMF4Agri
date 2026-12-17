"""The analysis figures of REPORT.md: TESSERA v2 and the U-Net baseline, zone models against the EU model.

    poetry run python experiments/2026-12-10_zone_eu_parcel/report.py --chips EU_2021_zones9 \
        --arms tessera_v2_medium unet_r18_scratch_s2s1 --out figures_tessera_unet      # scores.csv and the standard figures
    poetry run python experiments/2026-12-10_zone_eu_parcel/report_tessera_unet.py --chips EU_2021_zones9

Reads ``figures_tessera_unet/scores.csv`` (parcel scores per fit and test zone, over each zone's supported species),
every fit's ``results.json`` (training history, batch, drawn parcels and training chips) and ``draws.parquet`` (where
the EU model's parcels come from). Writes into ``figures_tessera_unet/``:

* ``curves.png``: parcel Macro-F1 against k per zone, zone model solid and EU model dashed (replaces report.py's
  ``curves_*.png`` here);
* ``convergence.png``: final training loss of every fit against the labelled parcels one update sees;
* ``kstar_home.png``: TESSERA's EU model in zone labels (k*) against the zone labels it holds (replaces ``kstar.png``);
* ``home_share.png``: the EU model minus the zone model on each zone, against the zone's share of the EU sample;
* ``arm_diff.png``: TESSERA minus the U-Net, per zone, for the zone models and the EU model;
* ``species_diff.png``: per-species F1 of TESSERA's EU model minus its zone model, per zone and k;
* ``analysis.md``: the tables the report quotes.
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

ARMS = {"tessera_v2_medium": ("TESSERA v2", "#d62728"), "unet_r18_scratch_s2s1": ("U-Net (scratch)", "#7f7f7f")}
EXPERIMENT = "2026-12-10_zone_eu_parcel"
LN9 = float(np.log(9))


def plain_log(ax, axis: str, ticks: list[float]) -> None:
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def kstar_rows(df: pd.DataFrame, share: pd.DataFrame, arm: str = "tessera_v2_medium") -> pd.DataFrame:
    """k* of the EU model per zone, k and draw (the draw's own nested zone curve), beside the home parcels per species
    the EU draw holds in that zone; and the same on the curves' means (draw = -1)."""
    import report as rp

    d = df[(df.rule == "last") & (df.arm == arm)]
    home = d[(d.model == "zone") & (d.pool == d.zone.astype(str))]
    eu = d[d.model == "EU"]
    rows = []
    for z in sorted(d.zone.unique()):
        for dr in (-1, 0, 1, 2):
            h = home[home.zone == z] if dr < 0 else home[(home.zone == z) & (home.draw == dr)]
            e = eu[eu.zone == z] if dr < 0 else eu[(eu.zone == z) & (eu.draw == dr)]
            c = h.groupby("k").macro_f1.mean()
            for k, s in e.groupby("k").macro_f1:
                rows.append({"zone": int(z), "draw": dr, "k": int(k),
                             "kstar": rp.kstar(c.index.to_numpy(), c.to_numpy(), s.mean())})
    r = pd.DataFrame(rows).merge(share, on=["zone", "k"])
    r["home_per_species"] = r.share * r.k
    # resolved comparison: k* below 10 is only known to be below 10
    r["above_home"] = np.where(r.kstar < 0, np.where(r.home_per_species >= 10, False, np.nan),
                               r.kstar > r.home_per_species)
    return r


def fits(root: Path) -> pd.DataFrame:
    rows = []
    for a in ARMS:
        for f in sorted(root.glob(f"{a}/*/k*_draw*/results.json")):
            r = json.loads(f.read_text())
            h = r["history"]
            tr = [x["train_loss"] for x in h if "train_loss" in x]
            va = [(x["step"], x["val_loss"]) for x in h if "val_loss" in x]
            drawn, chips = r["n_parcels"]["train_drawn"], r["chips"]["train"]
            per_update = r["effective_batch"] if r.get("batch_unit") == "parcels" else r["effective_batch"] * drawn / chips
            rows.append({"arm": a, "pool": str(r["pool"]), "model": "EU" if r["pool"] == "EU" else "zone",
                         "k": int(r["k"]), "draw": int(r["draw"]), "final_train": tr[-1],
                         "first_train": tr[0], "val_first": va[0][1] if va else np.nan,
                         "val_last": va[-1][1] if va else np.nan, "val_chosen_step": r.get("val_chosen_step"),
                         "drawn": drawn, "train_chips": chips, "parcels_per_chip": drawn / chips,
                         "parcels_per_update": per_update, "fit_h": r["fit_seconds"] / 3600})
    return pd.DataFrame(rows)


def eu_share(split_dir: Path) -> pd.DataFrame:
    d = pd.read_parquet(split_dir / "draws.parquet")
    c = pd.read_csv(split_dir / "chips.csv", usecols=["bx", "by", "zone"]).drop_duplicates(["bx", "by"])
    eu = d[d.pool == "EU"].merge(c, on=["bx", "by"], how="left")
    assert eu.zone.notna().all(), "an EU parcel outside every zone"
    out = []
    for k in (10, 50, 250):
        s = eu[eu["rank"] < k]
        n = s.groupby(["draw", "zone"]).size().unstack(0).fillna(0)
        out.append(pd.DataFrame({"zone": n.index.astype(int), "k": k, "share": (n / n.sum()).mean(1).values,
                                 "home_parcels": n.mean(1).values}))
    return pd.concat(out, ignore_index=True)


def home_and_eu(df: pd.DataFrame, rule: str = "last") -> pd.DataFrame:
    d = df[df.rule == rule]
    home = d[(d.model == "zone") & (d.pool == d.zone.astype(str))]
    eu = d[d.model == "EU"]
    key = ["arm", "k", "draw", "zone"]
    j = home.set_index(key)[["macro_f1", "accuracy"]].join(eu.set_index(key)[["macro_f1", "accuracy"]],
                                                            lsuffix="_zone", rsuffix="_eu").dropna()
    j["diff"] = j.macro_f1_eu - j.macro_f1_zone
    j["diff_acc"] = j.accuracy_eu - j.accuracy_zone
    return j.reset_index()


def figures(df: pd.DataFrame, fx: pd.DataFrame, share: pd.DataFrame, names: list[str], sup: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = sorted(df.k.unique())
    markers = {10: "o", 50: "s", 250: "^"}
    zones = sorted(df.zone.unique())

    # curves
    d = df[df.rule == "last"]
    home = d[(d.model == "zone") & (d.pool == d.zone.astype(str))]
    eu = d[d.model == "EU"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 10.5), sharey=True)
    for ax, z in zip(axes.flat, zones):
        for a, (lab, col) in ARMS.items():
            for src, ls, mk, name in ((home, "-", "o", "zone model"), (eu, "--", "s", "EU model")):
                s = src[(src.arm == a) & (src.zone == z)].groupby("k").macro_f1
                ax.plot(s.mean().index, s.mean().values, ls, marker=mk, color=col, ms=4, label=f"{lab}, {name}")
                ax.fill_between(s.mean().index, s.min().values, s.max().values, color=col, alpha=0.1)
        ax.set_xscale("log")
        ax.set_xlim(7, 360)
        plain_log(ax, "x", ks)
        ax.set_title(f"zone {z}")
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("parcel Macro-F1 (supported species)")
    for ax in axes[-1]:
        ax.set_xlabel("k parcels per species")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Each zone's test parcels: its own model (solid) and the EU model (dashed); mean and range of 3 draws, "
                 "last state", y=0.955, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "curves.png", dpi=110)
    plt.close(fig)

    # k* against home parcels, TESSERA
    r = kstar_rows(df, share)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, k in zip(axes, (50, 250)):
        m = r[(r.k == k) & (r.draw == -1)]
        per = r[(r.k == k) & (r.draw >= 0)]
        cap = lambda v: np.where(v < 0, 7.0, np.where(np.isinf(v), 400.0, v))
        ax.scatter(per.home_per_species, cap(per.kstar), s=14, color="#d62728", alpha=0.35, label="one draw")
        ax.scatter(m.home_per_species, cap(m.kstar), s=46, color="#d62728", label="mean of 3 draws")
        low = []
        for _, q in m.iterrows():
            if q.kstar < 0:
                low.append(str(int(q.zone)))
                continue
            ax.annotate(str(int(q.zone)), (q.home_per_species, cap(np.array([q.kstar]))[0]), fontsize=8,
                        xytext=(4, 3), textcoords="offset points")
        if low:
            ax.text(0.9, 8.3, "below 10: zones " + ", ".join(low), fontsize=8)
        lim = (0.3, 500)
        ax.plot(lim, lim, color="k", lw=0.8, label="worth its home labels only")
        ax.axhline(k, color="k", ls=":", lw=0.8, label=f"worth {k} home labels (equal to the zone model)")
        ax.axhspan(5, 10, color="0.85", zorder=0)
        ax.axhspan(250, 500, color="0.85", zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.8, 200)
        ax.set_ylim(5, 500)
        plain_log(ax, "x", [1, 2, 5, 10, 20, 50, 100])
        plain_log(ax, "y", [10, 20, 50, 100, 250])
        ax.set_xlabel("the EU sample's parcels per species from this zone")
        ax.set_title(f"TESSERA EU model at k = {k}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("k*: zone labels per species the EU model is worth\n(grey bands: below 10, above 250)")
    axes[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "kstar_home.png", dpi=120)
    plt.close(fig)

    # convergence
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for a, (lab, col) in ARMS.items():
        for k in ks:
            for m, fill in (("zone", True), ("EU", False)):
                s = fx[(fx.arm == a) & (fx.k == k) & (fx.model == m)]
                ax.scatter(s.parcels_per_update, s.final_train.clip(lower=1e-4), marker=markers[k], s=28,
                           facecolors=col if fill else "none", edgecolors=col,
                           label=f"{lab}, {m} model, k = {k}")
    ax.axhline(LN9, color="k", ls=":", lw=0.9)
    ax.text(2.2, LN9 * 1.08, "chance, ln 9", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log(ax, "x", [3, 4, 6, 8, 12, 16, 32])
    ax.set_xlabel("labelled parcels per update (U-Net: 4 chips x drawn parcels per training chip)")
    ax.set_ylabel("final training loss")
    ax.set_title("Did the fit train? Every fit, last logged training loss")
    ax.legend(fontsize=6, ncol=2, loc="lower left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=120)
    plt.close(fig)

    # home share
    p = home_and_eu(df).merge(share, on=["zone", "k"])
    g = p.groupby(["arm", "k", "zone"]).agg(diff=("diff", "mean"), lo=("diff", "min"), hi=("diff", "max"),
                                             share=("share", "first")).reset_index()
    fig, axes = plt.subplots(1, len(ARMS), figsize=(6 * len(ARMS), 4.3), sharey=True, squeeze=False)
    for ax, (a, (lab, col)) in zip(axes[0], ARMS.items()):
        for k in ks:
            s = g[(g.arm == a) & (g.k == k)]
            ax.errorbar(s.share * 100, s["diff"], yerr=[s["diff"] - s.lo, s.hi - s["diff"]], fmt=markers[k],
                        color=col, alpha=0.35 + 0.65 * ks.index(k) / max(len(ks) - 1, 1), ms=6, capsize=2,
                        label=f"k = {k}")
            for _, r in s.iterrows():
                if k == ks[-1]:
                    ax.annotate(str(int(r.zone)), (r.share * 100, r["diff"]), fontsize=7, xytext=(4, 2),
                                textcoords="offset points")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log")
        plain_log(ax, "x", [3, 4, 5, 7, 10, 20, 30, 50])
        ax.set_xlabel("zone's share of the EU model's drawn parcels (%)")
        ax.set_title(lab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel("EU model minus zone model, parcel Macro-F1\n(mean and range of 3 draws)")
    fig.suptitle("Where the EU model loses: zones that hold little of its sample (labels: zone, at k = 250)")
    fig.tight_layout()
    fig.savefig(out / "home_share.png", dpi=120)
    plt.close(fig)

    # TESSERA minus U-Net
    d = df[df.rule == "last"]
    home = d[(d.model == "EU") | (d.pool == d.zone.astype(str))]
    w = home.pivot_table(index=["model", "k", "draw", "zone"], columns="arm", values="macro_f1").dropna()
    w["diff"] = w["tessera_v2_medium"] - w["unet_r18_scratch_s2s1"]
    w = w.reset_index()
    zones = sorted(d.zone.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, m in zip(axes, ("zone", "EU")):
        for i, k in enumerate(ks):
            s = w[(w.model == m) & (w.k == k)].groupby("zone")["diff"].agg(["mean", "min", "max"])
            x = np.arange(len(zones)) + (i - 1) * 0.27
            ax.bar(x, s["mean"].reindex(zones), width=0.27, color="#d62728",
                   alpha=0.35 + 0.65 * i / max(len(ks) - 1, 1), label=f"k = {k}")
            ax.vlines(x, s["min"].reindex(zones), s["max"].reindex(zones), color="k", lw=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(zones)))
        ax.set_xticklabels([f"z{z}" for z in zones])
        ax.set_title(f"{'each zone' if m == 'zone' else 'the EU'} model, on each zone's test parcels")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("TESSERA minus U-Net, parcel Macro-F1\n(bar: mean of 3 draws; line: range)")
    fig.tight_layout()
    fig.savefig(out / "arm_diff.png", dpi=120)
    plt.close(fig)

    # per-species EU minus zone, TESSERA
    t = d[d.arm == "tessera_v2_medium"]
    hz = t[(t.model == "zone") & (t.pool == t.zone.astype(str))]
    eu = t[t.model == "EU"]
    cols = [f"f1_{n}" for n in names]
    fig, axes = plt.subplots(1, len(ks), figsize=(5.2 * len(ks), 4.6), sharey=True)
    vmax = 0.3
    for ax, k in zip(axes, ks):
        a_ = hz[hz.k == k].groupby("zone")[cols].mean()
        b_ = eu[eu.k == k].groupby("zone")[cols].mean()
        m = (b_ - a_).T
        m.index = names
        for z in m.columns:
            for c, n in enumerate(names):
                if c not in sup[int(z)]:
                    m.loc[n, z] = np.nan
        im = ax.imshow(m.values, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        for (i, j), v in np.ndenumerate(m.values):
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.5)
        ax.set_xticks(range(m.shape[1]))
        ax.set_xticklabels([f"z{z}" for z in m.columns], fontsize=8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_title(f"k = {k}")
    fig.colorbar(im, ax=axes, shrink=0.8, label="F1, EU model minus zone model")
    fig.suptitle("TESSERA: per-species F1 of the EU model minus the zone model (mean of 3 draws; blank: not supported)")
    fig.savefig(out / "species_diff.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def analysis(df: pd.DataFrame, fx: pd.DataFrame, share: pd.DataFrame, names: list[str], sup: dict, out: Path) -> None:
    L = ["# Analysis tables (TESSERA v2 and the U-Net)", "",
         "Parcel Macro-F1 over each zone's supported species, last state, unless stated.", ""]
    p = home_and_eu(df)
    # headline per arm and k
    L += ["## EU model minus zone model, over 9 zones x 3 draws", "",
          "| Arm | k | zone model | EU model | EU - zone | range of zone means | zones EU < zone (mean) | "
          "zone-draw pairs EU < zone | OA EU - zone |", "|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        for k in sorted(p.k.unique()):
            s = p[(p.arm == a) & (p.k == k)]
            zm = s.groupby("zone")["diff"].mean()
            L.append(f"| {ARMS[a][0]} | {k} | {s.macro_f1_zone.mean():.3f} | {s.macro_f1_eu.mean():.3f} | "
                     f"{s['diff'].mean():+.3f} | {zm.min():+.3f} to {zm.max():+.3f} | {(zm < 0).sum()} of {len(zm)} | "
                     f"{(s['diff'] < 0).sum()} of {len(s)} | {s.diff_acc.mean():+.3f} |")
    # draw spread: sd over draws of the 9-zone mean
    L += ["", "## Draw-to-draw spread of the 9-zone mean (standard deviation over the 3 draws)", "",
          "| Arm | k | zone model | EU model | EU - zone |", "|---|---|---|---|---|"]
    for a in ARMS:
        for k in sorted(p.k.unique()):
            s = p[(p.arm == a) & (p.k == k)].groupby("draw")[["macro_f1_zone", "macro_f1_eu", "diff"]].mean()
            L.append(f"| {ARMS[a][0]} | {k} | {s.macro_f1_zone.std():.3f} | {s.macro_f1_eu.std():.3f} | "
                     f"{s['diff'].std():.3f} |")
    # per zone table
    for a in ARMS:
        L += ["", f"## {ARMS[a][0]}: zone model / EU model per zone (mean of 3 draws)", "",
              "| Zone | EU share (k = 250) | " + " | ".join(f"k = {k}" for k in sorted(p.k.unique())) + " |",
              "|---|---|" + "---|" * p.k.nunique()]
        for z in sorted(p.zone.unique()):
            cells = []
            for k in sorted(p.k.unique()):
                s = p[(p.arm == a) & (p.k == k) & (p.zone == z)]
                cells.append(f"{s.macro_f1_zone.mean():.3f} / {s.macro_f1_eu.mean():.3f} ({s['diff'].mean():+.3f})")
            sh = share[(share.zone == z) & (share.k == 250)].share.iloc[0]
            L.append(f"| {z} | {sh * 100:.1f} % | " + " | ".join(cells) + " |")
    # home share correlation
    g = p.merge(share, on=["zone", "k"]).groupby(["arm", "k", "zone"]).agg(diff=("diff", "mean"),
                                                                           share=("share", "first")).reset_index()
    L += ["", "## Correlation of EU - zone with the zone's share of the EU sample (Spearman, 9 zones)", "",
          "| Arm | k = 10 | k = 50 | k = 250 |", "|---|---|---|---|"]
    for a in ARMS:
        L.append(f"| {ARMS[a][0]} | " + " | ".join(
            f"{g[(g.arm == a) & (g.k == k)][['diff', 'share']].corr('spearman').iloc[0, 1]:+.2f}"
            for k in (10, 50, 250)) + " |")
    # k* against home parcels
    r = kstar_rows(df, share)
    f = lambda v: "<10" if v < 0 else (">250" if np.isinf(v) else f"{v:.0f}")
    L += ["", "## TESSERA: the EU model in zone labels (k*) against the zone labels it holds", "",
          "k* reads the EU model's score off the zone model's curve (log-linear between 10, 50 and 250). Home: the EU "
          "draw's parcels per species from the zone (share x k). Per draw: k* on that draw's own nested zone curve.",
          "", "| Zone | k = 50: home / k* (mean curve) / k* per draw | k = 250: home / k* (mean curve) / k* per draw |",
          "|---|---|---|"]
    for z in sorted(r.zone.unique()):
        cells = []
        for k in (50, 250):
            m = r[(r.zone == z) & (r.k == k) & (r.draw == -1)].iloc[0]
            per = r[(r.zone == z) & (r.k == k) & (r.draw >= 0)].sort_values("draw")
            cells.append(f"{m.home_per_species:.0f} / {f(m.kstar)} / " + ", ".join(f(v) for v in per.kstar))
        L.append(f"| {z} | " + " | ".join(cells) + " |")
    for k in (50, 250):
        per = r[(r.k == k) & (r.draw >= 0)]
        L.append(f"\nk = {k}: k* above the home parcels in {int((per.above_home == 1).sum())} of {len(per)} zone-draw "
                 f"pairs, below in {int((per.above_home == 0).sum())}, unresolved (k* < 10 above fewer than 10 home "
                 f"parcels) in {int(per.above_home.isna().sum())}.")
    # TESSERA minus U-Net
    d = df[df.rule == "last"]
    home = d[(d.model == "EU") | (d.pool == d.zone.astype(str))]
    w = home.pivot_table(index=["model", "k", "draw", "zone"], columns="arm", values="macro_f1").dropna()
    w["diff"] = w["tessera_v2_medium"] - w["unet_r18_scratch_s2s1"]
    w = w.reset_index()
    L += ["", "## TESSERA minus U-Net on the same draws and test parcels", "",
          "| Model | k | TESSERA | U-Net | difference | zone-draw cells TESSERA ahead |", "|---|---|---|---|---|---|"]
    for m in ("zone", "EU"):
        for k in sorted(w.k.unique()):
            s = w[(w.model == m) & (w.k == k)]
            L.append(f"| {m} | {k} | {s.tessera_v2_medium.mean():.3f} | {s.unet_r18_scratch_s2s1.mean():.3f} | "
                     f"{s['diff'].mean():+.3f} | {(s['diff'] > 0).sum()} of {len(s)} |")
    # convergence
    L += ["", "## Final training loss (mean over fits; chance ln 9 = 2.197)", "",
          "| Arm | model | k = 10 | k = 50 | k = 250 | parcels per update (k = 250) |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        for m in ("zone", "EU"):
            s = fx[(fx.arm == a) & (fx.model == m)]
            L.append(f"| {ARMS[a][0]} | {m} | " + " | ".join(f"{s[s.k == k].final_train.mean():.3f}" for k in (10, 50, 250))
                     + f" | {s[s.k == 250].parcels_per_update.min():.1f} to {s[s.k == 250].parcels_per_update.max():.1f} |")
    u = fx[fx.arm == "unet_r18_scratch_s2s1"].pivot_table(index="pool", columns="k", values="final_train")
    L += ["", "U-Net final training loss per pool (mean of 3 draws):", "", "| Pool | k = 10 | k = 50 | k = 250 |",
          "|---|---|---|---|"] + [f"| {i} | " + " | ".join(f"{v:.2f}" for v in r) + " |" for i, r in u.iterrows()]
    # validation check
    w2 = df.pivot_table(index=["arm", "pool", "k", "draw", "zone"], columns="rule", values="macro_f1").dropna()
    w2 = w2[(w2.index.get_level_values("pool") == "EU")
            | (w2.index.get_level_values("pool") == w2.index.get_level_values("zone").astype(str))]
    L += ["", "## Validation-chosen state minus last state (parcel Macro-F1, every fit and test zone)", "",
          "| Arm | k | mean | min | max | chosen step (median) |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        for k in (10, 50, 250):
            s = w2.xs(a, level="arm")
            s = s[s.index.get_level_values("k") == k]
            dd = s.val_chosen - s["last"]
            st = fx[(fx.arm == a) & (fx.k == k)].val_chosen_step.median()
            L.append(f"| {ARMS[a][0]} | {k} | {dd.mean():+.3f} | {dd.min():+.3f} | {dd.max():+.3f} | {st:.0f} |")
    # per species mean over zones
    L += ["", "## Per-species F1, TESSERA, zone model / EU model (mean over supported zones and draws)", "",
          "| Species | " + " | ".join(f"k = {k}" for k in (10, 50, 250)) + " |", "|---|---|---|---|"]
    t = d[d.arm == "tessera_v2_medium"]
    for c, n in enumerate(names):
        cells = []
        for k in (10, 50, 250):
            zz = [z for z in sup if c in sup[z]]
            hz = t[(t.model == "zone") & (t.pool == t.zone.astype(str)) & (t.k == k) & t.zone.isin(zz)][f"f1_{n}"].mean()
            ee = t[(t.model == "EU") & (t.k == k) & t.zone.isin(zz)][f"f1_{n}"].mean()
            cells.append(f"{hz:.3f} / {ee:.3f} ({ee - hz:+.3f})")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    # test set sizes
    n = d[(d.arm == "tessera_v2_medium") & (d.model == "EU") & (d.k == 10) & (d.draw == 0)].set_index("zone").n_test
    L += ["", "Test parcels per zone: " + ", ".join(f"{z}: {v:,}" for z, v in n.items()), ""]
    (out / "analysis.md").write_text("\n".join(L))


def test_mix(chips: Path, split_dir: Path, names: list[str]) -> list[str]:
    """Share of each species among each zone's test parcels (a parcel counted once, in its largest piece's zone)."""
    cp = pd.read_parquet(chips / "chip_parcels.parquet")
    c = pd.read_csv(split_dir / "chips.csv", usecols=["chip_id", "split", "zone"])
    t = cp.merge(c[c.split == "test"], on="chip_id").sort_values("pixels").drop_duplicates("parcel_id", keep="last")
    m = t.groupby(["zone", "class_index"]).size().unstack(1).fillna(0)
    m = m.div(m.sum(1), axis=0) * 100
    L = ["## Species mix of each zone's test parcels (%)", "", "| Zone | " + " | ".join(names) + " |",
         "|---|" + "---|" * len(names)]
    L += [f"| {z} | " + " | ".join(f"{r.get(i, 0):.1f}" for i in range(len(names))) + " |" for z, r in m.iterrows()]
    return L + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", default="EU_2021_zones9")
    args = ap.parse_args()
    from gfm4agri.pipeline.config import resolve_split

    import report as rp

    chips = REPO / "data" / "eurocrops_chips" / args.chips
    split_dir = resolve_split(chips)
    names = [c["name"] for c in json.loads((chips / "manifest.json").read_text())["classes"]]
    sup = rp.supported(chips, split_dir, names)
    out = HERE / "figures_tessera_unet"
    df = pd.read_csv(out / "scores.csv")
    df = df[df.arm.isin(ARMS)]
    df["pool"] = df.pool.astype(str)
    fx = fits(REPO / "results" / EXPERIMENT / args.chips)
    share = eu_share(split_dir)
    fx.to_csv(out / "fits.csv", index=False)
    share.to_csv(out / "eu_share.csv", index=False)
    figures(df, fx, share, names, sup, out)
    analysis(df, fx, share, names, sup, out)
    with open(out / "analysis.md", "a") as fh:
        fh.write("\n".join(test_mix(chips, split_dir, names)))
    print(f"{len(df)} score rows, {len(fx)} fits -> {out}")


if __name__ == "__main__":
    main()
