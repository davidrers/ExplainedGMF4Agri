"""Portugal: crop-only TESSERA against the U-Net baseline: do the two models rely on the same windows and properties
for the same field? A copy of `experiments/2026-12-03_xai_unet_baseline/models.py`.

    poetry run python experiments/2026-12-03_xai_tessera_pt/models_pt.py

**Fields**: those both models predict correctly (stored predictions and explained score), out of the 483 explained by
both. **Per field**: the Spearman correlation between the two models' block rankings (windows: the consensus of
occlusion, SHAP and IG; properties and cells: occlusion, the cleanest at those levels) and whether their top block is
the same. **Null**: the same baseline field against the other TESSERA fields of its species (mean over them).
Agreement above the null is specific to the field; at the null, the two models share only the crop's typical
pattern. There is no seed-to-seed disagreement to judge against (one fit per model). Intervals: 95 % bootstrap over
fields.

Writes ``figures/PT_unet/models.png``, ``models_profiles.png`` and ``models.md``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
os.environ["XAI_RUN"] = "PT"
import compare_crop as CT  # noqa: E402  (Portugal's TESSERA, with its own chain and blocks)
import compare_unet_pt as CU  # noqa: E402

LEVELS = [("window", "Consensus", "windows (consensus)"), ("window", "Occlusion", "windows (occlusion)"),
          ("property", "Occlusion", "properties (occlusion)"), ("cell", "Occlusion", "cells (occlusion)")]
COL = {"TESSERA": "#2a78d6", "U-Net baseline": "#eb6834"}


def main() -> None:
    import matplotlib.pyplot as plt

    CU.style()
    dt, Xt, _, _ = CT.load()
    du, Xu, _, _ = CU.load()
    Xu.pop("extra", None)
    for lv in ("window", "property", "cell"):
        Xt[lv]["Consensus"] = CT.consensus(Xt, lv)
        Xu[lv]["Consensus"] = CU.consensus(Xu, lv)
    key = lambda d: list(zip(d.chip, d.field))  # noqa: E731
    it = {k: i for i, k in enumerate(key(dt))}
    pairs = [(it[k], j) for j, k in enumerate(key(du)) if k in it]
    ti, ui = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    both = dt.explained_right.to_numpy()[ti] & du.explained_right.to_numpy()[ui]
    ti, ui = ti[both], ui[both]
    sp = du.species.to_numpy()[ui]
    print(f"{len(pairs)} fields explained by both; {both.sum()} predicted correctly by both")

    rows = []
    for lv, m, label in LEVELS:
        A, B = Xt[lv][m][ti], Xu[lv][m][ui]
        for k in range(len(ti)):
            same = np.flatnonzero((sp == sp[k]) & (np.arange(len(ti)) != k))
            null = np.nanmean([CU.spearman(B[k], A[j]) for j in same]) if len(same) else np.nan
            rows.append({"level": label, "species": sp[k], "rho": CU.spearman(A[k], B[k]), "null": null,
                         "same_top": int(np.nanargmax(A[k])) == int(np.nanargmax(B[k])), "n_units": A.shape[1]})
    F = pd.DataFrame(rows)
    F["d"] = F.rho - F.null
    order = [s for s in ["potatoes", "rapeseed", "oats", "buckwheat", "wheat", "dry pulses", "maize", "barley", "rye",
                         "grassland", "forage legumes"] if s in set(sp)]

    def summ(g):
        m, lo, hi = CU.boot(g.d.to_numpy())
        return pd.Series({"fields": len(g), "Spearman, same field (median)": g.rho.median(),
                          "Spearman, other fields of the species (median)": g.null.median(),
                          "same field minus other fields": f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                          "same top block": g.same_top.mean(), "chance": 1 / g.n_units.iloc[0],
                          "_d": m, "_lo": lo, "_hi": hi})

    P = F.groupby("level", sort=False).apply(summ, include_groups=False).reset_index()
    S = F.groupby(["level", "species"], sort=False).apply(summ, include_groups=False).reset_index()

    # figure 1: per species, field-specific agreement between the two models
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(17, 0.36 * len(order) + 1.8), sharey=True,
                             gridspec_kw={"wspace": 0.55})
    for ax, (lv, m, label) in zip(axes, LEVELS):
        g = S[S.level == label].set_index("species").reindex(order)
        y = np.arange(len(order))[::-1]
        ax.axvline(0, color="#c3c2b7", lw=1)
        ax.hlines(y, g._lo, g._hi, color="#8a8a83", lw=2)
        ax.scatter(g._d, y, s=40, color="#3a3a37", zorder=3)
        for yy, r_, st in zip(y, g["Spearman, same field (median)"], g["same top block"]):
            ax.text(1.02, yy, f"{r_:+.2f} | {st:.0%}", transform=ax.get_yaxis_transform(), va="center", fontsize=7,
                    color="#55554f")
        ax.set_yticks(y, order)
        ax.set_title(label, loc="left", fontsize=9.5)
        ax.set_xlabel("Spearman, same field minus other fields", fontsize=8)
    fig.text(0.99, 0.985, "right margin: median Spearman for the same field | share with the same top block",
             ha="right", fontsize=8, color="#55554f")
    fig.suptitle("Do TESSERA and the U-Net baseline rely on the same blocks for the same field? (fields both predict "
                 "correctly; 95 % intervals)", x=0.01, ha="left", y=1.05, fontsize=10)
    fig.savefig(CU.FIG / "models.png")
    plt.close(fig)

    # figure 2: the species' mean window and property profiles of the two models (occlusion, scaled)
    cols = 4
    rws = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rws * 2, cols, figsize=(13, 2.4 * rws * 2), squeeze=False,
                             gridspec_kw={"hspace": 0.75, "wspace": 0.3})
    for k, s in enumerate(order):
        sel = sp == s
        for r_off, (lv, units, labs) in enumerate((("window", CU.WN, [w[:3] for w in CU.WN]),
                                                   ("property", CU.PROPS, ["Vis", "RE", "NIR", "SWIR", "VV", "VH", "NDVI", "NDMI"]))):
            ax = axes[(k // cols) * 2 + r_off, k % cols]
            for name, Xm, idx in (("TESSERA", Xt, ti), ("U-Net baseline", Xu, ui)):
                v = np.nanmean(Xm[lv]["Occlusion"][idx[sel]], 0)
                ax.plot(range(len(units)), v / (np.nanmax(np.abs(v)) or 1), marker="o", ms=3, lw=1.5, color=COL[name],
                        label=name)
            ax.axhline(0, color="#c3c2b7", lw=0.8)
            ax.set_xticks(range(len(units)), labs, fontsize=6.5, rotation=45 if lv == "property" else 0)
            ax.tick_params(axis="y", labelsize=7)
            ax.set_title(f"{s} ({int(sel.sum())}), {'windows' if lv == 'window' else 'properties'}", loc="left", fontsize=8.5)
    for k in range(len(order), rws * cols):
        axes[(k // cols) * 2, k % cols].axis("off")
        axes[(k // cols) * 2 + 1, k % cols].axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Occlusion: the species' mean fall per window and property, each model scaled to its largest (fields "
                 "both predict correctly)", x=0.01, ha="left", y=0.995, fontsize=10)
    fig.savefig(CU.FIG / "models_profiles.png")
    plt.close(fig)

    hide = lambda d: d[[c for c in d.columns if not c.startswith("_")]]  # noqa: E731
    text = (f"{both.sum()} fields predicted correctly by both models, of the {len(pairs)} explained by both.\n\n"
            "### Pooled\n\n" + CU.md(hide(P)) + "\n\n### Per species\n\n" + CU.md(hide(S)) + "\n")
    (CU.FIG / "models.md").write_text(text)
    F.to_csv(CU.FIG / "models_fields.csv.gz", index=False, float_format="%.4f")
    print(CU.md(hide(P)))


if __name__ == "__main__":
    main()
