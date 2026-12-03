"""Estonia against Portugal (Q5): does crop-only TESSERA move its evidence to each country's own season?

    poetry run python experiments/2026-12-03_xai_tessera_pt/zones.py

Reads the species' mean profiles each country's run wrote (``figures/{EE,PT}/profiles.csv``, from `compare_crop.py`):
for every species explained in both countries, the windows by each method and the country's own AUC of each window.
Per species and country: the model's main window (consensus), the main AUC window, and the shift between countries
of each, in months (the difference of the windows' first months). The model moves with the season when its shift
follows the AUC's.

Writes ``figures/zones.png`` and ``figures/zones.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
WN = ["Jan-Mar", "Feb-Apr", "Mar-May", "Apr-Jun", "May-Jul", "Jun-Aug", "Jul-Sep", "Aug-Oct", "Sep-Nov", "Oct-Dec"]
COL = {"Consensus": "#3a3a37", "Occlusion": "#2a78d6", "SHAP": "#1baf7a", "IG": "#eda100", "Drop": "#eb6834"}


def main() -> None:
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(HERE))
    import compare_crop as C  # noqa: E402  (style and md only)

    C.style()
    P = {r: pd.read_csv(FIG / r / "profiles.csv") for r in ("EE", "PT")}
    shared = sorted(set(P["EE"].species) & set(P["PT"].species))
    rows = []
    for s in shared:
        row = {"species": s}
        for r in ("EE", "PT"):
            g = P[r][(P[r].species == s) & (P[r].level == "window")]
            cons = g[g.method == "Consensus"].set_index("unit").reindex(WN)
            row[f"fields {r}"] = int(cons.fields.iloc[0])
            row[f"model {r}"] = WN[int(np.nanargmax(cons.value))]
            row[f"AUC best {r}"] = f"{WN[int(np.nanargmax(cons.auc))]} ({np.nanmax(cons.auc):.2f})"
            row[f"_m{r}"], row[f"_a{r}"] = int(np.nanargmax(cons.value)), int(np.nanargmax(cons.auc))
        row["model shift (months, PT - EE)"] = row["_mPT"] - row["_mEE"]
        row["AUC shift (months, PT - EE)"] = row["_aPT"] - row["_aEE"]
        rows.append(row)
    T = pd.DataFrame(rows)

    fig, axes = plt.subplots(len(shared), 2, figsize=(11, 2.3 * len(shared) + 0.8), squeeze=False,
                             gridspec_kw={"hspace": 0.7, "wspace": 0.35})
    for i, s in enumerate(shared):
        for j, r in enumerate(("EE", "PT")):
            ax = axes[i, j]
            g = P[r][(P[r].species == s) & (P[r].level == "window")]
            auc = g[g.method == "Consensus"].set_index("unit").reindex(WN).auc.to_numpy()
            ax2 = ax.twinx()
            ax2.bar(range(10), auc - 0.5, bottom=0.5, color="#dcdbd5", width=0.75, zorder=0)
            ax2.set_ylim(0.5, 1.0)
            ax2.tick_params(axis="y", labelsize=7)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
            for m in ("Occlusion", "SHAP", "IG", "Drop"):
                v = g[g.method == m].set_index("unit").reindex(WN).value.to_numpy()
                ax.plot(range(10), v / (np.nanmax(np.abs(v)) or 1), marker="o", ms=3, lw=1.4, color=COL[m], label=m)
            ax.axhline(0, color="#c3c2b7", lw=0.8)
            ax.set_xticks(range(10), [w[:3] for w in WN], fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.set_title(f"{s}, {'Estonia' if r == 'EE' else 'Portugal'} ({int(g.fields.iloc[0])} fields)", loc="left",
                         fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h + [plt.Rectangle((0, 0), 1, 1, color="#dcdbd5")], l + ["AUC of the window (right axis)"], frameon=False,
               fontsize=8, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("The same crop in two zones: crop-only TESSERA's evidence per window (left axis, scaled) and each "
                 "country's AUC (right axis)", x=0.01, ha="left", y=0.995, fontsize=10)
    fig.savefig(FIG / "zones.png")
    plt.close(fig)
    hide = T[[c for c in T.columns if not c.startswith("_")]]
    (FIG / "zones.md").write_text(C.md(hide) + "\n")
    print(C.md(hide))


if __name__ == "__main__":
    main()
