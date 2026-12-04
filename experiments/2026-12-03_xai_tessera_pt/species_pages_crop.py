"""One page per species: when and on what the model finds its evidence, against the AUC, beside the crop's 2021 NDVI.

    XAI_RUN=PT poetry run python experiments/2026-12-03_xai_tessera_pt/species_pages_crop.py

A copy of `experiments/2026-11-26_xai_tessera_blocks/species_pages.py` for a crop-only run. For Estonia the dense NDVI
curves of that run are used; Portugal has none, so its panel (d) shows the monthly composites of its training fields.

Per species, one figure with four panels: (a) the 10 three-month windows and (b) the 12 single months, each method's
mean evidence over the species' correctly predicted fields (left axis, scaled to its largest value) and the AUC of each
window or month (right axis, 0.5 to 1; a window's or month's AUC is that of its best property); (c) the 8 properties
the same way (a property's AUC is that of its best window); (d) the dense Sentinel-2 NDVI of 2021 for each of the
species' classes (`phenology_2021.py`, class median over parcels with the interquartile band) with the monthly
composites the model reads (thin dashed, training fields). Then the window x property maps and the verdict.

Writes ``SPECIES.md`` and ``figures/species/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import chain_crop as chain  # noqa: E402
import compare_crop as C  # noqa: E402

BLOCKS_RESULTS = chain.REPO / "results/2026-11-26_xai_tessera_blocks/EE_2021_rev"

OUT = C.FIG / "species"
MONTHS = chain.MONTHS
PROPS = C.PROPS
CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
AUC_BAR, AUC_MAIN = "#dcdbd5", "#b4b2a8"
ORDER = ["potatoes", "rapeseed", "oats", "buckwheat", "wheat", "dry pulses", "maize", "barley", "rye", "grassland",
         "forage legumes", "vegetables", "orchards"]
MONTH_DOY = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])


def month_values(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """``(n, 12)`` SHAP and IG per month for every field of ``compare.load``, in its order."""
    out, keys = {"SHAP": [], "IG": []}, []
    for f in sorted((chain.results_dir() / "explain").glob("*.npz")):
        if f.name.endswith(".part.npz"):
            continue
        d = np.load(f)
        r = np.arange(len(d["field"]))
        keys += [(f.stem, int(x)) for x in d["field"]]
        out["SHAP"].append(d["shap_months"][r, :, d["a_idx"]])
        out["IG"].append(d["ig"][:, 0].sum(-1))
    pos = {k: i for i, k in enumerate(keys)}
    idx = np.array([pos[(c, int(x))] for c, x in zip(df.chip, df.field)])          # compare.load's fields, deduplicated
    return {k: np.concatenate(v, 0)[idx] for k, v in out.items()}


SHORT = {"Visible": "Vis", "Red-edge": "RE", "NIR": "NIR", "SWIR": "SWIR", "VV": "VV", "VH": "VH", "NDVI": "NDVI",
         "NDMI": "NDMI"}


def month_auc() -> dict[str, tuple[np.ndarray, list[str]]]:
    """Per species: each month's AUC (its best property) and that property's short name."""
    a = pd.read_csv(HERE / "reference" / f"{chain.RUN.lower()}_block_auc.csv")
    a = a[(a.scale == "month") & a.name.isin(PROPS)]
    out = {}
    for s, g in a.groupby("species"):
        best = g.loc[g.groupby("period").auc.idxmax()].set_index("period").reindex(MONTHS)
        out[s] = (best.auc.to_numpy(), [SHORT[n] for n in best.name])
    return out


def window_initials(w: str) -> str:
    a, b = chain.WINDOWS[C.WN.index(w)]
    return "".join(MONTHS[k][0] for k in range(a, b))


def evidence_panel(ax, units, labels, auc, methods: dict, title: str, bar_labels: list[str] | None = None):
    """Left axis: each method's mean evidence scaled to its largest; right axis: the AUC (0.5 to 1)."""
    ax2 = ax.twinx()
    main = auc >= np.nanmax(auc) - C.TIE
    ax2.bar(range(len(units)), auc - 0.5, bottom=0.5, color=[AUC_MAIN if m else AUC_BAR for m in main], width=0.75,
            zorder=0, label="AUC (right axis; darker = main cue, within 0.02 of the best)")
    ax2.set_ylim(0.5, 1.0)
    ax2.set_ylabel("AUC", fontsize=8, color="#55554f")
    ax2.tick_params(axis="y", labelsize=7)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    low = -0.3
    for m, v in methods.items():
        if np.all(~np.isfinite(v)):
            continue
        sc = np.nanmax(np.abs(v)) or 1
        ax.plot(range(len(units)), v / sc, marker="o", ms=3.5, lw=1.7, color=C.COLOR[m], label=m)
        low = min(low, float(np.nanmin(v / sc)) - 0.08)
    ax.axhline(0, color="#c3c2b7", lw=0.8)
    ax.set_ylim(low, 1.1)                             # every value visible, IG's negative splits included
    for k, lab in enumerate(bar_labels or []):        # what each bar rests on, in front of the lines
        ax.text(k, auc[k] + 0.006, lab, transform=ax2.transData, ha="center", va="bottom", fontsize=5.8,
                color="#3a3a37", rotation=90, zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", fc="#fcfcfb", ec="none", alpha=0.85))
    ax.set_ylabel("evidence (scaled to its largest)", fontsize=8)
    ax.set_xticks(range(len(units)), labels, fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title(title, loc="left", fontsize=9.5)
    return ax2


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    C.style()
    OUT.mkdir(parents=True, exist_ok=True)
    df, X, total, _ = C.load()
    for lv in C.METHODS:
        X[lv]["Consensus"] = C.consensus(X, lv)
    maps, mauc = C.auc_maps(), month_auc()
    mv = month_values(df)
    keep = df.explained_right.to_numpy() & df.species.isin(list(maps)).to_numpy()
    F = pd.read_csv(C.FIG / "fields.csv.gz")

    res = json.loads((chain.CELL / "results.json").read_text())
    names = res["class_names"]
    species_of, sidx = chain.species_of_classes(names)
    # the model's F1 on the test set: per species from the pixel confusion matrix (classes summed), per class pixel and parcel
    met = json.loads((chain.results_dir() / "metrics.json").read_text())        # from metrics_crop.py
    conf = np.array(met["pixel_confusion"], float)
    S = np.zeros((len(species_of), len(species_of)))
    for i in range(len(names)):
        for j in range(len(names)):
            S[sidx[i], sidx[j]] += conf[i, j]
    f1_species = dict(zip(species_of, 2 * np.diag(S) / np.maximum(S.sum(0) + S.sum(1), 1)))
    f1_px, f1_pc = met["pixel_f1"], met["parcel_f1"]
    cls_species = {n: species_of[sidx[k]] for k, n in enumerate(names)}
    curves_f = BLOCKS_RESULTS / "phenology" / "s2_curves_2021.parquet" if chain.RUN == "EE" else Path("/nonexistent")
    curves = pd.read_parquet(curves_f) if curves_f.exists() else None
    if curves is not None:
        curves = curves[curves.year == 2021]
        curves["cls"] = curves.crop.str.replace(" ", "_")
    tr = pd.read_parquet((BLOCKS_RESULTS if chain.RUN == "EE" else chain.results_dir()) / "auc_map" / "fields.parquet",
                         columns=["cls"] + [f"{m}_{b}" for m in MONTHS for b in ("B04", "B08")])
    tr["name"] = [names[c] for c in tr.cls]
    comp = {}
    for n, g in tr.groupby("name"):
        nd = np.stack([(g[f"{m}_B08"] - g[f"{m}_B04"]) / (g[f"{m}_B08"] + g[f"{m}_B04"]) for m in MONTHS], 1)
        comp[n] = (np.nanmedian(nd, 0), len(g))

    def verdict(s, lv):
        g = F[(F.species == s) & (F.level == lv) & (F.method == "Consensus")]
        h = g.hit.mean()
        m, lo, hi = C.boot(g.d_rho.to_numpy())
        v = "agrees" if lo > 0 and h >= 0.5 else ("partly" if lo > 0 or h >= 0.5 else "does not agree")
        return v, h, m, lo, hi, C.chance(maps[s][lv])

    sections = []
    wlab = [w[:3] for w in C.WN]
    rank = {"agrees": 0, "partly": 1, "does not agree": 2}
    expl = [s for s in maps if (keep & (df.species == s).to_numpy()).sum() >= 5]
    order = sorted(expl, key=lambda s: (rank[verdict(s, "window")[0]], -verdict(s, "window")[2]))
    order += [s for s in species_of if s not in order and any(cls_species[n] == s for n in names)
              and s in set(tr["name"].map(cls_species))]
    for s in order:
        classes = [n for n in names if cls_species[n] == s]
        explained = s in maps and (keep & (df.species == s).to_numpy()).sum() >= 5
        if explained:
            fig, axes = plt.subplots(2, 2, figsize=(13, 7.4), gridspec_kw={"hspace": 0.45, "wspace": 0.32})
            sel = keep & (df.species == s).to_numpy()
            n = int(sel.sum())
            grid = maps[s]["grid"]                                                   # (10 windows, 8 properties)
            evidence_panel(axes[0, 0], C.WN, wlab, maps[s]["window"],
                           {m: np.nanmean(X["window"][m][sel], 0) for m in ["Occlusion", "SHAP", "IG", "Drop"]},
                           "(a) Three-month windows (labelled by their first month)",
                           [SHORT[PROPS[int(np.argmax(grid[k]))]] for k in range(len(C.WN))])
            evidence_panel(axes[0, 1], MONTHS, [m[0] for m in MONTHS], mauc[s][0],
                           {m: np.nanmean(mv[m][sel], 0) for m in ["SHAP", "IG"]},
                           "(b) Single months (SHAP and IG only)", mauc[s][1])
            evidence_panel(axes[1, 0], PROPS, ["Vis", "RE", "NIR", "SWIR", "VV", "VH", "NDVI", "NDMI"],
                           maps[s]["property"],
                           {m: np.nanmean(X["property"][m][sel], 0) for m in ["Occlusion", "SHAP (groups)", "IG"]},
                           "(c) Properties (SHAP: the six band groups only)",
                           [window_initials(C.WN[int(np.argmax(grid[:, j]))]) for j in range(len(PROPS))])
            ax = axes[1, 1]
        else:
            fig, ax = plt.subplots(figsize=(6.6, 3.6))
            n = 0
        # (d) NDVI 2021 per class
        top_w = None
        if explained:
            vc = pd.Series([C.WN[int(np.nanargmax(X["window"]["Consensus"][i]))] for i in np.flatnonzero(sel)]).value_counts()
            top_w = vc.index[0]
            a, b = chain.WINDOWS[C.WN.index(top_w)]
            ax.axvspan(MONTH_DOY[a] - 15, MONTH_DOY[b - 1] + 15, color="#e7e6e1", lw=0, zorder=0)
            bw = C.WN[int(np.argmax(maps[s]["window"]))]
            a2, b2 = chain.WINDOWS[C.WN.index(bw)]
            ax.axvspan(MONTH_DOY[a2] - 15, MONTH_DOY[b2 - 1] + 15, fill=False, ec="#55554f", ls="--", lw=1, zorder=0)
        handles = []
        for k, cl in enumerate(classes):
            col = CLASS_COLORS[k % 3]
            label = cl.replace("_", " ")
            if curves is not None and (curves.cls == cl).any():
                g = curves[curves.cls == cl].sort_values("dekad_doy")
                ax.fill_between(g.dekad_doy, g.NDVI_q25, g.NDVI_q75, color=col, alpha=0.15, lw=0)
                ax.plot(g.dekad_doy, g.NDVI_median, color=col, lw=2)
                label += f" ({int(g.n_parcels.max())} parcels"
            else:
                label += " (monthly composites only" if chain.RUN != "EE" else " (no dense curve"
            if cl in comp:
                ax.plot(MONTH_DOY, comp[cl][0], color=col, lw=1, ls="--", marker=".", ms=4)
                label += f"; {comp[cl][1]:,} training fields)"
            else:
                label += ")"
            handles.append(Line2D([0], [0], color=col, lw=2, label=label))
        handles += [Line2D([0], [0], color="#55554f", lw=1, ls="--", marker=".", label="monthly composites (what the model reads)")]
        if explained:
            handles += [Patch(color="#e7e6e1", label=f"the model's main window ({top_w})"),
                        Patch(fill=False, ec="#55554f", ls="--", label=f"the best AUC window ({bw})")]
        ax.set_xlim(*((60, 320) if curves is not None else (0, 365)))
        ax.set_ylim(0, 1)
        ax.set_xticks(*((MONTH_DOY[2:11], MONTHS[2:11]) if curves is not None else (MONTH_DOY, MONTHS)), fontsize=7)
        ax.set_ylabel("NDVI", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title("(d) NDVI 2021 per class " + ("(dense Sentinel-2, median and middle half)" if curves is not None
                     else "(monthly composites, training fields, median)"), loc="left", fontsize=9.5)
        ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=1)
        if explained:
            h, l = axes[0, 0].get_legend_handles_labels()
            h2, l2 = axes[0, 0].get_figure().axes[4].get_legend_handles_labels() if len(fig.axes) > 4 else ([], [])
            meth = [Line2D([0], [0], color=C.COLOR[m], lw=1.7, marker="o", ms=3.5, label=m)
                    for m in ["Occlusion", "SHAP", "IG", "Drop"]]
            fig.legend(handles=meth + [Patch(color=AUC_BAR, label="AUC (right axis)"),
                                       Patch(color=AUC_MAIN, label="AUC main cue (within 0.02 of the best)")],
                       frameon=False, fontsize=8, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.985))
            fig.suptitle(f"{s}: model F1 {f1_species[s]:.2f} per pixel; {n} correctly predicted fields explained",
                         x=0.01, ha="left", y=1.03, fontsize=11, fontweight="bold")
        else:
            fig.suptitle(f"{s}: model F1 {f1_species[s]:.2f}; not explained (no correctly predicted field)", x=0.01,
                         ha="left", y=1.04, fontsize=11, fontweight="bold")
        stem = s.replace(" ", "_")
        fig.savefig(OUT / f"{stem}.png")
        plt.close(fig)

        # text
        if explained:
            vw, hw, mw, lw_, hw_, cw = verdict(s, "window")
            vp, hp, mp, lp, hp_, cp_ = verdict(s, "property")
            mainw = [C.WN[k] for k in np.flatnonzero(maps[s]["window"] >= maps[s]["window"].max() - C.TIE)]
            mainp = [PROPS[k] for k in np.flatnonzero(maps[s]["property"] >= maps[s]["property"].max() - C.TIE)]
            tp = pd.Series([PROPS[int(np.nanargmax(X["property"]["Occlusion"][i]))] for i in np.flatnonzero(sel)]).value_counts().index[0]
            txt = (f"**When:** {vw} (top window a main AUC window for {hw:.0%} of fields, {cw:.0%} by chance; ranking own "
                   f"minus other maps {mw:+.2f} [{lw_:+.2f}, {hw_:+.2f}]). The model's main window is **{top_w}** "
                   f"(AUC {maps[s]['window'][C.WN.index(top_w)]:.2f}); the main AUC windows are {', '.join(mainw)} "
                   f"(best {maps[s]['window'].max():.2f}).  \n"
                   f"**Which property:** {vp} ({hp:.0%}, {cp_:.0%} by chance; {mp:+.2f} [{lp:+.2f}, {hp_:+.2f}]). "
                   f"Occlusion's main property is **{tp}** (AUC {maps[s]['property'][PROPS.index(tp)]:.2f}); the main "
                   f"AUC properties are {', '.join(mainp)} (best {maps[s]['property'].max():.2f}).")
        else:
            txt = "No correctly predicted test field, so no explanation; only the NDVI curves are shown."
        cls_f1 = ", ".join(f"{c.replace('_', ' ')} {f1_px[c]:.2f} / {f1_pc[c]:.2f}" for c in classes)
        txt = (f"**Model F1 (test set):** {f1_species[s]:.2f} per pixel for the species (classes summed); per class, pixel "
               f"/ parcel: {cls_f1}.  \n") + txt
        sections.append((s, stem, txt))

    text = [HEAD]
    for s, stem, txt in sections:
        text += [f"## {s.capitalize()}\n", f"![{s}](figures/species/{stem}.png)\n", txt + "\n"]
    vrows = []
    for s in expl:
        row = {"species": s, "model F1 (pixel)": f"{f1_species[s]:.2f}"}
        for lv in ("window", "property", "cell"):
            v, h, *_r, ch = verdict(s, lv)
            row[C.PLURAL[lv]] = f"{'**' + v + '**' if v == 'agrees' else v} ({h:.0%}; chance {ch:.0%})"
        vrows.append(row)
    head = HEAD.replace("figures/", f"figures/{chain.RUN}/")
    text[0] = head
    body = "\n".join(text[1:]).replace("](figures/species/", f"](figures/{chain.RUN}/species/")
    text = [head, body]
    text += ([DENSE_NOTE] if chain.RUN == "EE" else []) + [MAPS_SECTION.replace("figures/maps.png", f"figures/{chain.RUN}/maps.png"),
             VERDICT_HEAD.replace("figures/verdict.png", f"figures/{chain.RUN}/verdict.png"), C.md(pd.DataFrame(vrows)), ""]
    (HERE / f"SPECIES_{chain.RUN}.md").write_text("\n".join(text))
    print(f"wrote SPECIES_{chain.RUN}.md, {len(sections)} species; dense curves {'found' if curves is not None else 'pending'}")


HEAD = """# Crop-only TESSERA, per species: windows, months, properties and the NDVI, against the AUC

Generated by `species_pages_crop.py` ([REPORT.md](REPORT.md)). Species are ordered by how well the model's windows
agree with the country's AUC map (agrees, partly, does not agree); species without an explanation come last.

**How to read a figure.** The title gives the model's F1 for the species on the test set (per pixel, its classes summed);
the text below each figure gives each class's pixel and parcel F1.

- *Panels a to c*: each line is a method's mean evidence over the species' correctly predicted fields, scaled to its
  largest value (left axis; below 0 = works against the species). The grey bars are the AUC of the same block (right
  axis, 0.5 to 1): how well that block alone separates the species from the other crops in the training fields; the
  darker bars are the main AUC cues (within 0.02 of the best). A window's or month's AUC is that of its best property, a
  property's that of its best window, and the small label on each bar names it: the property for a window or month
  (Vis, RE = red-edge, NIR, SWIR, VV, VH, NDVI, NDMI), the window for a property (its months' initials, MJJ = May-Jul).
  The bar's value is the three-month (or one-month) mean of that property's best band, so the lines, which hide the
  whole block, and the bars do not measure quite the same thing.
- *Panel b*: single months by SHAP and IG only; occlusion and drop were run on the three-month windows, not on single
  months, in this run.
- *Panel d*: the 2021 NDVI of each of the species' classes. For Estonia, from dense Sentinel-2 (every acquisition,
  cloud screened, on a ten-day grid; the class median over parcels across Estonia with the middle half shaded, as in
  notebook 07), with the monthly composite the model reads as a thin dashed line (training fields). For Portugal no
  dense curves were pulled: the line is the monthly composite the model reads, the median over the training fields.
  The grey band is the model's main window, the dashed box the window with the best AUC.
"""

DENSE_NOTE = """## What the dense curves add

The monthly composites the model reads follow the dense curves, but blur what happens within a month. Three examples
from the figures above: winter rapeseed's NDVI dips in late May while it flowers yellow, then recovers in June; peas
fall from about 0.8 in late June to 0.35 by late July as they ripen, where the composites show June 0.63 and July
0.57; grassland dips in early July after the first cut and regrows from August. "Dried pulses / protein crops" stays
green into the autumn like a forage, unlike peas and beans, which is part of why the model rarely gets it right.
"""

MAPS_SECTION = """## Window × property: the AUC map and the model's evidence

![Window x property maps](figures/maps.png)

Per species, the AUC of each window × property cell (left) beside the model's mean evidence on the same grid by
occlusion and IG (dot: the top cell).

**Why only occlusion and IG.** A cell is one property in one window, and only these two methods give a value for it:

- **SHAP** was computed as two separate games, over the 12 months and over the 6 band groups. Neither splits into
  window × property cells, and a game whose players are the 80 cells would need about 2,300 model runs per field
  (against 238 for the two games), most of a day per chip on the hub GPU.
- **Drop** marks a whole frame as not observed. TESSERA can lose all of Sentinel-2 or all of Sentinel-1 in a month, but
  not one band group, so a cell such as "May-Jul red-edge" cannot be dropped.
- **IG** is shown, but its split between correlated bands (red-edge against NIR, an index against its brightness) is
  unstable; read its cells with that in mind.
"""

VERDICT_HEAD = """## Verdict

![Verdict](figures/verdict.png)

Per species and level, the consensus ranking's Spearman with the species' own AUC map minus with the other species'
maps (dot, 95 % interval over fields), and at the right the share of fields whose top block is a main AUC cue.
*Agrees*: the interval is above 0 and the share is at least half; *partly*: one of the two.
"""


if __name__ == "__main__":
    main()
