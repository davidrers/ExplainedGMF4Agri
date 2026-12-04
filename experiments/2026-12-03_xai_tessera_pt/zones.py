"""Estonia against Portugal (Q5): does crop-only TESSERA take its evidence from its own zone's season?

    poetry run python experiments/2026-12-03_xai_tessera_pt/zones.py

**Test, per field.** The field's window profile (the consensus of occlusion, SHAP and IG, as in `compare_crop.py`)
against the AUC map of its species in its own country and in the other country: Spearman with the own map minus
Spearman with the other map. Above 0, the field's evidence follows its own zone's season more than the other zone's.
Per species and country, the mean difference with a 95 % bootstrap interval over fields (2,000 draws). A species
*follows its zone* when the interval is above 0 in both countries, *partly* in one. The same for each method apart.
The test has power only where the two maps differ: the Spearman between the two countries' maps is given beside it.

**Fields.** Each country's explained fields that its crop-only model predicts correctly by the explained score
(``explained_right``), one copy per parcel. Portugal's sample was drawn as correct by its crop-only model's stored
predictions; Estonia's by the two-head model's, so Estonia's fields are also required to be correct by the crop-only
model's stored predictions (majority vote over the field's pixels, as the sample did). Species with a map in both
countries and 10 such fields or more in a country.

**Second test, the season's shift (added after the first, which reacts to competitor-driven dips in a map as much as
to the season).** Per field, the centre month of its positive evidence: the windows' centre months weighted by the
evidence clipped at 0 (occlusion, SHAP and drop apart; the consensus is a rank and has no magnitude). Per species, the
shift of the mean centre from Estonia to Portugal with a 95 % bootstrap interval, against the shift of the map's centre
by the same rule: the windows' centre months weighted by the AUC above the map's lowest window. A map whose range (best
minus worst window) is under 0.10 has no clear seasonal peak, and its shift is not read. Because a species-against-
the-rest map moves with the competitors as well, the crop's own season is also given: the month of its median NDVI
peak in each country's training fields, from the monthly composites the model reads (the weighted NDVI centre is not
used: gap-filled winter months and autumn regrowth pull it). The model moves with the season when its shift follows
the green peak's.

**Caveat.** Each map is the species against the rest of its own country: Portugal's rest is olive, vineyards and
orchards, Estonia's cereals and grassland. A difference between the maps is part phenology, part competitors.

Reads ``figures/{EE,PT}/window_values.npz`` (from `compare_crop.py`) and ``reference/{ee,pt}_block_auc.csv``. Writes
``figures/zones.png``, ``figures/zones_profiles.png``, ``figures/zones_shift.png`` and ``figures/zones.md``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIG = HERE / "figures"
WN = ["Jan-Mar", "Feb-Apr", "Mar-May", "Apr-Jun", "May-Jul", "Jun-Aug", "Jul-Sep", "Aug-Oct", "Sep-Nov", "Oct-Dec"]
PROPS = ["Visible", "Red-edge", "NIR", "SWIR", "VV", "VH", "NDVI", "NDMI"]
METHODS = ["Consensus", "Occlusion", "SHAP", "IG", "Drop"]
COUNTRY = {"EE": "Estonia", "PT": "Portugal"}
OTHER = {"EE": "PT", "PT": "EE"}
TIE = 0.02
MIN_RANGE = 0.10
MONTHS3 = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def month_label(x: float) -> str:
    """A centre month index (0 = Jan) as a month, or a pair of months for a half."""
    m, fr = int(np.floor(x)), x - np.floor(x)
    return MONTHS3[m] if fr < 0.25 else (f"{MONTHS3[m]}/{MONTHS3[m + 1]}" if fr < 0.75 else MONTHS3[m + 1])
MIN_FIELDS = 10
FIELDS = {"EE": REPO / "results/2026-11-26_xai_tessera_blocks/EE_2021_rev/auc_map/fields.parquet",
          "PT": REPO / "results/2026-12-03_xai_tessera_pt/PT/auc_map/fields.parquet"}
EE_CELL = REPO / "results/kshot/EE_2021_rev/tessera_v2_medium/P100_draw0_seed0"
EE_CHIPS = REPO / "data/eurocrops_chips/EE_2021_rev/chips"


def window_maps(run: str) -> dict[str, np.ndarray]:
    """Per species, each window's AUC: that of its best property (as `compare_crop.auc_maps`)."""
    a = pd.read_csv(HERE / "reference" / f"{run.lower()}_block_auc.csv")
    a = a[a.scale == "window"]
    out = {}
    for s, g in a.groupby("species"):
        cell = g.set_index(["period", "name"]).auc
        out[s] = np.array([[cell[(w, p)] for p in PROPS] for w in WN]).max(1)
    return out


def green_peak(run: str, species: list[str]) -> dict[str, int]:
    """Per species, the month (0 = Jan) of the median NDVI peak over the country's training fields."""
    t = pd.read_parquet(FIELDS[run], columns=["species"] + [f"{m}_{b}" for m in MONTHS3 for b in ("B04", "B08")])
    out = {}
    for s in species:
        g = t[t.species == s]
        nd = np.stack([(g[f"{m}_B08"] - g[f"{m}_B04"]) / (g[f"{m}_B08"] + g[f"{m}_B04"]) for m in MONTHS3], 1)
        out[s] = int(np.nanargmax(np.nanmedian(nd, 0)))
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok])[0]) if ok.sum() > 2 else np.nan


def boot(v: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    s = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def ee_crop_only_correct(chips: np.ndarray, fields: np.ndarray) -> np.ndarray:
    """Whether Estonia's crop-only model's stored predictions get each (chip, field) right (class majority vote)."""
    import rasterio

    st = np.load(EE_CELL / "predictions_test.npz")
    pos = {c: i for i, c in enumerate(st["ids"])}
    k = len(json.loads((EE_CELL / "results.json").read_text())["class_names"])
    out = np.zeros(len(chips), bool)
    for chip in np.unique(chips):
        with rasterio.open(EE_CHIPS / f"{chip}.parcels.tif") as p, rasterio.open(EE_CHIPS / f"{chip}.mask.tif") as m:
            par, mask = p.read(1), m.read(1).astype(np.int64)
        pred = st["pred"][pos[chip]].astype(np.int64)
        for j in np.flatnonzero(chips == chip):
            pix = par == fields[j]
            lab = mask[pix]
            lab = lab[lab >= 0]
            out[j] = len(lab) > 0 and np.bincount(pred[pix], minlength=k).argmax() == np.bincount(lab, minlength=k).argmax()
    return out


def load(run: str) -> dict:
    d = dict(np.load(FIG / run / "window_values.npz"))
    keep = d["explained_right"].astype(bool)
    if run == "EE":
        keep &= ee_crop_only_correct(d["chip"], d["field"])
    return {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in d.items()}


def main() -> None:
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(HERE))
    import compare_crop as C  # noqa: E402  (style and md only)

    C.style()
    maps = {r: window_maps(r) for r in ("EE", "PT")}
    D = {r: load(r) for r in ("EE", "PT")}
    shared = sorted(set(maps["EE"]) & set(maps["PT"]))
    print("species with a map in both countries:", shared)
    rows, mrows = [], []
    for s in shared:
        for r in ("EE", "PT"):
            sel = D[r]["species"] == s
            n = int(sel.sum())
            if n < MIN_FIELDS:
                continue
            own, oth = maps[r][s], maps[OTHER[r]][s]
            for m in METHODS:
                P = D[r][m][sel]
                ro = np.array([spearman(p, own) for p in P])
                rt = np.array([spearman(p, oth) for p in P])
                mean, lo, hi = boot(ro - rt)
                rec = {"species": s, "fields of": COUNTRY[r], "n": n, "method": m, "own": float(np.nanmedian(ro)),
                       "other": float(np.nanmedian(rt)), "diff": mean, "lo": lo, "hi": hi}
                (rows if m == "Consensus" else mrows).append(rec)
    T, M = pd.DataFrame(rows), pd.DataFrame(mrows)

    def call(g: pd.DataFrame) -> str:
        if len(g) < 2:
            return "one country only"
        up = int((g.lo > 0).sum())
        return "follows its zone" if up == 2 else ("partly" if up == 1 else "does not")

    summ = []
    for s in shared:
        g = T[T.species == s]
        row = {"species": s, "maps alike (Spearman EE vs PT)": f"{spearman(maps['EE'][s], maps['PT'][s]):+.2f}"}
        for r in ("EE", "PT"):
            a = maps[r][s]
            row[f"main AUC windows, {COUNTRY[r]}"] = ", ".join(WN[i] for i in np.flatnonzero(a >= a.max() - TIE))
            h = g[g["fields of"] == COUNTRY[r]]
            if len(h):
                prof = np.nanmean(D[r]["Consensus"][D[r]["species"] == s], 0)
                row[f"model's main window, {COUNTRY[r]}"] = WN[int(np.nanargmax(prof))]
                x = h.iloc[0]
                row[f"own - other map, {COUNTRY[r]} fields"] = f"{x['diff']:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}] (n {int(x.n)})"
            else:
                row[f"model's main window, {COUNTRY[r]}"] = "—"
                row[f"own - other map, {COUNTRY[r]} fields"] = f"under {MIN_FIELDS} fields"
        row["verdict"] = call(g)
        summ.append(row)
    S = pd.DataFrame(summ)

    # figure 1: the difference per species and country, consensus
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(shared) + 1.6))
    seen = set()
    for k, s in enumerate(shared):
        for j, r in enumerate(("EE", "PT")):
            h = T[(T.species == s) & (T["fields of"] == COUNTRY[r])]
            if not len(h):
                continue
            x = h.iloc[0]
            y = k + (j - 0.5) * 0.3
            col = "#2a78d6" if r == "EE" else "#eb6834"
            ax.plot([x.lo, x.hi], [y, y], color=col, lw=2)
            lab = f"{COUNTRY[r]}'s fields"
            ax.plot(x["diff"], y, "o", color=col, ms=6, label=None if lab in seen else lab)
            seen.add(lab)
    ax.axvline(0, color="#c3c2b7", lw=1)
    ax.set_yticks(range(len(shared)), shared)
    ax.invert_yaxis()
    ax.set_xlabel("Spearman with own country's map minus with the other country's map (mean, 95 % interval)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Does a field's evidence follow its own zone's season? (consensus of the methods)", loc="left", fontsize=10)
    fig.savefig(FIG / "zones.png")
    plt.close(fig)

    # figure 2: mean profiles with both countries' maps
    fig, axes = plt.subplots(len(shared), 2, figsize=(11, 2.2 * len(shared) + 0.9), squeeze=False,
                             gridspec_kw={"hspace": 0.75, "wspace": 0.35})
    for i, s in enumerate(shared):
        for j, r in enumerate(("EE", "PT")):
            ax = axes[i, j]
            ax2 = ax.twinx()
            own, oth = maps[r][s], maps[OTHER[r]][s]
            ax2.bar(range(10), own - 0.5, bottom=0.5, color=["#b4b2a8" if v >= own.max() - TIE else "#dcdbd5" for v in own],
                    width=0.75, zorder=0)
            ax2.plot(range(10), oth, color="#55554f", ls="--", lw=1.2, marker="x", ms=4)
            ax2.set_ylim(0.5, 1.0)
            ax2.tick_params(axis="y", labelsize=7)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
            sel = D[r]["species"] == s
            if sel.sum():
                ax.plot(range(10), np.nanmean(D[r]["Consensus"][sel], 0), color="#3a3a37", lw=1.8, marker="o", ms=3.5)
            ax.set_ylim(0, 1)
            ax.set_xticks(range(10), [w[:3] for w in WN], fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.set_title(f"{s}, {COUNTRY[r]} ({int(sel.sum())} fields)", loc="left", fontsize=9)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend([Line2D([], [], color="#3a3a37", marker="o", lw=1.8), Patch(color="#dcdbd5"), Patch(color="#b4b2a8"),
                Line2D([], [], color="#55554f", ls="--", marker="x")],
               ["model: mean consensus rank of the window (left axis)", "own country's AUC (right axis)",
                "own country's main AUC windows", "the other country's AUC for the species (right axis)"],
               frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("The same crop in two zones: crop-only TESSERA's windows against each country's AUC", x=0.01, ha="left",
                 y=0.995, fontsize=10)
    fig.savefig(FIG / "zones_profiles.png")
    plt.close(fig)

    # second test: the shift of the evidence's centre month
    centre = np.arange(10) + 1.0                                   # window k covers months k..k+2 (0 = Jan)
    cen = lambda P: (np.clip(P, 0, None) * centre).sum(1) / np.maximum(np.clip(P, 0, None).sum(1), 1e-9)  # noqa: E731
    rng = np.random.default_rng(0)
    peak = {r: green_peak(r, shared) for r in ("EE", "PT")}
    crow = []
    for s in shared:
        if min((D[r]["species"] == s).sum() for r in ("EE", "PT")) < MIN_FIELDS:
            continue
        wgt = {r: maps[r][s] - maps[r][s].min() for r in ("EE", "PT")}
        mc = {r: float((wgt[r] * centre).sum() / wgt[r].sum()) for r in ("EE", "PT")}
        rng_ = {r: float(np.ptp(maps[r][s])) for r in ("EE", "PT")}
        clear = min(rng_.values()) >= MIN_RANGE
        row = {"species": s, "AUC shift": mc["PT"] - mc["EE"], "clear": clear,
               "green": peak["PT"][s] - peak["EE"][s], "green peak": f"EE {MONTHS3[peak['EE'][s]]}, PT {MONTHS3[peak['PT'][s]]}",
               "AUC centre": f"EE {month_label(mc['EE'])}, PT {month_label(mc['PT'])}",
               "AUC range": f"EE {rng_['EE']:.2f}, PT {rng_['PT']:.2f}"}
        for m in ("Occlusion", "SHAP", "Drop"):
            c = {r: cen(D[r][m][D[r]["species"] == s]) for r in ("EE", "PT")}
            b = [rng.choice(c["PT"], len(c["PT"])).mean() - rng.choice(c["EE"], len(c["EE"])).mean() for _ in range(2000)]
            row[m] = (c["PT"].mean() - c["EE"].mean(), np.percentile(b, 2.5), np.percentile(b, 97.5),
                      c["EE"].mean(), c["PT"].mean())
        crow.append(row)

    fig, ax = plt.subplots(figsize=(11, 0.6 * len(crow) + 1.7))
    mcol = {"Occlusion": "#2a78d6", "SHAP": "#1baf7a", "Drop": "#eb6834"}
    for k, row in enumerate(crow):
        ax.plot(row["AUC shift"], k, marker="D", ms=7, ls="none", zorder=3, color="#3a3a37",
                mfc="#3a3a37" if row["clear"] else "none",
                label=("AUC map (hollow: a map with no clear peak, range < 0.10)" if k == 0 else None))
        ax.plot(row["green"], k, marker="^", ms=9, ls="none", zorder=3, color="#5a9e3a",
                label="the crop's NDVI peak" if k == 0 else None)
        for j, m in enumerate(("Occlusion", "SHAP", "Drop")):
            d, lo, hi = row[m][:3]
            y = k + (j - 1) * 0.22
            ax.plot([lo, hi], [y, y], color=mcol[m], lw=2)
            ax.plot(d, y, "o", color=mcol[m], ms=5, label=m if k == 0 else None)
    ax.axvline(0, color="#c3c2b7", lw=1)
    ax.set_yticks(range(len(crow)), [r["species"] for r in crow])
    ax.invert_yaxis()
    ax.set_xlabel("shift from Estonia to Portugal, in months (below 0 = earlier in Portugal)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title("Does the evidence move with the season? Centre month of the positive evidence (mean, 95 % interval)",
                 loc="left", fontsize=10)
    fig.savefig(FIG / "zones_shift.png")
    plt.close(fig)
    CT = pd.DataFrame([{"species": r["species"], "NDVI peak": r["green peak"], "NDVI peak shift": f"{r['green']:+d}",
                        "AUC range": r["AUC range"], "AUC centre": r["AUC centre"],
                        "AUC shift (months)": f"{r['AUC shift']:+.1f}" if r["clear"] else f"({r['AUC shift']:+.1f}, no clear peak)",
                        **{f"{m}: EE → PT (shift)": f"{month_label(r[m][3])} → {month_label(r[m][4])} "
                           f"({r[m][0]:+.1f} [{r[m][1]:+.1f}, {r[m][2]:+.1f}])" for m in ("Occlusion", "SHAP", "Drop")}}
                       for r in crow])

    fmt = lambda df: df.assign(**{c: df[c].map(lambda v: f"{v:+.2f}") for c in ("own", "other", "diff", "lo", "hi")})  # noqa: E731
    text = (f"Species with a map in both countries: {', '.join(shared)}.\n\n### Own map against the other country's map\n\n"
            + C.md(S) + "\n\n### The season's shift: centre month of the positive evidence\n\n" + C.md(CT)
            + "\n\n### Own map against the other country's map, per method\n\n" + C.md(fmt(M)) + "\n")
    (FIG / "zones.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
