"""One report per country with TESSERA and its baseline side by side, from the explanations already computed.

    poetry run python experiments/2026-12-04_xai_tessera_vs_baseline/unified.py --run EE
    poetry run python experiments/2026-12-04_xai_tessera_vs_baseline/unified.py --run PT

**The pairs.**

* ``EE``: the two-head models of the main workflow at K = 100 %, TESSERA (explained in
  `experiments/2026-11-26_xai_tessera_blocks`) and its baseline, PRUE from ImageNet
  (`experiments/2026-12-03_xai_unet_baseline`).
* ``PT``: Portugal's crop-only models, TESSERA and the ResNet-18 U-Net from scratch (`experiments/2026-12-03_xai_tessera_pt`).

**Fields.** One copy per parcel (a parcel crossing a chip edge was sampled in both chips; the copy with more interior
pixels is kept). A species is shown for both models on the fields **both** predict correctly (by their explained
scores), when it has 5 or more; otherwise for TESSERA alone, on its own correct fields, when it has 10 or more. Blocks, methods, AUC map and
verdict rule are those of the source experiments: *agrees* = the interval of the consensus ranking's Spearman with the
species' own map minus with the other species' maps is above 0, and the top block is a main AUC cue (within 0.02 of
the best) for half the fields or more; *partly* = one of the two.

**TESSERA against the baseline**, per field both get right: the Spearman between the two models' block rankings,
against the same baseline field compared with the other TESSERA fields of its species (the crop's typical pattern),
and the share of fields whose top block is the same.

Writes ``REPORT_<run>.md`` and ``figures/<run>/``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_DOY = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
SHORT = {"Visible": "Vis", "Red-edge": "RE", "NIR": "NIR", "SWIR": "SWIR", "VV": "VV", "VH": "VH", "NDVI": "NDVI",
         "NDMI": "NDMI"}
CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
AUC_BAR, AUC_MAIN = "#dcdbd5", "#b4b2a8"
T_COL, U_COL = "#2a78d6", "#eb6834"
MIN_FIELDS = 5
MIN_ALONE = 10            # a species shown for TESSERA alone needs 10 fields (triticale, 5, is left out as before)
TIE = 0.02
LEVELS = ("window", "property", "cell")
PLURAL = {"window": "windows", "property": "properties", "cell": "cells"}


def setup(run: str) -> dict:
    """The two models' comparison modules (each with its own chain), the AUC reference and the NDVI sources."""
    if run == "EE":
        tdir, udir = EXP / "2026-11-26_xai_tessera_blocks", EXP / "2026-12-03_xai_unet_baseline"
        sys.path[:0] = [str(tdir), str(udir), str(REPO / "src")]
        import compare as CT  # noqa: E402
        import compare_unet as CU  # noqa: E402
        res = REPO / "results/2026-11-26_xai_tessera_blocks/EE_2021_rev"
        return {"CT": CT, "CU": CU, "ref": tdir / "reference" / "ee_block_auc.csv",
                "curves": res / "phenology" / "s2_curves_2021.parquet", "fields": res / "auc_map" / "fields.parquet",
                "country": "Estonia", "T": "TESSERA (two-head)", "U": "PRUE baseline (two-head, from ImageNet)",
                "Ushort": "PRUE", "src_T": "2026-11-26_xai_tessera_blocks", "src_U": "2026-12-03_xai_unet_baseline",
                "old_T": tdir / "figures" / "tables.md", "old_U": udir / "figures" / "tables.md",
                "why": "the earlier reports kept 12 parcels twice (sampled in two chips) and judged each model on its own "
                       "correct fields; here each parcel counts once and both models are judged on the fields both get right"}
    d = EXP / "2026-12-03_xai_tessera_pt"
    sys.path[:0] = [str(d), str(REPO / "src")]
    os.environ["XAI_RUN"] = "PT"
    import compare_crop as CT  # noqa: E402
    import compare_unet_pt as CU  # noqa: E402
    return {"CT": CT, "CU": CU, "ref": d / "reference" / "pt_block_auc.csv", "curves": None,
            "fields": REPO / "results/2026-12-03_xai_tessera_pt/PT/auc_map/fields.parquet",
            "country": "Portugal", "T": "TESSERA (crop-only)", "U": "U-Net baseline (crop-only, ResNet-18 from scratch)",
            "Ushort": "U-Net", "src_T": "2026-12-03_xai_tessera_pt", "src_U": "2026-12-03_xai_tessera_pt",
            "old_T": d / "figures" / "PT" / "tables.md", "old_U": d / "figures" / "PT_unet" / "tables.md",
            "why": "the earlier report judged TESSERA on all its correct fields; here it is judged on the fields the "
                   "baseline also gets right"}


def dedup(df, X):
    """One copy per parcel: the one with more interior pixels (ties: the first chip)."""
    order = df.sort_values(["n_interior", "chip"], ascending=[False, True], kind="stable")
    sel = np.sort(order.drop_duplicates("field").index.to_numpy())
    take = lambda v: v[sel] if isinstance(v, np.ndarray) and len(v) == len(df) else (  # noqa: E731
        {k: take(w) for k, w in v.items()} if isinstance(v, dict) else v)
    return df.loc[sel].reset_index(drop=True), take(X)


def month_values(results_dir: Path, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """``(n, 12)`` SHAP and IG per month for the fields of ``df``, in its order."""
    out, keys = {"SHAP": [], "IG": []}, []
    for f in sorted((results_dir / "explain").glob("*.npz")):
        if f.name.endswith(".part.npz"):
            continue
        d = np.load(f)
        r = np.arange(len(d["field"]))
        keys += [(f.stem, int(x)) for x in d["field"]]
        out["SHAP"].append(d["shap_months"][r, :, d["a_idx"]])
        out["IG"].append(d["ig"][:, 0].sum(-1))
    pos = {k: i for i, k in enumerate(keys)}
    idx = np.array([pos[(c, int(x))] for c, x in zip(df.chip, df.field)])
    return {k: np.concatenate(v, 0)[idx] for k, v in out.items()}


def month_auc(ref: Path, props: list[str]) -> dict[str, tuple[np.ndarray, list[str]]]:
    a = pd.read_csv(ref)
    a = a[(a.scale == "month") & a.name.isin(props)]
    out = {}
    for s, g in a.groupby("species"):
        best = g.loc[g.groupby("period").auc.idxmax()].set_index("period").reindex(MONTHS)
        out[s] = (best.auc.to_numpy(), [SHORT[n] for n in best.name])
    return out


def f1_info(chain) -> dict:
    """Test-set F1: per species (pixel confusion, classes summed), per class pixel and parcel, and the macro scores."""
    res = json.loads((chain.CELL / "results.json").read_text())
    names = res["class_names"]
    species, sidx = chain.species_of_classes(names)
    if "crop_metrics" in res:
        conf = np.array(res["crop_metrics"]["confusion"], float)
        px = {c: res["crop_metrics"]["per_class"][c]["f1"] for c in names}
        pc = res["parcel_metrics"]["per_class_f1"]
        macro = (res["crop_metrics"]["macro_f1"], res["parcel_metrics"]["macro_f1"])
    else:
        met = json.loads((chain.results_dir() / "metrics.json").read_text())
        conf = np.array(met["pixel_confusion"], float)
        px, pc = met["pixel_f1"], met["parcel_f1"]
        macro = (met["pixel_macro_f1"], met["parcel_macro_f1"])
    S = np.zeros((len(species), len(species)))
    for i in range(len(names)):
        for j in range(len(names)):
            S[sidx[i], sidx[j]] += conf[i, j]
    return {"names": names, "species": dict(zip(species, 2 * np.diag(S) / np.maximum(S.sum(0) + S.sum(1), 1))),
            "px": px, "pc": pc, "macro": macro, "cls_species": {n: species[sidx[k]] for k, n in enumerate(names)}}


def old_verdicts(path: Path) -> dict:
    """The consensus verdicts of an earlier report's ``tables.md``: (species, level) -> (verdict, hit, fields)."""
    sec = path.read_text().split("### Verdict per species")[1].split("### ")[0]
    out = {}
    for line in sec.splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) > 4 and c[1] in LEVELS:
            out[(c[0], c[1])] = (c[3], c[4].split(" ")[0], c[2])
    return out


def evidence_panel(ax, units, labels, auc, lines: list, title: str, bar_labels=None):
    """Right axis: the AUC (0.5 to 1). Left axis: each line scaled to its largest; ``lines`` = (values, colour, style)."""
    ax2 = ax.twinx()
    main = auc >= np.nanmax(auc) - TIE
    ax2.bar(range(len(units)), auc - 0.5, bottom=0.5, color=[AUC_MAIN if m else AUC_BAR for m in main], width=0.75, zorder=0)
    ax2.set_ylim(0.5, 1.0)
    ax2.set_ylabel("AUC", fontsize=8, color="#55554f")
    ax2.tick_params(axis="y", labelsize=7)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    low = -0.3
    for v, col, ls in lines:
        if v is None or np.all(~np.isfinite(v)):
            continue
        sc = np.nanmax(np.abs(v)) or 1
        ax.plot(range(len(units)), v / sc, marker="o" if ls == "-" else "s", ms=3.4, lw=1.7 if ls == "-" else 1.5,
                ls=ls, color=col, mfc=col if ls == "-" else "white")
        low = min(low, float(np.nanmin(v / sc)) - 0.08)
    ax.axhline(0, color="#c3c2b7", lw=0.8)
    ax.set_ylim(low, 1.1)
    for k, lab in enumerate(bar_labels or []):
        ax.text(k, auc[k] + 0.006, lab, transform=ax2.transData, ha="center", va="bottom", fontsize=5.8, color="#3a3a37",
                rotation=90, zorder=6, bbox=dict(boxstyle="round,pad=0.12", fc="#fcfcfb", ec="none", alpha=0.85))
    ax.set_ylabel("evidence (scaled to its largest)", fontsize=8)
    ax.set_xticks(range(len(units)), labels, fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title(title, loc="left", fontsize=9.5)


def main(run: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    S = setup(run)
    CT, CU = S["CT"], S["CU"]
    CT.style()
    FIG = HERE / "figures" / run
    (FIG / "species").mkdir(parents=True, exist_ok=True)
    WN, PROPS, WINDOWS = CT.WN, CT.PROPS, CT.chain.WINDOWS
    UNITS = {"window": WN, "property": PROPS, "cell": [f"{w} {p}" for w in WN for p in PROPS]}

    # ---- both models' explanations, one copy per parcel, aligned field by field
    dt, Xt, _, _ = CT.load()
    du, Xu, _, _ = CU.load()
    dt, Xt = dedup(dt, Xt)
    du, Xu = dedup(du, Xu)
    Xt.pop("extra", None)
    Xu.pop("extra", None)
    for lv in LEVELS:
        Xt[lv]["Consensus"] = CT.consensus(Xt, lv)
        Xu[lv]["Consensus"] = CU.consensus(Xu, lv)
    mt, mu = month_values(CT.chain.results_dir(), dt), month_values(CU.chain.results_dir(), du)
    maps, mauc = CT.auc_maps(), month_auc(S["ref"], PROPS)
    ft, fu = f1_info(CT.chain), f1_info(CU.chain)
    kt = {(c, int(f)): i for i, (c, f) in enumerate(zip(dt.chip, dt.field))}
    ku = {(c, int(f)): j for j, (c, f) in enumerate(zip(du.chip, du.field))}
    okt = dt.explained_right.to_numpy() & dt.species.isin(list(maps)).to_numpy()
    shared_keys = [k for k in kt if k in ku and okt[kt[k]] and du.explained_right.iat[ku[k]]]
    TI = np.array([kt[k] for k in shared_keys])
    UI = np.array([ku[k] for k in shared_keys])
    sp_shared = dt.species.to_numpy()[TI]
    sp_own = dt.species.to_numpy()
    both_sp = [s for s in maps if (sp_shared == s).sum() >= MIN_FIELDS]
    tess_only = [s for s in maps if s not in both_sp and (okt & (sp_own == s)).sum() >= MIN_ALONE]
    others = sorted(maps)          # the "other maps" baseline: every species with a map, whatever its test fields

    def fields_of(s: str, model: str) -> np.ndarray:
        """Row indices of model ``T`` or ``U`` for species ``s``: shared fields, or TESSERA's own if not shared."""
        if s in both_sp:
            return (TI if model == "T" else UI)[sp_shared == s]
        return np.flatnonzero(okt & (sp_own == s)) if model == "T" else np.array([], int)

    def verdict(model: str, s: str, lv: str):
        X = Xt if model == "T" else Xu
        idx = fields_of(s, model)
        if not len(idx):
            return None
        h, d = [], []
        for i in idx:
            x = X[lv]["Consensus"][i]
            hh, rho, _ = CT.agree(x, maps[s][lv])
            oth = np.nanmean([CT.agree(x, maps[t][lv])[1] for t in others if t != s])
            h.append(hh)
            d.append(rho - oth)
        m, lo, hi = CT.boot(np.array(d))
        hit = float(np.nanmean(h))
        v = "agrees" if lo > 0 and hit >= 0.5 else ("partly" if lo > 0 or hit >= 0.5 else "does not agree")
        return {"v": v, "hit": hit, "m": m, "lo": lo, "hi": hi, "chance": CT.chance(maps[s][lv]), "n": len(idx),
                "d": np.array(d), "h": np.array(h)}

    V = {(mdl, s, lv): verdict(mdl, s, lv) for mdl in ("T", "U") for s in others for lv in LEVELS}

    # ---- TESSERA against the baseline, per field both get right
    def model_rows(lv: str, method: str):
        A, B = Xt[lv][method][TI], Xu[lv][method][UI]
        out = []
        for k in range(len(TI)):
            same = np.flatnonzero((sp_shared == sp_shared[k]) & (np.arange(len(TI)) != k))
            null = np.nanmean([CT.spearman(B[k], A[j]) for j in same]) if len(same) else np.nan
            ok = np.isfinite(A[k]) & np.isfinite(B[k])
            out.append({"species": sp_shared[k], "rho": CT.spearman(A[k], B[k]), "null": null,
                        "same_top": int(np.nanargmax(np.where(ok, A[k], -np.inf)) == np.nanargmax(np.where(ok, B[k], -np.inf)))})
        return pd.DataFrame(out)

    MLEV = [("window", "Consensus", "windows (consensus)"), ("window", "Occlusion", "windows (occlusion)"),
            ("property", "Occlusion", "properties (occlusion)"), ("cell", "Occlusion", "cells (occlusion)")]
    MR = {lab: model_rows(lv, m).assign(diff=lambda d: d.rho - d.null) for lv, m, lab in MLEV}
    chance_top = {"window": 1 / 10, "property": 1 / 8, "cell": 1 / 80}

    # ---- per species figures and text
    order_rank = {"agrees": 0, "partly": 1, "does not agree": 2}
    order = sorted(both_sp, key=lambda s: (order_rank[V[("T", s, "window")]["v"]], -V[("T", s, "window")]["m"])) + tess_only
    curves = None
    if S["curves"] is not None and S["curves"].exists():
        curves = pd.read_parquet(S["curves"])
        curves = curves[curves.year == 2021]
        curves["cls"] = curves.crop.str.replace(" ", "_")
    tr = pd.read_parquet(S["fields"], columns=["cls"] + [f"{m}_{b}" for m in MONTHS for b in ("B04", "B08")])
    tr["name"] = [ft["names"][c] for c in tr.cls]
    comp = {n: (np.nanmedian(np.stack([(g[f"{m}_B08"] - g[f"{m}_B04"]) / (g[f"{m}_B08"] + g[f"{m}_B04"]) for m in MONTHS], 1), 0),
                len(g)) for n, g in tr.groupby("name")}
    wlab = [w[:3] for w in WN]

    def initials(w: str) -> str:
        a, b = WINDOWS[WN.index(w)]
        return "".join(MONTHS[k][0] for k in range(a, b))

    def top_unit(X, idx, lv, method):
        return pd.Series([UNITS[lv][int(np.nanargmax(X[lv][method][i]))] for i in idx]).value_counts().index[0]

    sections = []
    for s in order:
        it, iu = fields_of(s, "T"), fields_of(s, "U")
        has_u = len(iu) > 0
        grid = maps[s]["grid"]
        fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), gridspec_kw={"hspace": 0.45, "wspace": 0.32})
        L = lambda X, idx, lv, m: np.nanmean(X[lv][m][idx], 0) if len(idx) else None  # noqa: E731
        evidence_panel(axes[0, 0], WN, wlab, maps[s]["window"],
                       [(L(Xt, it, "window", m), CT.COLOR[m], "-") for m in ("Occlusion", "SHAP", "IG", "Drop")]
                       + [(L(Xu, iu, "window", m), CT.COLOR[m], ":") for m in ("Occlusion", "SHAP", "IG")],
                       "(a) Three-month windows (labelled by their first month)",
                       [SHORT[PROPS[int(np.argmax(grid[k]))]] for k in range(len(WN))])
        evidence_panel(axes[0, 1], MONTHS, [m[0] for m in MONTHS], mauc[s][0],
                       [(np.nanmean(mt[m][it], 0), CT.COLOR[m], "-") for m in ("SHAP", "IG")]
                       + [(np.nanmean(mu[m][iu], 0) if has_u else None, CT.COLOR[m], ":") for m in ("SHAP", "IG")],
                       "(b) Single months (SHAP and IG only)", mauc[s][1])
        evidence_panel(axes[1, 0], PROPS, [SHORT[p] for p in PROPS], maps[s]["property"],
                       [(L(Xt, it, "property", m), CT.COLOR[m], "-") for m in ("Occlusion", "SHAP (groups)", "IG")]
                       + [(L(Xu, iu, "property", m), CT.COLOR[m], ":") for m in ("Occlusion", "SHAP (groups)", "IG")],
                       "(c) Properties (SHAP: the six band groups only)",
                       [initials(WN[int(np.argmax(grid[:, j]))]) for j in range(len(PROPS))])
        # (d) NDVI per class, with each model's main window and the best AUC window
        ax = axes[1, 1]
        tw = top_unit(Xt, it, "window", "Consensus")
        uw = top_unit(Xu, iu, "window", "Consensus") if has_u else None
        bw = WN[int(np.argmax(maps[s]["window"]))]
        span = lambda w: (MONTH_DOY[WINDOWS[WN.index(w)][0]] - 15, MONTH_DOY[WINDOWS[WN.index(w)][1] - 1] + 15)  # noqa: E731
        ax.axvspan(*span(tw), ymin=0.5, ymax=1.0, color="#cfe0f5", lw=0, zorder=0)
        if uw:
            ax.axvspan(*span(uw), ymin=0.0, ymax=0.5, color="#fadbc8", lw=0, zorder=0)
        ax.axvspan(*span(bw), fill=False, ec="#55554f", ls="--", lw=1, zorder=0)
        handles = []
        classes = [n for n in ft["names"] if ft["cls_species"][n] == s]
        for k, cl in enumerate(classes):
            col = CLASS_COLORS[k % 3]
            label = cl.replace("_", " ")
            if curves is not None and (curves.cls == cl).any():
                g = curves[curves.cls == cl].sort_values("dekad_doy")
                ax.fill_between(g.dekad_doy, g.NDVI_q25, g.NDVI_q75, color=col, alpha=0.15, lw=0)
                ax.plot(g.dekad_doy, g.NDVI_median, color=col, lw=2)
                label += f" ({int(g.n_parcels.max())} parcels"
            else:
                label += " (monthly composites"
            if cl in comp:
                ax.plot(MONTH_DOY, comp[cl][0], color=col, lw=1 if curves is not None else 2, ls="--" if curves is not None else "-",
                        marker=".", ms=4)
                label += f"; {comp[cl][1]:,} training fields)"
            else:
                label += ")"
            handles.append(Line2D([0], [0], color=col, lw=2, label=label))
        if curves is not None:
            handles.append(Line2D([0], [0], color="#55554f", lw=1, ls="--", marker=".", label="monthly composites (what the models read)"))
        handles += [Patch(color="#cfe0f5", label=f"TESSERA's main window ({tw}; upper half)")]
        if uw:
            handles += [Patch(color="#fadbc8", label=f"the baseline's main window ({uw}; lower half)")]
        handles += [Patch(fill=False, ec="#55554f", ls="--", label=f"the best AUC window ({bw})")]
        dense = curves is not None
        ax.set_xlim(*((60, 320) if dense else (0, 365)))
        ax.set_ylim(0, 1)
        ax.set_xticks(*((MONTH_DOY[2:11], MONTHS[2:11]) if dense else (MONTH_DOY, MONTHS)), fontsize=7)
        ax.set_ylabel("NDVI", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title("(d) NDVI 2021 per class " + ("(dense Sentinel-2, median and middle half)" if dense
                     else "(monthly composites, training fields, median)"), loc="left", fontsize=9.5)
        ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.12))
        meth = [Line2D([0], [0], color=CT.COLOR[m], lw=1.7, label=m) for m in ("Occlusion", "SHAP", "IG", "Drop")]
        style = [Line2D([0], [0], color="#3a3a37", lw=1.7, marker="o", ms=3.4, label="TESSERA (solid)"),
                 Line2D([0], [0], color="#3a3a37", lw=1.5, ls=":", marker="s", mfc="white", ms=3.4,
                        label=f"{S['Ushort']} baseline (dotted; no drop)")]
        fig.legend(handles=meth + style + [Patch(color=AUC_BAR, label="AUC (right axis)"),
                                           Patch(color=AUC_MAIN, label="AUC main cue")],
                   frameon=False, fontsize=8, loc="upper center", ncol=8, bbox_to_anchor=(0.5, 0.985))
        f1t, f1u = ft["species"][s], fu["species"].get(s, np.nan)
        basis = (f"{len(it)} fields both models predict correctly" if has_u else
                 f"baseline: no correctly predicted field; {len(it)} TESSERA fields")
        fig.suptitle(f"{s}: F1 TESSERA {f1t:.2f}, {S['Ushort']} baseline {f1u:.2f} (per pixel); {basis}",
                     x=0.01, ha="left", y=1.03, fontsize=11, fontweight="bold")
        stem = s.replace(" ", "_")
        fig.savefig(FIG / "species" / f"{stem}.png")
        plt.close(fig)

        # text
        cls_f1 = lambda F: ", ".join(f"{c.replace('_', ' ')} {F['px'][c]:.2f} / {F['pc'][c]:.2f}" for c in classes)  # noqa: E731
        vt = lambda lv: V[("T", s, lv)]  # noqa: E731
        vu = lambda lv: V[("U", s, lv)]  # noqa: E731
        fmt = lambda r: f"**{r['v']}**" if r["v"] == "agrees" else r["v"]  # noqa: E731
        mainw = [WN[k] for k in np.flatnonzero(maps[s]["window"] >= maps[s]["window"].max() - TIE)]
        mainp = [PROPS[k] for k in np.flatnonzero(maps[s]["property"] >= maps[s]["property"].max() - TIE)]
        tp = top_unit(Xt, it, "property", "Occlusion")
        txt = [f"**F1 (test set; pixel / parcel per class).** TESSERA: {cls_f1(ft)}. Baseline: {cls_f1(fu)}."]
        if has_u:
            up = top_unit(Xu, iu, "property", "Occlusion")
            mw = MR["windows (consensus)"]
            mw = mw[mw.species == s]
            txt += [f"**When (windows).** TESSERA {fmt(vt('window'))} (top window a main AUC window for {vt('window')['hit']:.0%} "
                    f"of fields); baseline {fmt(vu('window'))} ({vu('window')['hit']:.0%}); chance {vt('window')['chance']:.0%}. "
                    f"Main window: TESSERA **{tw}** (AUC {maps[s]['window'][WN.index(tw)]:.2f}), baseline **{uw}** "
                    f"(AUC {maps[s]['window'][WN.index(uw)]:.2f}); main AUC windows {', '.join(mainw)} (best {maps[s]['window'].max():.2f}).",
                    f"**Which property.** TESSERA {fmt(vt('property'))} ({vt('property')['hit']:.0%}); baseline "
                    f"{fmt(vu('property'))} ({vu('property')['hit']:.0%}); chance {vt('property')['chance']:.0%}. Occlusion's main "
                    f"property: TESSERA **{tp}**, baseline **{up}**; main AUC properties {', '.join(mainp)} "
                    f"(best {maps[s]['property'].max():.2f}).",
                    f"**Do the two models agree?** Per field, their window rankings correlate at {mw.rho.median():.2f} "
                    f"(median; {mw.null.median():.2f} with other TESSERA fields of the species); the same top window for "
                    f"{mw.same_top.mean():.0%} of the fields (chance 10 %)."]
        else:
            txt += [f"**When (windows).** TESSERA {fmt(vt('window'))} ({vt('window')['hit']:.0%}; chance "
                    f"{vt('window')['chance']:.0%}); main window **{tw}**; main AUC windows {', '.join(mainw)}.",
                    f"**Which property.** TESSERA {fmt(vt('property'))} ({vt('property')['hit']:.0%}; chance "
                    f"{vt('property')['chance']:.0%}); occlusion's main property **{tp}**; main AUC properties {', '.join(mainp)}.",
                    "The baseline gets no field of this species right, so it has no explanation here."]
        sections.append((s, stem, "  \n".join(txt)))

    # ---- verdict figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.48 * len(order) + 2.0), sharey=True, gridspec_kw={"wspace": 0.55})
    for a, lv in zip(axes, LEVELS):
        for k, s in enumerate(order):
            for mdl, dy, col in (("T", -0.15, T_COL), ("U", 0.15, U_COL)):
                r = V[(mdl, s, lv)]
                if r is None:
                    continue
                fc = col if r["v"] == "agrees" else ("#ffffff" if r["v"] == "does not agree" else col)
                a.plot([r["lo"], r["hi"]], [k + dy, k + dy], color=col, lw=1.8, alpha=0.8)
                a.plot(r["m"], k + dy, "o", ms=6.5, mec=col, mfc=fc, alpha=1 if r["v"] != "partly" else 0.55)
            t, u = V[("T", s, lv)], V[("U", s, lv)]
            a.text(1.02, k, f"{t['hit']:.0%}" + (f" / {u['hit']:.0%}" if u else ""), transform=a.get_yaxis_transform(),
                   va="center", fontsize=7.5, color="#55554f")
        a.axvline(0, color="#c3c2b7", lw=1)
        a.set_title(PLURAL[lv], loc="left", fontsize=10, fontweight="bold")
        a.set_xlabel("Spearman with own map minus other species' maps", fontsize=8)
    axes[0].set_yticks(range(len(order)), order)
    axes[0].invert_yaxis()
    fig.legend(handles=[Line2D([0], [0], color=T_COL, marker="o", lw=1.8, label="TESSERA"),
                        Line2D([0], [0], color=U_COL, marker="o", lw=1.8, label=f"{S['Ushort']} baseline"),
                        Line2D([0], [0], color="#55554f", marker="o", lw=0, label="filled: agrees; faded: partly; hollow: does not")],
               frameon=False, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{S['country']}: does each model's block ranking follow its species' AUC map? (95 % intervals; right "
                 f"margin: share of fields whose top block is a main cue, TESSERA / baseline)", x=0.01, ha="left", y=1.05,
                 fontsize=10)
    fig.savefig(FIG / "verdict.png")
    plt.close(fig)

    # ---- model agreement figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(both_sp) + 1.8), sharey=True, gridspec_kw={"wspace": 0.4})
    for a, lab in zip(axes, ("windows (consensus)", "properties (occlusion)")):
        R = MR[lab]
        for k, s in enumerate(both_sp):
            g = R[R.species == s]["diff"].to_numpy()
            m, lo, hi = CT.boot(g[np.isfinite(g)]) if np.isfinite(g).sum() > 1 else (np.nan, np.nan, np.nan)
            a.plot([lo, hi], [k, k], color="#3a3a37", lw=1.8)
            a.plot(m, k, "o", color="#3a3a37", ms=6)
            a.text(1.02, k, f"{R[R.species == s].same_top.mean():.0%}", transform=a.get_yaxis_transform(), va="center",
                   fontsize=7.5, color="#55554f")
        a.axvline(0, color="#c3c2b7", lw=1)
        a.set_title(lab, loc="left", fontsize=10, fontweight="bold")
        a.set_xlabel("Spearman TESSERA vs baseline: same field minus other fields of the species", fontsize=8)
    axes[0].set_yticks(range(len(both_sp)), both_sp)
    axes[0].invert_yaxis()
    fig.suptitle(f"{S['country']}: do TESSERA and the baseline rely on the same blocks for the same field? (95 % intervals; "
                 f"right margin: same top block)", x=0.01, ha="left", y=1.02, fontsize=10)
    fig.savefig(FIG / "models.png")
    plt.close(fig)

    # ---- tables
    def vcell(r):
        return "—" if r is None else (f"**{r['v']}**" if r["v"] == "agrees" else r["v"]) + f" ({r['hit']:.0%})"

    vrows = []
    for s in order:
        row = {"species": s, "fields": V[("T", s, "window")]["n"],
               "F1 TESSERA / baseline": f"{ft['species'][s]:.2f} / {fu['species'].get(s, np.nan):.2f}"}
        for lv in LEVELS:
            row[f"{PLURAL[lv]}: TESSERA"] = vcell(V[("T", s, lv)])
            row[f"{PLURAL[lv]}: baseline"] = vcell(V[("U", s, lv)])
            row[f"{PLURAL[lv]}: chance"] = f"{V[('T', s, lv)]['chance']:.0%}"
        vrows.append(row)
    VT = pd.DataFrame(vrows)
    tally = {(mdl, lv): sum(V[(mdl, s, lv)]["v"] == "agrees" for s in both_sp) for mdl in ("T", "U") for lv in LEVELS}
    pooled = []
    for lv in LEVELS:
        row = {"level": PLURAL[lv]}
        for mdl, lab in (("T", "TESSERA"), ("U", "baseline")):
            d = np.concatenate([V[(mdl, s, lv)]["d"] for s in both_sp])
            h = np.concatenate([V[(mdl, s, lv)]["h"] for s in both_sp])
            m, lo, hi = CT.boot(d[np.isfinite(d)])
            row[f"{lab}: hit"] = f"{np.nanmean(h):.0%}"
            row[f"{lab}: own − other maps"] = f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        pooled.append(row)
    PT_ = pd.DataFrame(pooled)
    mp = []
    for lv, m, lab in MLEV:
        R = MR[lab]
        d = R["diff"].to_numpy()
        mm, lo, hi = CT.boot(d[np.isfinite(d)])
        mp.append({"level": lab, "fields": len(R), "Spearman, same field (median)": f"{R.rho.median():.2f}",
                   "other fields of the species (median)": f"{R.null.median():.2f}",
                   "same minus other": f"{mm:+.2f} [{lo:+.2f}, {hi:+.2f}]", "same top block": f"{R.same_top.mean():.0%}",
                   "chance": f"{chance_top[lv]:.0%}"})
    MP = pd.DataFrame(mp)
    ms = []
    for s in both_sp:
        row = {"species": s, "fields": int((sp_shared == s).sum())}
        for lab in ("windows (consensus)", "properties (occlusion)", "cells (occlusion)"):
            R = MR[lab]
            g = R[R.species == s]
            d = g["diff"].to_numpy()
            mm, lo, hi = CT.boot(d[np.isfinite(d)]) if np.isfinite(d).sum() > 1 else (np.nan, np.nan, np.nan)
            row[f"{lab}: same / other"] = f"{g.rho.median():.2f} / {g.null.median():.2f}"
            row[f"{lab}: same minus other"] = f"{mm:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            row[f"{lab}: same top"] = f"{g.same_top.mean():.0%}"
        ms.append(row)
    MS = pd.DataFrame(ms)

    # ---- against the earlier reports
    chg = []
    for mdl, lab in (("T", "TESSERA"), ("U", "baseline")):
        old = old_verdicts(S[f"old_{mdl}"])
        for s in order:
            for lv in LEVELS:
                r = V[(mdl, s, lv)]
                if r is None or (s, lv) not in old or old[(s, lv)][0] == r["v"]:
                    continue
                o = old[(s, lv)]
                chg.append({"model": lab, "species": s, "level": PLURAL[lv],
                            "earlier": f"{o[0]} ({float(o[1]):.0%} of {o[2]} fields)",
                            "here": f"{r['v']} ({r['hit']:.0%} of {r['n']} fields)"})
    n_old = sum(1 for mdl in ("T", "U") for s in order for lv in LEVELS
                if V[(mdl, s, lv)] is not None and (s, lv) in old_verdicts(S[f"old_{mdl}"]))

    # ---- the report
    nb, ns = len(TI), len(both_sp)
    agree_list = lambda mdl, lv: ", ".join(s for s in both_sp if V[(mdl, s, lv)]["v"] == "agrees") or "none"  # noqa: E731
    pw = PT_.set_index("level")
    mpi = MP.set_index("level")
    lines = [f"# XAI in {S['country']}: TESSERA and its baseline side by side",
             "",
             f"Generated by `unified.py --run {run}` from the explanations of `experiments/{S['src_T']}`"
             + ("" if S["src_T"] == S["src_U"] else f" and `experiments/{S['src_U']}`") + ". No model was rerun.",
             "",
             "**In short.**",
             "",
             f"- **Against the AUC map, on the same {nb} fields ({ns} species):** windows agree for TESSERA in "
             f"{tally[('T', 'window')]} of {ns} species ({agree_list('T', 'window')}), for the baseline in "
             f"{tally[('U', 'window')]} ({agree_list('U', 'window')}). Properties: TESSERA {tally[('T', 'property')]}, baseline "
             f"{tally[('U', 'property')]}. Cells: TESSERA {tally[('T', 'cell')]}, baseline {tally[('U', 'cell')]}.",
             f"- **Pooled over these fields** (Spearman with own map minus other maps): windows TESSERA "
             f"{pw.loc['windows', 'TESSERA: own − other maps']}, baseline {pw.loc['windows', 'baseline: own − other maps']}; "
             f"properties TESSERA {pw.loc['properties', 'TESSERA: own − other maps']}, baseline "
             f"{pw.loc['properties', 'baseline: own − other maps']}.",
             f"- **TESSERA against the baseline:** per field, their window rankings correlate at "
             f"{mpi.loc['windows (consensus)', 'Spearman, same field (median)']} (median), against "
             f"{mpi.loc['windows (consensus)', 'other fields of the species (median)']} with other fields of the species; the "
             f"same top window for {mpi.loc['windows (consensus)', 'same top block']} of the fields (chance 10 %). Properties: "
             f"{mpi.loc['properties (occlusion)', 'Spearman, same field (median)']} against "
             f"{mpi.loc['properties (occlusion)', 'other fields of the species (median)']}.",
             "",
             "## The models",
             "",
             "| | model | pixel Macro-F1 | parcel Macro-F1 |",
             "|---|---|---|---|",
             f"| TESSERA | {S['T']} | {ft['macro'][0]:.3f} | {ft['macro'][1]:.3f} |",
             f"| baseline | {S['U']} | {fu['macro'][0]:.3f} | {fu['macro'][1]:.3f} |",
             "",
             f"**Fields.** {len(dt)} explained fields after keeping one copy per parcel. {nb} are predicted correctly by both "
             f"models, in {ns} species with {MIN_FIELDS} or more; every comparison of the two models uses these. "
             + (f"Species the baseline never gets right ({', '.join(tess_only)}) are shown for TESSERA alone, on its own "
                f"correct fields ({MIN_ALONE} or more). " if tess_only else "")
             + "Blocks, methods, AUC map and verdict rule as in the source experiments.",
             "",
             "**How to read a species figure.** Solid lines with dots are TESSERA, dotted lines with open squares the "
             "baseline, one colour per method (drop exists only for TESSERA). Each line is the method's mean evidence over the "
             "fields, scaled to its largest value (left axis; below 0 = works against the species). The grey bars are the AUC "
             "of the same block (right axis, 0.5 to 1), darker = main cue (within 0.02 of the best); the small label on a bar "
             "names the property a window rests on, or the window a property rests on. Panel (d): the NDVI of the species' "
             "classes, with TESSERA's main window shaded blue in the upper half, the baseline's orange in the lower half, and "
             "the best AUC window as a dashed box.",
             ""]
    for s, stem, txt in sections:
        lines += [f"## {s.capitalize()}", "", f"![{s}](figures/{run}/species/{stem}.png)", "", txt, ""]
    lines += ["## Verdict, for each model",
              "",
              f"![Verdict](figures/{run}/verdict.png)",
              "",
              "In brackets: the share of fields whose top block is a main AUC cue. *Agrees*: the interval of own minus other "
              "maps is above 0 and that share is at least half; *partly*: one of the two. An agreement whose chance level is "
              "high (half or more of the blocks are main cues) says little.",
              "",
              CT.md(VT),
              "",
              f"**Pooled over the {nb} fields both models get right:**",
              "",
              CT.md(PT_),
              "",
              f"**Against the earlier reports.** {len(chg)} of {n_old} verdicts differ, because {S['why']}"
              + (":" if chg else "."),
              "",
              CT.md(pd.DataFrame(chg)) if chg else "",
              "",
              "## How TESSERA agrees with the baseline",
              "",
              f"![TESSERA against the baseline](figures/{run}/models.png)",
              "",
              "Per field both models get right: the Spearman between the two models' block rankings (windows: the consensus "
              "of occlusion, SHAP and IG; properties and cells: occlusion), against the same baseline field compared with "
              "the other TESSERA fields of its species. Above that, the two models share something specific to the field, "
              "not just the crop's typical pattern. Same top block: both models name the same main block.",
              "",
              CT.md(MP),
              "",
              "**Per species:**",
              "",
              CT.md(MS),
              ""]
    (HERE / f"REPORT_{run}.md").write_text("\n".join(lines))
    print("\n".join(lines[:16]))
    print(f"wrote REPORT_{run}.md: {len(order)} species ({len(both_sp)} both, {len(tess_only)} TESSERA only)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["EE", "PT"], required=True)
    main(ap.parse_args().run)
