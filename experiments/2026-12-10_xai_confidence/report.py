"""Explanations against confidence and uncertainty, Estonia 2021: the generated report and its figures.

    poetry run python experiments/2026-12-10_xai_confidence/report.py

**Models and explanations.** The two-head TESSERA and PRUE baseline cells (K = 100 %) of
`experiments/2026-12-04_xai_tessera_vs_baseline` (``unified.py`` and the source modules are imported unchanged).
Correct fields: the explanations of `experiments/2026-11-26_xai_tessera_blocks` and
`experiments/2026-12-03_xai_unet_baseline`, one copy per parcel, on the fields both models predict correctly (as
``REPORT_EE.md`` there). Misclassified fields: this folder's ``explain_wrong.py`` (each model's own wrong fields, by
its explained score at species level). Every explanation is of the field's **true species** (IG target 0); for
misclassified fields the explanation of the predicted species (IG target 1, occlusion and SHAP from the stored
outputs) is read as well.

**Confidence and uncertainty.** Per parcel from `experiments/2026-12-03_parcel_uncertainty` (same checkpoints):
temperature-scaled confidence of the soft vote, aleatoric and epistemic uncertainty of MC dropout.

**Subsets, per model.**

* ``all``: the correct fields both models predict correctly (as before);
* ``ideal`` (definition A): per species, confidence at or above the species median, aleatoric and epistemic at or
  below theirs, and the class right in the uncertainty run;
* ``rest``: ``all`` minus ``ideal`` (the primary contrast is ideal against rest, of similar size);
* ``wrong``: the model's own misclassified fields, also split per species at the median confidence into a confident
  and an uncertain half;
* ``fixed`` (definition B, side table): confidence >= 0.9, aleatoric and epistemic at or below the median over all
  correctly predicted test parcels of the model, the class right.

**Measures, per field.** Agreement with the AUC map as before (top block a main cue; Spearman with its own species'
map minus the mean with the other species' maps), on the consensus of the methods. Noise: (1) agreement between the
methods on the same field, the mean pairwise Spearman of occlusion, SHAP and IG over the 10 windows, and occlusion
against SHAP over the 6 band groups (IG is left out on properties: it fails on TESSERA's); (2) agreement between
fields, the mean Spearman of a field's window consensus with the other fields of its species in the same subset
(misclassified: the same true and predicted species); (3) the total evidence, log p(species) of the field minus of
the mean field. In the species figures every line is scaled by the largest value of the same model and method on all
correct fields, so weaker evidence shows as smaller.

Writes ``REPORT_EE.md``, ``figures/`` and ``figures/tables.md``.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = yaml.safe_load((HERE / "experiment.yaml").read_text())["name"]
OUT = REPO / "results" / NAME / "EE_2021_rev"
FIG = HERE / "figures"
UQ = REPO / "results/2026-12-03_parcel_uncertainty/EE_2021_rev"
UQ_CELL = {"T": "tessera_v2_medium", "U": "unet_b7_s2s1"}
SUB = {"T": "tessera", "U": "unet"}
sys.path.insert(0, str(REPO / "experiments/2026-12-04_xai_tessera_vs_baseline"))
import unified as UF  # noqa: E402

MIN_N = 5
warnings.filterwarnings("ignore", category=RuntimeWarning)
FIXED_CONF = 0.9
LV = ("window", "property")
SUBS = ["all", "ideal", "rest", "wrong", "wrong_conf", "wrong_unc", "fixed"]
LABEL = {"all": "all correct", "ideal": "ideal: confident and certain", "rest": "rest of the correct",
         "wrong": "misclassified", "wrong_conf": "misclassified, confident half",
         "wrong_unc": "misclassified, uncertain half", "fixed": "fixed thresholds (B)"}
SCOL = {"all": "#3a3a37", "ideal": "#1baf7a", "rest": "#a3a199", "wrong": "#d6453d", "wrong_conf": "#a8322b",
        "wrong_unc": "#f09a93", "fixed": "#2a78d6"}
MCOL = {"T": "#2a78d6", "U": "#eb6834"}
MLAB = {"T": "TESSERA", "U": "PRUE baseline"}
WMETH = ("Occlusion", "SHAP", "IG")


# --------------------------------------------------------------------------------------------------------- loading
def load_from(M, root: Path | None):
    """``M.load()`` on the explanations under ``root`` (None: the source run), one copy per parcel, with consensus."""
    if root is not None and not any(p for p in (root / "explain").glob("*.npz") if not p.name.endswith(".part.npz")):
        return None, None
    old = M.chain.results_dir
    if root is not None:
        M.chain.results_dir = lambda *a, **k: root
    try:
        d, X, total, _ = M.load()
    finally:
        M.chain.results_dir = old
    X.pop("extra", None)
    X["total"] = total
    d, X = UF.dedup(d, X)
    for lv in UF.LEVELS:
        X[lv]["Consensus"] = M.consensus(X, lv)
    return d, X


def rival_root(model: str) -> Path:
    """The misclassified fields' npz with the rival (predicted) species as the target: a and b swapped.

    TESSERA's IG holds both targets, so its target 1 becomes target 0. The baseline's IG function uses its first
    target only (see ``ig_rival_unet.py``), so its target 1 repeats the true species: the baseline's rival IG is read
    from ``unet/ig_rival/`` instead, and is NaN for a chip that file is missing for."""
    src, dst = OUT / SUB[model] / "explain", OUT / SUB[model] / "rival" / "explain"
    dst.mkdir(parents=True, exist_ok=True)
    missing = 0
    for f in src.glob("*.npz"):
        if f.name.endswith(".part.npz"):
            continue
        g = dst / f.name
        h = OUT / SUB[model] / "ig_rival" / f.name
        newest = max(f.stat().st_mtime, h.stat().st_mtime if h.exists() else 0, Path(__file__).stat().st_mtime)
        if g.exists() and g.stat().st_mtime >= newest:
            continue
        d = dict(np.load(f))
        d["a_idx"], d["b_idx"] = d["b_idx"].copy(), d["a_idx"].copy()
        if model == "T":
            for k in ("ig", "ig_index", "ig_f0", "ig_f1"):
                d[k] = d[k][:, ::-1].copy()
        elif h.exists():
            e = np.load(h)
            assert np.array_equal(e["field"], d["field"]) and np.array_equal(e["b_idx"], d["a_idx"]), f.name
            for k in ("ig", "ig_index", "ig_f0", "ig_f1"):
                d[k] = e[k].copy()
        else:
            missing += 1
            for k in ("ig", "ig_index", "ig_f0", "ig_f1"):
                d[k] = np.full_like(d[k][:, :1], np.nan)
        np.savez(g, **d)
    if missing:
        print(f"{model}: rival IG missing for {missing} chips (run ig_rival_unet.py); IG left out of their rival rows")
    return dst.parent


def uq_table(model: str) -> pd.DataFrame:
    return pd.read_csv(UQ / UQ_CELL[model] / "test_parcel_table.csv").set_index("parcel_id")


# -------------------------------------------------------------------------------------------------------- measures
def diff_boot(a, b, n: int = 2000, seed: int = 0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    d = a[rng.integers(0, len(a), (n, len(a)))].mean(1) - b[rng.integers(0, len(b), (n, len(b)))].mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def evidence_strata(ra: pd.DataFrame, rb: pd.DataFrame, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Stratum of each field: its species and the third (``n_bins``) of that species' total evidence, pooled over
    both groups. The evidence for the true species is mostly a property of the species (median log p 0.7 for rye,
    8 for potatoes on the baseline's correct fields), so bins pooled over species would compare species, not fields."""
    sa, sb = np.full(len(ra), "", object), np.full(len(rb), "", object)
    for sp in set(ra.species) | set(rb.species):
        ia, ib = (ra.species == sp).to_numpy(), (rb.species == sp).to_numpy()
        tot = np.concatenate([ra.total.to_numpy(float)[ia], rb.total.to_numpy(float)[ib]])
        edges = np.nanquantile(tot, np.linspace(0, 1, n_bins + 1))[1:-1]
        sa[ia] = [f"{sp}|{k}" for k in np.digitize(ra.total.to_numpy(float)[ia], edges)]
        sb[ib] = [f"{sp}|{k}" for k in np.digitize(rb.total.to_numpy(float)[ib], edges)]
    return sa, sb


def matched(ra: pd.DataFrame, rb: pd.DataFrame, col: str, n_bins: int = 3, min_n: int = 3, n: int = 2000, seed: int = 0):
    """``ra − rb`` in ``col`` at matched species and evidence: strata from ``evidence_strata``; in each stratum with at
    least ``min_n`` fields of both, the difference of means, weighted by ``rb``'s fields in it; the interval resamples
    within strata. Returns (difference, low, high, fields of a, fields of b, strata used)."""
    sa, sb = evidence_strata(ra, rb, n_bins)
    ya, yb = ra[col].to_numpy(float), rb[col].to_numpy(float)
    parts = []
    for k in sorted(set(sa) & set(sb)):
        a_, b_ = ya[(sa == k) & np.isfinite(ya)], yb[(sb == k) & np.isfinite(yb)]
        if len(a_) >= min_n and len(b_) >= min_n:
            parts.append((a_, b_))
    if not parts:
        return np.nan, np.nan, np.nan, 0, 0, 0
    w = np.array([len(b_) for _, b_ in parts], float)
    w /= w.sum()
    est = float(sum(wk * (a_.mean() - b_.mean()) for wk, (a_, b_) in zip(w, parts)))
    rng = np.random.default_rng(seed)
    bs = np.zeros(n)
    for wk, (a_, b_) in zip(w, parts):
        bs += wk * (a_[rng.integers(0, len(a_), (n, len(a_)))].mean(1) - b_[rng.integers(0, len(b_), (n, len(b_)))].mean(1))
    return (est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)),
            int(sum(len(a_) for a_, _ in parts)), int(sum(len(b_) for _, b_ in parts)), len(parts))


def regress(ra: pd.DataFrame, rb: pd.DataFrame, col: str, n: int = 1000, seed: int = 0):
    """``ra − rb`` in ``col`` from one least-squares fit on both groups with species indicators, the total evidence
    and its size (|total|: the methods' agreement against evidence is V-shaped); interval by resampling fields."""
    d = pd.concat([ra.assign(_b=0.0), rb.assign(_b=1.0)], ignore_index=True)
    d = d[np.isfinite(d[col].astype(float)) & np.isfinite(d.total.astype(float))]
    sp = sorted(d.species.unique())[1:]

    def fit(dd):
        X = np.column_stack([np.ones(len(dd)), dd._b, dd.total, np.abs(dd.total)]
                            + [(dd.species == t).to_numpy(float) for t in sp])
        return -np.linalg.lstsq(X.astype(float), dd[col].to_numpy(float), rcond=None)[0][1]

    rng = np.random.default_rng(seed)
    bs = [fit(d.iloc[rng.integers(0, len(d), len(d))]) for _ in range(n)]
    return float(fit(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def ci(v) -> str:
    m, lo, hi = CT.boot(np.asarray(v, float))
    return "" if not np.isfinite(m) else f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def field_rows(Xd: dict, idx: np.ndarray, species: np.ndarray, pair: np.ndarray | None) -> pd.DataFrame:
    """Per field: agreement with its species' AUC map, the methods' agreement, consistency, total evidence."""
    rows = []
    for k, i in enumerate(idx):
        s = species[k]
        r = {"row": int(i), "species": s}
        for lv in LV:
            x = Xd[lv]["Consensus"][i]
            h, rho, _ = CT.agree(x, maps[s][lv])
            oth = np.nanmean([CT.agree(x, maps[t][lv])[1] for t in OTHERS if t != s])
            r[f"{lv}_hit"], r[f"{lv}_d"], r[f"{lv}_chance"] = h, rho - oth, CT.chance(maps[s][lv])
            r[f"{lv}_top"] = UF_UNITS[lv][int(np.nanargmax(np.where(np.isfinite(x), x, -np.inf)))]
        w = [Xd["window"][m][i] for m in WMETH]
        r["meth_window"] = np.nanmean([CT.spearman(w[a], w[b]) for a, b in ((0, 1), (0, 2), (1, 2))])
        r["meth_property"] = CT.spearman(Xd["property"]["Occlusion"][i][:6], Xd["property"]["SHAP (groups)"][i][:6])
        r["total"] = float(Xd["total"][i])
        rows.append(r)
    df = pd.DataFrame(rows)
    key = species if pair is None else np.array([f"{a}|{b}" for a, b in zip(species, pair)])
    C = Xd["window"]["Consensus"][idx]
    cons, size = [], []
    for k in range(len(idx)):
        same = np.flatnonzero((key == key[k]) & (np.arange(len(idx)) != k))
        cons.append(np.nanmean([CT.spearman(C[k], C[j]) for j in same]) if len(same) else np.nan)
        size.append(len(same) + 1)
    df["consistency"] = cons
    df["group_size"] = size
    return df


def summarise(df: pd.DataFrame) -> dict:
    out = {"n": len(df)}
    if not len(df):
        return out
    for lv in LV:
        out[f"{lv}_hit"] = float(np.nanmean(df[f"{lv}_hit"]))
        out[f"{lv}_chance"] = float(np.nanmean(df[f"{lv}_chance"]))
        out[f"{lv}_d"] = CT.boot(df[f"{lv}_d"].to_numpy())
    for c in ("meth_window", "meth_property", "consistency", "total"):
        out[c] = CT.boot(df[c].to_numpy())
    for c in ("conf", "aleatoric", "epistemic"):
        if c in df:
            out[c] = float(np.nanmedian(df[c]))
    return out


def verdict(df: pd.DataFrame, lv: str) -> str:
    if len(df) < MIN_N:
        return "—"
    _, lo, _ = CT.boot(df[f"{lv}_d"].to_numpy())
    hit = float(np.nanmean(df[f"{lv}_hit"]))
    v = "agrees" if lo > 0 and hit >= 0.5 else ("partly" if lo > 0 or hit >= 0.5 else "does not agree")
    return f"{v} ({hit:.0%}, n {len(df)})"


# ------------------------------------------------------------------------------------------------------------ main
def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    global CT, CU, maps, OTHERS, UF_UNITS
    S = UF.setup("EE")
    CT, CU = S["CT"], S["CU"]
    CT.style()
    (FIG / "species").mkdir(parents=True, exist_ok=True)
    WN, PROPS, WINDOWS = CT.WN, CT.PROPS, CT.chain.WINDOWS
    UF_UNITS = {"window": WN, "property": PROPS}
    maps = CT.auc_maps()
    OTHERS = sorted(maps)
    MOD = {"T": CT, "U": CU}

    # ---- correct fields (source runs), the shared set of REPORT_EE.md
    D, X = {}, {}
    for m in "TU":
        D[m], X[m] = load_from(MOD[m], None)
    kt = {(c, int(f)): i for i, (c, f) in enumerate(zip(D["T"].chip, D["T"].field))}
    ku = {(c, int(f)): j for j, (c, f) in enumerate(zip(D["U"].chip, D["U"].field))}
    okt = D["T"].explained_right.to_numpy() & D["T"].species.isin(list(maps)).to_numpy()
    shared = [k for k in kt if k in ku and okt[kt[k]] and D["U"].explained_right.iat[ku[k]]]
    IDX = {"T": np.array([kt[k] for k in shared]), "U": np.array([ku[k] for k in shared])}
    sp_shared = D["T"].species.to_numpy()[IDX["T"]]
    keep_sp = [s for s in OTHERS if (sp_shared == s).sum() >= MIN_N]
    UQT = {m: uq_table(m) for m in "TU"}
    med_all = {m: UQT[m][UQT[m].correct == 1][["aleatoric", "epistemic_mi"]].median() for m in "TU"}

    def attach(df: pd.DataFrame, m: str, fields: np.ndarray) -> pd.DataFrame:
        t = UQT[m].loc[fields]
        df["field"] = fields
        df["conf"] = t.confidence_temperature.to_numpy()
        df["aleatoric"] = t.aleatoric.to_numpy()
        df["epistemic"] = t.epistemic_mi.to_numpy()
        df["uq_correct"] = t.correct.to_numpy()
        df["uq_class"] = t.soft_vote.to_numpy()
        df["area_ha"] = t.area_ha.to_numpy()
        return df

    R = {}                                           # (model, subset) -> per-field rows
    G = {}                                           # (model, subset) -> (X, rows into X)
    for m in "TU":
        fields = D[m].field.to_numpy()[IDX[m]]
        df = attach(field_rows(X[m], IDX[m], sp_shared, None), m, fields)
        g = df.groupby("species")
        ideal = ((df.conf >= g.conf.transform("median")) & (df.aleatoric <= g.aleatoric.transform("median"))
                 & (df.epistemic <= g.epistemic.transform("median")) & (df.uq_correct == 1))
        fixed = ((df.conf >= FIXED_CONF) & (df.aleatoric <= med_all[m].aleatoric)
                 & (df.epistemic <= med_all[m].epistemic_mi) & (df.uq_correct == 1))
        R[(m, "all")], G[(m, "all")] = df, (X[m], IDX[m])
        for sub, sel in (("ideal", ideal), ("rest", ~ideal), ("fixed", fixed)):
            sel = sel.to_numpy()
            # consistency within the subset: recomputed on the subset's own fields
            R[(m, sub)] = attach(field_rows(X[m], IDX[m][sel], sp_shared[sel], None), m, fields[sel])
            G[(m, sub)] = (X[m], IDX[m][sel])

    # ---- misclassified fields (this run), explanation of the true species and of the predicted one
    W, XW, XR, RV, PAIR, wrong_info = {}, {}, {}, {}, {}, {}
    for m in "TU":
        dw, xw = load_from(MOD[m], OUT / SUB[m])
        if dw is None:
            R[(m, "wrong")] = R[(m, "wrong_conf")] = R[(m, "wrong_unc")] = pd.DataFrame()
            continue
        dr, xr = load_from(MOD[m], rival_root(m))
        assert (dr.field.to_numpy() == dw.field.to_numpy()).all() and (dr.chip.to_numpy() == dw.chip.to_numpy()).all()
        samp = pd.read_parquet(HERE / "sample" / f"wrong_{m}.parquet")
        sel = (~dw.explained_right.to_numpy()) & dw.species.isin(list(maps)).to_numpy()
        wrong_info[m] = {"explained": len(dw), "sampled": len(samp),
                         "right_by_explained_score": int(dw.explained_right.sum()),
                         "kept": int(sel.sum())}
        idx = np.flatnonzero(sel)
        pred = dr.species.to_numpy()[idx]
        df = attach(field_rows(xw, idx, dw.species.to_numpy()[idx], pred), m, dw.field.to_numpy()[idx])
        df["pred_species"] = pred
        wrong_info[m]["uq_also_wrong"] = int((df.uq_correct == 0).sum())
        g = df.groupby("species")
        conf_half = (df.conf >= g.conf.transform("median")).to_numpy()
        R[(m, "wrong")], G[(m, "wrong")] = df, (xw, idx)
        for sub, s_ in (("wrong_conf", conf_half), ("wrong_unc", ~conf_half)):
            R[(m, sub)] = attach(field_rows(xw, idx[s_], df.species.to_numpy()[s_], pred[s_]), m, df.field.to_numpy()[s_])
            R[(m, sub)]["pred_species"] = pred[s_]
            G[(m, sub)] = (xw, idx[s_])
        # the decision: explanation of the predicted species against its own map, for predicted species with a map
        has = np.array([p in maps for p in pred])
        RV[m] = field_rows(xr, idx[has], pred[has], None)
        # which map each explanation follows: the true species' or the predicted species'
        prow = []
        for i, t, p_ in zip(idx[has], dw.species.to_numpy()[idx[has]], pred[has]):
            r = {"true": t, "pred": p_}
            for lv in LV:
                for en, Xe in (("true", xw), ("pred", xr)):
                    x = Xe[lv]["Consensus"][i]
                    r[f"{lv}_{en}_on_true"] = CT.agree(x, maps[t][lv])[1]
                    r[f"{lv}_{en}_on_pred"] = CT.agree(x, maps[p_][lv])[1]
                r[f"{lv}_maps"] = CT.spearman(maps[t][lv], maps[p_][lv])
            prow.append(r)
        PAIR[m] = pd.DataFrame(prow)
        W[m], XW[m], XR[m] = dw, xw, xr

    have_wrong = all(len(R[(m, "wrong")]) for m in "TU")

    # ---- per species figures
    curves = pd.read_parquet(S["curves"]) if S["curves"] is not None and S["curves"].exists() else None
    if curves is not None:
        curves = curves[curves.year == 2021]
        curves["cls"] = curves.crop.str.replace(" ", "_")
    ft = UF.f1_info(CT.chain)
    fu = UF.f1_info(CU.chain)
    wlab = [w[:3] for w in WN]
    meth_lv = {"window": {"T": ("Occlusion", "SHAP", "IG", "Drop"), "U": ("Occlusion", "SHAP", "IG")},
               "property": {"T": ("Occlusion", "SHAP (groups)", "IG"), "U": ("Occlusion", "SHAP (groups)", "IG")}}
    COLS = ["all", "ideal", "wrong"]

    def rows_of(m, sub, s):
        r = R[(m, sub)]
        if not len(r):
            return np.array([], int)
        return r.loc[r.species == s, "row"].to_numpy()

    def initials(w):
        a, b = WINDOWS[WN.index(w)]
        return "".join(UF.MONTHS[k][0] for k in range(a, b))

    def top_of(m, sub, s, lv="window"):
        r = R[(m, sub)]
        r = r[r.species == s] if len(r) else r
        return r[f"{lv}_top"].value_counts().index[0] if len(r) else None

    sections = []
    for s in keep_sp:
        fig = plt.figure(figsize=(16, 12.5))
        gs = GridSpec(3, 3, figure=fig, height_ratios=[1, 1, 0.95], hspace=0.5, wspace=0.3)
        grid = maps[s]["grid"]
        for r_, lv in enumerate(LV):
            units = WN if lv == "window" else PROPS
            labels = wlab if lv == "window" else [UF.SHORT[p] for p in PROPS]
            auc = maps[s][lv]
            bar_labels = ([UF.SHORT[PROPS[int(np.argmax(grid[k]))]] for k in range(len(WN))] if lv == "window"
                          else [initials(WN[int(np.argmax(grid[:, j]))]) for j in range(len(PROPS))])
            scale = {}
            for m in "TU":
                Xd, _ = G[(m, "all")]
                ia = rows_of(m, "all", s)
                for meth in meth_lv[lv][m]:
                    scale[(m, meth)] = np.nanmax(np.abs(np.nanmean(Xd[lv][meth][ia], 0))) or 1.0
            axes, lims = [], {0: [-0.3, 1.1], 2: [-0.3, 1.1]}
            for c_, sub in enumerate(COLS):
                lk = 2 if sub == "wrong" else 0
                ax = fig.add_subplot(gs[r_, c_])
                ax2 = ax.twinx()
                main = auc >= np.nanmax(auc) - UF.TIE
                ax2.bar(range(len(units)), auc - 0.5, bottom=0.5, color=[UF.AUC_MAIN if mm else UF.AUC_BAR for mm in main],
                        width=0.75, zorder=0)
                ax2.set_ylim(0.5, 1.0)
                ax2.tick_params(axis="y", labelsize=7)
                if c_ == 2:
                    ax2.set_ylabel("AUC", fontsize=8, color="#55554f")
                for k, lab in enumerate(bar_labels):
                    ax.text(k, auc[k] + 0.006, lab, transform=ax2.transData, ha="center", va="bottom", fontsize=5.6,
                            color="#3a3a37", rotation=90, zorder=6,
                            bbox=dict(boxstyle="round,pad=0.12", fc="#fcfcfb", ec="none", alpha=0.85))
                ax.set_zorder(ax2.get_zorder() + 1)
                ax.patch.set_visible(False)
                ns = {}
                for m, ls in (("T", "-"), ("U", ":")):
                    if (m, sub) not in G:
                        ns[m] = 0
                        continue
                    Xd, _ = G[(m, sub)]
                    ii = rows_of(m, sub, s)
                    ns[m] = len(ii)
                    if len(ii) < MIN_N:
                        continue
                    for meth in meth_lv[lv][m]:
                        v = np.nanmean(Xd[lv][meth][ii], 0) / scale[(m, meth)]
                        if np.all(~np.isfinite(v)):
                            continue
                        ax.plot(range(len(units)), v, marker="o" if ls == "-" else "s", ms=3.2, lw=1.6 if ls == "-" else 1.4,
                                ls=ls, color=CT.COLOR[meth], mfc=CT.COLOR[meth] if ls == "-" else "white")
                        lims[lk] = [min(lims[lk][0], float(np.nanmin(v)) - 0.08), max(lims[lk][1], float(np.nanmax(v)) + 0.08)]
                ax.axhline(0, color="#c3c2b7", lw=0.8)
                ax.set_xticks(range(len(units)), labels, fontsize=7)
                ax.tick_params(axis="y", labelsize=7)
                if c_ == 0:
                    ax.set_ylabel("evidence (scale: all correct)", fontsize=8)
                tag = "abc"[c_] if lv == "window" else "def"[c_]
                what = "windows" if lv == "window" else "properties"
                ax.set_title(f"({tag}) {LABEL[sub]}, {what}  [n {ns['T']} / {ns['U']}]" + ("  (own y range)" if lk == 2 else ""),
                             loc="left", fontsize=9)
                if sub == "wrong" and min(ns.values()) < MIN_N:
                    ax.text(0.5, 0.92, f"fewer than {MIN_N} fields: " + ", ".join(MLAB[m] for m in "TU" if ns[m] < MIN_N)
                            + " not drawn", transform=ax.transAxes, ha="center", fontsize=7, color="#a8322b")
                axes.append(ax)
            for c_, ax in enumerate(axes):
                ax.set_ylim(*lims[2 if COLS[c_] == "wrong" else 0])
        # (g) NDVI with each model's main window on all correct and on the ideal fields
        ax = fig.add_subplot(gs[2, :2])
        WINDOWS_ = WINDOWS
        span = lambda w: (UF.MONTH_DOY[WINDOWS_[WN.index(w)][0]] - 15, UF.MONTH_DOY[WINDOWS_[WN.index(w)][1] - 1] + 15)  # noqa: E731
        tw, uw = top_of("T", "all", s), top_of("U", "all", s)
        twi, uwi = top_of("T", "ideal", s), top_of("U", "ideal", s)
        bw = WN[int(np.argmax(maps[s]["window"]))]
        ax.axvspan(*span(tw), ymin=0.75, ymax=1.0, color="#cfe0f5", lw=0, zorder=0)
        if twi:
            ax.axvspan(*span(twi), ymin=0.5, ymax=0.75, color="#9fc2ea", lw=0, zorder=0)
        ax.axvspan(*span(uw), ymin=0.25, ymax=0.5, color="#fadbc8", lw=0, zorder=0)
        if uwi:
            ax.axvspan(*span(uwi), ymin=0.0, ymax=0.25, color="#f4b994", lw=0, zorder=0)
        ax.axvspan(*span(bw), fill=False, ec="#55554f", ls="--", lw=1, zorder=0)
        handles = []
        classes = [n for n in ft["names"] if ft["cls_species"][n] == s]
        for k, cl in enumerate(classes):
            col = UF.CLASS_COLORS[k % 3]
            if curves is not None and (curves.cls == cl).any():
                g_ = curves[curves.cls == cl].sort_values("dekad_doy")
                ax.fill_between(g_.dekad_doy, g_.NDVI_q25, g_.NDVI_q75, color=col, alpha=0.15, lw=0)
                ax.plot(g_.dekad_doy, g_.NDVI_median, color=col, lw=2)
                handles.append(Line2D([0], [0], color=col, lw=2, label=f"{cl.replace('_', ' ')} ({int(g_.n_parcels.max())} parcels)"))
        handles += [Patch(color="#cfe0f5", label=f"TESSERA main window, all correct ({tw})"),
                    Patch(color="#9fc2ea", label=f"TESSERA main window, ideal ({twi})"),
                    Patch(color="#fadbc8", label=f"baseline main window, all correct ({uw})"),
                    Patch(color="#f4b994", label=f"baseline main window, ideal ({uwi})"),
                    Patch(fill=False, ec="#55554f", ls="--", label=f"best AUC window ({bw})")]
        ax.set_xlim(60, 320)
        ax.set_ylim(0, 1)
        ax.set_xticks(UF.MONTH_DOY[2:11], UF.MONTHS[2:11], fontsize=7)
        ax.set_ylabel("NDVI", fontsize=8)
        ax.set_title("(g) NDVI 2021 per class (dense Sentinel-2, median and middle half)", loc="left", fontsize=9)
        ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.1), ncol=3)
        # (h) numbers
        ax = fig.add_subplot(gs[2, 2])
        ax.axis("off")
        lines = ["            n   win hit  own-oth  methods", ""]
        for m in "TU":
            lines.append(MLAB[m])
            for sub in ("all", "ideal", "rest", "wrong"):
                r = R[(m, sub)]
                r = r[r.species == s] if len(r) else r
                if len(r) < 1:
                    lines.append(f"  {sub:7s}   0")
                    continue
                lines.append(f"  {sub:7s} {len(r):3d}   {np.nanmean(r.window_hit):4.0%}   {np.nanmean(r.window_d):+.3f}   "
                             f"{np.nanmean(r.meth_window):+.2f}")
            lines.append("")
        lines.append(f"chance (win hit) {CT.chance(maps[s]['window']):.0%}")
        ax.text(0.0, 1.05, "\n".join(lines), family="monospace", fontsize=7.6, va="top", transform=ax.transAxes)
        meth = [Line2D([0], [0], color=CT.COLOR[mm], lw=1.7, label=mm) for mm in ("Occlusion", "SHAP", "IG", "Drop")]
        style_ = [Line2D([0], [0], color="#3a3a37", lw=1.6, marker="o", ms=3.2, label="TESSERA (solid)"),
                  Line2D([0], [0], color="#3a3a37", lw=1.4, ls=":", marker="s", mfc="white", ms=3.2, label="PRUE baseline (dotted)")]
        fig.legend(handles=meth + style_ + [Patch(color=UF.AUC_BAR, label="AUC (right axis)"), Patch(color=UF.AUC_MAIN, label="AUC main cue")],
                   frameon=False, fontsize=8, loc="upper center", ncol=8, bbox_to_anchor=(0.5, 0.965))
        fig.suptitle(f"{s}: evidence for the species on all correct, ideal and misclassified fields "
                     f"(n TESSERA / baseline in brackets; F1 {ft['species'][s]:.2f} / {fu['species'].get(s, np.nan):.2f})",
                     x=0.01, ha="left", y=0.995, fontsize=11, fontweight="bold")
        stem = s.replace(" ", "_")
        fig.savefig(FIG / "species" / f"{stem}.png")
        plt.close(fig)

        # text
        txt = []
        for m in "TU":
            parts = []
            for sub in ("all", "ideal", "rest", "wrong"):
                r = R[(m, sub)]
                r = r[r.species == s] if len(r) else r
                if len(r) < 1:
                    continue
                parts.append(f"{LABEL[sub]} {np.nanmean(r.window_hit):.0%} (n {len(r)}, methods {np.nanmean(r.meth_window):+.2f})")
            txt.append(f"**{MLAB[m]}, top window a main AUC window:** " + "; ".join(parts) + ".")
        rw = {m: R[(m, "wrong")] for m in "TU"}
        if have_wrong:
            conf_ = []
            for m in "TU":
                r = rw[m][rw[m].species == s]
                if len(r):
                    vc = r.pred_species.value_counts()
                    conf_.append(f"{MLAB[m]} " + ", ".join(f"{k} {v}" for k, v in vc.head(3).items()))
            txt.append("**Misclassified as:** " + "; ".join(conf_) + ".")
        txt.append(f"**Main window** (all correct / ideal): TESSERA {tw} / {twi}, baseline {uw} / {uwi}; best AUC window {bw} "
                   f"(chance {CT.chance(maps[s]['window']):.0%}).")
        sections.append((s, stem, "  \n".join(txt)))

    # ---- tables
    def pooled_table(subs):
        rows = []
        for m in "TU":
            for sub in subs:
                r = R[(m, sub)]
                if not len(r):
                    continue
                o = summarise(r)
                rows.append({"model": MLAB[m], "subset": LABEL[sub], "fields": o["n"],
                             "confidence (median)": f"{o['conf']:.3f}", "aleatoric": f"{o['aleatoric']:.3f}",
                             "epistemic": f"{o['epistemic']:.4f}",
                             "windows: hit / chance": f"{o['window_hit']:.0%} / {o['window_chance']:.0%}",
                             "windows: own − other": ci(r.window_d),
                             "properties: hit / chance": f"{o['property_hit']:.0%} / {o['property_chance']:.0%}",
                             "properties: own − other": ci(r.property_d)})
        return pd.DataFrame(rows)

    def noise_table(subs):
        rows = []
        for m in "TU":
            for sub in subs:
                r = R[(m, sub)]
                if not len(r):
                    continue
                rows.append({"model": MLAB[m], "subset": LABEL[sub], "fields": len(r),
                             "methods agree, windows (Spearman)": ci(r.meth_window),
                             "methods agree, band groups": ci(r.meth_property),
                             "fields agree, windows": ci(r.consistency),
                             "fields per group (median)": f"{np.nanmedian(r.group_size):.0f}",
                             "total evidence (log p)": ci(r.total)})
        return pd.DataFrame(rows)

    def contrast_table(a, b):
        rows = []
        for m in "TU":
            ra, rb = R[(m, a)], R[(m, b)]
            if not len(ra) or not len(rb):
                continue
            row = {"model": MLAB[m], "contrast": f"{LABEL[a]} − {LABEL[b]}"}
            for c, lab in (("window_hit", "windows: hit"), ("window_d", "windows: own − other"),
                           ("property_hit", "properties: hit"), ("property_d", "properties: own − other"),
                           ("meth_window", "methods agree, windows"), ("meth_property", "methods agree, band groups"),
                           ("consistency", "fields agree, windows"), ("total", "total evidence")):
                mm, lo, hi = diff_boot(ra[c], rb[c])
                row[lab] = "" if not np.isfinite(mm) else f"{mm:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            rows.append(row)
        return pd.DataFrame(rows)

    def matched_table(pairs):
        rows = []
        for a, b in pairs:
            for m in "TU":
                ra, rb = R[(m, a)], R[(m, b)]
                if not len(ra) or not len(rb):
                    continue
                row = {"model": MLAB[m], "contrast at matched species and evidence": f"{LABEL[a]} − {LABEL[b]}"}
                for c, lab in (("meth_window", "methods agree, windows"), ("meth_property", "methods agree, band groups"),
                               ("window_d", "windows: own − other"), ("window_hit", "windows: hit"),
                               ("property_d", "properties: own − other")):
                    raw = diff_boot(ra[c], rb[c])[0]
                    mm, lo, hi, na, nb, k = matched(ra, rb, c)
                    row[lab] = "" if not np.isfinite(mm) else f"{mm:+.3f} [{lo:+.3f}, {hi:+.3f}] (raw {raw:+.3f})"
                row["fields used (a / b), strata"] = f"{na} / {nb}, {k}"
                rows.append(row)
        return pd.DataFrame(rows)

    ROB_SCHEMES = [("halves", 2), ("thirds (main)", 3), ("quarters", 4), ("fifths", 5)]
    ROB_COLS = [("meth_window", "methods agree, windows"), ("meth_property", "methods agree, band groups"),
                ("window_hit", "windows: hit"), ("window_d", "windows: own − other"), ("property_d", "properties: own − other")]

    def robustness():
        """correct − misclassified under several matchings and one regression, per model and measure."""
        out = {}
        for m in "TU":
            ra, rb = R[(m, "all")], R[(m, "wrong")]
            if not len(rb):
                continue
            for c, _ in ROB_COLS:
                out[(m, c, "raw")] = diff_boot(ra[c], rb[c])
                for lab, nb in ROB_SCHEMES:
                    out[(m, c, lab)] = matched(ra, rb, c, n_bins=nb)[:3]
                out[(m, c, "regression")] = regress(ra, rb, c)
        return out

    def robustness_table(rob):
        rows = []
        for m in "TU":
            for c, clab in ROB_COLS:
                if (m, c, "raw") not in rob:
                    continue
                row = {"model": MLAB[m], "measure": clab}
                for lab in ["raw"] + [l_ for l_, _ in ROB_SCHEMES] + ["regression"]:
                    mm, lo, hi = rob[(m, c, lab)]
                    row[lab] = "" if not np.isfinite(mm) else f"{mm:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                rows.append(row)
        return pd.DataFrame(rows)

    def main_window_table():
        """SHAP evidence for the true species summed over its main AUC windows (log p), correct and misclassified."""
        rows = []
        for s in keep_sp:
            auc = maps[s]["window"]
            main = auc >= np.nanmax(auc) - UF.TIE
            row = {"species": s, "main AUC windows": ", ".join(np.array(WN)[main])}
            for m in "TU":
                for sub in ("all", "wrong"):
                    if (m, sub) not in G or not len(R[(m, sub)]):
                        continue
                    Xd, _ = G[(m, sub)]
                    ii = rows_of(m, sub, s)
                    key = f"{MLAB[m]}: {'correct' if sub == 'all' else 'misclassified'}"
                    if len(ii) < MIN_N:
                        row[key] = f"— ({len(ii)})"
                        continue
                    mm, lo, hi = CT.boot(Xd["window"]["SHAP"][ii][:, main].sum(1))
                    row[key] = f"{mm:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            rows.append(row)
        return pd.DataFrame(rows)

    def dependence_table():
        from scipy.stats import spearmanr

        rows = []
        for m in "TU":
            for sub in ("all", "wrong"):
                r = R[(m, sub)]
                if not len(r):
                    continue
                g = r.groupby("species")
                rk = {c: g[c].rank(pct=True) for c in ("conf", "aleatoric", "epistemic")}
                for c, lab in (("conf", "confidence"), ("aleatoric", "aleatoric"), ("epistemic", "epistemic")):
                    row = {"model": MLAB[m], "fields": f"{LABEL[sub]} ({len(r)})", "rank within species of": lab}
                    for y, ylab in (("window_d", "windows: own − other"), ("property_d", "properties: own − other"),
                                    ("meth_window", "methods agree, windows"), ("meth_property", "methods agree, band groups"),
                                    ("total", "total evidence")):
                        ok = np.isfinite(rk[c]) & np.isfinite(r[y])
                        rho = spearmanr(rk[c][ok], r[y][ok]).statistic
                        rng = np.random.default_rng(0)
                        a_, b_ = rk[c][ok].to_numpy(), r[y][ok].to_numpy()
                        bs = [spearmanr(a_[ii], b_[ii]).statistic for ii in rng.integers(0, len(a_), (500, len(a_)))]
                        row[ylab] = f"{rho:+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"
                    rows.append(row)
        return pd.DataFrame(rows)

    def species_table(m):
        rows = []
        for s in keep_sp:
            row = {"species": s}
            for sub in ("all", "ideal", "rest", "wrong"):
                r = R[(m, sub)]
                r = r[r.species == s] if len(r) else r
                if len(r) == 0:
                    row[f"{sub}: n"] = 0
                    continue
                row[f"{sub}: n"] = len(r)
                row[f"{sub}: win hit"] = f"{np.nanmean(r.window_hit):.0%}"
                row[f"{sub}: win own−oth"] = f"{np.nanmean(r.window_d):+.2f}"
                row[f"{sub}: prop hit"] = f"{np.nanmean(r.property_hit):.0%}"
                row[f"{sub}: methods (win)"] = f"{np.nanmean(r.meth_window):+.2f}"
            row["chance (win / prop)"] = f"{CT.chance(maps[s]['window']):.0%} / {CT.chance(maps[s]['property']):.0%}"
            rows.append(row)
        return pd.DataFrame(rows).fillna("")

    def verdict_table():
        rows = []
        for s in keep_sp:
            row = {"species": s}
            for m in "TU":
                for sub in ("all", "ideal", "wrong"):
                    r = R[(m, sub)]
                    r = r[r.species == s] if len(r) else r
                    for lv in LV:
                        row[f"{MLAB[m]}, {sub}, {UF.PLURAL[lv]}"] = verdict(r, lv) if len(r) else "—"
            rows.append(row)
        return pd.DataFrame(rows)

    def sizes_table():
        rows = []
        for s in keep_sp:
            row = {"species": s}
            for m in "TU":
                for sub in ("all", "ideal", "rest", "fixed", "wrong", "wrong_conf", "wrong_unc"):
                    r = R[(m, sub)]
                    row[f"{MLAB[m]}: {sub}"] = int((r.species == s).sum()) if len(r) else 0
            rows.append(row)
        return pd.DataFrame(rows)

    def rival_table():
        rows = []
        for m in "TU":
            if m not in RV:
                continue
            rv = RV[m]
            ra = R[(m, "all")]
            for lab, r in (("misclassified: evidence for the predicted species", rv),
                           ("misclassified: evidence for the true species", R[(m, "wrong")]),
                           ("correct (all): evidence for the species", ra)):
                rows.append({"model": MLAB[m], "explanation": lab, "fields": len(r),
                             "windows: hit": f"{np.nanmean(r.window_hit):.0%}", "windows: own − other": ci(r.window_d),
                             "properties: hit": f"{np.nanmean(r.property_hit):.0%}", "properties: own − other": ci(r.property_d),
                             "methods agree, windows": ci(r.meth_window), "total evidence": ci(r.total)})
        return pd.DataFrame(rows)

    def pair_table():
        rows = []
        for m in "TU":
            if m not in PAIR:
                continue
            q = PAIR[m]
            for lv in LV:
                for en, lab in (("true", "evidence for the true species"), ("pred", "evidence for the predicted species")):
                    rows.append({"model": MLAB[m], "blocks": UF.PLURAL[lv], "explanation": lab, "fields": len(q),
                                 "Spearman with the true species' map": ci(q[f"{lv}_{en}_on_true"]),
                                 "with the predicted species' map": ci(q[f"{lv}_{en}_on_pred"]),
                                 "true − predicted map": ci(q[f"{lv}_{en}_on_true"] - q[f"{lv}_{en}_on_pred"]),
                                 "the two maps with each other": ci(q[f"{lv}_maps"])})
        return pd.DataFrame(rows)

    POOL = pooled_table(SUBS)
    NOISE = noise_table(SUBS)
    CON = pd.concat([contrast_table("ideal", "rest"), contrast_table("all", "wrong"), contrast_table("wrong_conf", "wrong_unc"),
                     contrast_table("ideal", "wrong")], ignore_index=True)
    DEP = dependence_table()
    ROB = robustness()
    ROBT = robustness_table(ROB)
    MAINW = main_window_table()
    MATCH = matched_table([("all", "wrong"), ("ideal", "wrong"), ("wrong_conf", "wrong_unc"), ("ideal", "rest")])
    SIZES = sizes_table()
    VERD = verdict_table()
    RIV = rival_table()
    PAIRT = pair_table()

    # ---- summary figure: pooled agreement and noise by subset
    subs_plot = [s_ for s_ in SUBS if all(len(R[(m, s_)]) for m in "TU")]
    panels = [("window_d", "windows: own map − other maps"), ("property_d", "properties: own map − other maps"),
              ("meth_window", "methods agree on the windows"), ("meth_property", "methods agree on the band groups"),
              ("consistency", "fields of a species agree (windows)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(19, 0.55 * len(subs_plot) + 2.2), sharey=True, gridspec_kw={"wspace": 0.25})
    for a, (c, lab) in zip(axes, panels):
        for k, sub in enumerate(subs_plot):
            for m, dy in (("T", -0.14), ("U", 0.14)):
                mm, lo, hi = CT.boot(R[(m, sub)][c].to_numpy())
                a.plot([lo, hi], [k + dy, k + dy], color=MCOL[m], lw=1.8)
                a.plot(mm, k + dy, "o" if m == "T" else "s", color=MCOL[m], ms=6, mfc=MCOL[m] if m == "T" else "white")
            if c in ("window_d", "property_d"):
                lv = c.split("_")[0]
                a.text(1.01, k, f"{np.nanmean(R[('T', sub)][f'{lv}_hit']):.0%} / {np.nanmean(R[('U', sub)][f'{lv}_hit']):.0%}",
                       transform=a.get_yaxis_transform(), va="center", fontsize=7, color="#55554f")
        a.axvline(0, color="#c3c2b7", lw=1)
        a.set_title(lab, loc="left", fontsize=9.5)
        a.set_xlabel("mean, 95 % interval", fontsize=8)
    axes[0].set_yticks(range(len(subs_plot)), [LABEL[s_] for s_ in subs_plot])
    axes[0].invert_yaxis()
    fig.legend(handles=[Line2D([0], [0], color=MCOL["T"], marker="o", lw=1.8, label="TESSERA"),
                        Line2D([0], [0], color=MCOL["U"], marker="s", mfc="white", lw=1.8, label="PRUE baseline")],
               frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Agreement with the AUC map and noise of the explanations, by subset (right of the first two panels: "
                 "share of fields whose top block is a main cue, TESSERA / baseline)", x=0.01, ha="left", y=1.08, fontsize=10)
    fig.savefig(FIG / "summary.png")
    plt.close(fig)

    # ---- per species: ideal, rest, wrong for window agreement and the methods' agreement
    sub3 = [s_ for s_ in ("ideal", "rest", "wrong") if all(len(R[(m, s_)]) for m in "TU")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 0.42 * len(keep_sp) * 2 + 2.5), sharey=True, gridspec_kw={"wspace": 0.3, "hspace": 0.3})
    for r_, m in enumerate("TU"):
        for a, (c, lab) in zip(axes[r_], (("window_d", "windows: own − other maps"), ("meth_window", "methods agree, windows"),
                                          ("meth_property", "methods agree, band groups"))):
            for k, s in enumerate(keep_sp):
                for j, sub in enumerate(sub3):
                    r = R[(m, sub)]
                    v = r.loc[r.species == s, c].to_numpy()
                    if np.isfinite(v).sum() < 2:
                        continue
                    mm, lo, hi = CT.boot(v)
                    y = k + (j - 1) * 0.22
                    a.plot([lo, hi], [y, y], color=SCOL[sub], lw=1.6)
                    a.plot(mm, y, "o", color=SCOL[sub], ms=4.5)
            a.axvline(0, color="#c3c2b7", lw=1)
            a.set_title(f"{MLAB[m]}: {lab}", loc="left", fontsize=9.5)
        axes[r_, 0].set_yticks(range(len(keep_sp)), keep_sp)
    axes[0, 0].invert_yaxis()
    fig.legend(handles=[Line2D([0], [0], color=SCOL[s_], marker="o", lw=1.6, label=LABEL[s_]) for s_ in sub3],
               frameon=False, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(FIG / "species_summary.png")
    plt.close(fig)

    # ---- noise against confidence and evidence, per field
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), gridspec_kw={"hspace": 0.4, "wspace": 0.25})
    for c_, m in enumerate("TU"):
        for r_, (xc, xlab) in enumerate((("conf", "parcel confidence (temperature-scaled)"), ("total", "total evidence for the species (log p, field − mean field)"))):
            a = axes[r_, c_]
            for sub in ("ideal", "rest", "wrong"):
                r = R[(m, sub)]
                if not len(r):
                    continue
                a.scatter(r[xc], r.meth_window, s=7, color=SCOL[sub], alpha=0.45, lw=0, label=LABEL[sub])
            allr = pd.concat([R[(m, s_)] for s_ in ("all", "wrong") if len(R[(m, s_)])], ignore_index=True)
            q = np.nanquantile(allr[xc], np.linspace(0, 1, 7))
            mids, ms_, los, his = [], [], [], []
            for lo_, hi_ in zip(q[:-1], q[1:]):
                v = allr.loc[(allr[xc] >= lo_) & (allr[xc] <= hi_), "meth_window"].to_numpy()
                mm, lo, hi = CT.boot(v)
                mids.append(np.nanmedian(allr.loc[(allr[xc] >= lo_) & (allr[xc] <= hi_), xc]))
                ms_.append(mm), los.append(lo), his.append(hi)
            a.fill_between(mids, los, his, color="#3a3a37", alpha=0.15, lw=0)
            a.plot(mids, ms_, color="#3a3a37", lw=1.8, marker="o", ms=4, label="mean per sixth of the fields")
            a.set_xlabel(xlab, fontsize=8)
            a.set_ylabel("methods agree, windows (Spearman)", fontsize=8)
            a.set_title(f"{MLAB[m]}", loc="left", fontsize=9.5)
            if r_ == 0 and c_ == 0:
                a.legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("Do the methods agree more on confident fields and on fields with more evidence? (every explained field)",
                 x=0.01, ha="left", fontsize=10)
    fig.savefig(FIG / "noise_vs_confidence.png")
    plt.close(fig)

    # ---- noise against evidence, correct and misclassified apart: evidence ranked within species
    NB = 5
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), gridspec_kw={"hspace": 0.45, "wspace": 0.22})
    for c_, m in enumerate("TU"):
        if not len(R[(m, "wrong")]):
            continue
        ra, rb = R[(m, "all")].copy(), R[(m, "wrong")].copy()
        pool = pd.concat([ra.assign(g="all"), rb.assign(g="wrong")], ignore_index=True)
        pool["q"] = pool.groupby("species").total.rank(pct=True)
        pool["k"] = np.minimum((pool.q * NB).astype(int), NB - 1)
        for r_, (y, ylab) in enumerate((("meth_window", "methods agree, windows (Spearman)"),
                                        ("meth_property", "methods agree, band groups (Spearman)"),
                                        ("window_d", "windows: own − other maps"))):
            a = axes[r_, c_]
            for g_ in ("all", "wrong"):
                xs, ms_, los, his, ns_ = [], [], [], [], []
                for k in range(NB):
                    v = pool.loc[(pool.g == g_) & (pool.k == k), y].to_numpy(float)
                    if np.isfinite(v).sum() < 5:
                        continue
                    mm, lo, hi = CT.boot(v)
                    xs.append(k), ms_.append(mm), los.append(lo), his.append(hi), ns_.append(int(np.isfinite(v).sum()))
                col = SCOL["all"] if g_ == "all" else SCOL["wrong"]
                a.fill_between(xs, los, his, color=col, alpha=0.15, lw=0)
                a.plot(xs, ms_, color=col, lw=1.8, marker="o", ms=4, label=LABEL[g_])
                for x_, m_, n_ in zip(xs, ms_, ns_):
                    a.annotate(str(n_), (x_, m_), textcoords="offset points", xytext=(4, 5 if g_ == "all" else -10),
                               fontsize=6.5, color=col)
            a.set_xticks(range(NB), [f"{100 * k // NB}–{100 * (k + 1) // NB} %" for k in range(NB)], fontsize=7)
            a.set_xlabel("evidence for the true species, rank within the species (correct and misclassified pooled)", fontsize=7.5)
            a.set_ylabel(ylab, fontsize=8)
            if y == "window_d":
                a.axhline(0, color="#c3c2b7", lw=1)
            a.set_title(f"{MLAB[m]}", loc="left", fontsize=9.5)
            if r_ == 0:
                a.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("Correct and misclassified fields at the same evidence for the true species, ranked within each species "
                 "(mean, 95 % interval, fields per point)", x=0.01, ha="left", fontsize=10)
    fig.savefig(FIG / "noise_vs_evidence.png")
    plt.close(fig)

    # ---- robustness of correct − misclassified to the matching
    if ROB:
        labs = ["raw"] + [l_ for l_, _ in ROB_SCHEMES] + ["regression"]
        fig, axes = plt.subplots(1, len(ROB_COLS), figsize=(18, 3.6), sharey=True, gridspec_kw={"wspace": 0.25})
        for a, (c, clab) in zip(axes, ROB_COLS):
            for k, lab in enumerate(labs):
                for m, dy in (("T", -0.13), ("U", 0.13)):
                    if (m, c, lab) not in ROB:
                        continue
                    mm, lo, hi = ROB[(m, c, lab)]
                    a.plot([lo, hi], [k + dy, k + dy], color=MCOL[m], lw=1.8)
                    a.plot(mm, k + dy, "o" if m == "T" else "s", color=MCOL[m], ms=6, mfc=MCOL[m] if m == "T" else "white")
            a.axvline(0, color="#c3c2b7", lw=1)
            a.axhspan(0.5, len(labs) - 0.5, color="#f3f2ee", zorder=0)
            a.set_title(clab, loc="left", fontsize=9.5)
            a.set_xlabel("correct − misclassified, 95 % interval", fontsize=8)
        axes[0].set_yticks(range(len(labs)), ["raw difference"] + [f"matched: species × {l_}" for l_, _ in ROB_SCHEMES]
                           + ["regression: species, evidence, |evidence|"], fontsize=8)
        axes[0].invert_yaxis()
        fig.legend(handles=[Line2D([0], [0], color=MCOL["T"], marker="o", lw=1.8, label="TESSERA"),
                            Line2D([0], [0], color=MCOL["U"], marker="s", mfc="white", lw=1.8, label="PRUE baseline")],
                   frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
        fig.suptitle("Correct − misclassified fields: raw, and at the same species and evidence under several matchings "
                     "(shaded: adjusted for evidence)", x=0.01, ha="left", y=1.16, fontsize=10)
        fig.savefig(FIG / "matched_robustness.png")
        plt.close(fig)

    # ---- tables.md and REPORT_EE.md
    md = CT.md
    info = "".join(f"- {MLAB[m]}: {v['sampled']} misclassified fields sampled by the stored predictions, {v['explained']} "
                   f"explained after one copy per parcel, {v['right_by_explained_score']} of them right by the explained "
                   f"score (left out), {v['kept']} kept; {v['uq_also_wrong']} of these are also wrong in the uncertainty run.\n"
                   for m, v in wrong_info.items())
    (FIG / "tables.md").write_text("\n\n".join([
        "# Tables", "## Subset sizes per species", md(SIZES), "## Pooled agreement with the AUC map", md(POOL),
        "## Noise", md(NOISE), "## Contrasts", md(CON), "## Contrasts at matched species and evidence", md(MATCH),
        "## Correct − misclassified under several matchings", md(ROBT),
        "## Evidence for the true species in its main AUC windows (SHAP, log p)", md(MAINW), "## Dependence on confidence and uncertainty (within species)", md(DEP),
        "## Per species, TESSERA", md(species_table("T")), "## Per species, baseline", md(species_table("U")),
        "## Verdicts (secondary; n beside each)", md(VERD), "## Misclassified fields: the decision", md(RIV) if len(RIV) else "",
        "## Misclassified fields: which map each explanation follows", md(PAIRT) if len(PAIRT) else "",
        "## Misclassified fields: counts", info]))
    n_all = len(R[("T", "all")])
    lines = ["# XAI in Estonia against confidence and uncertainty: all correct, ideal and misclassified fields", "",
             "Generated by `report.py` from the explanations of `experiments/2026-11-26_xai_tessera_blocks`, "
             "`experiments/2026-12-03_xai_unet_baseline` (correct fields) and of this folder (misclassified fields), and "
             "the per-parcel confidence and uncertainty of `experiments/2026-12-03_parcel_uncertainty`. The analysis is in "
             "[REPORT.md](REPORT.md).", "",
             f"**Fields.** All correct: the {n_all} fields both models predict correctly, in {len(keep_sp)} species (as "
             "`experiments/2026-12-04_xai_tessera_vs_baseline/REPORT_EE.md`). Ideal, per model and species: confidence at "
             "or above the species median, aleatoric and epistemic uncertainty at or below theirs, and the class right in "
             "the uncertainty run. Misclassified: each model's own wrong fields, explained here; the explanation is "
             "always of the field's true species.", "", info, "",
             "**How to read a species figure.** Columns: all correct fields, the ideal subset, misclassified fields; "
             "rows: three-month windows (labelled by their first month) and properties. Solid lines with dots are TESSERA, "
             "dotted lines with open squares the baseline, one colour per method. **Every line is scaled by the largest "
             "value of the same model and method on all correct fields of the species**, so weaker evidence is smaller "
             "here (unlike the earlier report, where each line was scaled to its own largest value); the misclassified column has "
             "its own y range, in the same units, because the evidence against the true species there can be large. Grey bars: the AUC of "
             "the same block for the species, darker = main cue. Panel (g): NDVI of the species' classes with each model's "
             "main window on all correct fields and on the ideal subset; (h): per subset, fields, the share whose top "
             "window is a main AUC window, own minus other maps, and the methods' agreement on the windows.", "",
             "## Pooled", "", "![summary](figures/summary.png)", "", md(POOL), "", md(NOISE), "", "**Contrasts** (difference "
             "of means, 95 % bootstrap interval):", "", md(CON), "", "**The same contrasts at matched species and evidence** "
             "(strata: species × third of the species' total evidence for the true species, both groups pooled; per "
             "stratum with three or more fields of both, the difference of means, weighted by the second group's fields; "
             "the raw difference in brackets):", "", md(MATCH), "", "**Correct − misclassified under several matchings** "
             "(species × halves to fifths of the species' evidence; regression with species, the evidence and its size):",
             "", md(ROBT), "", "![robustness](figures/matched_robustness.png)", "",
             "**Evidence for the true species in its main AUC windows** (SHAP summed over the windows, log p):", "",
             md(MAINW), "", "![noise against evidence](figures/noise_vs_evidence.png)", "", "**Dependence within species** (Spearman of the field's "
             "rank within its species against each measure):", "", md(DEP), "",
             "![per species](figures/species_summary.png)", "", "![noise against confidence](figures/noise_vs_confidence.png)", ""]
    if len(RIV):
        lines += ["## Misclassified fields: what the decision rests on", "",
                  "The explanation of the species the model predicted, against that species' AUC map, beside the explanation "
                  "of the true species on the same fields and of correct fields:", "", md(RIV), "",
                  "Which map each explanation follows (per field, Spearman of the consensus ranking with the AUC map of the "
                  "true and of the predicted species; last column: how alike the two maps are):", "", md(PAIRT), ""]
    for s, stem, txt in sections:
        lines += [f"## {s.capitalize()}", "", f"![{s}](figures/species/{stem}.png)", "", txt, ""]
    lines += ["## Tables per species", "", "**Subset sizes**", "", md(SIZES), "", "**TESSERA**", "", md(species_table("T")), "",
              "**Baseline**", "", md(species_table("U")), "", "**Verdicts** (secondary: with about half the fields, an interval "
              "widens and *agrees* turns into *partly* from the number of fields alone)", "", md(VERD), ""]
    (HERE / "REPORT_EE.md").write_text("\n".join(lines))
    print(md(POOL))
    print(md(NOISE))
    print(md(CON))
    print(md(DEP))
    print(md(MATCH))
    print(md(ROBT))
    print(md(MAINW))
    if len(RIV):
        print(md(RIV))
        print(md(PAIRT))
    print(info)


if __name__ == "__main__":
    main()
