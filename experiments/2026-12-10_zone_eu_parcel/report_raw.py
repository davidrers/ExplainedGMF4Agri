"""TESSERA against the raw-band baseline, and the rerun's first fits (REPORT.md, 22 December 2026).

    poetry run python experiments/2026-12-10_zone_eu_parcel/crosszone.py --chips data/eurocrops_chips/EU_2021_zones9 \
        --arm mlp_raw_s2s1 -e experiments/2026-12-10_zone_eu_parcel/raw.yaml      # raw-band zone models on every zone
    poetry run python experiments/2026-12-10_zone_eu_parcel/report_raw.py

Same scores, losses and climate groups as ``report_transfer.py`` (its functions are used). Writes ``figures_raw/``:
``fig1_curves.png``, ``fig2_transfer.png``, ``scores.csv`` and ``tables.md``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import report as rp  # noqa: E402
import report_transfer as rt  # noqa: E402

TESS, RAW, TM = "tessera_v2_medium", "mlp_raw_s2s1", "terramind_v1_large_s2s1"
LAB = {TESS: "TESSERA v2", RAW: "Raw bands"}
COL = {TESS: "#d62728", RAW: "#1f77b4"}
KINDS = ["within group", "between groups", "EU model"]
KS = [10, 50, 250]
CHIPS = "EU_2021_zones9"
R = REPO / "results"


def scores_of(arm: str, root: Path, cross: Path, sup, names) -> pd.DataFrame:
    keep = rt.ARMS
    rt.ARMS = {arm: ("", "")}
    try:
        return rt.score_all(root, cross, sup, names)
    finally:
        rt.ARMS = keep


def fig_curves(raw: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9), sharex=True, sharey=True)
    for ax, z in zip(axes.flat, rt.ZONES):
        for arm in (TESS, RAW):
            for src, ls in ((z, "-"), ("EU", "--")):
                g = raw[(raw.arm == arm) & (raw.source == src) & (raw.target == z)].groupby("k").macro_f1
                m = g.mean()
                ax.fill_between(m.index, g.min(), g.max(), color=COL[arm], alpha=0.12, lw=0)
                ax.plot(m.index, m, ls, color=COL[arm], lw=2, marker="o", ms=5, mec="white", mew=0.8)
        ax.set_title(f"zone {rt.ZONE_LABEL[z]}", fontsize=10)
        ax.set_xscale("log")
        ax.set_xticks(KS, KS)
        ax.minorticks_off()
        ax.grid(axis="y", color="#e5e5e5", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("k, parcels per species")
    for ax in axes[:, 0]:
        ax.set_ylabel("parcel Macro-F1")
    h = [Line2D([], [], color=COL[a], ls=ls, lw=2, label=f"{LAB[a]}, {w}")
         for a in (TESS, RAW) for ls, w in (("-", "zone's own model"), ("--", "EU model"))]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out / "fig1_curves.png", dpi=130)
    plt.close(fig)


def fig_transfer(m: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharey="row", sharex=True)
    for row, (col, lab) in enumerate((("loss", "relative loss"), ("drop", "drop in Macro-F1"))):
        for ax, k in zip(axes[row], KS):
            for i, arm in enumerate((TESS, RAW)):
                v = [m[(m.arm == arm) & (m.k == k) & (m.kind == kd)][col].mean() for kd in KINDS]
                x = np.arange(3) + (i - 0.5) * 0.36
                ax.bar(x, v, 0.33, color=COL[arm], label=LAB[arm])
                for a, b in zip(x, v):
                    ax.text(a, b + (0.005 if row == 0 else 0.002), f"{b:.2f}" if row == 0 else f"{b:.3f}", ha="center",
                            fontsize=8, color="#333333")
            ax.grid(axis="y", color="#e5e5e5", lw=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(f"k = {k}", fontsize=10)
            ax.set_xticks(range(3), ["within a\nclimate group", "between\ngroups", "EU model"])
        axes[row][0].set_ylabel(lab)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig2_transfer.png", dpi=130)
    plt.close(fig)


def tables(raw: pd.DataFrame, m: pd.DataFrame, rerun: pd.DataFrame, names: list[str], sup: dict, out: Path) -> None:
    L = ["# Tables of the raw-band section of REPORT.md", "",
         "Scores and losses as in `figures_transfer/tables.md` (supported species per zone, last state).", ""]
    z = raw[raw.target != rt.ALL]
    own, eu = z[z.source == z.target], z[z.source == "EU"]
    key = ["k", "draw", "target"]
    L += ["## Mean over the 9 zones, and TESSERA minus raw bands on the same draw and zone", ""]
    rows = []
    for nm, d in (("zone's own model", own), ("EU model", eu),
                  ("foreign, within group", z[[s != "EU" and s != t and rt.GROUP[s] == rt.GROUP[t]
                                               for s, t in zip(z.source, z.target)]]),
                  ("foreign, between groups", z[[s != "EU" and rt.GROUP.get(s) != rt.GROUP[t]
                                                 for s, t in zip(z.source, z.target)]])):
        for k in KS:
            p = d[d.k == k].pivot_table(index=["source", "draw", "target"], columns="arm", values="macro_f1")
            a = d[d.k == k].groupby("arm").accuracy.mean()
            q = p[TESS] - p[RAW]
            rows.append({"model": nm, "k": k, "TESSERA": p[TESS].mean(), "raw bands": p[RAW].mean(),
                         "difference": f"{q.mean():+.3f}", "TESSERA ahead": f"{(q > 0).sum()} of {len(q)}",
                         "OA TESSERA": a[TESS], "OA raw": a[RAW]})
    L += rt._md(pd.DataFrame(rows))
    L += ["", "## Raw bands ahead of TESSERA (own and EU models)", ""]
    for nm, d in (("own", own), ("EU", eu)):
        p = d.pivot_table(index=key, columns="arm", values="macro_f1")
        w = p[p[RAW] > p[TESS]]
        L += [f"- {nm}: " + ("; ".join(f"zone {t}, k = {k}, draw {dd} ({r[RAW] - r[TESS]:+.3f})"
                                         for (k, dd, t), r in w.iterrows()) or "none")]
    L += ["", "## Per zone: TESSERA / raw bands", ""]
    mm = m[m.target != rt.ALL]
    get = lambda a, s, t, k: float(mm[(mm.arm == a) & (mm.source == s) & (mm.target == t) & (mm.k == k)].macro_f1.iloc[0])  # noqa: E731
    L += rt._md(pd.DataFrame([{"zone": t} | {f"{w} k = {k}": f"{get(TESS, s, t, k):.3f} / {get(RAW, s, t, k):.3f}"
                                              for w, s in (("own", t), ("EU", "EU")) for k in KS} for t in rt.ZONES]))
    L += ["", "## Zone model minus EU model", ""]
    rows = []
    for a in (TESS, RAW):
        for k in KS:
            p = pd.concat([own, eu]).query("arm == @a and k == @k").assign(w=lambda d: np.where(d.source == "EU", "EU", "own"))
            p = p.pivot_table(index=["draw", "target"], columns="w", values="macro_f1")
            g = p.own - p.EU
            rows.append({"arm": LAB[a], "k": k, "mean gap": g.mean(), "own ahead (zone-draw)": f"{(g > 0).sum()} of 27",
                         "own ahead (zone means)": f"{(g.groupby('target').mean() > 0).sum()} of 9"})
    L += rt._md(pd.DataFrame(rows))
    L += ["", "## Transfer: loss / drop by kind, all pairs and without zone 24", ""]
    rows = []
    for a in (TESS, RAW):
        for k in KS:
            d = mm[(mm.arm == a) & (mm.k == k)]
            r = {"arm": LAB[a], "k": k, "home": d[d.kind == "home"].macro_f1.mean()}
            for kd in KINDS:
                s = d[d.kind == kd]
                r[kd] = f"{s.loss.mean():.3f} / {s['drop'].mean():.3f}"
            s = d[(d.source != "24") & (d.target != "24")]
            w, b = (s[s.kind == kd].loss.mean() for kd in KINDS[:2])
            r["without 24: within / between"] = f"{w:.3f} / {b:.3f} ({b / w:.2f}x)"
            rows.append(r)
    L += rt._md(pd.DataFrame(rows))
    L += ["", "## Pairs where TESSERA loses less than the raw bands: loss / drop", ""]
    rows = []
    for k in KS:
        p = mm[mm.k == k].pivot_table(index=["source", "target", "kind"], columns="arm", values=["loss", "drop"])
        for kd in KINDS:
            q = p.xs(kd, level="kind")
            rows.append({"k": k, "kind": kd, "loss": f"{(q['loss'][TESS] < q['loss'][RAW]).sum()} of {len(q)}",
                         "drop": f"{(q['drop'][TESS] < q['drop'][RAW]).sum()} of {len(q)}"})
    L += rt._md(pd.DataFrame(rows))
    L += ["", "## Mean loss per draw: within / between", ""]
    rows = []
    for a in (TESS, RAW):
        for k in KS:
            r = {"arm": LAB[a], "k": k}
            for dd in range(3):
                q = rt.means(raw[(raw.arm == a) & (raw.k == k) & (raw.draw == dd)])
                r[f"draw {dd}"] = " / ".join(f"{q[q.kind == kd].loss.mean():.3f}" for kd in KINDS[:2])
            rows.append(r)
    L += rt._md(pd.DataFrame(rows))
    L += ["", "## Fitted line, score abroad against home score (foreign zone pairs)", ""]
    rows = []
    for a in (TESS, RAW):
        for k in KS:
            d = mm[(mm.arm == a) & (mm.k == k) & mm.kind.isin(KINDS[:2])]
            b = np.polyfit(d.home_macro_f1, d.macro_f1, 1)
            rows.append({"arm": LAB[a], "k": k, "home range": f"{d.home_macro_f1.min():.2f} to {d.home_macro_f1.max():.2f}"}
                        | {f"at {x}": float(np.polyval(b, x)) for x in (0.3, 0.4, 0.5, 0.6)})
    L += rt._md(pd.DataFrame(rows))
    L += ["", "## EU test set (pooled)", ""]
    p = m[m.target == rt.ALL]
    L += rt._md(p.assign(c=[f"{LAB[a]} k = {k}" for a, k in zip(p.arm, p.k)]).pivot(
        index="source", columns="c", values="macro_f1").reindex(rt.SOURCES).reset_index())
    L += ["", "## Per species: F1 of TESSERA minus raw bands, mean over supporting zones", ""]
    rows = []
    for c, nm in enumerate(names):
        r = {"species": nm}
        for w, d in (("own", mm[mm.kind == "home"]), ("EU", mm[mm.kind == "EU model"])):
            for k in KS:
                s = d[(d.k == k) & d.target.map(lambda t: c in sup[int(t)])]
                g = s.groupby("arm")[f"f1_{nm}"].mean()
                r[f"{w} k = {k}"] = f"{g[TESS] - g[RAW]:+.3f}"
        rows.append(r)
    L += rt._md(pd.DataFrame(rows))
    L += ["", "## The rerun's finished fits: EU model, mean over the 9 zones per draw", ""]
    L += rt._md(rerun)
    (out / "tables.md").write_text("\n".join(L) + "\n")


def rerun_rows(sup, names, raw: pd.DataFrame) -> pd.DataFrame:
    """TerraMind's EU model: the rerun (32 parcels per update) against the first grid (4 chips) on the same draws."""
    a = rp.score_table(R / f"{rt.EXPERIMENT}_p32" / CHIPS, sup, names, [TM])
    b = rp.score_table(R / rt.EXPERIMENT / CHIPS, sup, names, [TM])
    a, b = (d[(d.model == "EU")] for d in (a, b))
    rows = []
    for (k, d), g in a[a.rule == "last"].groupby(["k", "draw"]):
        f = R / f"{rt.EXPERIMENT}_p32" / CHIPS / TM / "EU" / f"k{k}_draw{d}" / "results.json"
        r = json.loads(f.read_text())
        pick = lambda t, rule: t[(t.k == k) & (t.draw == d) & (t.rule == rule)].macro_f1.mean()  # noqa: E731
        ref = raw[(raw.source == "EU") & (raw.target != rt.ALL) & (raw.k == k) & (raw.draw == d)].groupby("arm").macro_f1.mean()
        tl = [h["train_loss"] for h in r["history"] if "train_loss" in h]
        rows.append({"k": k, "draw": d, "first grid": pick(b, "last"), "rerun": g.macro_f1.mean(),
                     "rerun, val-chosen": pick(a, "val_chosen"), "raw bands": ref[RAW], "TESSERA": ref[TESS],
                     "final train loss": tl[-1], "val step": str(r["val_chosen_step"]), "fit h": r["fit_seconds"] / 3600})
    return pd.DataFrame(rows)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from gfm4agri.pipeline.config import resolve_split

    chips = REPO / "data" / "eurocrops_chips" / CHIPS
    split = resolve_split(chips, None)
    names = [c["name"] for c in json.loads((chips / "manifest.json").read_text())["classes"]]
    sup = rp.supported(chips, split, names)
    out = HERE / "figures_raw"
    out.mkdir(exist_ok=True)
    raw = pd.concat([scores_of(TESS, R / rt.EXPERIMENT / CHIPS, R / f"{rt.EXPERIMENT}_cross" / CHIPS, sup, names),
                     scores_of(RAW, R / f"{rt.EXPERIMENT}_raw" / CHIPS, R / f"{rt.EXPERIMENT}_raw_cross" / CHIPS, sup,
                               names)], ignore_index=True)
    for arm in (TESS, RAW):
        for k in KS:
            if not rt.cross_complete(raw, arm, k):
                raise SystemExit(f"{arm} k = {k}: cross-zone tests incomplete")
    raw.to_csv(out / "scores.csv", index=False)
    m = rt.means(raw)
    fig_curves(raw, out)
    fig_transfer(m, out)
    tables(raw, m, rerun_rows(sup, names, raw), names, sup, out)
    print(f"{len(raw)} scores; figures and tables in {out}")


if __name__ == "__main__":
    main()
