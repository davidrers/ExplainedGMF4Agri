"""AlphaEarth beside TESSERA and the raw bands: the same parcel MLP on three inputs (25 December 2026).

    poetry run python experiments/2026-12-10_zone_eu_parcel/run.py -e .../aef.yaml --chips data/eurocrops_chips/EU_2021_zones9
    poetry run python experiments/2026-12-10_zone_eu_parcel/crosszone.py --arm mlp_alphaearth_v1 -e .../aef.yaml --chips ...
    poetry run python experiments/2026-12-10_zone_eu_parcel/report_aef.py

TESSERA's and the raw bands' scores are ``figures_raw/scores.csv`` (report_raw.py), AlphaEarth's are computed the same
way. Writes ``figures_aef/``: fig1_mean_curves.png, fig2_zones.png, fig3_transfer.png, scores.csv, tables.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]

import report as rp  # noqa: E402
import report_raw as rr  # noqa: E402
import report_transfer as rt  # noqa: E402

TESS, RAW, AEF = rr.TESS, rr.RAW, "mlp_alphaearth_v1"
ARMS = [TESS, RAW, AEF]
LAB = {TESS: "TESSERA v2", RAW: "Raw bands", AEF: "AlphaEarth"}
COL = {TESS: "#d62728", RAW: "#1f77b4", AEF: "#b8860b"}
MARK = {TESS: "o", RAW: "s", AEF: "^"}
KS, KINDS, R = rr.KS, rr.KINDS, rr.R


def subsets(s: pd.DataFrame) -> dict[str, pd.DataFrame]:
    z = s[s.target != rt.ALL]
    same = np.array([a != "EU" and rt.GROUP[a] == rt.GROUP[b] for a, b in zip(z.source, z.target)])
    home, eu = (z.source == z.target).to_numpy(), (z.source == "EU").to_numpy()
    return {"zone's own model": z[home], "EU model": z[eu], "foreign, within group": z[same & ~home],
            "foreign, between groups": z[~same & ~eu]}


def _clean(ax) -> None:
    ax.grid(axis="y", color="#e5e5e5", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _kaxis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xticks(KS, KS)
    ax.minorticks_off()


def fig_mean(s: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), sharey=True)
    for ax, (nm, d) in zip(axes, subsets(s).items()):
        for a in ARMS:
            g = d[d.arm == a].groupby(["k", "draw"]).macro_f1.mean().groupby("k")
            m = g.mean()
            ax.fill_between(m.index, g.min(), g.max(), color=COL[a], alpha=0.15, lw=0)
            ax.plot(m.index, m, color=COL[a], marker=MARK[a], ms=6, lw=2, mec="white", mew=0.8, label=LAB[a])
        _kaxis(ax)
        _clean(ax)
        ax.set_title(nm, fontsize=10)
        ax.set_xlabel("k, parcels per species")
    axes[0].set_ylabel("parcel Macro-F1, mean over tests")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "fig1_mean_curves.png", dpi=130)
    plt.close(fig)


def fig_zones(s: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    d = subsets(s)["zone's own model"]
    fig, axes = plt.subplots(3, 3, figsize=(10, 8.6), sharex=True, sharey=True)
    for ax, z in zip(axes.flat, rt.ZONES):
        for a in ARMS:
            g = d[(d.arm == a) & (d.target == z)].groupby("k").macro_f1
            ax.fill_between(KS, g.min(), g.max(), color=COL[a], alpha=0.15, lw=0)
            ax.plot(KS, g.mean(), color=COL[a], marker=MARK[a], ms=6, lw=2, mec="white", mew=0.8, label=LAB[a])
        ax.set_title(f"zone {rt.ZONE_LABEL[z]}", fontsize=10)
        _kaxis(ax)
        _clean(ax)
    for ax in axes[-1]:
        ax.set_xlabel("k, parcels per species")
    for ax in axes[:, 0]:
        ax.set_ylabel("parcel Macro-F1")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out / "fig2_zones.png", dpi=130)
    plt.close(fig)


def fig_transfer(m: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for ax, k in zip(axes, KS):
        for i, a in enumerate(ARMS):
            v = [m[(m.arm == a) & (m.k == k) & (m.kind == kd)].loss.mean() for kd in KINDS]
            x = np.arange(3) + (i - 1) * 0.28
            ax.bar(x, v, 0.25, color=COL[a], label=LAB[a])
            for p, q in zip(x, v):
                ax.text(p, max(q, 0) + 0.006, f"{q:.2f}", ha="center", fontsize=8, color="#333333")
        ax.set_xticks(range(3), ["within a\nclimate group", "between\ngroups", "EU model"])
        ax.set_title(f"k = {k}", fontsize=10)
        _clean(ax)
    axes[0].set_ylabel("loss against the zone's own model")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "fig3_transfer.png", dpi=130)
    plt.close(fig)


def tables(s: pd.DataFrame, m: pd.DataFrame, names: list[str], sup: dict, out: Path) -> None:
    L = ["# AlphaEarth beside TESSERA and the raw bands", "",
         "Parcel Macro-F1 over each zone's supported species, last state, 3 draws; loss = 1 - score / the target zone's "
         "own model's.", "", "## Means, and AlphaEarth paired with each arm on the same model, draw and test zone", ""]
    rows = []
    for nm, d in subsets(s).items():
        for k in KS:
            p = d[d.k == k].pivot_table(index=["source", "draw", "target"], columns="arm", values="macro_f1")
            rows.append({"model": nm, "k": k} | {LAB[a]: p[a].mean() for a in ARMS}
                        | {f"AlphaEarth ahead of {LAB[a]}": f"{(p[AEF] > p[a]).sum()} of {len(p)}" for a in (TESS, RAW)})
    L += rt._md(pd.DataFrame(rows))
    mm = m[m.target != rt.ALL]
    L += ["", "## Per zone, own model: TESSERA / raw bands / AlphaEarth", ""]
    h = mm[mm.kind == "home"].set_index(["target", "k", "arm"]).macro_f1
    L += rt._md(pd.DataFrame([{"zone": z} | {f"k = {k}": " / ".join(f"{h[z, k, a]:.3f}" for a in ARMS) for k in KS}
                              for z in rt.ZONES]))
    L += ["", "## Loss / drop by kind of transfer", ""]
    rows = []
    for a in ARMS:
        for k in KS:
            d = mm[(mm.arm == a) & (mm.k == k)]
            r = {"arm": LAB[a], "k": k} | {kd: f"{d[d.kind == kd].loss.mean():.3f} / {d[d.kind == kd]['drop'].mean():.3f}"
                                           for kd in KINDS}
            n = d[(d.source != "24") & (d.target != "24")]
            w, b = (n[n.kind == kd].loss.mean() for kd in KINDS[:2])
            rows.append(r | {"without 24: within / between": f"{w:.3f} / {b:.3f} ({b / w:.2f}x)"})
    L += rt._md(pd.DataFrame(rows))
    L += ["", "## Foreign pairs (of 26 within, 46 between) where AlphaEarth loses less", ""]
    rows = []
    for k in KS:
        for kd in KINDS[:2]:
            q = mm[(mm.k == k) & (mm.kind == kd)].pivot_table(index=["source", "target"], columns="arm", values="loss")
            rows.append({"k": k, "kind": kd} | {f"than {LAB[a]}": f"{(q[AEF] < q[a]).sum()} of {len(q)}" for a in (TESS, RAW)})
    L += rt._md(pd.DataFrame(rows))
    L += ["", "## Zone model minus EU model", ""]
    rows = []
    for a in ARMS:
        for k in KS:
            d = mm[(mm.arm == a) & (mm.k == k)]
            g = d[d.kind == "home"].set_index("target").macro_f1 - d[d.kind == "EU model"].set_index("target").macro_f1
            rows.append({"arm": LAB[a], "k": k, "mean gap": g.mean(), "own ahead": f"{(g > 0).sum()} of 9"})
    L += rt._md(pd.DataFrame(rows))
    L += ["", "## F1 per species, own models, mean over supporting zones: TESSERA / raw bands / AlphaEarth", ""]
    rows = []
    for c, nm in enumerate(names):
        r = {"species": nm}
        for k in KS:
            d = mm[(mm.kind == "home") & (mm.k == k) & mm.target.map(lambda t: t != rt.ALL and c in sup[int(t)])]
            g = d.groupby("arm")[f"f1_{nm}"].mean()
            r[f"k = {k}"] = " / ".join(f"{g[a]:.3f}" for a in ARMS)
        rows.append(r)
    L += rt._md(pd.DataFrame(rows))
    (out / "tables.md").write_text("\n".join(L) + "\n")


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from gfm4agri.pipeline.config import resolve_split

    chips = rr.REPO / "data" / "eurocrops_chips" / rr.CHIPS
    names = [c["name"] for c in json.loads((chips / "manifest.json").read_text())["classes"]]
    sup = rp.supported(chips, resolve_split(chips, None), names)
    two = pd.read_csv(HERE / "figures_raw" / "scores.csv", dtype={"source": str, "target": str})
    x = rt.EXPERIMENT
    s = pd.concat([two, rr.scores_of(AEF, R / f"{x}_aef" / rr.CHIPS, R / f"{x}_aef_cross" / rr.CHIPS, sup, names)],
                  ignore_index=True)
    for a in ARMS:
        for k in KS:
            if not rt.cross_complete(s, a, k):
                raise SystemExit(f"{a} k = {k}: cross-zone tests incomplete")
    out = HERE / "figures_aef"
    out.mkdir(exist_ok=True)
    s[s.arm == AEF].to_csv(out / "scores.csv", index=False)
    m = rt.means(s)
    fig_mean(s, out)
    fig_zones(s, out)
    fig_transfer(m, out)
    tables(s, m, names, sup, out)
    print(f"{len(s)} scores; figures and tables in {out}")


if __name__ == "__main__":
    main()
