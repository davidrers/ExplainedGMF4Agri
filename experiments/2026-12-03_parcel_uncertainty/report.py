"""Step 2, on the CPU: parcel calibration, MC-dropout uncertainty, the figures, the tables and the parcel tables.

Reads ``results/<name>/<chip set>/<arm>/{val,test}_parcels.npz`` (``predict.py``). The **parcel probability** is the
soft vote: the mean of the pixel softmax over the parcel's labelled pixels.

**Calibration.** Four versions of each test parcel's probability vector: *uncalibrated* (the deterministic soft
vote); *temperature-scaled* (``softmax(log p / T)``, one ``T`` fitted on the validation parcels by NLL; it never
changes a parcel's class, only its confidence); *MC dropout* (the mean over the passes of the shared variant); and
*MC dropout + temperature* (its own ``T``). Scored per parcel, each parcel counted once: ECE (15 equal-width bins,
top label), the same weighted by parcel area, class-wise ECE, Brier (multiclass, 0 to 2), NLL, and mean confidence
minus accuracy (> 0: overconfident). 95 % intervals from a bootstrap over the test blocks.

**Uncertainty** (MC dropout, shared variant): total = H(mean over passes), aleatoric = mean over passes of H,
epistemic = their difference (the mutual information). Each is judged by how well it finds the misclassified
parcels (AUROC) and by the accuracy left after rejecting the most uncertain parcels (accuracy-rejection curves and
the area under the risk-coverage curve, AURC), beside ``1 - confidence`` of the temperature-scaled soft vote.

Writes ``figures/`` and ``figures/tables.md`` in this folder, and per arm ``test_parcel_table.csv`` beside the npz.

    poetry run python experiments/2026-12-03_parcel_uncertainty/report.py --chips EE_2021_rev
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

import models  # noqa: E402

FIG = models.HERE / "figures"
CFG = yaml.safe_load((models.HERE / "experiment.yaml").read_text())
N_BINS = int(CFG["calibration"]["bins"])
EPS = 1e-12
HA_PER_PIXEL = 0.01                                     # 10 m pixels
MIN_BIN = 20                                            # bins with fewer parcels are drawn faded

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
ARM_COLOUR = {"tessera_v2_medium": SLOTS[3], "unet_b7_s2s1": SLOTS[5]}     # as the two-head workflow's report
METHODS = {"uncal": ("Uncalibrated", SLOTS[0]), "ts": ("Temperature-scaled", SLOTS[1]),
           "mc": ("MC dropout", SLOTS[2]), "mc_ts": ("MC dropout + temperature", SLOTS[6])}
SCORES = {"one_minus_conf": ("1 - confidence (temperature-scaled)", SLOTS[0]),
          "total": ("Total entropy (MC)", SLOTS[1]), "aleatoric": ("Aleatoric (MC)", SLOTS[2]),
          "epistemic": ("Epistemic, mutual information (MC)", SLOTS[6])}
CORRECT, WRONG = SLOTS[0], SLOTS[1]
SURFACE, INK, INK_2, MUTED, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 10.5,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK_2, "ytick.color": INK_2, "font.size": 9.5, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 7,
})


# ------------------------------------------------------------------------------------------------------ data

def entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, EPS, 1.0))).sum(-1)


def scale(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(p, EPS, 1.0)) / t
    z -= z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def nll(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    v = -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))
    return float(np.average(v, weights=w))


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    r = minimize_scalar(lambda lt: nll(scale(p, float(np.exp(lt))), y), bounds=(np.log(0.05), np.log(20.0)),
                        method="bounded", options={"xatol": 1e-5})
    return float(np.exp(r.x))


def load(chips: str, arm: str, split: str) -> dict:
    z = np.load(models.results_dir(Path(chips)) / arm / f"{split}_parcels.npz", allow_pickle=False)
    n = z["npix"].astype(np.float64)
    d = {k: z[k] for k in z.files}
    d["names"] = [str(c) for c in z["class_names"]]
    d["p"] = z["det"] / n[:, None]
    d["mc_runs"] = z["mc"].astype(np.float64) / n[:, None, None]
    d["mcpix_runs"] = z["mc_pixel"].astype(np.float64) / n[:, None, None]
    d["p_mc"] = d["mc_runs"].mean(1)
    return d


def prepare(chips: str, arm: str) -> dict:
    """The test parcels of one arm with every probability version, the temperatures and the uncertainties."""
    va, te = load(chips, arm, "val"), load(chips, arm, "test")
    t_det, t_mc = fit_temperature(va["p"], va["ref"]), fit_temperature(va["p_mc"], va["ref"])
    probs = {"uncal": te["p"], "ts": scale(te["p"], t_det), "mc": te["p_mc"], "mc_ts": scale(te["p_mc"], t_mc)}
    tot = entropy(te["p_mc"])
    ale = entropy(te["mc_runs"]).mean(1)
    pix_tot = entropy(te["mcpix_runs"].mean(1))
    pix_ale = entropy(te["mcpix_runs"]).mean(1)
    return {"arm": arm, "test": te, "val": va, "T": {"ts": t_det, "mc_ts": t_mc}, "probs": probs,
            "y": te["ref"], "names": te["names"], "npix": te["npix"], "block": te["block"],
            "unc": {"one_minus_conf": 1.0 - probs["ts"].max(1), "total": tot, "aleatoric": ale,
                    "epistemic": np.maximum(tot - ale, 0.0)},
            "epistemic_pixel_variant": np.maximum(pix_tot - pix_ale, 0.0)}


# ------------------------------------------------------------------------------------------------------ metrics

def bins_of(conf: np.ndarray) -> np.ndarray:
    return np.minimum((conf * N_BINS).astype(int), N_BINS - 1)


def reliability(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> dict:
    w = np.ones(len(y)) if w is None else w
    conf, hit = p.max(1), (p.argmax(1) == y).astype(float)
    b = bins_of(conf)
    cnt = np.bincount(b, weights=w, minlength=N_BINS)
    sc = np.bincount(b, weights=w * conf, minlength=N_BINS)
    sh = np.bincount(b, weights=w * hit, minlength=N_BINS)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"count": cnt, "conf": sc / cnt, "acc": sh / cnt, "ece": float(np.abs(sh - sc).sum() / cnt.sum())}


def classwise_ece(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    w = np.ones(len(y)) if w is None else w
    out = []
    for k in range(p.shape[1]):
        q, t = p[:, k], (y == k).astype(float)
        b = bins_of(q)
        cnt = np.bincount(b, weights=w, minlength=N_BINS)
        out.append(np.abs(np.bincount(b, weights=w * t, minlength=N_BINS)
                          - np.bincount(b, weights=w * q, minlength=N_BINS)).sum() / cnt.sum())
    return float(np.mean(out))


def brier(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return float(np.average(((p - oh) ** 2).sum(1), weights=w))


def macro_f1(pred: np.ndarray, y: np.ndarray, k: int) -> float:
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    present = cm.sum(1) > 0
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1[present].mean())


def calib_metrics(p: np.ndarray, y: np.ndarray, npix: np.ndarray, w: np.ndarray | None = None) -> dict:
    w1 = np.ones(len(y)) if w is None else w
    conf, hit = p.max(1), (p.argmax(1) == y)
    return {"ece": reliability(p, y, w1)["ece"], "ece_area": reliability(p, y, w1 * npix)["ece"],
            "cw_ece": classwise_ece(p, y, w1), "brier": brier(p, y, w1), "nll": nll(p, y, w1),
            "overconf": float(np.average(conf, weights=w1) - np.average(hit, weights=w1)),
            "conf": float(np.average(conf, weights=w1)), "acc": float(np.average(hit, weights=w1))}


def block_weights(block: np.ndarray, n_boot: int, seed: int):
    """Per bootstrap resample, each parcel's weight: how many times its block was drawn."""
    ub, inv = np.unique(block, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        draw = np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub))
        yield draw[inv].astype(float)


def with_intervals(fn, block: np.ndarray, keys: list[str]) -> dict:
    point = fn(None)
    boots = {k: [] for k in keys}
    for w in block_weights(block, int(CFG["calibration"]["bootstrap"]), int(CFG["calibration"]["bootstrap_seed"])):
        if w.sum() == 0:
            continue
        r = fn(w)
        for k in keys:
            boots[k].append(r[k])
    return {k: (point[k], *np.percentile(boots[k], [2.5, 97.5])) if k in keys else point[k] for k in point}


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    from scipy.stats import rankdata

    r = rankdata(score)
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def rejection_curve(score: np.ndarray, hit: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Accuracy of the parcels kept after rejecting the fraction ``grid`` with the highest ``score``."""
    order = np.argsort(score, kind="stable")                   # most certain first
    cum = np.cumsum(hit[order]) / np.arange(1, len(hit) + 1)
    keep = np.maximum(1, np.round((1 - grid) * len(hit)).astype(int))
    return cum[keep - 1]


def aurc(score: np.ndarray, hit: np.ndarray) -> float:
    order = np.argsort(score, kind="stable")
    risk = 1 - np.cumsum(hit[order]) / np.arange(1, len(hit) + 1)
    return float(risk.mean())


# ------------------------------------------------------------------------------------------------------ figures

def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_reliability(R: dict, M: dict) -> None:
    """Rows: arms; columns: uncalibrated, temperature-scaled, MC dropout. Bars: accuracy per confidence bin, the gap
    to the bin's mean confidence outlined; below, the parcels per bin."""
    cols = ["uncal", "ts", "mc"]
    arms = list(R)
    fig = plt.figure(figsize=(12, 4.6 * len(arms)))
    outer = fig.add_gridspec(len(arms), len(cols), hspace=0.42, wspace=0.18)
    edges = np.linspace(0, 1, N_BINS + 1)
    centres, width = (edges[:-1] + edges[1:]) / 2, 1 / N_BINS
    for i, arm in enumerate(arms):
        d = R[arm]
        for j, m in enumerate(cols):
            g = outer[i, j].subgridspec(2, 1, height_ratios=[3.2, 1], hspace=0.08)
            ax, axh = fig.add_subplot(g[0]), fig.add_subplot(g[1])
            rel = reliability(d["probs"][m], d["y"])
            for ok, alpha, lab in ((rel["count"] >= MIN_BIN, 0.9, "accuracy"),
                                   ((rel["count"] > 0) & (rel["count"] < MIN_BIN), 0.3,
                                    f"accuracy, bin under {MIN_BIN} parcels")):
                ax.bar(centres[ok], rel["acc"][ok], width=width * 0.92, color=METHODS[m][1], alpha=alpha,
                       label=lab)
            ok = rel["count"] > 0
            ax.bar(centres[ok], (rel["conf"] - rel["acc"])[ok], bottom=rel["acc"][ok], width=width * 0.92,
                   facecolor="none", edgecolor=SLOTS[7], hatch="////", linewidth=0.8, label="gap to confidence")
            ax.plot([0, 1], [0, 1], ls="--", lw=1, color=MUTED)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticklabels([])
            e = M[arm][m]["ece"]
            extra = f", T = {d['T'][m]:.2f}" if m in d["T"] else ""
            ax.set_title(f"{models.ARMS[arm]['label']}: {METHODS[m][0]}\nECE {e[0]:.3f} [{e[1]:.3f}, {e[2]:.3f}]"
                         f"{extra}", fontsize=9.5)
            if j == 0:
                ax.set_ylabel("accuracy")
            axh.bar(centres, rel["count"], width=width * 0.92, color=MUTED)
            axh.set_xlim(0, 1)
            axh.set_yscale("log")
            axh.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            axh.yaxis.set_minor_formatter(NullFormatter())
            axh.set_xlabel("confidence (top-class probability of the parcel)")
            if j == 0:
                axh.set_ylabel("parcels")
            if i == 0 and j == 0:
                ax.legend(loc="upper left", fontsize=7.5)
    fig.suptitle("Parcel reliability diagrams, test partition (each parcel counted once; 95 % block-bootstrap "
                 "interval)", x=0.08, ha="left", fontsize=11.5, color=INK)
    _save(fig, "01_reliability_parcels.png")


def fig_reliability_overlay(R: dict, M: dict) -> None:
    fig, axes = plt.subplots(1, len(R), figsize=(5.4 * len(R), 4.8), sharey=True)
    for ax, (arm, d) in zip(np.atleast_1d(axes), R.items()):
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=MUTED)
        for m in ("uncal", "ts", "mc", "mc_ts"):
            rel = reliability(d["probs"][m], d["y"])
            ok = rel["count"] >= 20
            ax.plot(rel["conf"][ok], rel["acc"][ok], marker="o", ms=5, color=METHODS[m][1],
                    label=f"{METHODS[m][0]} (ECE {M[arm][m]['ece'][0]:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("mean confidence in the bin")
        ax.set_title(models.ARMS[arm]["label"])
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(axis="x", color=GRID, lw=0.8)
    np.atleast_1d(axes)[0].set_ylabel("accuracy in the bin")
    fig.suptitle("Parcel reliability curves, test partition (bins with at least 20 parcels)", x=0.06, ha="left",
                 fontsize=11.5, color=INK)
    _save(fig, "02_reliability_overlay.png")


def fig_pixel_vs_parcel(R: dict, chips: str) -> None:
    fig, axes = plt.subplots(1, len(R), figsize=(5.4 * len(R), 4.6), sharey=True)
    for ax, (arm, d) in zip(np.atleast_1d(axes), R.items()):
        pb = d["test"]["pixel_bins"]
        ok = pb[0] > 0
        pe = float(np.abs(pb[2] - pb[1]).sum() / pb[0].sum())
        rel = reliability(d["probs"]["uncal"], d["y"])
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=MUTED)
        ax.plot(pb[1][ok] / pb[0][ok], pb[2][ok] / pb[0][ok], marker="s", ms=5, color=SLOTS[4],
                label=f"per pixel (ECE {pe:.3f})")
        okp = rel["count"] >= 20
        ax.plot(rel["conf"][okp], rel["acc"][okp], marker="o", ms=5, color=METHODS["uncal"][1],
                label=f"per parcel, soft vote (ECE {rel['ece']:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("mean confidence in the bin")
        ax.set_title(models.ARMS[arm]["label"])
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(axis="x", color=GRID, lw=0.8)
    np.atleast_1d(axes)[0].set_ylabel("accuracy in the bin")
    fig.suptitle("Uncalibrated reliability, per labelled pixel and per parcel (test partition)", x=0.06,
                 ha="left", fontsize=11.5, color=INK)
    _save(fig, "03_pixel_vs_parcel.png")


def fig_uncertainty_split(R: dict) -> None:
    """Aleatoric and epistemic uncertainty of correct and misclassified parcels."""
    fig, axes = plt.subplots(len(R), 2, figsize=(11, 3.6 * len(R)))
    axes = np.atleast_2d(axes)
    for i, (arm, d) in enumerate(R.items()):
        hit = d["probs"]["mc"].argmax(1) == d["y"]
        for j, key in enumerate(("aleatoric", "epistemic")):
            ax, v = axes[i, j], d["unc"][key]
            if key == "epistemic":
                lo = max(np.percentile(v[v > 0], 0.5), 1e-6)
                bins = np.logspace(np.log10(lo), np.log10(v.max() * 1.01), 50)
                ax.set_xscale("log")
            else:
                bins = np.linspace(0, v.max() * 1.01, 50)
            for sel, c, lab in ((hit, CORRECT, "correct"), (~hit, WRONG, "misclassified")):
                ax.hist(np.clip(v[sel], bins[0], None), bins=bins, density=True, histtype="step", lw=2, color=c,
                        label=f"{lab} (n = {sel.sum():,}, median {np.median(v[sel]):.3g})")
            ax.set_title(f"{models.ARMS[arm]['label']}: {SCORES[key][0]}", fontsize=10)
            ax.set_xlabel("nats")
            ax.set_ylabel("density")
            ax.legend(fontsize=8)
    fig.suptitle("MC dropout uncertainty per parcel, correct against misclassified (test partition)", x=0.06,
                 ha="left", fontsize=11.5, color=INK)
    fig.tight_layout()
    _save(fig, "04_uncertainty_correct_vs_wrong.png")


def fig_rejection(R: dict, U: dict) -> None:
    grid = np.linspace(0, 0.9, 91)
    fig, axes = plt.subplots(1, len(R), figsize=(5.6 * len(R), 4.6), sharey=True)
    for ax, (arm, d) in zip(np.atleast_1d(axes), R.items()):
        hit = (d["probs"]["mc"].argmax(1) == d["y"]).astype(float)
        hit_ts = (d["probs"]["ts"].argmax(1) == d["y"]).astype(float)
        for key, (lab, c) in SCORES.items():
            h = hit_ts if key == "one_minus_conf" else hit
            ax.plot(grid * 100, rejection_curve(d["unc"][key], h, grid), color=c, label=lab)
        ax.plot(grid * 100, rejection_curve(-hit, hit, grid), ls=":", lw=1.5, color=INK_2,
                label="oracle (misclassified parcels first)")
        ax.axhline(hit.mean(), ls="--", lw=1, color=MUTED, label="no rejection (also random rejection)")
        ax.set_xlabel("parcels rejected, most uncertain first (%)")
        ax.set_title(models.ARMS[arm]["label"] + "  (AURC: " + ", ".join(
            f"{k_.replace('one_minus_conf', '1-conf')} {U[arm][k_]['aurc']:.3f}" for k_ in SCORES) + ")",
            fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("accuracy of the parcels kept")
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Accuracy-rejection curves (test partition)", x=0.06, ha="left", fontsize=11.5, color=INK)
    _save(fig, "05_accuracy_rejection.png")


def fig_by_class(R: dict) -> None:
    arms = list(R)
    names = R[arms[0]]["names"]
    y = R[arms[0]]["y"]
    present = [k for k in range(len(names)) if (y == k).sum() >= 10]
    err = {a: np.array([1 - (R[a]["probs"]["mc"].argmax(1)[R[a]["y"] == k] == k).mean() for k in present])
           for a in arms}
    order = np.argsort(err[arms[0]])
    cols = [("error rate", lambda a, k: 1 - (R[a]["probs"]["mc"].argmax(1)[R[a]["y"] == k] == k).mean()),
            ("mean aleatoric (nats)", lambda a, k: R[a]["unc"]["aleatoric"][R[a]["y"] == k].mean()),
            ("mean epistemic (nats)", lambda a, k: R[a]["unc"]["epistemic"][R[a]["y"] == k].mean())]
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.32 * len(present) + 1.6), sharey=True)
    ypos = np.arange(len(present))
    for ax, (lab, fn) in zip(axes, cols):
        for s, a in enumerate(arms):
            v = np.array([fn(a, present[o]) for o in order])
            ax.scatter(v, ypos + (s - 0.5) * 0.25, s=36, color=ARM_COLOUR[a], label=models.ARMS[a]["label"],
                       edgecolor=SURFACE, linewidth=1)
        ax.set_xlabel(lab)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([f"{names[present[o]]} (n = {(y == present[o]).sum():,})" for o in order], fontsize=8)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Per class: error rate and MC dropout uncertainty (test parcels, classes with at least 10)",
                 x=0.02, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout()
    _save(fig, "06_by_class.png")


SIZE_EDGES_HA = [0, 0.5, 1, 2, 5, 10, np.inf]


def fig_by_size(R: dict) -> None:
    labels = [f"{a:g}-{b:g}" if np.isfinite(b) else f"> {a:g}" for a, b in zip(SIZE_EDGES_HA[:-1],
                                                                              SIZE_EDGES_HA[1:])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(len(labels))
    for a, d in R.items():
        ha = d["npix"] * HA_PER_PIXEL
        b = np.digitize(ha, SIZE_EDGES_HA[1:-1])
        hit = d["probs"]["mc"].argmax(1) == d["y"]
        vals = [[1 - hit[b == i].mean() for i in x], [d["unc"]["aleatoric"][b == i].mean() for i in x],
                [d["unc"]["epistemic"][b == i].mean() for i in x]]
        for ax, v in zip(axes, vals):
            ax.plot(x, v, marker="o", color=ARM_COLOUR[a], label=models.ARMS[a]["label"])
    for ax, lab in zip(axes, ("error rate", "mean aleatoric (nats)", "mean epistemic (nats)")):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("parcel area inside the test chips (ha)")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=8)
    d0 = next(iter(R.values()))
    counts = np.bincount(np.digitize(d0["npix"] * HA_PER_PIXEL, SIZE_EDGES_HA[1:-1]), minlength=len(labels))
    fig.suptitle("By parcel size (test parcels per size class: " + ", ".join(f"{c:,}" for c in counts) + ")",
                 x=0.02, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout()
    _save(fig, "07_by_size.png")


def subgroups(d: dict, m: str) -> dict:
    """Mean confidence and accuracy of version ``m`` per predicted class and per size class."""
    p = d["probs"][m]
    pred, conf = p.argmax(1), p.max(1)
    hit = pred == d["y"]
    cls = [(k, int((pred == k).sum()), float(conf[pred == k].mean()), float(hit[pred == k].mean()))
           for k in range(len(d["names"])) if (pred == k).sum() >= 20]
    b = np.digitize(d["npix"] * HA_PER_PIXEL, SIZE_EDGES_HA[1:-1])
    size = [(i, int((b == i).sum()), float(conf[b == i].mean()), float(hit[b == i].mean()))
            for i in range(len(SIZE_EDGES_HA) - 1)]
    return {"class": cls, "size": size}


def fig_subgroups(R: dict) -> None:
    """The overall diagram pools opposite errors: per predicted class (precision against confidence) and per size
    class (confidence minus accuracy), uncalibrated and temperature-scaled."""
    labels = [f"{a:g}-{b:g}" if np.isfinite(b) else f"> {a:g}" for a, b in zip(SIZE_EDGES_HA[:-1],
                                                                              SIZE_EDGES_HA[1:])]
    fig, axes = plt.subplots(len(R), 2, figsize=(12.5, 5.2 * len(R)), gridspec_kw={"width_ratios": [1.25, 1]})
    axes = np.atleast_2d(axes)
    for i, (arm, d) in enumerate(R.items()):
        ax = axes[i, 0]
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=MUTED)
        g = subgroups(d, "ts")
        n = np.array([c[1] for c in g["class"]])
        ax.scatter([c[2] for c in g["class"]], [c[3] for c in g["class"]], s=12 + 900 * n / n.max(),
                   color=METHODS["ts"][1], alpha=0.75, edgecolor=SURFACE, linewidth=1)
        for k, nk, c, a in g["class"]:
            if abs(c - a) > 0.1 or nk > 5000:
                ax.annotate(f"{d['names'][k]} ({nk:,})", (c, a), xytext=(5, -3), textcoords="offset points",
                            fontsize=7.5, color=INK_2)
        ax.set_xlim(0.3, 1)
        ax.set_ylim(0.3, 1)
        ax.set_xlabel("mean confidence of the parcels predicted as the class (temperature-scaled)")
        ax.set_ylabel("share of them that are the class (precision)")
        ax.set_title(f"{models.ARMS[arm]['label']}: per predicted class (dot area: parcels; classes with 20 or more)",
                     fontsize=9.5)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax = axes[i, 1]
        x = np.arange(len(labels))
        for j, m in enumerate(("uncal", "ts")):
            g = subgroups(d, m)
            ax.bar(x + (j - 0.5) * 0.38, [c[2] - c[3] for c in g["size"]], width=0.36, color=METHODS[m][1],
                   label=METHODS[m][0])
        ax.axhline(0, color=BASELINE, lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("parcel area inside the test chips (ha)")
        ax.set_ylabel("confidence - accuracy (> 0: overconfident)")
        ax.set_title(f"{models.ARMS[arm]['label']}: per size class", fontsize=9.5)
        ax.legend(fontsize=8)
    fig.suptitle("Where the parcels are over- and underconfident (test partition)", x=0.02, ha="left",
                 fontsize=11.5, color=INK)
    fig.tight_layout()
    _save(fig, "10_subgroups.png")


def fig_variants(R: dict) -> None:
    """Epistemic uncertainty of the shared (one network per pass) and per-pixel (PyTorch default) MC variants."""
    fig, axes = plt.subplots(1, len(R), figsize=(5.6 * len(R), 4.2), sharey=True)
    for ax, (arm, d) in zip(np.atleast_1d(axes), R.items()):
        for v, lab, c in ((d["unc"]["epistemic"], "shared mask per pass", SLOTS[6]),
                          (d["epistemic_pixel_variant"], "independent mask per pixel", SLOTS[4])):
            s = np.sort(np.maximum(v, 1e-8))
            ax.plot(s, np.arange(1, len(s) + 1) / len(s), color=c, label=f"{lab} (median {np.median(v):.2g})")
        ax.set_xscale("log")
        ax.set_xlabel("epistemic uncertainty per parcel (nats)")
        ax.set_title(models.ARMS[arm]["label"])
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="x", color=GRID, lw=0.8)
    np.atleast_1d(axes)[0].set_ylabel("share of test parcels at or below")
    fig.suptitle("Two ways of sampling dropout masks (cumulative distribution)", x=0.06, ha="left",
                 fontsize=11.5, color=INK)
    _save(fig, "08_mc_variants.png")


def fig_maps(R: dict, chips: str, arm: str, n_chips: int = 3) -> None:
    """Test chips with the most misclassified parcels among the 40 with the most parcels: correct or not,
    temperature-scaled confidence, and MC dropout's aleatoric and epistemic uncertainty, each parcel one value."""
    from matplotlib.colors import ListedColormap, LogNorm

    from gfm4agri.benchmark.parcel_metrics import read_parcels

    d = R[arm]
    root = (models.REPO / "data/eurocrops_chips" / chips).resolve()
    with open(root / "splits" / models.SPLIT / "chips.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["partition"] == "test"]
    rows.sort(key=lambda r: -int(r["labelled_parcels"]))
    ids = d["test"]["ids"]
    hit = d["probs"]["mc"].argmax(1) == d["y"]
    cand = []
    for r in rows[:40]:
        par = read_parcels(root / "chips", r["chip_id"])
        u = np.unique(par[par > 0])
        idx = np.searchsorted(ids, u)
        ok = (idx < len(ids)) & (ids[np.minimum(idx, len(ids) - 1)] == u)
        cand.append(((~hit[idx[ok]]).sum(), r["chip_id"], par))
    cand.sort(key=lambda c: -c[0])
    sel = cand[:n_chips]
    layers = [("correct (blue) or misclassified (orange)", None),
              ("confidence, temperature-scaled (dark: low)", d["probs"]["ts"].max(1)),
              ("aleatoric, MC dropout (nats)", d["unc"]["aleatoric"]),
              ("epistemic, MC dropout (nats)", d["unc"]["epistemic"])]
    fig, axes = plt.subplots(len(sel), len(layers), figsize=(14, 3.6 * len(sel)))
    axes = np.atleast_2d(axes)
    epi = d["unc"]["epistemic"]
    epi_norm = LogNorm(vmin=max(np.percentile(epi[epi > 0], 2), 1e-6), vmax=np.percentile(epi, 99.5))
    for i, (nwrong, cid, par) in enumerate(sel):
        idx = np.searchsorted(ids, par)
        valid = (par > 0) & (idx < len(ids)) & (ids[np.minimum(idx, len(ids) - 1)] == par)
        for j, (lab, v) in enumerate(layers):
            ax = axes[i, j]
            img = np.full(par.shape, np.nan)
            if v is None:
                img[valid] = (~hit[idx[valid]]).astype(float)
                ax.imshow(img, cmap=ListedColormap([CORRECT, WRONG]), vmin=0, vmax=1, interpolation="nearest")
            else:
                img[valid] = v[idx[valid]]
                kw = ({"norm": epi_norm} if j == 3 else
                      {"vmin": 0, "vmax": 1 if j == 1 else float(np.percentile(d["unc"]["aleatoric"], 99.5))})
                im = ax.imshow(img, cmap="Blues" if j != 1 else "Blues_r", interpolation="nearest", **kw)
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(lab if i == 0 else "", fontsize=9.5)
        axes[i, 0].set_ylabel(f"{cid}\n{nwrong} misclassified", fontsize=8.5)
    fig.suptitle(f"{models.ARMS[arm]['label']}: per-parcel values on three test chips (white: no labelled parcel)",
                 x=0.02, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout()
    _save(fig, f"09_maps_{arm}.png")


# ------------------------------------------------------------------------------------------------------ tables

def parcel_table(d: dict, chips: str) -> Path:
    names = d["names"]
    p_ts, p_mc = d["probs"]["ts"], d["probs"]["mc"]
    top = np.argsort(-p_mc, 1)
    f = models.results_dir(Path(chips)) / d["arm"] / "test_parcel_table.csv"
    with open(f, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["parcel_id", "block", "n_pixels", "area_ha", "reference", "hard_vote", "soft_vote", "correct",
                    "confidence_uncalibrated", "confidence_temperature", "mc_class", "mc_confidence",
                    "mc_second_class", "mc_second_prob", "total_entropy", "aleatoric", "epistemic_mi"])
        hard, soft = d["test"]["vote"].argmax(1), d["probs"]["uncal"].argmax(1)
        for i in range(len(d["y"])):
            w.writerow([int(d["test"]["ids"][i]), d["block"][i], int(d["npix"][i]),
                        round(float(d["npix"][i]) * HA_PER_PIXEL, 2), names[d["y"][i]], names[hard[i]],
                        names[soft[i]], int(top[i, 0] == d["y"][i]), round(float(d["probs"]["uncal"][i].max()), 4),
                        round(float(p_ts[i].max()), 4), names[top[i, 0]], round(float(p_mc[i, top[i, 0]]), 4),
                        names[top[i, 1]], round(float(p_mc[i, top[i, 1]]), 4),
                        round(float(d["unc"]["total"][i]), 5), round(float(d["unc"]["aleatoric"][i]), 5),
                        round(float(d["unc"]["epistemic"][i]), 6)])
    return f


def convergence(d: dict, ns=(5, 10, 20, 30)) -> list[dict]:
    from scipy.stats import spearmanr

    runs = d["test"]["mc_runs"]
    full = d["unc"]["epistemic"]
    out = []
    for n in ns:
        sub = runs[:, :n]
        mi = np.maximum(entropy(sub.mean(1)) - entropy(sub).mean(1), 0)
        out.append({"passes": n, "spearman": float(spearmanr(mi, full)[0]),
                    "rel_mean_abs_diff": float(np.abs(mi - full).mean() / full.mean())})
    return out


def write_tables(R: dict, M: dict, U: dict, C: dict, chips: str) -> None:
    L = [f"# Tables: parcel calibration and MC-dropout uncertainty ({chips})", ""]
    L += ["## Parcels and the soft vote", "",
          "| Model | test parcels | val parcels | soft = hard vote | parcel Macro-F1, hard vote (D28) | soft vote | "
          "MC mean | accuracy, soft vote |", "|---|---|---|---|---|---|---|---|"]
    for a, d in R.items():
        k = len(d["names"])
        hard, soft, mc = d["test"]["vote"].argmax(1), d["probs"]["uncal"].argmax(1), d["probs"]["mc"].argmax(1)
        L.append(f"| {models.ARMS[a]['label']} | {len(d['y']):,} | {len(d['val']['ref']):,} | "
                 f"{(hard == soft).mean() * 100:.2f} % | {macro_f1(hard, d['y'], k):.4f} | "
                 f"{macro_f1(soft, d['y'], k):.4f} | {macro_f1(mc, d['y'], k):.4f} | {(soft == d['y']).mean():.4f} |")
    L += ["", "## Calibration per parcel (test; 95 % block-bootstrap intervals)", "",
          "| Model | version | T | ECE | ECE, area-weighted | class-wise ECE | Brier | NLL | confidence - accuracy |",
          "|---|---|---|---|---|---|---|---|---|"]

    def ci(v):
        return f"{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]"

    for a, d in R.items():
        for m in METHODS:
            r = M[a][m]
            t = f"{d['T'][m]:.3f}" if m in d["T"] else ""
            L.append(f"| {models.ARMS[a]['label']} | {METHODS[m][0]} | {t} | {ci(r['ece'])} | {ci(r['ece_area'])} | "
                     f"{ci(r['cw_ece'])} | {ci(r['brier'])} | {ci(r['nll'])} | {ci(r['overconf'])} |")
    L += ["", "Class-wise ECE averages the one-against-rest calibration of all 20 class probabilities, most of them "
          "near zero for any parcel, so it stays small; the per-class picture is in the predicted-class table below.",
          "", "Per labelled pixel, uncalibrated: " + ", ".join(
        f"{models.ARMS[a]['label']} ECE {float(np.abs(d['test']['pixel_bins'][2] - d['test']['pixel_bins'][1]).sum() / d['test']['pixel_bins'][0].sum()):.4f}"
        for a, d in R.items()) + ".", ""]
    L += ["## Calibration per predicted class and per size class (temperature-scaled)", "",
          "| Model | group | parcels | mean confidence | accuracy (precision) | confidence - accuracy |",
          "|---|---|---|---|---|---|"]
    labels = [f"{a:g}-{b:g} ha" if np.isfinite(b) else f"> {a:g} ha" for a, b in zip(SIZE_EDGES_HA[:-1],
                                                                                    SIZE_EDGES_HA[1:])]
    for a, d in R.items():
        g = subgroups(d, "ts")
        for k, nk, c, acc in sorted(g["class"], key=lambda t: -t[1]):
            L.append(f"| {models.ARMS[a]['label']} | predicted {d['names'][k]} | {nk:,} | {c:.3f} | {acc:.3f} | "
                     f"{c - acc:+.3f} |")
        for i, nk, c, acc in g["size"]:
            L.append(f"| {models.ARMS[a]['label']} | {labels[i]} | {nk:,} | {c:.3f} | {acc:.3f} | {c - acc:+.3f} |")
    L += ["", "## Uncertainty: finding the misclassified parcels (test)", "",
          "| Model | score | AUROC, error detection | AURC (lower is better) | mean, correct | mean, misclassified |",
          "|---|---|---|---|---|---|"]
    for a in R:
        for key, (lab, _) in SCORES.items():
            u = U[a][key]
            L.append(f"| {models.ARMS[a]['label']} | {lab} | {u['auroc']:.4f} | {u['aurc']:.4f} | "
                     f"{u['mean_correct']:.4g} | {u['mean_wrong']:.4g} |")
        L.append(f"| {models.ARMS[a]['label']} | oracle | 1 | {U[a]['oracle_aurc']:.4f} | | |")
    L += ["", "## MC passes needed (epistemic uncertainty against 50 passes)", "",
          "| Model | passes | Spearman | mean abs. difference / mean |", "|---|---|---|---|"]
    for a in R:
        for c in C[a]:
            L.append(f"| {models.ARMS[a]['label']} | {c['passes']} | {c['spearman']:.4f} | "
                     f"{c['rel_mean_abs_diff']:.4f} |")
    L += ["", "## The two MC variants (epistemic uncertainty per parcel)", "",
          "| Model | variant | median | mean | AUROC, error detection |", "|---|---|---|---|---|"]
    for a, d in R.items():
        wrong = d["probs"]["mc"].argmax(1) != d["y"]
        for v, lab in ((d["unc"]["epistemic"], "shared mask per pass"),
                       (d["epistemic_pixel_variant"], "independent mask per pixel")):
            L.append(f"| {models.ARMS[a]['label']} | {lab} | {np.median(v):.3g} | {v.mean():.3g} | "
                     f"{auroc(v, wrong):.4f} |")
    (FIG / "tables.md").write_text("\n".join(L) + "\n")


def provenance(chips: str, arms: list[str]) -> dict:
    """What the numbers rest on: commit, cells, checkpoint hashes, chip manifest, split, MC settings."""
    import hashlib
    import subprocess

    def git(*a):
        return subprocess.run(["git", "-C", str(models.REPO), *a], capture_output=True, text=True).stdout.strip()

    def sha(f: Path) -> str:
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                h.update(block)
        return h.hexdigest()

    root = (models.REPO / "data/eurocrops_chips" / chips).resolve()
    cells = {}
    for a in arms:
        res = json.loads((models.cell_dir(a) / "results.json").read_text())
        cells[a] = {"cell": str(models.cell_dir(a).relative_to(models.REPO)),
                    "best_pt_sha256": sha(models.cell_dir(a) / "best.pt"),
                    "cell_chip_manifest_sha256": res.get("chip_manifest_sha256"),
                    "chain_check": json.loads((models.results_dir(Path(chips)) / a / "chain.json").read_text())}
    return {"experiment": models.NAME, "git_commit": git("rev-parse", "HEAD"),
            "git_dirty_in_folder": bool(git("status", "--porcelain", str(models.HERE))),
            "chips": chips, "chip_manifest_sha256": sha(root / "manifest.json"), "split": models.SPLIT,
            "mc_dropout": CFG["mc_dropout"], "calibration": CFG["calibration"],
            "tessera_stats": str(models.TESSERA_STATS.relative_to(models.REPO)), "cells": cells}


# ------------------------------------------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chips", default="EE_2021_rev")
    ap.add_argument("--arms", nargs="+", default=list(models.ARMS))
    args = ap.parse_args()
    R = {a: prepare(args.chips, a) for a in args.arms}
    M, U, C, summary = {}, {}, {}, {}
    keys = ["ece", "ece_area", "cw_ece", "brier", "nll", "overconf"]
    for a, d in R.items():
        M[a] = {m: with_intervals(lambda w, p=p: calib_metrics(p, d["y"], d["npix"], w), d["block"], keys)
                for m, p in d["probs"].items()}
        U[a] = {}
        for key, s in d["unc"].items():
            pr = d["probs"]["ts"] if key == "one_minus_conf" else d["probs"]["mc"]
            hit = pr.argmax(1) == d["y"]
            U[a][key] = {"auroc": auroc(s, ~hit), "aurc": aurc(s, hit.astype(float)),
                         "mean_correct": float(s[hit].mean()), "mean_wrong": float(s[~hit].mean())}
        hit = (d["probs"]["mc"].argmax(1) == d["y"]).astype(float)
        U[a]["oracle_aurc"] = aurc(-hit, hit)
        C[a] = convergence(d)
        f = parcel_table(d, args.chips)
        summary[a] = {"T": d["T"], "calibration": {m: {k: list(map(float, v)) if isinstance(v, tuple) else v
                                                       for k, v in M[a][m].items()} for m in M[a]},
                      "uncertainty": U[a], "convergence": C[a], "parcel_table": models.repo_relative(f)
                      if hasattr(models, "repo_relative") else str(f)}
        print(f"{a}: T = {d['T']['ts']:.3f} (MC {d['T']['mc_ts']:.3f}); ECE uncal {M[a]['uncal']['ece'][0]:.4f} -> "
              f"TS {M[a]['ts']['ece'][0]:.4f}, MC {M[a]['mc']['ece'][0]:.4f}; AUROC epistemic "
              f"{U[a]['epistemic']['auroc']:.3f}, aleatoric {U[a]['aleatoric']['auroc']:.3f}, 1-conf "
              f"{U[a]['one_minus_conf']['auroc']:.3f}")
    FIG.mkdir(parents=True, exist_ok=True)
    summary["provenance"] = provenance(args.chips, args.arms)
    (models.results_dir(Path(args.chips)) / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    fig_reliability(R, M)
    fig_reliability_overlay(R, M)
    fig_pixel_vs_parcel(R, args.chips)
    fig_uncertainty_split(R)
    fig_rejection(R, U)
    fig_by_class(R)
    fig_by_size(R)
    fig_variants(R)
    fig_subgroups(R)
    for a in R:
        fig_maps(R, args.chips, a)
    write_tables(R, M, U, C, args.chips)
    print(f"figures and tables in {FIG}")


if __name__ == "__main__":
    main()
