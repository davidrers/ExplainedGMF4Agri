"""Test scores by parcel size, from the stored predictions: is a country hard because its parcels are small?

Portugal's test parcels are small (median 21 labelled pixels, 0.2 ha; Germany 175, France 132). This script splits
every finished fit's test parcels into three size classes by their labelled pixels in the test chips, under 20
(under 0.2 ha), 20 to 99 and 100 or more (1 ha or more), and scores each class on the supported species (plan
decision 11, as ``supported.py`` counts them):

* pixel Macro-F1 over the pixels of the parcels of that size, which says whether the pixels of small parcels are
  themselves misread (mixed pixels, the token grid's resolution) or only lose the vote;
* parcel Macro-F1 and parcel accuracy over the parcels of that size, by the core's vote.

A species that is absent from a size class and never predicted there drops out of that class's average; one
predicted there but absent scores 0, as in the runner. Sizes are labelled pixels in the test chips, so a parcel
clipped at a test block's edge counts small. It writes ``parcel_size.csv`` and ``parcel_size.md`` into ``--out``.

Countries support different species, so their scores compare only on a shared list: ``--with CHIPS RESULTS``
(repeatable) keeps the species supported here and in each named chip set, and writes ``parcel_size_common.*``.

    poetry run python experiments/2026-12-03_transfer_pt_fr/parcel_size.py --chips PT_2021_transfer_country \
        --out experiments/2026-12-03_transfer_pt_fr/figures/PT
    poetry run python experiments/2026-12-03_transfer_pt_fr/parcel_size.py --chips DE_2021_transfer_country \
        --results results/transfer_de/DE_2021_transfer_country --out <folder>     # another experiment's fits
    poetry run python experiments/2026-12-03_transfer_pt_fr/parcel_size.py --chips PT_2021_transfer_country \
        --with DE_2021_transfer_country results/transfer_de/DE_2021_transfer_country --out <folder>   # shared species
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(REPO / "src"), str(HERE)]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import report as R  # noqa: E402
import supported as S  # noqa: E402

EDGES = (20, 100)
BINS = ("under 20 px", "20 to 99 px", "100 px or more")


def macro(cm: np.ndarray, sup: np.ndarray) -> float:
    f1 = S.f1_of(cm)[sup]
    return float(np.nanmean(f1)) if np.isfinite(f1).any() else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chips", required=True, help="the chip set's name, e.g. PT_2021_transfer_country")
    ap.add_argument("--results", type=Path, help="the fits' folder; default results/<this experiment>/<chips>")
    ap.add_argument("--with", dest="others", nargs=2, action="append", default=[], metavar=("CHIPS", "RESULTS"),
                    help="score only the species also supported in this chip set, with its fits' folder")
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    args = ap.parse_args()

    from gfm4agri.benchmark.parcel_metrics import chip_votes, pool_votes, read_parcels
    from gfm4agri.pipeline.config import load_experiment

    chips = REPO / "data" / "eurocrops_chips" / args.chips
    results = args.results or REPO / "results" / load_experiment(HERE / "experiment.yaml")["name"] / args.chips
    results = results if results.is_absolute() else REPO / results
    t = S.support_table(chips, results)
    sup, n = t["supported"].to_numpy(), len(t)
    for other, other_results in args.others:
        o = S.support_table(REPO / "data" / "eurocrops_chips" / other, REPO / other_results)
        sup &= t["species"].isin(set(o.loc[o["supported"], "species"])).to_numpy()
    stem = "parcel_size_common" if args.others else "parcel_size"
    cache: dict[str, np.ndarray] = {}

    rows = []
    for f in sorted(results.glob("*/P*_draw*_seed*/predictions_test.npz")):
        r = json.loads((f.parent / "results.json").read_text())
        arm, pct = f.parent.parent.name, float(r["label_budget"]["pct"])
        d = np.load(f)
        ids, preds, masks = [str(c) for c in d["ids"]], d["pred"], d["mask"]
        for c in ids:
            if c not in cache:
                cache[c] = read_parcels(chips / "chips", c)
        uniq, votes, ref = pool_votes((chip_votes(p, m, cache[c], n) for c, p, m in zip(ids, preds, masks)), n)
        size_bin = np.digitize(votes.sum(1), EDGES)
        pix = np.zeros((len(BINS), n, n), dtype=np.int64)
        for c, p, m in zip(ids, preds, masks):
            par = cache[c]
            sel = (m >= 0) & (par > 0)
            b = size_bin[np.searchsorted(uniq, par[sel])]
            np.add.at(pix, (b, m[sel].astype(np.int64), p[sel].astype(np.int64)), 1)
        for b, label in enumerate(BINS):
            keep = size_bin == b
            par_cm = np.bincount(ref[keep] * n + votes[keep].argmax(1), minlength=n * n).reshape(n, n)
            rows.append({"arm": arm, "pct": pct, "size": label, "parcels": int(keep.sum()),
                         "pixels": int(pix[b].sum()), "pixel_supported": macro(pix[b], sup),
                         "parcel_supported": macro(par_cm, sup),
                         "parcel_accuracy": float(np.trace(par_cm) / max(par_cm.sum(), 1))})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no finished fits in {results}")
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / f"{stem}.csv", index=False)

    styles = R.arm_styles(sorted(df["arm"].unique()))
    first = df[(df["arm"] == df["arm"].iloc[0]) & (df["pct"] == df["pct"].iloc[0])].set_index("size")
    total = first["parcels"].sum()
    shared = (f"Scored on the {int(sup.sum())} species supported here and in "
              + ", ".join(o for o, _ in args.others) + ": " + ", ".join(t.loc[sup, "species"]).replace("_", " ")
              + ".") if args.others else f"Scored on the {int(sup.sum())} supported species."
    text = [f"# Scores by parcel size, {args.chips}", "", shared, "",
            "Test parcels by labelled pixels in the test chips: "
            + ", ".join(f"{s} {first.loc[s, 'parcels']:,} ({first.loc[s, 'parcels'] / total:.0%} of parcels, "
                        f"{first.loc[s, 'pixels'] / first['pixels'].sum():.0%} of pixels)" for s in BINS) + ".", ""]
    for col, title in (("pixel_supported", "Macro-F1 on the scored species, per pixel"),
                       ("parcel_supported", "Macro-F1 on the scored species, per parcel"),
                       ("parcel_accuracy", "Parcel accuracy")):
        for pct in sorted(df["pct"].unique(), reverse=True):
            g = df[df["pct"] == pct].pivot_table(index="arm", columns="size", values=col)
            text += [f"**{title}, K = {pct:g} %**", "", "| Arm | " + " | ".join(BINS) + " |",
                     "|---|" + "--:|" * len(BINS)]
            for arm, (label, _, _) in styles.items():
                text.append(f"| {label} | " + " | ".join(f"{g.loc[arm, s]:.3f}" for s in BINS) + " |")
            text.append("")
    (args.out / f"{stem}.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
