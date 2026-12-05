"""What each supported species is read as: the parcel confusions of chosen fits, from the stored predictions.

For every species with support (plan decision 11, as ``supported.py`` counts it), the share of its test parcels
the vote gives to each class, the three largest shown, and the number of test parcels predicted per class against
the number there are. It writes ``confusions.md`` into ``--out``.

    poetry run python experiments/2026-12-03_transfer_pt_fr/confusions.py --chips PT_2021_transfer_country \\
        --arms tessera_v2_medium terramind_v1_large_s2s1 --pct 100 --out experiments/2026-12-03_transfer_pt_fr/figures/PT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(REPO / "src"), str(HERE)]

import numpy as np  # noqa: E402

import supported as S  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chips", required=True, help="the chip set's name, e.g. PT_2021_transfer_country")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--pct", nargs="+", default=["100"], help="budgets K, e.g. 100 5")
    ap.add_argument("--results", type=Path, help="the fits' folder; default results/<this experiment>/<chips>")
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    args = ap.parse_args()

    from gfm4agri.pipeline.config import load_experiment

    chips = REPO / "data" / "eurocrops_chips" / args.chips
    results = args.results or REPO / "results" / load_experiment(HERE / "experiment.yaml")["name"] / args.chips
    results = results if results.is_absolute() else REPO / results
    t = S.support_table(chips, results)
    names = [s.replace("_", " ") for s in t["species"]]
    text = [f"# Parcel confusions, {args.chips}", "",
            "Per supported species: its test parcels, and the share the vote gives to each of the three most "
            "frequent classes (rows of the parcel confusion matrix).", ""]
    for pct in args.pct:
        for arm in args.arms:
            _, par = S.confusions(results / arm / f"P{pct}_draw0_seed0" / "predictions_test.npz", chips, len(t))
            text += [f"**{arm}, K = {pct} %**", "", "| Species | Test parcels | Read as |", "|---|--:|---|"]
            for k in np.where(t["supported"])[0]:
                row = par[k] / max(par[k].sum(), 1)
                top = np.argsort(row)[::-1][:3]
                text.append(f"| {names[k]} | {par[k].sum():,} | "
                            + ", ".join(f"{names[j]} {row[j]:.2f}" for j in top) + " |")
            order = np.argsort(par.sum(0))[::-1]
            text += ["", "Parcels predicted / present per class: "
                     + ", ".join(f"{names[j]} {par[:, j].sum():,} / {par[j].sum():,}" for j in order
                                 if par[:, j].sum() or par[j].sum()) + ".", ""]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "confusions.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
