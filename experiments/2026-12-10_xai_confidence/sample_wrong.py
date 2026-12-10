"""The misclassified fields to explain: per model, test fields whose predicted species is not their species.

    poetry run python experiments/2026-12-10_xai_confidence/sample_wrong.py

Every test field with 20 interior pixels or more is listed with the species each model's stored predictions give it
(``predictions_test.npz``, majority of the parcel's labelled pixels), exactly as
``experiments/2026-11-26_xai_tessera_blocks/sample.py`` lists them (its ``chip_rows`` is imported). The listing is
cached in ``results/<name>/EE_2021_rev/test_fields.parquet``. Per model, only fields whose predicted species differs
from their species are kept, for the 11 species with an AUC map; chips are then taken by the same greedy rule as the
correct sample (rare species first, at most ``per_chip`` per species and chip, drawn at random with seed 0) until
every species has ``quota`` fields or no chip adds any.

Writes ``sample/wrong_{T,U}.parquet`` and ``sample/chips_{T,U}.json`` (T = TESSERA, U = the PRUE baseline).
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC_T = REPO / "experiments/2026-11-26_xai_tessera_blocks"
sys.path[:0] = [str(SRC_T), str(REPO / "src")]
import chain  # noqa: E402
import sample as S0  # noqa: E402

NAME = yaml.safe_load((HERE / "experiment.yaml").read_text())["name"]
OUT = REPO / "results" / NAME / "EE_2021_rev"
CELLS = {"T": REPO / "results/2026-11-09_borders_all_arms/EE_2021_rev/tessera_v2_medium/P100_draw0_seed0",
         "U": REPO / "results/2026-11-09_borders_all_arms/EE_2021_rev/unet_b7_s2s1/P100_draw0_seed0"}


def listing() -> pd.DataFrame:
    """Every test field with its class and each model's predicted class (cached)."""
    f = OUT / "test_fields.parquet"
    if f.exists():
        return pd.read_parquet(f)
    from gfm4agri.benchmark.segmentation_data import split_list
    from gfm4agri.pipeline.config import resolve_split

    names = json.loads((chain.CELL / "results.json").read_text())["class_names"]
    species, sidx = chain.species_of_classes(names)
    out = []
    for tag, cell in CELLS.items():
        assert json.loads((cell / "results.json").read_text())["class_names"] == names
        st = np.load(cell / "predictions_test.npz")
        pos = {c: i for i, c in enumerate(st["ids"])}
        test = [c for c in split_list(S0.CHIPS, "test", resolve_split(S0.CHIPS, None)).read_text().split() if c in pos]
        with ThreadPoolExecutor(16) as pool:
            parts = list(pool.map(lambda c: S0.chip_rows(c, st["pred"][pos[c]]), test))
        df = pd.DataFrame([r for p in parts for r in p])
        df["model"] = tag
        df["species"] = [species[sidx[c]] for c in df.cls]
        df["pred_species"] = [species[sidx[c]] for c in df.pred_cls]
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f, index=False)
    return df


def greedy(ok: pd.DataFrame, quota: int, per_chip: int) -> tuple[pd.DataFrame, list[str], dict]:
    """The chip selection of the correct sample (``sample.py``), on the fields of ``ok``."""
    rng = np.random.default_rng(0)
    ok = ok.copy()
    ok["draw"] = rng.random(len(ok))
    avail = ok.species.value_counts()
    need = {s: min(quota, int(avail[s])) for s in avail.index}
    weight = {s: 1.0 / avail[s] for s in avail.index}
    by_chip = {c: g for c, g in ok.groupby("chip")}
    taken, chosen = [], []
    while sum(need.values()) > 0:
        def gain(g):
            vc = g.species.value_counts()
            return sum(min(need[s], per_chip, int(k)) * weight[s] for s, k in vc.items())
        cand = {c: gain(g) for c, g in by_chip.items() if c not in taken}
        if not cand:
            break
        best = max(cand, key=cand.get)
        if cand[best] <= 0:
            break
        for s, gs in by_chip[best].groupby("species"):
            k = min(need[s], per_chip, len(gs))
            if k > 0:
                chosen.append(gs.nsmallest(k, "draw"))
                need[s] -= k
        taken.append(best)
    return pd.concat(chosen, ignore_index=True).drop(columns="draw"), taken, need


def main() -> None:
    cfg = yaml.safe_load((HERE / "experiment.yaml").read_text())["sample"]
    df = listing()
    maps = set(pd.read_csv(SRC_T / "reference" / "ee_block_auc.csv").species)
    (HERE / "sample").mkdir(exist_ok=True)
    for tag in ("T", "U"):
        d = df[(df.model == tag) & (df.interior >= int(cfg["min_interior"]))]
        wrong = d[(d.species != d.pred_species) & d.species.isin(maps)]
        sel, chips, need = greedy(wrong, int(cfg["quota"]), int(cfg["per_chip"]))
        sel.to_parquet(HERE / "sample" / f"wrong_{tag}.parquet", index=False)
        (HERE / "sample" / f"chips_{tag}.json").write_text(json.dumps(chips, indent=0))
        print(f"== {tag}: {len(chips)} chips, {len(sel)} fields; short of the quota: "
              f"{ {s: int(k) for s, k in need.items() if k > 0} }")
        print(sel.groupby(["species", "pred_species"]).size().rename("n").reset_index()
              .pivot(index="species", columns="pred_species", values="n").fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
