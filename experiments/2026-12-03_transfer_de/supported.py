"""Test scores on the species with support, the transfer plan's rule (decision 11), from the stored predictions.

The runner's Macro-F1 averages over every species that occurs in the test chips or is predicted there, so a species
with a handful of parcels weighs as much as wheat. The plan scores a pair on the species with support on both
sides: at least 30 parcels in the training sample and at least 30 parcels spread over at least 5 test blocks
(``docs/research/transferability/transfer_plan.md``). This script rescores every finished fit of the experiment
that way, per pixel and per parcel, without a refit:

* ``supported``: the species with support. The training count is the trainable parcels at K = 100 % (the buffer
  withheld), as ``results.json`` records them, so the species set is the same at every K;
* ``test domain``: every species with a test parcel, F1 = 0 where the model never gets one right;
* both again at the group level (9 groups of ``crop_classes.csv``), a group's support counted the same way.

Every F1 comes from the confusion matrix over all 21 species, so a supported species still pays for the pixels
and parcels of other species predicted as it. The parcel vote is the core's (``benchmark/parcel_metrics``). It
writes into ``figures/``: ``supported.md`` (tables), ``supported.csv`` (one row per fit and score),
``supported_species.csv`` (per-species F1 and training parcels per fit) and ``supported_curves.png``.

    poetry run python experiments/<folder>/supported.py --chips DE_2021_transfer_country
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

import report as R  # noqa: E402  (this folder's report.py: palette, arm order, the K-curve figure)

PLAN = REPO / "docs" / "research" / "transferability"
MIN_PARCELS, MIN_BLOCKS, MIN_SHOWN_5 = 30, 5, 10


def support_table(chips: Path, results: Path) -> pd.DataFrame:
    """Per species: trainable parcels at K = 100 %, test parcels, test blocks, group, and whether supported."""
    man = json.loads((chips / "manifest.json").read_text())
    names = [c["name"] for c in sorted(man["classes"], key=lambda c: c["index"])]
    split = next((chips / "splits").iterdir())
    roles = pd.read_csv(split / "chips.csv")
    parcels = pd.read_parquet(chips / "chip_parcels.parquet").merge(roles, on="chip_id")
    test = parcels[parcels["split"] == "test"]
    n_test = test.groupby("class_index")["parcel_id"].nunique()
    blocks = test.drop_duplicates(["class_index", "bx", "by"]).groupby("class_index").size()
    full = next(results.glob("*/P100_draw0_seed0/results.json"))
    avail = json.loads(full.read_text())["label_budget"]["support"]
    avail = avail if isinstance(avail, dict) else eval(avail)  # noqa: S307  (stored as its repr)
    groups = pd.read_csv(PLAN / "crop_classes.csv").drop_duplicates("species").set_index("species")["group"]
    rows = []
    for k, name in enumerate(names):
        rows.append({"index": k, "species": name, "group": groups[name.replace("_", " ")],
                     "train": int(avail.get(name, {}).get("available", 0)), "test": int(n_test.get(k, 0)),
                     "test_blocks": int(blocks.get(k, 0))})
    t = pd.DataFrame(rows)
    t["supported"] = (t["train"] >= MIN_PARCELS) & (t["test"] >= MIN_PARCELS) & (t["test_blocks"] >= MIN_BLOCKS)
    return t


def group_support(chips: Path, t: pd.DataFrame) -> pd.Series:
    """Per group: supported by the same rule, its parcels pooled over its species."""
    split = next((chips / "splits").iterdir())
    roles = pd.read_csv(split / "chips.csv")
    parcels = pd.read_parquet(chips / "chip_parcels.parquet").merge(roles, on="chip_id")
    parcels["group"] = t.set_index("index").loc[parcels["class_index"], "group"].to_numpy()
    test = parcels[parcels["split"] == "test"]
    n_test = test.groupby("group")["parcel_id"].nunique()
    blocks = test.drop_duplicates(["group", "bx", "by"]).groupby("group").size()
    train = t.groupby("group")["train"].sum()
    out = {}
    for g in train.index:
        out[g] = bool(train[g] >= MIN_PARCELS and n_test.get(g, 0) >= MIN_PARCELS and blocks.get(g, 0) >= MIN_BLOCKS)
    return pd.Series(out)


def f1_of(cm: np.ndarray) -> np.ndarray:
    """Per-class F1 of a confusion matrix (rows the reference); NaN where the class neither occurs nor is predicted."""
    cm = cm.astype(float)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)


def confusions(pred_file: Path, chips: Path, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel and parcel confusion matrices of one fit's test predictions."""
    from gfm4agri.benchmark.parcel_metrics import chip_votes, pool_votes, read_parcels

    d = np.load(pred_file)
    pix = np.zeros((n, n), dtype=np.int64)
    parts = []
    for c, p, m in zip(d["ids"], d["pred"], d["mask"], strict=True):
        sel = m >= 0
        pix += np.bincount(m[sel].astype(np.int64) * n + p[sel].astype(np.int64), minlength=n * n).reshape(n, n)
        parts.append(chip_votes(p, m, read_parcels(chips / "chips", str(c)), n))
    _, votes, ref = pool_votes(parts, n)
    par = np.bincount(ref * n + votes.argmax(1), minlength=n * n).reshape(n, n)
    return pix, par


def merge(cm: np.ndarray, member: np.ndarray, k: int) -> np.ndarray:
    """The confusion matrix of the groups: ``member[i]`` is species i's group index."""
    a = np.zeros((k, cm.shape[0]), dtype=np.int64)
    a[member, np.arange(cm.shape[0])] = 1
    return a @ cm @ a.T


def fig_curves(df: pd.DataFrame, path: Path) -> None:
    """Macro-F1 on the supported species against K, per pixel and per parcel, in report.py's style."""
    R.METRICS = [("pixel_supported", "Macro-F1, supported species, per pixel"),
                 ("parcel_supported", "Macro-F1, supported species, per parcel")]
    R.fig_kshot(df, R.arm_styles(sorted(df["arm"].unique())), path)


def table(df: pd.DataFrame, col: str, title: str, styles: dict) -> str:
    budgets = sorted(df["pct"].unique(), reverse=True)
    out = [f"**{title}**", "", "| Arm | " + " | ".join(f"K = {b:g} %" for b in budgets) + " |",
           "|---|" + "---|" * len(budgets)]
    for arm, (label, _, _) in styles.items():
        g = df[df["arm"] == arm].groupby("pct")[col].mean()
        out.append(f"| {label} | " + " | ".join(f"{g.get(b, float('nan')):.3f}" for b in budgets) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chips", required=True, help="the chip set's name, e.g. DE_2021_transfer_country")
    ap.add_argument("--out", type=Path, default=HERE / "figures")
    args = ap.parse_args()

    from gfm4agri.pipeline.config import load_experiment

    name = load_experiment(HERE / "experiment.yaml")["name"]
    results, chips = REPO / "results" / name / args.chips, REPO / "data" / "eurocrops_chips" / args.chips
    t = support_table(chips, results)
    gsup = group_support(chips, t)
    group_names = sorted(t["group"].unique())
    member = np.array([group_names.index(g) for g in t["group"]])
    sup = t["supported"].to_numpy()
    in_test = (t["test"] > 0).to_numpy()
    g_sup = np.array([gsup.get(g, False) for g in group_names])

    rows, species_rows = [], []
    for f in sorted(results.glob("*/P*_draw*_seed*/predictions_test.npz")):
        r = json.loads((f.parent / "results.json").read_text())
        arm, pct = f.parent.parent.name, float(r["label_budget"]["pct"])
        drawn = r["label_budget"]["support"]
        drawn = drawn if isinstance(drawn, dict) else eval(drawn)  # noqa: S307
        row = {"arm": arm, "pct": pct, "draw": r["label_budget"].get("draw_seed", 0), "seed": r["seed"]}
        pix, par = confusions(f, chips, len(t))
        f1s = {}
        for level, cm in (("pixel", pix), ("parcel", par)):
            f1 = f1s[level] = np.nan_to_num(f1_of(cm))          # a species never got right scores 0
            row[f"{level}_supported"] = float(f1[sup].mean())
            row[f"{level}_test_domain"] = float(f1[in_test].mean())
            gcm = merge(cm, member, len(group_names))
            gf1 = np.nan_to_num(f1_of(gcm))
            row[f"{level}_groups_supported"] = float(gf1[g_sup].mean())
            row[f"{level}_groups_test_domain"] = float(gf1[gcm.sum(1) > 0].mean())
        for k, s in enumerate(t["species"]):
            species_rows.append({"arm": arm, "pct": pct, "species": s,
                                 "train_parcels": int(drawn.get(s, {}).get("drawn", 0)),
                                 "pixel_f1": float(f1s["pixel"][k]), "parcel_f1": float(f1s["parcel"][k])})
        rows.append(row)
    df = pd.DataFrame(rows)
    sp = pd.DataFrame(species_rows)
    if df.empty:
        raise SystemExit(f"no finished fits in {results}")

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "supported.csv", index=False)
    sp.to_csv(args.out / "supported_species.csv", index=False)
    fig_curves(df, args.out / "supported_curves.png")

    styles = R.arm_styles(sorted(df["arm"].unique()))
    country = json.loads((chips / "manifest.json").read_text())["country"]
    plan = pd.read_csv(PLAN / "crop_classes_support.csv").set_index("model")
    plan_set = {s.strip().replace(" ", "_") for s in plan.loc[f"country {country}", "species"].split(",")}
    ours = set(t.loc[t["supported"], "species"])
    text = [f"# Scores on the species with support, {args.chips}", "",
            f"Supported: at least {MIN_PARCELS} trainable parcels at K = 100 %, at least {MIN_PARCELS} test parcels "
            f"in at least {MIN_BLOCKS} test blocks. {int(sup.sum())} of {len(t)} species and {int(g_sup.sum())} of "
            f"{len(group_names)} groups. The plan's list for 'country {country}' (`crop_classes_support.csv`, "
            f"counted on the sample before the buffer) has {len(plan_set)}; "
            + ("the same species." if ours == plan_set else
               f"only ours: {sorted(ours - plan_set) or 'none'}; only the plan's: {sorted(plan_set - ours) or 'none'}."),
            "",
            "| Species | Group | Trainable parcels (K = 100 %) | Test parcels | Test blocks | Supported |",
            "|---|---|--:|--:|--:|:-:|"]
    for _, s in t.iterrows():
        text.append(f"| {s.species.replace('_', ' ')} | {s.group} | {s.train:,} | {s.test:,} | {s.test_blocks} | "
                    f"{'yes' if s.supported else ''} |")
    for col, title in (("pixel_supported", "Macro-F1 on the supported species, per pixel"),
                       ("parcel_supported", "Macro-F1 on the supported species, per parcel"),
                       ("pixel_test_domain", "Macro-F1 on every species with a test parcel, per pixel"),
                       ("parcel_test_domain", "Macro-F1 on every species with a test parcel, per parcel"),
                       ("pixel_groups_supported", "Macro-F1 on the supported groups, per pixel"),
                       ("parcel_groups_supported", "Macro-F1 on the supported groups, per parcel")):
        text += ["", table(df, col, title, styles)]
    # Per-species F1 per parcel on the supported species; at K = 5 % only where 10 or more parcels were drawn.
    budgets = sorted(df["pct"].unique(), reverse=True)
    for pct in budgets:
        g = sp[(sp["pct"] == pct) & sp["species"].isin(ours)]
        piv = g.pivot_table(index="species", columns="arm", values="parcel_f1")
        n = g.groupby("species")["train_parcels"].max()
        head = [a for a in styles if a in piv.columns]
        text += ["", f"**Per-species F1 per parcel, K = {pct:g} %** (training parcels drawn; "
                 + (f"blank where fewer than {MIN_SHOWN_5})" if pct == min(budgets) else "all shown)"), "",
                 "| Species | Parcels | " + " | ".join(styles[a][0] for a in head) + " |",
                 "|---|--:|" + "--:|" * len(head)]
        for s in t.loc[t["supported"], "species"]:
            few = pct == min(budgets) and n.get(s, 0) < MIN_SHOWN_5
            cells = ["" if few or pd.isna(piv.loc[s, a]) else f"{piv.loc[s, a]:.2f}" for a in head]
            text.append(f"| {s.replace('_', ' ')} | {n.get(s, 0):,} | " + " | ".join(cells) + " |")
    (args.out / "supported.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
