"""Portugal: TESSERA's and the baseline's verdicts on the same fields.

    poetry run python experiments/2026-12-03_xai_tessera_pt/same_fields.py

Each model's verdicts in `compare_crop.py` / `compare_unet_pt.py` use the fields it predicts correctly. The baseline's
are therefore the fields both models get right (the sample is TESSERA's), TESSERA's all of its own: a difference
between the two could come from the fields, not the models. Here both are judged on the fields both get right, with the
same rule (consensus; *agrees*: interval of own minus other Spearman above 0 and hit share at least half; *partly*: one
of the two), from each run's ``figures/<run>/fields.csv.gz``. Species with 10 such fields or more.

Fields are matched by chip and parcel: 18 parcels cross a chip edge and were sampled in both chips, each copy with its
own interior pixels. Writes ``figures/PT_unet/same_fields.md``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
os.environ["XAI_RUN"] = "PT"
import compare_crop as C  # noqa: E402  (boot, chance, auc_maps, md)

MIN_FIELDS = 10


def verdict(g: pd.DataFrame) -> tuple[str, float, float, float, float]:
    h = g.hit.mean()
    m, lo, hi = C.boot(g.d_rho.to_numpy())
    v = "agrees" if lo > 0 and h >= 0.5 else ("partly" if lo > 0 or h >= 0.5 else "does not agree")
    return v, h, m, lo, hi


def main() -> None:
    F = {r: pd.read_csv(HERE / "figures" / r / "fields.csv.gz") for r in ("PT", "PT_unet")}
    F = {r: f[f.method == "Consensus"].assign(key=f.chip + ":" + f.parcel.astype(str)) for r, f in F.items()}
    both = set(F["PT"].key) & set(F["PT_unet"].key)
    maps = C.auc_maps()
    rows, tally = [], {r: {lv: 0 for lv in ("window", "property", "cell")} for r in F}
    for sp in sorted(set(F["PT_unet"].species)):
        n = len(set(F["PT_unet"][F["PT_unet"].species == sp].key) & both)
        if n < MIN_FIELDS or sp not in maps:
            continue
        row = {"species": sp, "fields": n}
        for lv in ("window", "property", "cell"):
            for r, label in (("PT", "TESSERA"), ("PT_unet", "U-Net")):
                g = F[r][(F[r].species == sp) & (F[r].level == lv) & F[r].key.isin(both)]
                v, h, m, lo, hi = verdict(g)
                tally[r][lv] += v == "agrees"
                row[f"{C.PLURAL[lv]}: {label}"] = f"{'**' + v + '**' if v == 'agrees' else v} ({h:.0%}; {m:+.2f} [{lo:+.2f}, {hi:+.2f}])"
            row[f"{C.PLURAL[lv]}: chance"] = f"{C.chance(maps[sp][lv]):.0%}"
        rows.append(row)
    T = pd.DataFrame(rows)
    n_sp = len(T)
    sp_in = set(T.species)
    prow = []
    for lv in ("window", "property", "cell"):
        row = {"level": C.PLURAL[lv]}
        for r, label in (("PT", "TESSERA"), ("PT_unet", "U-Net")):
            g = F[r][(F[r].level == lv) & F[r].key.isin(both) & F[r].species.isin(sp_in)]
            m, lo, hi = C.boot(g.d_rho.to_numpy())
            row[f"{label}: hit"] = f"{g.hit.mean():.2f} (other maps {g.hit_other.mean():.2f})"
            row[f"{label}: own - other"] = f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        prow.append(row)
    P = pd.DataFrame(prow)
    summary = "; ".join(f"{C.PLURAL[lv]}: TESSERA {tally['PT'][lv]} of {n_sp}, U-Net {tally['PT_unet'][lv]} of {n_sp}"
                        for lv in ("window", "property", "cell"))
    text = (f"Fields both models predict correctly: {len(both)}; species with {MIN_FIELDS} or more: {n_sp}.\n\n"
            f"Species that agree, on the same fields: {summary}.\n\n"
            "In brackets: hit share; own minus other Spearman with its 95 % interval.\n\n" + C.md(T) + "\n\n"
            f"### Pooled over these species ({int(F['PT'][F['PT'].key.isin(both) & F['PT'].species.isin(sp_in)].key.nunique())} fields)\n\n"
            + C.md(P) + "\n")
    (HERE / "figures" / "PT_unet" / "same_fields.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
