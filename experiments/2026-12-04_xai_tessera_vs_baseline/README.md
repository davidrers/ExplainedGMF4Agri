# XAI, TESSERA and its baseline side by side: one report per country, 4 December 2026

**Question.** Per country, how do TESSERA's explanations and its baseline's compare, crop by crop, against the AUC map
and against each other?

**What it is.** A report built from explanations already computed; no model is rerun and no earlier experiment is
changed. `unified.py --run EE|PT` writes `REPORT_EE.md`, `REPORT_PT.md` and `figures/{EE,PT}/`.

| Country | Pair | Source |
|---|---|---|
| Estonia | the two-head models of the main workflow, K = 100 %: TESSERA (0.645 pixel Macro-F1) and PRUE from ImageNet (0.655) | `experiments/2026-11-26_xai_tessera_blocks`, `experiments/2026-12-03_xai_unet_baseline` |
| Portugal | the crop-only models of the transfer plan, K = 100 %: TESSERA (0.457) and a ResNet-18 U-Net from scratch (0.315) | `experiments/2026-12-03_xai_tessera_pt` |

**Basis.** One copy per parcel; both models on the fields both predict correctly (5 or more per species); a species
the baseline never gets right is shown for TESSERA alone. Each report lists the verdicts that differ from the earlier
reports and why.

**Per species:** both models in the same figure (TESSERA solid, baseline dotted), the F1 of both, each model's
verdict, and how the two agree per field. **At the end:** the verdict of each model, pooled numbers, and TESSERA
against the baseline.

**Outcome:** [REPORT.md](REPORT.md).
