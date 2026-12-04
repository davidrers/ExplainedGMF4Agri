# XAI, TESSERA and its baseline side by side: Estonia and Portugal, 4 December 2026

The two reports: **[Estonia](REPORT_EE.md)** (two-head models) and **[Portugal](REPORT_PT.md)** (crop-only models).
Each has one section per crop with both models in the same figure, then each model's verdict and how TESSERA agrees
with the baseline. Built by `unified.py` from the explanations already computed.

| | Estonia | Portugal |
|---|---|---|
| Models (pixel Macro-F1) | TESSERA 0.645, PRUE baseline 0.655 | TESSERA 0.457, U-Net baseline 0.315 |
| Fields both get right | 412, in 11 species | 233, in 9 species |
| Species whose **windows** agree with the AUC map | TESSERA 3, baseline 6 | TESSERA 4, baseline 4 |
| Species whose **properties** agree | TESSERA 2, baseline 3 | TESSERA 1, baseline 2 |
| Species whose **cells** agree | TESSERA 1, baseline 2 | TESSERA 1, baseline 3 |
| Pooled, own minus other maps: windows | TESSERA +0.059, baseline +0.064 | TESSERA +0.33, baseline +0.43 |
| properties | TESSERA +0.16, baseline **+0.32** | TESSERA −0.05, baseline **+0.10** |
| cells | TESSERA +0.12, baseline +0.15 | TESSERA +0.01, baseline **+0.17** |
| TESSERA against the baseline, per field: windows | Spearman 0.84 (other fields of the species 0.70); same top window 57 % (chance 10 %) | 0.71 (0.40); 40 % |
| properties | 0.55 (0.44); same top property 50 % (chance 12 %) | 0.19 (0.13); 30 % |

**What it says.**

- **The baseline follows the AUC map at least as closely as TESSERA in both countries.** The gap is clearest on
  properties: the baseline reads the raw bands the AUC map is built from.
- **The two models share a field's windows.** The sharing goes beyond the crop's typical pattern in both countries.
  They share far less of a field's properties, especially in Portugal.
- **Most verdicts hold from the earlier reports.** Only 1 of 66 differs in Estonia (rye properties for the baseline,
  50 % of 38 fields before, 48 % of 33 now, after removing duplicated parcels). In Portugal 3 differ, because TESSERA
  is now judged on the fields the baseline also gets right.

**Caveats.** The two countries' pairs are different models: two-head in Estonia, crop-only in Portugal. Estonia's
crop-only pair would match Portugal exactly; its U-Net (`results/kshot/EE_2021_rev/unet_r18_scratch_s2s1`) is not
explained yet. Everything rests on one fit per model. Verdicts near the threshold can move with small choices: TESSERA's
wheat windows in Portugal are *partly* with the interval just above 0, and turn to *does not agree* if one species' map
is left out of the other-maps baseline.
