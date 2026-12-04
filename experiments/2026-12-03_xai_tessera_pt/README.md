# XAI on crop-only TESSERA in Portugal, with Estonia as the reference, 3 December 2026

**Question.** For fields Portugal's TESSERA model predicts correctly, does its evidence agree with what separates the
crop in Portugal's data, on the blocks of the Estonian focused run? And does the model move its evidence to each
zone's season (Q5): the same crops in Estonia (temperate, cool) and Portugal (Mediterranean)?

**What is explained.**

| Run | Model | Test pixel Macro-F1 |
|---|---|---|
| `PT` | Portugal's in-country model of the transfer plan: frozen TESSERA v2 Medium + per-pixel MLP, K = 100 %, 21 species (`results/transfer_pt_fr/PT_2021_transfer_country/tessera_v2_medium/P100_draw0_seed0`, from `experiments/2026-12-03_transfer_pt_fr`) | 0.457 |
| `EE` | Estonia's crop-only TESSERA arm of the main workflow, the same architecture (`results/kshot/EE_2021_rev/tessera_v2_medium/P100_draw0_seed0`) | 0.618 |
| `PT_unet` | Portugal's baseline of the transfer plan: a ResNet-18 U-Net trained from scratch on the 168 monthly S2 + S1 channels, K = 100 % (`results/transfer_pt_fr/PT_2021_transfer_country/unet_r18_scratch_s2s1/P100_draw0_seed0`) | 0.315 |

These are crop-only models: the two-head Estonian model of the earlier runs has no Portuguese counterpart. No
retraining; the core is imported, not changed.

## Design

| Choice | Decided |
|---|---|
| Blocks, methods | those of `experiments/2026-11-26_xai_tessera_blocks`: 10 windows, 6 band groups, NDVI and NDMI (the index swap), 80 cells, the windows also under drop; occlusion, SHAP (months, 16 permutations; band groups exact), IG (32 steps). The head is per pixel (checked), so only the fields' interior pixels are encoded and field scope is exact |
| Reference | each country's species-balanced training mean (Estonia's is the verified one of the focused run) |
| AUC map | each country's, from its own training fields and composites (`auc_map_crop.py`): Portugal 58,191 fields, 13 species with 200 fields or more; Estonia the focused run's |
| Fields | Portugal: correctly predicted test fields, 40 per species where available, at most 3 per species and chip (483 fields, 73 chips); Estonia: the focused run's 440 |
| Chain check | each model's predictions recomputed on 300 test chips against its stored `predictions_test.npz`; **pass: fp32 pixels ≥ 99.0 %, parcels ≥ 99.5 %**, set before the check |
| Q5 | `zones.py`: for the species explained in both countries, the model's main window and the main AUC window in each, and whether the model's shift follows the AUC's |
| Baseline | as `experiments/2026-12-03_xai_unet_baseline` (`*_unet_pt.py`, `models_pt.py`): the Portuguese TESSERA run's 483 fields, each model analysed on the fields it predicts correctly (254 for both by the stored predictions), the two compared on the fields both get right; the same reference (asserted equal on the 12 shared inputs); B01 and B09 as an Atmospheric property, no drop, chip-scope occlusion beside field scope |
| Test scores | `metrics_crop.py`: confusion matrix, pixel and parcel F1 per class from each fit's stored predictions (the crop-only fits store none); asserted equal to the logged pixel Macro-F1 and, for Estonia, the stored parcel one |

**Steps:** `step0_crop.py` / `step0_unet_pt.py` (mean field, chain check), `blocks_crop.py` / `blocks_unet_pt.py`
(pilot, then every chip: `run_hub.sh`, `run_hub_unet.sh`), then the outputs (`run_hub.sh`, `finish_unet.sh`).

**Chain checks (fp32, 300 test chips):** Portugal TESSERA 99.85 % of pixels, 99.87 % of parcels; Estonia TESSERA
99.63 % / 99.93 %; Portugal U-Net 99.994 % / 100 %. All pass.

**Outputs:** `REPORT.md`; `SPECIES_{PT,EE,PT_unet}.md`; `FIELD_CASES_{PT,EE,PT_unet}.md`; `figures/{PT,EE,PT_unet}/`,
`figures/zones.png`, `figures/zones_shift.png`, `figures/zones_profiles.png`; `same_fields.py` (both Portuguese models on
the same fields).

**Outcome (4 December 2026, [REPORT.md](REPORT.md)).**

- **Timing agrees for a quarter to a third of the crops.** Portugal's TESSERA agrees with Portugal's AUC map on windows for
  3 of 12 species: grassland, oats and vineyards. Estonia's crop-only arm agrees for 4 of 11.
- **Properties carry no species-specific signal in Portugal** (pooled own minus other −0.05).
- **The evidence mostly does not move with the season.** The crops' NDVI peaks come 3 to 4 months earlier in Portugal
  (maize: same month). Only wheat's evidence moves the right way under every method, 1.0 to 1.4 months. Maize stays,
  as its season does. Oats, barley, grassland and dry pulses barely move. This test was added after the first
  one (exploratory).
- **Portugal's U-Net follows the map more closely.** On the same 233 fields it beats TESSERA at every level (windows
  +0.45 against +0.33, properties +0.11 against −0.05). The two models share a field's windows (Spearman 0.71
  against 0.41 for other fields of the species).
- **Duplicated parcels were removed.** 18 parcels sampled twice across chip edges, with no verdict change. Estonia's
  sample has 12, which the earlier Estonian XAI reports share.
