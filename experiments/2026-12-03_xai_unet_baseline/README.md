# XAI on the U-Net baseline: the TESSERA focused run, repeated for PRUE from ImageNet, 3 December 2026

**Question.** For fields the baseline predicts correctly, does its evidence agree with what separates the crop in the
data, on the same blocks as TESSERA's focused run? And do the two models rely on the same windows and properties
for the same field (RQ2.3: agreement with the raw-imagery baseline)?

**What is explained.** The baseline of the two-head workflow at K = 100 %: PRUE's U-Net (EfficientNet-B7, from
ImageNet) with its border and crop heads, trained end to end on the 12 monthly Sentinel-2 composites (12 bands) and
Sentinel-1 composites (VV, VH) stacked on 168 channels (`configs/arms_borders/unet_b7_s2s1.yaml`,
`results/2026-11-09_borders_all_arms/EE_2021_rev/unet_b7_s2s1/P100_draw0_seed0/best.pt`; pixel Macro-F1 0.655,
parcel 0.629). No retraining; the core is imported, not changed.

## Design: the focused run's, except where the model forces a change

| Choice | Decided |
|---|---|
| Fields | the 440 fields of `experiments/2026-11-26_xai_tessera_blocks` (`sample/`, copied), drawn as correct by TESSERA's stored predictions. Each model's analysis keeps the fields it predicts correctly; the model-to-model comparison keeps the fields both do. The baseline's profiles are therefore conditioned on TESSERA being right too |
| Blocks | the same 10 windows, 6 band groups, NDVI, NDMI and their 80 cells. The baseline also reads B01 and B09: **Atmospheric** is hidden in its windows, is a ninth occlusion property and a seventh SHAP player (so the band-group game covers every input), and is reported apart; the AUC map does not cover it |
| Reference | the species-balanced training mean of the 14 inputs, by the TESSERA rule, asserted equal to TESSERA's mean field on the 12 shared inputs (`step0_unet.py`), so both models are explained from the same reference |
| Methods | occlusion (the mean replacement and the index swap); SHAP (12 months, 16 permutations, summed to windows; 7 band-group players, exact); IG (32 steps, the species only, at the input channels, with the index split in raw units). **No drop**: the network has no notion of a missing frame, so the TESSERA drop finding cannot be repeated here |
| Context | whole-chip occlusion of the windows and properties: a CNN reads well past the field, so the field-scope fall is reported as a share of the chip-scope fall |
| AUC map | TESSERA's run's (`reference/ee_block_auc.csv`, copied): model-independent, from the same composites |
| Chain check | the baseline's predictions recomputed on 300 test chips against its stored `predictions_test.npz`. **Pass criterion, set before the check: fp32 pixels ≥ 99.0 %, parcels ≥ 99.5 %** |

## Steps

| Step | What | Where |
|---|---|---|
| 0 | mean field (CPU) and chain check (GPU) | `step0_unet.py` |
| P | pilot chip with the asserts | `blocks_unet.py --pilot` |
| E | the 42 chips | `run_hub.sh` |
| C | against the AUC map: `compare_unet.py`; per species: `species_pages_unet.py`; field cases: `field_cases_unet.py`; TESSERA against the baseline: `models.py` | hub |

**Results:** `results/2026-12-03_xai_unet_baseline/EE_2021_rev/`.

**Outcome (3 December 2026, [REPORT.md](REPORT.md)).** Step 0 passed: the same reference as TESSERA, and the chain
reproduces the stored predictions (fp32 99.84 % of pixels, 99.88 % of parcels). The baseline agrees with the AUC map
more often than TESSERA, on the same crops: windows for 6 of 11 species (TESSERA 3), properties for 4 (TESSERA 2).
Grassland, forage legumes and barley agree for neither model, so that gap belongs to the crops, not to TESSERA.
The two models rely on the same windows for the same field (Spearman 0.84 against 0.70 for other fields of the
species; same top window 57 %, chance 10 %), less so on properties (0.55 against 0.44). Per species:
[SPECIES.md](SPECIES.md); field cases: [FIELD_CASES.md](FIELD_CASES.md).
