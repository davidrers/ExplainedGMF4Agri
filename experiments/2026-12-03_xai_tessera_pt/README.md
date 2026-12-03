# XAI on crop-only TESSERA in Portugal, with Estonia as the reference, 3 December 2026

**Question.** For fields Portugal's TESSERA model predicts correctly, does its evidence agree with what separates the
crop in Portugal's data, on the blocks of the Estonian focused run? And does the model move its evidence to each
zone's season (Q5): the same crops in Estonia (temperate, cool) and Portugal (Mediterranean)?

**What is explained.**

| Run | Model | Test pixel Macro-F1 |
|---|---|---|
| `PT` | Portugal's in-country model of the transfer plan: frozen TESSERA v2 Medium + per-pixel MLP, K = 100 %, 21 species (`results/transfer_pt_fr/PT_2021_transfer_country/tessera_v2_medium/P100_draw0_seed0`, from `experiments/2026-12-03_transfer_pt_fr`) | 0.457 |
| `EE` | Estonia's crop-only TESSERA arm of the main workflow, the same architecture (`results/kshot/EE_2021_rev/tessera_v2_medium/P100_draw0_seed0`) | 0.618 |

These are crop-only models: the two-head Estonian model of the earlier runs has no Portuguese counterpart. No
retraining; the core is imported, not changed. Portugal's U-Net baseline is added once its training ends.

## Design

| Choice | Decided |
|---|---|
| Blocks, methods | those of `experiments/2026-11-26_xai_tessera_blocks`: 10 windows, 6 band groups, NDVI and NDMI (the index swap), 80 cells, the windows also under drop; occlusion, SHAP (months, 16 permutations; band groups exact), IG (32 steps). The head is per pixel (checked), so only the fields' interior pixels are encoded and field scope is exact |
| Reference | each country's species-balanced training mean (Estonia's is the verified one of the focused run) |
| AUC map | each country's, from its own training fields and composites (`auc_map_crop.py`): Portugal 58,191 fields, 13 species with 200 fields or more; Estonia the focused run's |
| Fields | Portugal: correctly predicted test fields, 40 per species where available, at most 3 per species and chip (483 fields, 73 chips); Estonia: the focused run's 440 |
| Chain check | each model's predictions recomputed on 300 test chips against its stored `predictions_test.npz`; **pass: fp32 pixels ≥ 99.0 %, parcels ≥ 99.5 %**, set before the check |
| Q5 | `zones.py`: for the species explained in both countries, the model's main window and the main AUC window in each, and whether the model's shift follows the AUC's |

**Outputs:** `REPORT.md`; `SPECIES_PT.md`, `SPECIES_EE.md`; `FIELD_CASES_PT.md`, `FIELD_CASES_EE.md`; `figures/{PT,EE}/`,
`figures/zones.png`. **Outcome.** Not run yet.
