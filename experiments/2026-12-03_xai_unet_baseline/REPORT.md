# XAI on the U-Net baseline: the TESSERA focused run repeated for PRUE from ImageNet: report, 3 December 2026

**Answer.** On the same fields, blocks and AUC map, the baseline's evidence agrees with what separates the crops in
the data **more often than TESSERA's, and on the same crops**:

- **When.** Its window ranking agrees for **6 of 11 species**: rye, potatoes, rapeseed, oats, maize and dry pulses.
  TESSERA agrees for 3: potatoes, rapeseed and oats.
- **Which property.** It agrees for **4 of 11 species**: rye, potatoes, maize and wheat. TESSERA agrees for 2: maize
  and wheat. Unlike TESSERA, the baseline gives radar VH, the best AUC property of rapeseed and dry pulses, a large
  part of their evidence: their top occlusion cell is VH.
- **Where neither agrees.** Grassland, forage legumes and barley don't agree for either model. Their strongest AUC
  cues are late season or weak, and both models read them in May to July.
- **The two models.** They largely rely on the same evidence for the same field. Their window rankings correlate at
  0.84 per field, against 0.70 with other fields of the same species. They name the same top window for 57 % of the
  fields, against 10 % by chance.

The explanations pass every check, and the baseline barely uses the field's surroundings. Everything rests on one
fit per model.

## Setup

| | |
|---|---|
| Model | the two-head workflow's baseline at K = 100 %: PRUE's U-Net (EfficientNet-B7, from ImageNet), border and crop heads, trained end to end on 168 channels (12 months × 12 Sentinel-2 bands + VV, VH). Pixel Macro-F1 0.655, parcel 0.629 (TESSERA 0.645, 0.621) |
| Fields | the 440 fields of the TESSERA focused run; 425 also correct by the baseline's explained score. The baseline's profiles are therefore conditioned on TESSERA being right too. 424 fields are correct for both models |
| Blocks, score, AUC map | as the TESSERA focused run: 10 windows, 6 band groups, NDVI and NDMI (the index swap), 80 cells; the field-interior mean of log p(species); the Estonian AUC map from the training chips |
| Reference | the species-balanced training mean of the 14 inputs. **Identical to TESSERA's on the 12 shared inputs** (largest difference 0.0), so both models are explained from the same reference |
| Methods | occlusion; SHAP (months, 16 permutations, summed to windows; band groups exact, with the atmospheric bands B01 and B09 as a seventh player); IG (32 steps, at the input channels). **No drop**, because the network has no notion of a missing frame. TESSERA's drop finding can't be repeated here |
| Added for a CNN | whole-chip occlusion of the windows and properties, to measure how much evidence comes from the field's surroundings |
| Runs | hub RTX A4000, 3 December 2026, `run_hub.sh`; 14 s per field (TESSERA 45 s); about 2 hours |

## Checks

| Check | Result |
|---|---|
| Chain against the stored predictions (300 test chips; pass ≥ 99.0 % / 99.5 %, set before) | fp32 **99.84 %** of pixels, **99.88 %** of parcels; bf16 99.94 % / 99.96 % |
| SHAP: parts add up to the total (months; band groups with Atmospheric) | exact (largest gap 0.0000) |
| IG: completeness, median over chips | 0.09 % |
| Field against whole-chip occlusion | the same ranking for every species (Spearman 0.98 to 1.00), and the field-scope fall equals the chip-scope fall (share 0.96 to 1.03), except grassland (Spearman 0.88 to 0.90; share 1.30 on windows, 0.84 on properties) |
| The atmospheric bands | 5 % of the band-group SHAP; hiding them all year costs nothing (median fall 0.00) |

The context check settles a concern specific to a CNN. Hiding only the field's own pixels captures the baseline's
evidence, as it does for TESSERA, except for grassland, whose explanations also draw on the surroundings.

## Results

### Against the AUC map

![Verdict, baseline](figures/verdict.png)

**What it shows.** The same chart as TESSERA's. Per species and level, the consensus ranking's Spearman with the
species' own AUC map minus with the other species' maps (dot, 95 % interval). At the right, the share of fields whose
top block is a main AUC cue.

| species | F1 baseline / TESSERA | windows: baseline / TESSERA | properties: baseline / TESSERA | cells: baseline / TESSERA |
|---|---|---|---|---|
| potatoes | 0.81 / 0.81 | **agrees** (100 %) / **agrees** (97 %) | **agrees** (75 %) / partly (15 %) | partly (35 %) / partly (31 %) |
| rapeseed | 0.96 / 0.95 | **agrees** (100 %) / **agrees** (95 %) | partly (20 %) / partly (0 %) | partly (33 %) / partly (0 %) |
| oats | 0.61 / 0.58 | **agrees** (86 %) / **agrees** (50 %) | does not (3 %) / does not (0 %) | partly (0 %) / partly (0 %) |
| rye | 0.81 / 0.73 | **agrees** (74 %) / does not (25 %) | **agrees** (50 %) / partly (18 %) | partly (8 %) / partly (0 %) |
| maize | 0.95 / 0.95 | **agrees** (77 %) / partly (70 %) | **agrees** (97 %) / **agrees** (80 %) | **agrees** (85 %) / partly (40 %) |
| dry pulses | 0.88 / 0.85 | **agrees** (74 %) / partly (42 %) | does not (21 %) / does not (5 %) | partly (3 %) / partly (0 %) |
| buckwheat | 0.85 / 0.86 | partly (45 %) / partly (15 %) | partly (0 %) / partly (25 %) | partly (0 %) / partly (5 %) |
| wheat | 0.88 / 0.88 | partly (5 %) / partly (10 %) | **agrees** (60 %) / **agrees** (52 %) | **agrees** (65 %) / **agrees** (50 %) |
| barley | 0.84 / 0.83 | does not (3 %) / does not (2 %) | partly (21 %) / does not (18 %) | does not (0 %) / does not (0 %) |
| forage legumes | 0.72 / 0.72 | does not (0 %) / does not (0 %) | partly (41 %) / does not (12 %) | partly (8 %) / does not (0 %) |
| grassland | 0.89 / 0.89 | does not (3 %) / does not (26 %) | partly (0 %) / partly (8 %) | does not (0 %) / does not (0 %) |

Chance levels are as for TESSERA: windows 20 % (potatoes 30 %, maize 10 %, grassland 50 %), properties 25 %
(rapeseed and maize 12 %, barley 50 %). Every "agrees" is well above its chance level. The per-method verdicts are in
`figures/tables.md`.

**Pooled over species.** Share of fields whose top block is a main AUC cue, against the other species' maps:

| level, method | baseline | TESSERA |
|---|---|---|
| windows, consensus | **0.52** vs 0.43 | 0.39 vs 0.43 |
| properties, occlusion | **0.33** vs 0.18 | **0.34** vs 0.17 |
| properties, SHAP (6 groups) | **0.42** vs 0.20 | **0.33** vs 0.19 |
| properties, IG | **0.38** vs 0.19 | 0.16 vs 0.17 |
| cells, consensus | **0.22** vs 0.04 | 0.11 vs 0.04 |

![Window x property maps, baseline](figures/maps.png)

**What it tells us.** The baseline's occlusion picks the data's best cell or one close to it for rye (May-Jul SWIR),
potatoes (May-Jul SWIR), maize (Jul-Sep red-edge) and wheat (May-Jul red-edge, against Apr-Jun). For rapeseed and dry
pulses its top cell is VH radar (Jul-Sep and Apr-Jun), the data's best property; TESSERA's were May-Jul NDMI and Jun-Aug
red-edge. **IG works for the baseline at
the property level** (top property a main cue for 38 % of fields against 19 %), unlike for TESSERA. Its gradient goes
straight to the raw bands, not through TESSERA's encoder, whose split between correlated inputs was unstable.

Per species, with the AUC on its own axis and the 2021 NDVI per class: [SPECIES.md](SPECIES.md). One confident field
per species: [FIELD_CASES.md](FIELD_CASES.md). The baseline's main blocks have a median AUC of 0.79 (windows), 0.82
(properties) and 0.78 (cells), against the best 0.85 and a typical block 0.77, 0.80 and 0.66.

### TESSERA against the baseline

![Field-specific agreement between the models](figures/models.png)

**What it shows.** For the 424 fields both models predict correctly:
- **the dot:** the Spearman between the two models' block rankings for the same field, minus the same against the
  other TESSERA fields of that species, with its 95 % interval;
- **the right margin:** the median Spearman for the same field, and the share of fields with the same top block.

| level | Spearman, same field | Spearman, other fields of the species | difference | same top block (chance) |
|---|---|---|---|---|
| windows (consensus) | 0.84 | 0.70 | **+0.14** [+0.12, +0.16] | 57 % (10 %) |
| windows (occlusion) | 0.81 | 0.64 | **+0.15** [+0.13, +0.17] | 52 % (10 %) |
| properties (occlusion) | 0.55 | 0.44 | **+0.10** [+0.08, +0.12] | 50 % (12 %) |
| cells (occlusion) | 0.40 | 0.26 | **+0.14** [+0.13, +0.15] | 23 % (1 %) |

**What it tells us.** The two models largely share their evidence:
- **Windows:** the same field's rankings correlate at 0.84. That is above what the crop's typical season alone gives
  (0.70), so the agreement is specific to the field. It holds for every species but buckwheat (+0.02, interval
  through 0), and is strongest for rye (+0.37), forage legumes (+0.28) and wheat (+0.21).
- **Properties:** the agreement is weaker (0.55).
- **Cells:** weaker still (0.40). But the top cell is the same for 23 % of fields, against 1 % by chance.

![Mean profiles of the two models](figures/models_profiles.png)

Per species, the two models' mean occlusion profiles are nearly the same over the windows: potatoes, rapeseed,
dry pulses, maize, grassland and forage legumes. They differ in two places:
- **rye's season:** the baseline peaks in May-Jul, TESSERA in Jul-Sep;
- **the radar crops:** the baseline gives VH a large share of rapeseed's evidence (0.87 of its top property) and of dry
  pulses' (0.38); TESSERA gives it almost none.

## Analysis

**The disagreement with the data belongs to the crops, not to TESSERA.** A model trained end to end on the raw bands
fails on the same crops: grassland, forage legumes and barley. For grassland and forage legumes, the data's
strongest cues come late in the season, when the arable fields are harvested and grass stays green. Both models
recognise them from May to July instead. Barley's map is flat. What TESSERA's report noted for these crops (optical evidence
in May to July) is shared by the baseline, so it is not a property of the
foundation model's embedding.

**Where the models differ, the baseline is closer to the data.** It reads rye in rye's best window, and gives the radar
cue the AUC rates highest a large part of rapeseed's and dry pulses' evidence. TESSERA reads those through optical properties that are
good cues (AUC 0.89 for rapeseed's red-edge) but not the best. One explanation, not tested here: TESSERA reaches
the head through a 128-dimensional embedding, while the baseline sees every band directly.

**IG is usable for the baseline.** It agrees with the map at the property level (38 % against 19 %), where for TESSERA
it sat at the baseline. Occlusion's diffuse fields are slightly more common for the baseline (properties 8 %, cells
16 %, against 3 % and 11 % for TESSERA). The CNN's large receptive field turns out not to matter: field and whole-chip
occlusion agree, except for grassland.

**For RQ2.3** (agreement with the raw-imagery baseline): the two models agree beyond the shared crop season, field by
field, on when they find the evidence, and less on which property. This is judged against the other fields of the
species, not against seed-to-seed variation, which would need more fits.

## Caveats

- **One fit per model.** How much two seeds of the same model would disagree is unknown, so "the models agree" is
  judged against fields, not against refits.
- **The fields were drawn as correct by TESSERA.** 425 of the 440 are also correct for the baseline, so its profiles
  describe fields both models handle.
- **No drop** for the baseline. The drop finding stays a TESSERA result.
- **The atmospheric bands** are read by the baseline only. They carry about 5 % of its band-group SHAP and nothing
  under occlusion, and they are left out of the AUC comparison.
- **The AUC is univariate per block**, and the main cues are a threshold (0.02 AUC), as in the TESSERA report.

## Next steps

- Seeds for both models, to judge model-to-model agreement against model-to-model noise.
- The same frame on the other foundation-model arms (TerraMind, Prithvi), to see whether the optical, May-to-July
  pattern holds for every model.

## Reproduce

    poetry run python experiments/2026-12-03_xai_unet_baseline/step0_unet.py --stage mean
    poetry run python experiments/2026-12-03_xai_unet_baseline/step0_unet.py --stage verify
    bash experiments/2026-12-03_xai_unet_baseline/run_hub.sh      # every chip, then compare, species, field cases, models
