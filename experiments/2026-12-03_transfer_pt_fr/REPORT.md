# Portugal and France in country, the transfer plan's country models: report, 5 December 2026

**Answer.** Frozen **TESSERA v2 with its per-pixel MLP maps both countries best at every budget**, as it did in
Germany.

- **France.** On all 21 species, Macro-F1 per pixel is 0.672, 0.635 and 0.569 at K = 100, 20 and 5 %, and per
  parcel 0.645, 0.616 and 0.541. That is 0.04 to 0.11 per pixel above the next model at each budget. Behind it,
  TerraMind is second per pixel at K = 100 % and 20 %. At 5 % the U-Net from scratch is second, with the three
  token-grid models 0.08 to 0.16 below it, as in Germany. At 20 % the order differs from Germany's, where the U-Net
  was 0.008 ahead of TerraMind, within one-seed noise.
- **Portugal.** On its 15 supported species, TESSERA scores 0.464, 0.389 and 0.379 per pixel and 0.342, 0.303 and
  0.287 per parcel. That is 0.07 to 0.12 per pixel and 0.07 to 0.10 per parcel above the next model. The other
  four models are bunched within 0.05 of each other at every budget.

**Portugal is hard for every model, and not only because its fields are small.**
- Half of its test parcels have under 20 labelled pixels (0.2 ha). Germany has 6 % and France 12 %.
- That is why its parcel scores fall 0.07 to 0.12 below its pixel scores.
- On the 12 species supported in all three countries, and on parcels of 1 ha or more, TESSERA still scores 0.469
  per parcel in Portugal against 0.727 in France and 0.762 in Germany.
- Grassland, half of Portugal's test parcels, absorbs most minor arable crops. Olive, orchards and vineyards
  overlap with each other and with grassland.

Every cell is one draw and one seed, so differences of a few hundredths are not established.

## Setup

| | |
|---|---|
| Question | as in README.md: the frozen GFMs and the U-Net from scratch on Portugal's and France's crops at K = 100, 20 and 5 %, labels spread over each country's labelled land, training and test stratified on the transfer plan's 21 species |
| Arms | those of `experiments/2026-12-03_transfer_de`, unchanged: the main workflow's crop-only arms less AlphaEarth. TerraMind v1 large and THOR v1 large on S2 + S1 and Prithvi-EO-2.0 600M TL on S2, frozen, each with the 53 M trainable token-grid decoder; TESSERA v2 Medium on S2 + S1, frozen, with the 0.2 M per-pixel MLP; the ResNet-18 U-Net from scratch on S2 + S1 as the baseline |
| Chip sets | `PT_2021_transfer_country`: the sample "country PT" of the transfer draw, as whole blocks of 4 x 4 chips. 102 training blocks (1,475 chips), 15 validation (201) and 50 test (679). Split `country_PT__99fb4fc5`. `FR_2021_transfer_country`: 69 training blocks (1,073 chips), 10 validation (154) and 50 test (745). Split `country_FR__c7d13121` |
| Labels | the 21 species as classes; labels that name only a group are ignored: 1.45 % of Portugal's labelled pixels and 2.42 % of France's. **Portugal:** 220,855 training parcels, of which 13,678 (6.2 %) lie within 1,600 m of a held-out block and are withheld, leaving 207,177 trainable at K = 100 %, 41,443 at 20 % and 10,367 at 5 %. 123,405 test parcels. **France:** 86,826 training parcels, 2,416 (2.8 %) withheld, 84,410 trainable at K = 100 %, 16,892 at 20 % and 4,231 at 5 %. 68,858 test parcels. Each country has about 24 M labelled training pixels, the plan's 250,000 ha, as Germany has |
| Protocol | K = 100, 20 and 5 % of each class's trainable parcels, draw 0, seed 0, 45 epochs, checkpoint of lowest validation loss |
| Scores | the runner's pixel and parcel Macro-F1 (`figures/<CC>/tables.md`), and rescored by `supported.py` on the plan's rule (decision 11): the species with at least 30 trainable parcels and at least 30 test parcels in at least 5 test blocks. That gives **15 species in Portugal** (durum wheat, rye, rapeseed, sunflower, sugar beet and buckwheat are left out) and **all 21 in France**, the same as the plan's lists. `parcel_size.py` splits the test parcels by size; `confusions.py` shows what each species is read as |
| Runs | **TESSERA v2 and the U-Net on the hub** (RTX A4000), finished 4 December 2026: Portugal at commit `4b288f0`, France at `ccb18f1` (no change to `src/`, `configs/` or `scripts/` between the two). Fitting took 3.5 and 5.2 GPU hours in Portugal, 2.5 and 3.8 in France. **The token-grid models on the UT HPC cluster**, one job per arm, commit `4b288f0`, run one after another on hpc-node29: Portugal jobs 871396 to 871398 (1 h 27 to 1 h 48 each, encoding included), France jobs 871399 to 871401 (1 h 06 to 1 h 24). No failure |

## Results

### Headline: the supported species, three countries

![Portugal: Macro-F1 on the supported species against K](figures/PT/supported_curves.png)

![France: Macro-F1 on the supported species against K](figures/FR/supported_curves.png)

Macro-F1 on each country's supported species (Germany 17, Portugal 15, France 21), **per pixel**. Germany is from
`experiments/2026-12-03_transfer_de`:

| Arm | DE 100 % | DE 20 % | DE 5 % | PT 100 % | PT 20 % | PT 5 % | FR 100 % | FR 20 % | FR 5 % |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| TerraMind v1 large, S2 + S1 | 0.711 | 0.566 | 0.427 | 0.375 | 0.322 | 0.256 | 0.631 | 0.533 | 0.326 |
| THOR v1 large, S2 + S1 | 0.667 | 0.548 | 0.410 | 0.332 | 0.296 | 0.256 | 0.599 | 0.460 | 0.298 |
| Prithvi-EO-2.0 600M TL | 0.647 | 0.504 | 0.403 | 0.337 | 0.290 | 0.252 | 0.610 | 0.478 | 0.376 |
| TESSERA v2 Medium + MLP | **0.715** | **0.681** | **0.626** | **0.464** | **0.389** | **0.379** | **0.672** | **0.635** | **0.569** |
| U-Net from scratch | 0.675 | 0.574 | 0.543 | 0.336 | 0.296 | 0.258 | 0.597 | 0.502 | 0.455 |

**Per parcel:**

| Arm | DE 100 % | DE 20 % | DE 5 % | PT 100 % | PT 20 % | PT 5 % | FR 100 % | FR 20 % | FR 5 % |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| TerraMind v1 large, S2 + S1 | 0.628 | 0.523 | 0.390 | 0.270 | 0.228 | 0.187 | 0.534 | 0.458 | 0.285 |
| THOR v1 large, S2 + S1 | 0.595 | 0.488 | 0.374 | 0.222 | 0.211 | 0.173 | 0.508 | 0.388 | 0.259 |
| Prithvi-EO-2.0 600M TL | 0.594 | 0.473 | 0.370 | 0.245 | 0.213 | 0.179 | 0.537 | 0.422 | 0.336 |
| TESSERA v2 Medium + MLP | **0.695** | **0.663** | **0.602** | **0.342** | **0.303** | **0.287** | **0.645** | **0.616** | **0.541** |
| U-Net from scratch | 0.630 | 0.549 | 0.520 | 0.238 | 0.212 | 0.192 | 0.535 | 0.459 | 0.424 |

**TESSERA against the U-Net:**

| | Per pixel | Per parcel |
|---|---|---|
| Portugal | +0.128, +0.093, +0.121 | +0.104, +0.091, +0.095 |
| France | +0.075, +0.133, +0.114 | +0.110, +0.157, +0.117 |

**The token-grid models against the U-Net, per pixel:**

| | TerraMind | THOR | Prithvi |
|---|---|---|---|
| France, K = 100 % | +0.034 | +0.002 | +0.013 |
| France, K = 20 % | +0.031 | −0.042 | −0.024 |
| France, K = 5 % | −0.129 | −0.157 | −0.079 |
| Portugal, K = 100 % | +0.039 | −0.004 | +0.001 |
| Portugal, K = 20 % | +0.026 | 0.000 | −0.006 |
| Portugal, K = 5 % | −0.002 | −0.002 | −0.006 |

**Loss from K = 100 to 5 % per pixel, France:** TerraMind 0.31, THOR 0.30, Prithvi 0.23, U-Net 0.14 and TESSERA
0.10. In Portugal every model loses 0.08 to 0.12, from a much lower start.

**At the group level** (9 groups, all supported in both countries; `figures/<CC>/supported.md`), the ranking is the
same. Per pixel:

| | TESSERA | U-Net | TerraMind |
|---|---|---|---|
| France | 0.787, 0.768, 0.718 | 0.734, 0.670, 0.631 | 0.756, 0.681, 0.576 |
| Portugal | 0.516, 0.487, 0.464 | 0.422, 0.386, 0.378 | 0.435, 0.387, 0.330 |

### The runner's scores

![Portugal: test Macro-F1, mIoU and Macro-F1 per parcel against K](figures/PT/kshot_curves.png)

![France: test Macro-F1, mIoU and Macro-F1 per parcel against K](figures/FR/kshot_curves.png)

The runner averages over every species that occurs in the test chips or is predicted there.

- **France:** all 21 species are supported and occur in the test chips, so the runner's scores are those of the
  headline tables to the third decimal.
- **Portugal:** the runner adds rapeseed and sunflower, with 5 and 47 test parcels. Rapeseed scores 0 for every
  model but TESSERA at K = 100 % (0.16 per pixel). TESSERA reads sunflower at 0.59 to 0.73 per pixel, the other
  models at 0 to 0.39. The runner's scores are 0.003 to 0.04 below the supported ones per pixel. Per pixel / per
  parcel:

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 large, S2 + S1 | 0.346 / 0.246 | 0.284 / 0.201 | 0.226 / 0.165 |
| THOR v1 large, S2 + S1 | 0.315 / 0.210 | 0.272 / 0.189 | 0.226 / 0.153 |
| Prithvi-EO-2.0 600M TL | 0.298 / 0.216 | 0.256 / 0.188 | 0.222 / 0.158 |
| TESSERA v2 Medium + MLP | 0.457 / 0.348 | 0.386 / 0.301 | 0.369 / 0.282 |
| U-Net from scratch | 0.315 / 0.219 | 0.271 / 0.192 | 0.228 / 0.170 |

On every species with a test parcel, `supported.py` reproduces these to the third decimal for every arm in both
countries: no model predicts a species absent from the test chips, unlike TESSERA in Germany. So in Portugal and
France TESSERA's parcel score is below its pixel score in the runner's scores too, as for every arm.

### Paired differences

![Portugal: paired differences in test Macro-F1](figures/PT/paired_differences.png)

![France: paired differences in test Macro-F1](figures/FR/paired_differences.png)

One draw and one seed per cell, so each difference is a single fit and has no spread. The figures show the
runner's Macro-F1; the differences on the supported species are given above.

### Training dynamics

![Portugal: validation loss and Macro-F1 per epoch](figures/PT/validation_curves.png)

![France: validation loss and Macro-F1 per epoch](figures/FR/validation_curves.png)

Validation Macro-F1 at the checkpoint / the best epoch, from `figures/<CC>/tables.md`:

| Arm | PT 100 % | PT 20 % | PT 5 % | FR 100 % | FR 20 % | FR 5 % |
|---|---|---|---|---|---|---|
| TerraMind | 0.375 / 0.434 | 0.324 / 0.355 | 0.270 / 0.295 | 0.655 / 0.687 | 0.545 / 0.558 | 0.326 / 0.371 |
| THOR | 0.300 / 0.393 | 0.302 / 0.325 | 0.233 / 0.244 | 0.604 / 0.608 | 0.474 / 0.479 | 0.315 / 0.353 |
| Prithvi | 0.334 / 0.413 | 0.288 / 0.350 | 0.255 / 0.282 | 0.643 / 0.666 | 0.474 / 0.541 | 0.366 / 0.373 |
| TESSERA v2 | 0.490 / 0.496 | 0.404 / 0.424 | 0.343 / 0.378 | 0.675 / 0.676 | 0.643 / 0.643 | 0.575 / 0.612 |
| U-Net | 0.314 / 0.321 | 0.301 / 0.318 | 0.243 / 0.245 | 0.608 / 0.627 | 0.496 / 0.528 | 0.430 / 0.451 |

- **The token-grid models behave as in Estonia and Germany.** Their validation loss bottoms out early, at epochs 13
  to 26 in Portugal and 7 to 29 in France, while Macro-F1 keeps rising to epochs 19 to 44. The checkpoint costs
  them up to 0.09 of validation Macro-F1 in Portugal and up to 0.07 in France (Prithvi at K = 20 %).
- **In France at K = 5 %** their loss minimum comes at epochs 7 to 11 and climbs steeply after. **Even their best
  epochs (0.353 to 0.373) stay below the U-Net's checkpoint (0.430)**, so a different checkpoint criterion would
  not lift them above the U-Net there.
- **TESSERA's** loss is flat and lowest throughout in both countries. Its checkpoint is within 0.02 of its best
  epoch in four of six cells. In France at K = 5 % it falls at epoch 5, 0.04 below the best epoch (42).
- **The U-Net's** loss falls for most of the run; its checkpoint lies at epochs 29 to 43.
- **In Portugal** every model's validation Macro-F1 stays under 0.50, against 0.61 to 0.69 in France at K = 100 %.
  At K = 100 % the token-grid models' best epochs (0.393 to 0.434) are well above the U-Net's (0.321); their
  checkpoints (0.300 to 0.375) straddle it.

### Per class

![Portugal: per-class test F1, each GFM minus the U-Net](figures/PT/per_class_f1.png)

![France: per-class test F1, each GFM minus the U-Net](figures/FR/per_class_f1.png)

The figures show per-pixel F1 differences against the U-Net, species ordered by training parcels.

**France**, per-species F1 per parcel at K = 5 %, on the supported species with at least 10 training parcels drawn:

| Species | Training parcels | TerraMind | THOR | Prithvi | TESSERA v2 | U-Net |
|---|--:|--:|--:|--:|--:|--:|
| grassland | 1,923 | 0.88 | 0.85 | 0.87 | 0.90 | 0.89 |
| wheat | 489 | 0.70 | 0.67 | 0.73 | 0.84 | 0.80 |
| maize | 417 | 0.76 | 0.68 | 0.74 | 0.92 | 0.84 |
| fallow | 325 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 |
| vineyards | 276 | 0.74 | 0.69 | 0.75 | 0.85 | 0.80 |
| barley | 194 | 0.53 | 0.49 | 0.58 | 0.80 | 0.71 |
| forage legumes | 114 | 0.16 | 0.01 | 0.27 | 0.48 | 0.29 |
| rapeseed | 83 | 0.70 | 0.66 | 0.71 | 0.92 | 0.81 |
| sunflower | 74 | 0.60 | 0.55 | 0.60 | 0.85 | 0.72 |
| orchards | 62 | 0.00 | 0.00 | 0.00 | 0.09 | 0.00 |
| triticale | 54 | 0.00 | 0.01 | 0.27 | 0.37 | 0.35 |
| vegetables | 44 | 0.00 | 0.00 | 0.00 | 0.20 | 0.00 |
| dry pulses | 42 | 0.30 | 0.23 | 0.26 | 0.61 | 0.36 |
| sugar beet | 27 | 0.61 | 0.60 | 0.67 | 0.93 | 0.81 |
| durum wheat | 26 | 0.02 | 0.00 | 0.30 | 0.53 | 0.46 |
| potatoes | 24 | 0.00 | 0.00 | 0.00 | 0.53 | 0.20 |
| oats | 19 | 0.00 | 0.00 | 0.01 | 0.23 | 0.02 |
| soy | 17 | 0.00 | 0.00 | 0.29 | 0.85 | 0.53 |

Rye (7 parcels drawn), buckwheat (9) and olive (5) are left blank. All K are in `figures/FR/supported.md`.

- **The common crops hold up for every model.** Grassland, wheat, maize, vineyards, barley, rapeseed, sunflower
  and sugar beet stay at 0.49 or above for every model even at K = 5 %.
- **TerraMind and THOR lose the minor species entirely at K = 5 %:** F1 = 0 on soy, potatoes and oats, which have
  17 to 24 training parcels, and on orchards and vegetables. TerraMind predicts no parcel at all of eight species
  there (`figures/FR/confusions.md`). TESSERA keeps soy at 0.85 and potatoes at 0.53 from 17 and 24 parcels.
- **Three species are weak for every model, even at K = 100 %:**
  - fallow, F1 0.08 to 0.11: TESSERA reads 55 % of its test parcels as grassland, 12 % as wheat and 7 % as
    maize;
  - olive, F1 0 for every model: 89 trainable parcels, and TESSERA reads 90 % of its 258 test parcels (in 5 test
    blocks) as grassland;
  - orchards are read as grassland (TESSERA 64 %), F1 0.04 to 0.46.
- **Durum wheat is separable in France**, unlike Germany: TESSERA labels 63 % of its test parcels durum and 21 %
  wheat at K = 100 % (F1 0.65), where in Germany it labelled 89 % wheat.

**Portugal**, per-species F1 per parcel at K = 100 %:

| Species | Training parcels | TerraMind | THOR | Prithvi | TESSERA v2 | U-Net |
|---|--:|--:|--:|--:|--:|--:|
| grassland | 105,238 | 0.77 | 0.75 | 0.76 | 0.81 | 0.77 |
| olive | 31,955 | 0.58 | 0.47 | 0.54 | 0.65 | 0.52 |
| orchards | 24,386 | 0.35 | 0.37 | 0.37 | 0.46 | 0.36 |
| maize | 14,479 | 0.60 | 0.56 | 0.59 | 0.64 | 0.60 |
| vineyards | 13,783 | 0.52 | 0.47 | 0.46 | 0.57 | 0.54 |
| fallow | 6,832 | 0.12 | 0.01 | 0.07 | 0.05 | 0.00 |
| oats | 3,525 | 0.13 | 0.10 | 0.11 | 0.14 | 0.07 |
| potatoes | 1,894 | 0.01 | 0.03 | 0.00 | 0.08 | 0.05 |
| dry pulses | 1,553 | 0.04 | 0.02 | 0.07 | 0.05 | 0.00 |
| vegetables | 1,342 | 0.18 | 0.15 | 0.19 | 0.30 | 0.17 |
| wheat | 916 | 0.26 | 0.25 | 0.18 | 0.41 | 0.24 |
| soy | 415 | 0.01 | 0.01 | 0.00 | 0.16 | 0.00 |
| barley | 372 | 0.27 | 0.04 | 0.15 | 0.49 | 0.26 |
| triticale | 221 | 0.21 | 0.11 | 0.17 | 0.11 | 0.00 |
| forage legumes | 134 | 0.00 | 0.00 | 0.00 | 0.19 | 0.00 |

All K are in `figures/PT/supported.md`.

- **Five species reach 0.35 or more for every model:** grassland, olive, maize, vineyards and orchards. These five
  hold 92 % of the trainable parcels. TESSERA alone also reaches 0.41 on wheat and 0.49 on barley.
- **With more than 1,500 training parcels each, fallow, oats, potatoes and dry pulses stay under 0.15** for every
  model.
- **Grassland absorbs the rest** (`figures/PT/confusions.md`, TESSERA at K = 100 %). It takes 75 % of the oats
  test parcels, 65 % of dry pulses, 64 % of fallow, 62 % of triticale and 55 % of forage legumes. TESSERA predicts
  74,302 grassland parcels against 61,170 present. TerraMind and the U-Net read them mostly as grassland too; the U-Net predicts no parcel of fallow, dry pulses, triticale or forage legumes.
- **The permanent crops overlap.** TESSERA reads 27 % of olive and 29 % of orchards as grassland, 23 % of vineyards
  as orchards and 12 % of olive as orchards.

### Why Portugal is hard: parcel size and the species mix

Test parcels by labelled pixels in the test chips (`figures/<CC>/parcel_size.md`; Germany's computed from
`transfer_de`'s fits into `figures/DE/`). A parcel clipped at a test block's edge counts small:

| | Median pixels per parcel | Under 20 px (0.2 ha) | 20 to 99 px | 100 px or more (1 ha) |
|---|--:|---|---|---|
| Germany | 175 | 6 % of parcels, 0 % of pixels | 26 %, 5 % | 68 %, 95 % |
| Portugal | 21 | 49 %, 4 % | 36 %, 17 % | 16 %, 79 % |
| France | 132 | 12 %, 0 % | 30 %, 6 % | 58 %, 93 % |

**Small parcels explain Portugal's parcel scores falling below its pixel scores.**
- Every model scores worse on small parcels, per pixel as well as per parcel. So their pixels are misread too,
  plausibly because they are mixed with their neighbours', not merely outvoted.
- Per pixel, the parcels of 1 ha or more carry 79 % of Portugal's labelled pixels. Per parcel, half the weight
  falls on parcels under 0.2 ha.
- TESSERA's parcel Macro-F1 at K = 100 % on Portugal's supported species: 0.198 under 20 px, 0.344 from 20 to 99 px,
  0.499 at 100 px or more.

**Size does not explain why Portugal is hard overall.** The species sets differ, so the countries are compared on
the 12 species supported in all three (wheat, barley, oats, triticale, maize, potatoes, dry pulses, forage legumes,
grassland, fallow, vegetables, orchards), on parcels of 1 ha or more (`figures/<CC>/parcel_size_common.md`).
Parcel Macro-F1:

| Arm, K = 100 % | Germany | France | Portugal |
|---|--:|--:|--:|
| TerraMind | 0.730 | 0.657 | 0.362 |
| TESSERA v2 | 0.762 | 0.727 | 0.469 |
| U-Net | 0.681 | 0.609 | 0.328 |

Parcel accuracy on the same parcels, which needs no species list: TESSERA 0.950 in Germany, 0.924 in France and
0.815 in Portugal. Germany's under-20 px class (2,863 parcels over 17 species) is too small for a stable Macro-F1
and is not used.

So even large Portuguese fields of the same species are read far worse. Plausible causes, none tested here:
- **Grassland as the majority sink:** half of the test parcels and of the trainable parcels, with the minor
  arable crops read as it.
- **The overlap of permanent crops** (olive, orchards, vineyards) with each other and with grassland, all with
  sparse, evergreen or partly bare canopies.
- **Sparse labels:** 30 % of Portugal's training pixels are labelled, against 44 % in France and 45 % in Germany,
  so more unlabelled land surrounds each labelled field.

## Analysis

**TESSERA's lead holds at K ≤ 20 % in all four countries, and at every K in the three new ones.**
- Frozen TESSERA v2 leads at every budget in Portugal and France, as in Germany. In all of Estonia at 45 epochs it
  led at K = 20 % and 5 %, and TerraMind led at 100 % (0.661 against 0.618, on the runner's metric).
- Its margin over the U-Net is 0.07 to 0.13 per pixel in France and 0.09 to 0.13 in Portugal. That is the
  difference least likely to be seed noise, though no spread has been measured.
- It also loses the least from K = 100 to 5 % in France (0.10 per pixel).

**Among the other four, France matches Germany at K = 100 % and 5 %.**
- TerraMind is second per pixel at K = 100 %, as in Germany; per parcel it ties Prithvi and the U-Net (0.534 to
  0.537).
- At K = 5 % the U-Net from scratch is second and the three token-grid models last, as in Germany.
- At K = 20 % TerraMind is second, 0.031 above the U-Net per pixel; in Germany the U-Net was 0.008 ahead of it.
  Both gaps are single fits.
- In France the collapse is steeper than in Germany: TerraMind and THOR lose 0.30 per pixel from K = 100 to 5 %.
- It is not the checkpoint alone: their best validation epochs at K = 5 % are still 0.06 to 0.08 below the U-Net's
  checkpoint.
- TerraMind and THOR lose the minor species entirely; Prithvi keeps a little of some (soy 0.29, durum wheat
  0.30, triticale 0.27 per parcel). The U-Net and TESSERA keep more of each. A plausible cause, not tested here:
  the token-grid decoders train 53 M parameters on 4,231 parcels, TESSERA's MLP 0.2 M.

**Portugal compresses everything but TESSERA.**
- At K = 5 % the token-grid models and the U-Net lie within 0.006 of each other per pixel; at 100 % within 0.05.
- With most minor crops read as grassland by every model, the scores are set by the five large classes, which all
  models map comparably. TESSERA is the only one ahead of the pack.

**Per parcel, the token-grid models lose the most, as in Germany.**
- In France, TESSERA's parcel score is 0.02 to 0.03 below its pixel score, the U-Net's 0.03 to 0.06 and the
  token-grid models' 0.04 to 0.10.
- In Portugal all models lose 0.07 to 0.12, set by the share of small parcels rather than by the architecture.

**For the transfer plan,** these are the home scores of two more country models, one in the Mediterranean zone:
- **The species sets are the plan's own** (15 and 21), so the in-country cells of the country matrix are scored on
  them.
- **Portugal's low home score is the denominator of every loss into Portugal.** The plan's loss is 1 − score /
  home score of the test set's own model, with the absolute drop beside it (decision 15). With Portugal's home
  score at 0.46 or below per pixel, the same absolute drop gives a larger loss into Portugal than into France or
  Germany, so the absolute drop matters most there.

## Caveats

- **One draw and one seed per cell.** Differences under about 0.03 are not established: most of Portugal's
  differences among the four non-TESSERA models, and TerraMind against the U-Net at K = 100 % in France. The plan's
  final run has three seeds.
- **The checkpoint criterion decides the token-grid models**, as in Germany. In France at K = 5 % their best epoch
  would still not reach the U-Net.
- **The causes of Portugal's difficulty are not tested.** The size split and the shared-species comparison rule
  out parcel size as the whole explanation; the grassland sink, the permanent-crop overlap and the sparse labels
  are read off the confusions and counts, not isolated.
- **Group-only labels are ignored** rather than learned with the plan's two-level loss: 1.45 % of Portugal's
  labelled pixels and 2.42 % of France's (mostly a bare "legumes" and mixed grains), more than Germany's 0.22 %.
- **Crop-only workflow.** These are the crop-only arms. The two-head workflow (field borders and PRUE from ImageNet as
  the baseline), which answers RQ1.1 and RQ1.2 in the thesis, was not run here.
- **The test sets are the transfer draw's.** The buffer withholds training parcels within 1,600 m of every test block
  of the draw in any country, so that the same model can later be tested on other countries' test sets. It
  withheld 6.2 % of Portugal's training parcels and 2.8 % of France's.
- **Olive in France** is supported on the plan's rule (89 trainable parcels, 258 test parcels in exactly 5 blocks)
  but scores 0 for every model; it lowers France's Macro-F1 by 0.015 to 0.034, in proportion to each score.

## Next steps

- **Cross-country cells.** The three country models (Germany, Portugal, France) tested on each other's test sets
  are the first cells of the country matrix off the diagonal. They need a test-only run of a trained model on
  another chip set, which `run_kshot.py` has no option for yet.
- **Three seeds** for the cells the final matrix uses.
- **Portugal's ceiling.** Whether a two-level loss, the group-only labels, or a grassland-balanced sample raises
  Portugal's home score is a question for the plan, not for this experiment.
- **Checkpoint criterion.** Whether to keep validation loss for the token-grid models is a choice for the whole
  pipeline.

Nothing here is proposed for the main workflow.

## Reproduce

    poetry run python experiments/2026-12-03_transfer_pt_fr/build_chipset.py --country PT --workers 12     # hub, once
    poetry run python experiments/2026-12-03_transfer_pt_fr/build_chipset.py --country FR --workers 12
    poetry run python scripts/run_kshot.py -e experiments/2026-12-03_transfer_pt_fr/experiment.yaml \
        --chips data/eurocrops_chips/PT_2021_transfer_country --arms tessera_v2_medium unet_r18_scratch_s2s1      # hub
    bash scripts/cluster/push_data.sh eurocrops_chips/PT_2021_transfer_country
    TIME=06:00:00 bash scripts/cluster/submit.sh experiments/2026-12-03_transfer_pt_fr/experiment.yaml PT_2021_transfer_country \
        terramind_v1_large_s2s1 thor_v1_large_s2s1 prithvi_eo_v2_600_tl                                          # cluster
    rsync -a --exclude summary.csv utwente-hpc:ExplainedGMF4Agri/results/transfer_pt_fr/PT_2021_transfer_country/ \
        results/transfer_pt_fr/PT_2021_transfer_country/      # keeps the hub's summary.csv, which pull_results.sh would overwrite
    poetry run python scripts/run_kshot.py -e experiments/2026-12-03_transfer_pt_fr/experiment.yaml \
        --chips data/eurocrops_chips/PT_2021_transfer_country --summarise
    F="$PWD/experiments/2026-12-03_transfer_pt_fr/figures"
    poetry run python experiments/2026-12-03_transfer_pt_fr/report.py --chips PT_2021_transfer_country --out "$F/PT"
    poetry run python experiments/2026-12-03_transfer_pt_fr/supported.py --chips PT_2021_transfer_country --out "$F/PT"
    poetry run python experiments/2026-12-03_transfer_pt_fr/parcel_size.py --chips PT_2021_transfer_country --out "$F/PT"
    poetry run python experiments/2026-12-03_transfer_pt_fr/parcel_size.py --chips PT_2021_transfer_country --out "$F/PT" \
        --with DE_2021_transfer_country results/transfer_de/DE_2021_transfer_country \
        --with FR_2021_transfer_country results/transfer_pt_fr/FR_2021_transfer_country
    poetry run python experiments/2026-12-03_transfer_pt_fr/confusions.py --chips PT_2021_transfer_country \
        --arms tessera_v2_medium terramind_v1_large_s2s1 unet_r18_scratch_s2s1 --pct 100 5 --out "$F/PT"

and the same for FR (its shared-species run `--with` DE and PT). Germany's size scores, into `figures/DE/`:

    poetry run python experiments/2026-12-03_transfer_pt_fr/parcel_size.py --chips DE_2021_transfer_country \
        --results results/transfer_de/DE_2021_transfer_country --out "$F/DE"
    poetry run python experiments/2026-12-03_transfer_pt_fr/parcel_size.py --chips DE_2021_transfer_country \
        --results results/transfer_de/DE_2021_transfer_country --out "$F/DE" \
        --with PT_2021_transfer_country results/transfer_pt_fr/PT_2021_transfer_country \
        --with FR_2021_transfer_country results/transfer_pt_fr/FR_2021_transfer_country
