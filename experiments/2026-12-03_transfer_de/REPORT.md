# Germany in country, the transfer plan's country model: report, 4 December 2026

**Answer.** On Germany's 17 species with support, frozen **TESSERA v2 with its per-pixel MLP maps Germany best at
every budget**: Macro-F1 per pixel 0.715, 0.681 and 0.626 at K = 100, 20 and 5 %, and per parcel 0.695, 0.663 and
0.602. It loses the least as labels shrink (0.09 per pixel from 100 to 5 %, against 0.13 for the U-Net and 0.24 to
0.28 for the token-grid models).

- **At K = 100 %, TerraMind ties TESSERA per pixel** (0.711 against 0.715) but not per parcel (0.628 against 0.695).
- **At K = 20 % and 5 %, the three token-grid models fall below the U-Net from scratch**, by up to 0.14 at 5 %.
- **The pattern is Estonia's.** In all of Estonia at 45 epochs, TerraMind led at K = 100 %, TESSERA led at 20 %
  and 5 %, and at 5 % the U-Net was second and the token-grid models last.

Every cell is one draw and one seed, so differences of a few hundredths are not established.

## Setup

| | |
|---|---|
| Question | as in README.md: the frozen GFMs and the U-Net from scratch on Germany's crops at K = 100, 20 and 5 %, labels spread over Germany's labelled land, training and test stratified on the transfer plan's 21 species |
| Arms | the main workflow's crop-only arms (`configs/arms/`), unchanged, less AlphaEarth: TerraMind v1 large and THOR v1 large on S2 + S1 and Prithvi-EO-2.0 600M TL on S2, frozen, each with the 53 M trainable token-grid decoder; TESSERA v2 Medium on S2 + S1, frozen, with the 0.2 M per-pixel MLP; the ResNet-18 U-Net from scratch on S2 + S1 as the baseline |
| Chip set | `DE_2021_transfer_country`: the sample "country DE" of the transfer draw, as whole blocks of 4 x 4 chips. 73 training blocks (1,074 chips), 11 validation (166) and 50 test (695). Split `country_DE__2c05b49c` |
| Labels | the 21 species as classes; the 0.22 % of labelled pixels that name only a group are ignored. 84,726 training parcels, of which 4,630 lie within 1,600 m of a held-out block and are withheld, leaving 80,096 trainable at K = 100 %, 16,027 at 20 % and 4,015 at 5 %. 49,924 test parcels |
| Protocol | K = 100, 20 and 5 % of each class's trainable parcels, draw 0, seed 0, 45 epochs, checkpoint of lowest validation loss |
| Scores | the runner's pixel and parcel Macro-F1 (`figures/tables.md`), and rescored by `supported.py` from the stored predictions on the plan's rule (decision 11): the species with at least 30 trainable parcels and at least 30 test parcels in at least 5 test blocks. That gives **17 species**, the same as the plan's list for "country DE"; soy, buckwheat, olive and vineyards are left out. The same is done for the 9 groups |
| Runs | UT HPC cluster, jobs 871348 to 871352, one arm each, commit `4b288f0`, 4 December 2026. Each job took 1 h 05 to 1 h 23, encoding included; 3.7 GPU hours of fitting in all. No failure |

## Results

### Headline: the supported species

![Macro-F1 on the supported species against K, per pixel and per parcel](figures/supported_curves.png)

Macro-F1 on the 17 supported species, per pixel / per parcel:

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 large, S2 + S1 | 0.711 / 0.628 | 0.566 / 0.523 | 0.427 / 0.390 |
| THOR v1 large, S2 + S1 | 0.667 / 0.595 | 0.548 / 0.488 | 0.410 / 0.374 |
| Prithvi-EO-2.0 600M TL | 0.647 / 0.594 | 0.504 / 0.473 | 0.403 / 0.370 |
| TESSERA v2 Medium + MLP | **0.715 / 0.695** | **0.681 / 0.663** | **0.626 / 0.602** |
| U-Net from scratch | 0.675 / 0.630 | 0.574 / 0.549 | 0.543 / 0.520 |

**TESSERA against the U-Net:** +0.040, +0.107 and +0.083 per pixel and +0.065, +0.114 and +0.082 per parcel.

**TerraMind against the U-Net:** +0.036 at K = 100 %, −0.008 at 20 % and −0.116 at 5 % per pixel. THOR and
Prithvi are below the U-Net at every K.

The token-grid models lose 0.24 to 0.28 per pixel from K = 100 to 5 %, the U-Net 0.13 and TESSERA 0.09.

At the group level (9 groups, all supported) the ranking is the same. Per pixel, TESSERA scores 0.772, 0.740 and
0.699 and the U-Net 0.710, 0.621 and 0.595. TerraMind scores 0.741, 0.610 and 0.516 (`figures/supported.md`).

### The runner's scores

![Test Macro-F1, mIoU and Macro-F1 per parcel against K](figures/kshot_curves.png)

The runner averages over every species that occurs in the test chips or is predicted there. That adds soy and
buckwheat, with a few test parcels each, and any species predicted without being present. Its Macro-F1, per pixel / per parcel:

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 large, S2 + S1 | 0.636 / 0.562 | 0.506 / 0.468 | 0.382 / 0.349 |
| THOR v1 large, S2 + S1 | 0.597 / 0.532 | 0.490 / 0.437 | 0.367 / 0.335 |
| Prithvi-EO-2.0 600M TL | 0.579 / 0.532 | 0.451 / 0.423 | 0.361 / 0.331 |
| TESSERA v2 Medium + MLP | 0.657 / 0.642 | 0.568 / 0.614 | 0.517 / 0.565 |
| U-Net from scratch | 0.620 / 0.575 | 0.514 / 0.491 | 0.493 / 0.470 |

The ranking is the same as on the supported species. These scores are 0.04 to 0.11 lower. Soy and buckwheat, with 3
and 15 test parcels, score near 0, and that accounts for the gap except in TESSERA's case. On every species with a test parcel, `supported.py` reproduces
the runner's score to the third decimal for every arm that predicts no absent species. That checks the rescoring.
TESSERA at K = 20 % and 5 % is the exception: it predicts absent species on a few pixels, which costs it 0.06 in
the runner's pixel score.

### Paired differences

![Paired differences in test Macro-F1](figures/paired_differences.png)

One draw and one seed per cell, so each difference is a single fit and has no spread. The figure shows the
runner's Macro-F1; the differences on the supported species are given above.

### Training dynamics

![Validation loss and Macro-F1 per epoch](figures/validation_curves.png)

The three token-grid models behave as they did in Estonia:

- **Validation loss** bottoms out early, at epochs 5 to 27.
- **Validation Macro-F1** keeps rising to epochs 35 to 44.
- **The checkpoint gives up validation Macro-F1.** It is kept at the loss minimum, which costs 0.01 to 0.08 against
  the best epoch: TerraMind 0.569 against 0.613 at K = 100 %, Prithvi 0.419 against 0.494 at K = 20 %.
- **At K = 20 % and 5 %** their validation loss climbs steadily after the minimum while Macro-F1 still improves. The
  decoders grow more confident on the pixels they get wrong.

TESSERA's loss is flat and lowest throughout, and its checkpoint is within 0.01 to 0.04 of its best epoch. The U-Net's
loss falls for most of the run, and its checkpoint lies at epochs 30 to 44.

### Per class

![Per-class test F1, each GFM minus the U-Net](figures/per_class_f1.png)

The figure shows per-pixel F1 differences against the U-Net, species ordered by training parcels.

Per-species F1 per parcel at K = 5 %, on the supported species with at least 10 training parcels drawn:

| Species | Training parcels | TerraMind | THOR | Prithvi | TESSERA v2 | U-Net |
|---|--:|--:|--:|--:|--:|--:|
| grassland | 1,917 | 0.91 | 0.88 | 0.90 | 0.96 | 0.94 |
| maize | 660 | 0.86 | 0.84 | 0.86 | 0.96 | 0.95 |
| wheat | 403 | 0.75 | 0.72 | 0.73 | 0.88 | 0.87 |
| barley | 256 | 0.71 | 0.62 | 0.69 | 0.87 | 0.82 |
| rye | 165 | 0.67 | 0.65 | 0.68 | 0.81 | 0.79 |
| triticale | 97 | 0.16 | 0.28 | 0.02 | 0.47 | 0.53 |
| rapeseed | 97 | 0.80 | 0.72 | 0.78 | 0.97 | 0.92 |
| potatoes | 84 | 0.59 | 0.54 | 0.63 | 0.84 | 0.78 |
| sugar beet | 79 | 0.77 | 0.67 | 0.74 | 0.93 | 0.89 |
| fallow | 54 | 0.00 | 0.00 | 0.00 | 0.17 | 0.00 |
| orchards | 49 | 0.00 | 0.00 | 0.00 | 0.14 | 0.00 |
| forage legumes | 47 | 0.07 | 0.07 | 0.03 | 0.42 | 0.13 |
| vegetables | 34 | 0.00 | 0.00 | 0.00 | 0.27 | 0.24 |
| oats | 31 | 0.00 | 0.00 | 0.00 | 0.51 | 0.44 |
| dry pulses | 26 | 0.35 | 0.37 | 0.22 | 0.73 | 0.54 |

Durum wheat (8 parcels drawn) and sunflower (5) are left blank. All K are in `figures/supported.md`.

- **The common crops hold up for every model.** Grassland, maize, the main cereals, rapeseed and the root crops
  stay above 0.5 even at K = 5 %.
- **The token-grid models lose the minor species.** At K = 5 % they score F1 = 0 on oats, fallow, orchards and
  vegetables, which have 31 to 54 training parcels each. TESSERA keeps something of each, and the U-Net keeps
  oats and vegetables.
- **Three species are weak for every model, even at K = 100 %:**
  - durum wheat is read as wheat: TESSERA labels 89 % of its test parcels wheat, TerraMind 83 %;
  - orchards are read as grassland (TESSERA 89 %, TerraMind 71 %);
  - fallow is mostly read as grassland, with the rest spread over maize and barley.

  Durum wheat counts as a supported species, so it lowers every model's supported Macro-F1 by 0.02 to 0.04.

## Analysis

**TESSERA's lead under scarcity is the clearest result, and it repeats Estonia.**
- In all of Estonia at 45 epochs, frozen TESSERA v2 also led at K = 5 %, with the U-Net second and the token-grid
  models last (CLAUDE.md, the main workflow's grid).
- Germany has the same order at K = 5 %, and TESSERA leads at 20 % as well. That holds on another country's crops,
  with another species list, and with a fifth of Estonia's training chips (1,074 against 4,898) but a similar
  number of trainable parcels (80,096 against 86,909).
- TESSERA's margin over the U-Net, about 0.08 to 0.11 at K ≤ 20 %, is the result least likely to be seed noise,
  though no spread has been measured yet.
- Its margin over the token-grid models at K = 5 % is 0.20 to 0.22, which is larger still.

**The token-grid models' collapse at low K is partly the checkpoint.** At K = 20 % and 5 %, TerraMind's and
Prithvi's validation Macro-F1 at the last epoch is 0.03 to 0.06 above the epoch the loss criterion keeps; THOR's
is −0.01 to 0.02. Even at the best epoch, though,
they stay below the U-Net at 5 %: TerraMind's best validation Macro-F1 is 0.418, against the U-Net's 0.445. A
different checkpoint criterion would narrow the gap but not reverse it. This is the open choice that moves the
numbers, as in Estonia (pipeline.md section 10).

**Per parcel, the token-grid models lose the most.**
- TESSERA's parcel score is 0.02 below its pixel score; the U-Net's is 0.02 to 0.05 below.
- The token-grid models' parcel scores are 0.03 to 0.08 below their pixel scores. A plausible cause, not tested here: their
  predictions are decoded from 160 m tokens and may blur across field edges, so a parcel's majority vote picks up
  its neighbours' classes.
- On the runner's scores TESSERA looks higher per parcel than per pixel at K = 20 % and 5 %. That comes from the
  class set, not the vote: its pixel score includes the absent species it predicts on a few pixels, each at
  F1 = 0, and the parcel vote removes them. On a fixed class set it is lower per parcel, like every arm (0.627
  against 0.614 at 20 %, 0.572 against 0.565 at 5 %, every species with a test parcel).
- This matches the parcel experiment on Estonia (`experiments/2026-10-16_parcel_metric`).

**For the transfer plan,** this is the home score of the German country model:
- **The baseline is now in place** for the denominator of the loss (decision 15).
- **The species set is the plan's own:** the 17 supported species agree with `crop_classes_support.csv`, so the
  in-country cell of the country matrix is scored on them.

## Caveats

- **One draw and one seed per cell.** Differences under about 0.03 (TerraMind against TESSERA at K = 100 % per pixel,
  THOR against Prithvi) are not established. The plan's final run has three seeds.
- **Germany is three states.** EuroCrops has 2021 labels for Brandenburg, North Rhine-Westphalia and Lower Saxony
  only, so "Germany" means the north German plain and the Rhineland.
- **The checkpoint criterion decides the token-grid models at low K,** as above.
- **Group-only labels are ignored rather than learned with the plan's two-level loss.** That is harmless here (0.22 %
  of labelled pixels), but it is not the plan's design for Lithuania.
- **Crop-only workflow.** These are the crop-only arms. The two-head workflow (field borders and PRUE from ImageNet as
  the baseline), which answers RQ1.1 and RQ1.2 in the thesis, was not run here.
- **The test set is the transfer draw's.** The buffer withholds training parcels within 1,600 m of every test block of
  the draw in any country, so that the same model can later be tested on other countries' and zones' test sets. It
  withheld 5.5 % of the training parcels.

## Next steps

- **Portugal and France** (`experiments/2026-12-03_transfer_pt_fr`) are the next home scores. Their 10 m arms are
  done and their token-grid arms are queued on the cluster.
- **Cross-country cells.** The German model on Portugal's and France's test sets, and the reverse, are the first
  cells of the country matrix off the diagonal. They need a test-only run of a trained model on another chip set,
  which `run_kshot.py` has no option for yet.
- **Three seeds** for the cells the final matrix uses.
- **Checkpoint criterion.** Whether to keep validation loss for the token-grid models is a choice for the whole
  pipeline, not for this experiment.

Nothing here is proposed for the main workflow.

## Reproduce

    poetry run python experiments/2026-12-03_transfer_de/build_chipset.py --workers 16                       # hub, once
    bash scripts/cluster/push_data.sh eurocrops_chips/DE_2021_transfer_country
    bash scripts/cluster/submit.sh experiments/2026-12-03_transfer_de/experiment.yaml DE_2021_transfer_country   # TIME=06:00:00
    bash scripts/cluster/pull_results.sh transfer_de DE_2021_transfer_country
    poetry run python experiments/2026-12-03_transfer_de/report.py --chips DE_2021_transfer_country
    poetry run python experiments/2026-12-03_transfer_de/supported.py --chips DE_2021_transfer_country
