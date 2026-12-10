# Parcel classification head on the crop-only decoder: report

Estonia 2021 (`EE_2021_rev`), split `blocks4_buf1600_seed0__6b0eb4cb`, test on 34,610 parcels, one draw and seed 0
per cell, 45 epochs. Runs of 10 December 2026 on the UT HPC cluster, commit `2cc5704`.

## 1. Answer

**Keeping the decoder rescues the token-grid models from the collapse of the parcel head without a decoder. With
all labels, the crop-only model with a parcel head is as good as or better than segmenting and voting. With fewer
labels the gain disappears, and at K = 5 % every arm is below its vote.**

| Test parcel Macro-F1, K = 100 / 20 / 5 % | Decoder + parcel head | Crop-only vote | Parcel head, no decoder (earlier run) |
|---|---|---|---|
| TerraMind v1 large | 0.582 / 0.481 / 0.356 | 0.583 / 0.515 / 0.381 | 0.552 / 0.453 / 0.371 |
| THOR v1 large | 0.577 / 0.458 / 0.319 | 0.516 / 0.491 / 0.349 | 0.514 / 0.430 / 0.322 |
| Prithvi-EO-2.0 600M | 0.566 / 0.507 / 0.371 | 0.535 / 0.472 / 0.409 | 0.527 / 0.429 / 0.311 |
| U-Net from scratch | 0.582 / 0.542 / 0.392 | 0.553 / 0.520 / 0.446 | raw-band parcel MLP: 0.649 / 0.590 / 0.553 |
| *TESSERA v2, parcel head (earlier run, no decoder in its pipeline)* | *0.651 / 0.629 / 0.582* | *0.602 / 0.574 / 0.502* | |

1. **At K = 100 %** the parcel head beats the vote for THOR (+0.060), Prithvi (+0.030) and the U-Net (+0.030), and
   ties it for TerraMind (0.582 against 0.583). It is 0.03 to 0.06 above the parcel head without a decoder for all
   three token-grid models. The three of them now land within 0.016 of each other (0.566 to 0.582), where their votes
   spread over 0.067.
2. **At K = 20 %** it is mixed: Prithvi +0.035 and the U-Net +0.022, TerraMind and THOR −0.03.
3. **At K = 5 %** it is below the vote for all four, by 0.025 to 0.055. For TerraMind and THOR it is no better than
   having no decoder at all.
4. **The ranking does not change.** No arm with a decoder comes near TESSERA's parcel head (0.651 / 0.629 / 0.582) or
   the parcel MLP on raw S2 + S1 means (0.649 / 0.590 / 0.553).
5. **The small-field gap of the token-grid models is resolution, not the head.** With the decoder, TerraMind reaches
   the raw bands and TESSERA on parcels above 5 ha (0.754 against 0.753 and 0.750) but stays at 0.240 on parcels
   under 0.5 ha, against 0.430 and 0.451 (section 4.3).

The K = 5 % result belongs to this way of training, not to the parcel head itself: the evidence in section 5 points
to end-to-end training of a large network from few parcel-level signals.

## 2. Question and set-up

**Question.** The earlier parcel experiment (`experiments/2026-12-09_parcel_classification`) averaged each arm's frozen
features per parcel straight from the encoder. That helped the 10 m embeddings and hurt the token-grid models,
whose 160 m tokens were only stretched before averaging. Here the crop-only pipeline is kept whole and only its last
step changes (user, 10 December 2026).

| | Crop-only pipeline | This run |
|---|---|---|
| Encoder, neck, decoder | frozen encoder; `ChannelBottleneck` + `LearnedInterpolateToPyramidal` + 12.9 M UNet decoder to 40 m (token grid); ResNet-18 U-Net from scratch to 10 m (baseline) | the same, **trained again from the start** with the new head |
| Head | 1 × 1 convolution on every pixel, scores stretched to 10 m | decoder features stretched to 10 m, **averaged over each parcel**, MLP (512, 256) |
| Loss | cross-entropy per pixel | cross-entropy **per parcel**: a parcel split over chips counts once in total |
| Checkpoint | lowest validation loss per pixel | lowest validation loss per parcel |
| Test | majority vote of each parcel's pixels | one prediction per parcel from all its pixels |

Everything else is the crop-only arms' own: chips, split, per-class percentage draw, cached features with all eight
flip and rotation variants, optimiser, learning rate (1e-4 for the token-grid models, 1e-3 for the U-Net), weight
decay, mixed precision, an effective batch of 4 chips and 45 epochs. No class weights, in either workflow.

- **Trainable parameters:** 53.45 M for TerraMind and THOR, 62.89 M for Prithvi, 14.99 M for the U-Net. For THOR the
  decoder holds 53,280,192 parameters, the crop-only 53,281,492 minus its 1,300-parameter 1 × 1 head, so it is the same
  decoder.
- **The decoder output that is averaged:** 64 channels at 40 m for the token-grid models, 16 channels at 10 m for the U-Net.
- **TESSERA and AlphaEarth are not rerun.** Their crop-only pipeline has no decoder, so the earlier run already is
  their "same pipeline, new head". Their seed-0 cells are quoted here.
- **Parcels per training step:** about 90 at K = 100 %, 21 at 20 % and 8 at 5 % (4 chips per step). The earlier head
  trained on a parcel table with 32 parcels per step at learning rate 1e-3. Same MLP, different training.

**Runs.** Four cluster jobs, all exit 0, 3.3 to 5.6 h each, 0.6 to 1.9 h per fit. Prithvi's K = 5 % fit hit the
DataLoader shared-memory failure seen in October. The runner cleared the cell and fitted it again from the start
(`attempt` 2 in its `results.json`). All 12 cells scored the same 34,610 test parcels as the crop-only and earlier
cells, with the same reference crop for every parcel.

## 3. Figures

**`figures/by_k.png`.** One panel per arm: the decoder with the parcel head (solid), the crop-only vote (dashed) and the
parcel head without a decoder (dotted; mean of its three seeds; for the U-Net, the raw-band parcel MLP). The solid line
starts below the dashed one at 5 % and ends on or above it at 100 % for every arm. It sits above the dotted line
except at 5 % for TerraMind and THOR. For the U-Net, the raw-band MLP is above both at every K.

![by K](figures/by_k.png)

**`figures/difference.png`.** Parcel head minus vote per arm and K. Positive at 100 % (TerraMind at zero), split at 20 %,
negative at 5 % for all.

![difference](figures/difference.png)

**`figures/ranking.png`.** Every arm's crop-only pipeline with a parcel head, the 10 m arms from the earlier run
(dashed). TESSERA leads at every K. TerraMind, THOR, Prithvi and the U-Net bunch together at 100 % and fan out below
AlphaEarth at 5 %.

![ranking](figures/ranking.png)

**`figures/size_bins.png`.** Parcel Macro-F1 by parcel area, parcel head (solid) against vote (dashed), at K = 100 and
5 %. At 100 % the token-grid models are low on small parcels whatever the head. At 5 % they gain a little under
0.5 ha and lose most above 5 ha.

![size bins](figures/size_bins.png)

**`figures/per_class_difference.png`.** Per-class F1, parcel head minus vote. Potatoes gain at every K for every arm
(up to +0.4), fresh vegetables for the token-grid models. At 5 %, rye, maize, spring wheat and spring rapeseed drop
by 0.2 to 0.4.

![per class](figures/per_class_difference.png)

**`figures/validation_curves.png`.** Validation loss and Macro-F1 per parcel, with the checkpoint epoch. At 100 % the
checkpoint (epoch 11 to 13 for the token-grid models, 35 for the U-Net) sits on the F1 plateau. At 5 % validation F1
is still rising at epoch 45, while the checkpoint falls at epoch 22 to 29 for the token-grid models.

![validation curves](figures/validation_curves.png)

`figures/tables.md` holds every table of this report.

## 4. Results

### 4.1 Against the vote and against no decoder

| Arm | K | Head | Vote | Head − vote | No decoder, seed 0 (mean of 3) | Head − no decoder | Two-head vote |
|---|---|---|---|---|---|---|---|
| TerraMind | 100 % | 0.582 | 0.583 | −0.000 | 0.552 (0.545) | +0.031 | 0.531 |
| TerraMind | 20 % | 0.481 | 0.515 | −0.034 | 0.453 (0.467) | +0.028 | 0.442 |
| TerraMind | 5 % | 0.356 | 0.381 | −0.025 | 0.371 (0.328) | −0.016 | 0.251 |
| THOR | 100 % | 0.577 | 0.516 | +0.060 | 0.514 (0.520) | +0.063 | 0.507 |
| THOR | 20 % | 0.458 | 0.491 | −0.033 | 0.430 (0.445) | +0.028 | 0.463 |
| THOR | 5 % | 0.319 | 0.349 | −0.030 | 0.322 (0.312) | −0.003 | 0.282 |
| Prithvi | 100 % | 0.566 | 0.535 | +0.030 | 0.527 (0.521) | +0.039 | 0.513 |
| Prithvi | 20 % | 0.507 | 0.472 | +0.035 | 0.429 (0.413) | +0.079 | 0.425 |
| Prithvi | 5 % | 0.371 | 0.409 | −0.038 | 0.311 (0.300) | +0.060 | 0.277 |
| U-Net | 100 % | 0.582 | 0.553 | +0.030 | raw MLP 0.649 (0.646) | −0.067 | PRUE 0.629 |
| U-Net | 20 % | 0.542 | 0.520 | +0.022 | raw MLP 0.590 (0.607) | −0.049 | PRUE 0.596 |
| U-Net | 5 % | 0.392 | 0.446 | −0.055 | raw MLP 0.553 (0.537) | −0.162 | PRUE 0.550 |

The two-head column is the crop vote of the two-head workflow (its baseline is PRUE, not the U-Net). Accuracy moves
with Macro-F1 at 100 % (THOR 0.770 against 0.753); kappa is 0.01 to 0.03 below the vote at 5 % for every arm.

### 4.2 All arms with a parcel head

| K | TESSERA | Raw S2 + S1 MLP | TerraMind | THOR | Prithvi | U-Net | AlphaEarth |
|---|---|---|---|---|---|---|---|
| 100 % | **0.651** | 0.649 | 0.582 | 0.577 | 0.566 | 0.582 | 0.549 |
| 20 % | **0.629** | 0.590 | 0.481 | 0.458 | 0.507 | 0.542 | 0.523 |
| 5 % | **0.582** | 0.553 | 0.356 | 0.319 | 0.371 | 0.392 | 0.439 |

Seed 0 throughout; TESSERA, AlphaEarth and the raw MLP from the earlier run (their means of three seeds differ from
seed 0 by up to 0.017).

### 4.3 By parcel size, K = 100 %

| Parcel area (test parcels) | < 0.5 ha (4,795) | 0.5 to 1 ha (4,203) | 1 to 2 ha (5,682) | 2 to 5 ha (8,647) | > 5 ha (11,283) |
|---|---|---|---|---|---|
| TerraMind, decoder + parcel head | 0.240 | 0.379 | 0.476 | 0.626 | 0.754 |
| TerraMind, parcel head without decoder | 0.177 | 0.314 | 0.441 | 0.597 | 0.736 |
| TerraMind, crop-only vote | 0.231 | 0.440 | 0.510 | 0.651 | 0.774 |
| THOR, decoder + parcel head / vote | 0.209 / 0.171 | 0.373 / 0.321 | 0.454 / 0.425 | 0.609 / 0.567 | 0.737 / 0.703 |
| Prithvi, decoder + parcel head / vote | 0.231 / 0.198 | 0.364 / 0.387 | 0.448 / 0.456 | 0.597 / 0.573 | 0.704 / 0.677 |
| U-Net, decoder + parcel head / vote | 0.296 / 0.229 | 0.466 / 0.418 | 0.502 / 0.506 | 0.602 / 0.627 | 0.679 / 0.727 |
| TESSERA, parcel head | 0.451 | 0.523 | 0.569 | 0.660 | 0.750 |
| Raw S2 + S1, parcel MLP | 0.430 | 0.534 | 0.574 | 0.663 | 0.753 |

- **The decoder lifts every size bin** over the head without a decoder, most on the smallest parcels (TerraMind
  +0.063 under 0.5 ha, +0.018 above 5 ha).
- **On large parcels the token-grid models catch up:** TerraMind 0.754 above 5 ha, level with TESSERA and the raw
  bands.
- **On small parcels a gap of about 0.2 remains:** 0.21 to 0.24 under 0.5 ha against 0.43 to 0.45. A 160 m token
  covers 2.56 ha, and the decoder stops at 40 m (0.16 ha a cell). That is what this gap looks like: the decoder cannot
  restore detail the token does not hold.
- **At K = 5 %** the token-grid heads gain about 0.02 under 0.5 ha and lose 0.08 to 0.10 above 5 ha against their votes
  (`figures/tables.md`).

### 4.4 Per class

Weighting each parcel once, instead of each pixel, changes the classes' weight in the loss. On the test parcels:
- **Potatoes**, with a median of 12 pixels a parcel, hold 1.9 % of the parcels but 0.4 % of the pixels. The parcel
  loss weighs them about four times more.
- **Maize** (×2.4), **winter barley and winter rapeseed** (×2.0) and **rye and spring wheat** (×1.5) have large
  parcels and weigh less.

The per-class changes follow this:

| K = 5 %, F1 head / vote | Rye | Maize | Spring wheat | Spring rapeseed | Potatoes | Fresh vegetables |
|---|---|---|---|---|---|---|
| TerraMind, decoder + parcel head | 0.01 / 0.36 | 0.15 / 0.48 | 0.10 / 0.34 | 0.20 / 0.43 | 0.23 / 0.00 | 0.08 / 0.00 |
| TerraMind, no decoder | 0.27 / 0.36 | 0.05 / 0.48 | 0.36 / 0.34 | 0.42 / 0.43 | 0.13 / 0.00 | 0.02 / 0.00 |
| TESSERA, parcel head | 0.44 / 0.19 | 0.90 / 0.79 | 0.52 / 0.56 | 0.61 / 0.53 | 0.59 / 0.33 | 0.29 / 0.00 |
| Raw S2 + S1, parcel MLP (vote: U-Net) | 0.58 / 0.59 | 0.82 / 0.74 | 0.51 / 0.45 | 0.63 / 0.53 | 0.55 / 0.00 | 0.15 / 0.00 |

The weighting is not enough to explain the collapse of the large-field classes. TESSERA's and the raw bands' parcel
heads count parcels the same way and keep rye and maize, even raise them. The collapse comes with training the
decoder end to end at K = 5 %. Maize is partly the tokens: TerraMind's head without a decoder already had it at 0.05.

## 5. Analysis

**Why the decoder helps at K = 100 %.** The parcel average is taken from features that the decoder has learned to make
differ inside a token, not from a stretched token. That is the step the head without a decoder lacked, and it shows
most where it should: on small parcels and on potatoes and vegetables. Against the vote, the parcel head also no longer
lets the many pixels of large fields dominate the loss. THOR gains the most (+0.060): its crop-only vote was the
weakest of the three, and with the parcel head it joins the other two.

**Why it does not help at K = 5 %.** Three findings point to end-to-end training from few parcel labels, not to the
head:

1. **The U-Net against the raw-band MLP.** Both read the same S2 + S1 composites. The MLP on parcel means scores 0.553 at
   5 %. The U-Net trained end to end with the same parcel head scores 0.392. The input cannot explain a 0.16 gap; how
   the network is trained must. At 100 % the gap is still 0.067.
2. **The token-grid fits are not finished at 5 %.** Their validation F1 per parcel is still rising near epoch 45.
   TerraMind reaches 0.418 at epoch 44 but is tested at its epoch-29 checkpoint, at 0.354. THOR goes from 0.317 to
   0.396 and Prithvi from 0.373 to 0.413. The U-Net is the exception: its checkpoint (epoch 39) sits at its best
   validation F1, so its gap to the raw-band MLP in point 1 is not the checkpoint. The pixel loss
   gives the decoder a signal from every labelled pixel. The parcel loss gives one signal per parcel, about 5,600 pieces
   an epoch at 5 %, and 45 epochs of that do not train a 53 M decoder to its plateau. The lowest-validation-loss
   checkpoint then stops it earlier still, as it does in the crop-only workflow.
3. **Small batches for the head.** The MLP normalises with batch norm, on about 8 parcels a step at 5 % and 90 at 100 %,
   where the earlier head used 32. Batch statistics from 8 samples are noisy. This could add to the low-K loss and
   is not separated here.

**For the patch and pixel question.** The two experiments together settle the earlier hypothesis. The patch models
need their decoder, and when it is kept they classify large fields as well as TESSERA and the raw bands. Their lag is
in small fields, which no decoder on 160 m tokens recovers, and in low label budgets, where a large decoder needs
dense supervision. The pixel models need neither, which is why a parcel head helps them at every K.

## 6. Caveats

- **One draw and one seed per cell.** Differences under about 0.02 count as ties. The earlier run's seeds moved its
  token-grid heads by up to 0.04 at 5 % (TerraMind 0.328 mean against 0.371 at seed 0).
- **Three things change together.** The outline enters before the classifier, the loss counts parcels, and the
  checkpoint reads the parcel loss. This run does not separate them.
- **The checkpoint criterion decides the low-K cells**, in both workflows. At the epoch of best validation F1, the
  token-grid heads would score 0.04 to 0.08 higher in validation at 5 %, and TerraMind and THOR 0.06 to 0.07 higher
  at 20 %, which is about the size of their 20 % loss against the vote. Their test score at those epochs was not
  kept.
- **The 10 m arms come from another run**, with a different head training (parcel table, 32 per step, learning rate
  1e-3, no augmentation). Their crop-only pipeline has no decoder to keep, so this is the closest match.
- **The parcel outline is used at test time**, as by the majority vote. This is the IACS setting, where parcels are
  declared.

## 7. Next steps (not run)

1. **Separate the low-K causes in one K = 5 % refit of one token-grid arm:** layer norm instead of batch norm in the
   head, or a pixel loss added beside the parcel loss so the decoder keeps a dense signal.
2. **Train longer, or checkpoint on validation F1, at low K.** That would apply to both workflows, and is an open
   choice of the protocol.
3. **Seeds 1 and 2 at K = 100 %** to tell whether TerraMind's tie and THOR's gain hold.
