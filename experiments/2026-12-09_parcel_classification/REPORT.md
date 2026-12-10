# Parcel classification on mean-pooled frozen features: report, 10 December 2026

**Answer.**
- **Comparing the two routes on the same arm, classifying each parcel once beats segmenting and voting for TESSERA, AlphaEarth and the raw bands.**
  - The question: is it better to classify each parcel once, from the average of its features, or to segment it pixel by pixel and take a majority vote?
  - TESSERA v2 rises from 0.602, 0.574 and 0.502 (vote) to 0.661, 0.625 and 0.573 (parcel head, mean of three seeds) at K = 100, 20 and 5 %.
  - AlphaEarth rises by 0.03 to 0.07.
  - The three token-grid models fall instead, by up to 0.11; THOR ties at 100 %.
- **Ranking all arms under the same parcel head, the raw monthly S2 + S1 bands come second, tied with TESSERA except at 5 %.**
  - An MLP on the parcel average of the raw bands reaches 0.646, 0.607 and 0.537. That beats every crop-only segmentation vote, TESSERA's included.
  - TESSERA is ahead of the raw bands by 0.015, 0.018 and 0.036. Only the 5 % gap is clearly larger than the seed spread, so frozen TESSERA adds about 0.04 over raw bands only when labels are scarce.
  - AlphaEarth sits 0.08 to 0.10 below the raw bands at every K.
  - The token-grid models sit 0.10 to 0.24 below the raw bands. Their rows reflect a parcel head that overfits on 49,000 to 61,000 inputs per parcel and the 140 to 160 m token size, not the encoders alone.
- **How sure:** one draw and three seeds per cell, so the seed range is training noise only, not an interval.

## Setup

| | |
|---|---|
| Question | As in [README.md](README.md): one crop prediction per parcel, from the parcel average of each arm's frozen features, against the crop-only workflow's segmentation and per-parcel majority vote |
| Arms | TerraMind v1 large and THOR v1 large (S2 + S1, four cached layers, 4 × 12 months × 1,024 = 49,152 inputs per parcel); Prithvi-EO-2.0 600M TL (S2, 4 × 12 × 1,280 = 61,440); TESSERA v2 Medium (128-d); AlphaEarth v1 (64-d); raw monthly S2 + S1 composites (168 values), the baseline. Only the input differs; the head is the crop-only per-pixel MLP (512, 256), with the crop-only squeeze of each token layer to 768 features first |
| Chip set | `EE_2021_rev`, split `blocks4_buf1600_seed0__6b0eb4cb`: 4,898 / 769 / 1,475 chips; 86,909 / 17,421 / 34,610 parcels with labelled pixels (training without the buffer parcels) |
| Protocol | K = 100, 20 and 5 % (86,909, 17,390 and 4,354 training parcels, the crop-only workflow's draw 0); seeds 0, 1 and 2; 45 epochs; checkpoint of lowest validation loss; cross-entropy per parcel; AdamW, lr 1e-3, weight decay 0.05, batch 32; inputs standardised on training parcels; test scored with the core `score_parcels` |
| Runs | UT HPC, jobs 884637 to 884642, one per arm, all `COMPLETED` with exit 0 on 10 December 2026: 12 min (raw bands) to 98 min (TESSERA, including its raster cache); token-grid arms 43 to 48 min, each encoding every chip once. TerraMind and THOR ran at commit `6fc28ef`, the other four at `0653afb`, which adds only another experiment's folder (`git diff 6fc28ef 0653afb` is empty over `src/`, `configs/`, `scripts/` and this folder). A pilot of all 54 cells ran on `EE_2021_rev_mini` before |

The reference is the crop-only grid at 45 epochs (`results/kshot/EE_2021_rev/`, seed 0, draw 0), re-voted per parcel from
its stored predictions. **Both routes score the same parcels against the same reference:** for every arm and K, all
34,610 test parcels are in both, none in only one, and the reference crop agrees on every parcel (`figures/tables.md`,
last line).

**Where the parcel outline enters.** The head and the vote both need the parcel raster at test time. The head
averages features inside the outline before classifying; the vote classifies every pixel without the outline, then
counts the decisions inside it. So the comparison is fair in what each sees. The head, however, gives no pixel map
and needs declared parcels: it answers the setting where declarations exist (IACS, the EuroCrops benchmarks, the
paper), not the panoptic setting of RQ1.1, where the fields themselves must be found.

## Results

### Every arm under the same head

![Test Macro-F1 per parcel against K, every arm under the same classification head](figures/ranking.png)

Mean of seeds 0 to 2, with the range over seeds as the band. Test Macro-F1 per parcel:

| Arm | K = 100 % | 20 % | 5 % | Minus raw bands, 100 / 20 / 5 % |
|---|---|---|---|---|
| TESSERA v2 Medium | **0.661** (0.651 to 0.666) | **0.625** (0.616 to 0.629) | **0.573** (0.567 to 0.582) | +0.015 / +0.018 / +0.036 |
| Raw S2 + S1 (baseline) | 0.646 (0.642 to 0.649) | 0.607 (0.590 to 0.620) | 0.537 (0.524 to 0.553) | 0 |
| AlphaEarth v1 | 0.549 (0.542 to 0.556) | 0.513 (0.503 to 0.523) | 0.457 (0.439 to 0.474) | −0.097 / −0.094 / −0.080 |
| TerraMind v1 large | 0.545 (0.540 to 0.552) | 0.467 (0.453 to 0.489) | 0.328 (0.304 to 0.371) | −0.101 / −0.140 / −0.209 |
| Prithvi-EO-2.0 600M | 0.521 (0.516 to 0.527) | 0.413 (0.375 to 0.435) | 0.300 (0.294 to 0.311) | −0.125 / −0.194 / −0.237 |
| THOR v1 large | 0.520 (0.514 to 0.530) | 0.445 (0.430 to 0.453) | 0.312 (0.277 to 0.335) | −0.126 / −0.162 / −0.225 |

The figure shows three tiers:
- **Top:** TESSERA and the raw bands. Their seed ranges touch at 100 % and overlap at 20 %; at 5 % they are apart, TESSERA above by 0.036.
- **Middle:** AlphaEarth, flatter in K than the raw bands and the token-grid models.
- **Bottom:** the token-grid models, which lose the most as K falls.

Accuracy and kappa per parcel follow the same order (TESSERA 0.813 / 0.736, raw bands 0.808 / 0.725 at 100 %).

### Classifying once against segmenting and voting

![Per arm, the classification head against the crop-only majority vote](figures/parcel_by_k.png)

![Head minus vote per arm and K](figures/difference.png)

| Arm | Head, mean of seeds, 100 / 20 / 5 % | Crop-only vote | Head minus vote | Two-head workflow's crop vote |
|---|---|---|---|---|
| TESSERA v2 Medium | 0.661 / 0.625 / 0.573 | 0.602 / 0.574 / 0.502 | +0.059 / +0.051 / +0.071 | 0.621 / 0.594 / 0.566 |
| AlphaEarth v1 | 0.549 / 0.513 / 0.457 | 0.484 / 0.455 / 0.425 | +0.065 / +0.058 / +0.032 | 0.520 / 0.488 / 0.457 |
| Raw S2 + S1 against the U-Net from scratch | 0.646 / 0.607 / 0.537 | 0.553 / 0.520 / 0.446 | +0.093 / +0.087 / +0.091 | 0.629 / 0.596 / 0.550 |
| TerraMind v1 large | 0.545 / 0.467 / 0.328 | 0.583 / 0.515 / 0.381 | −0.038 / −0.048 / −0.053 | 0.531 / 0.442 / 0.251 |
| THOR v1 large | 0.520 / 0.445 / 0.312 | 0.516 / 0.491 / 0.349 | +0.004 / −0.046 / −0.037 | 0.507 / 0.463 / 0.282 |
| Prithvi-EO-2.0 600M | 0.521 / 0.413 / 0.300 | 0.535 / 0.472 / 0.409 | −0.014 / −0.059 / −0.109 | 0.513 / 0.425 / 0.277 |

The bar chart shows seed 0 as the bar and the range over the three seeds as the line. The crop-only reference is one
fit, so the difference carries the head's seed spread only.
- **TESSERA, AlphaEarth and the raw bands:** every seed is above the vote, in every cell. The smallest margin is AlphaEarth at 5 %, with seeds from +0.014 to +0.050.
- **Token-grid models:** below zero in eight of nine cells. THOR at 100 % ties.
- **Two-head workflow (last column, same 34,610 parcels and 20 classes):** TESSERA's parcel head beats that workflow's crop vote at 100 and 20 % (+0.04, +0.03) and ties it at 5 % (+0.007). The raw bands tie PRUE from ImageNet at 100 and 20 % (+0.017, +0.011) and trail it by 0.013 at 5 %. AlphaEarth gains 0.03 at 100 and 20 % and ties at 5 % (0.000).

### By parcel size

![Macro-F1 per parcel by parcel area, head solid, vote dashed](figures/size_bins.png)

Seed 0, head / vote, in five area bins (4,795, 4,203, 5,682, 8,647 and 11,283 test parcels):

| Arm, K | < 0.5 ha | 0.5 to 1 ha | 1 to 2 ha | 2 to 5 ha | > 5 ha |
|---|---|---|---|---|---|
| Raw bands, 100 % | 0.430 / 0.229 | 0.534 / 0.418 | 0.574 / 0.506 | 0.663 / 0.627 | 0.753 / 0.727 |
| TESSERA, 100 % | 0.451 / 0.369 | 0.523 / 0.528 | 0.569 / 0.578 | 0.660 / 0.659 | 0.750 / 0.748 |
| TESSERA, 5 % | 0.364 / 0.302 | 0.485 / 0.415 | 0.511 / 0.474 | 0.558 / 0.516 | 0.675 / 0.589 |
| TerraMind, 100 % | 0.177 / 0.231 | 0.314 / 0.440 | 0.441 / 0.510 | 0.597 / 0.651 | 0.736 / 0.774 |

- **The gain is in small parcels.** At 100 % the raw-band head gains 0.20 below 0.5 ha and 0.03 above 5 ha; TESSERA gains 0.08 below 0.5 ha and nothing above 1 ha.
- **TESSERA at 5 % also gains in large parcels** (+0.09 above 5 ha). That is where its crop-only reference is weakest (Caveats).
- **The token-grid gap is in small parcels too.** Above 5 ha, TerraMind's head (0.736) nearly reaches the raw bands (0.753); below 0.5 ha it reaches 0.177 against 0.430.

### Per class

![F1 per class, head minus crop-only vote](figures/per_class_difference.png)

Seed 0, F1 head / vote, for the classes that move most (test parcels in brackets):

| Arm, K | Potatoes (661) | Fresh vegetables (337) | Orchards (172) | Rye (287) | Peas (805) | Grassland (17,107) |
|---|---|---|---|---|---|---|
| Raw bands, 100 % | 0.65 / 0.20 | 0.16 / 0.00 | 0.38 / 0.00 | 0.75 / 0.69 | 0.87 / 0.81 | 0.90 / 0.88 |
| Raw bands, 5 % | 0.55 / 0.00 | 0.15 / 0.00 | 0.21 / 0.00 | 0.58 / 0.59 | 0.80 / 0.77 | 0.88 / 0.86 |
| TESSERA, 100 % | 0.65 / 0.46 | 0.31 / 0.00 | 0.36 / 0.00 | 0.72 / 0.76 | 0.83 / 0.85 | 0.91 / 0.89 |
| TESSERA, 5 % | 0.59 / 0.33 | 0.29 / 0.00 | 0.16 / 0.00 | 0.44 / 0.19 | 0.78 / 0.78 | 0.89 / 0.86 |
| TerraMind, 100 % | 0.28 / 0.18 | 0.04 / 0.00 | 0.00 / 0.00 | 0.66 / 0.74 | 0.76 / 0.84 | 0.87 / 0.88 |

- **Most of the head's gain sits in three classes of small fields: potatoes, fresh vegetables and orchards.** At K = 100 and 5 %, where the votes were recomputed, no crop-only vote of any arm gets a single fresh-vegetable or orchard parcel right; the parcel head gets 0.15 to 0.38 F1 on them for TESSERA and the raw bands.
- **The large and common classes barely move.** Grassland, winter wheat and winter rapeseed shift by 0.04 at most, for any arm.
- **The token-grid heads lose on rye, spring wheat and peas,** where their crop-only decoders were good.

### Training dynamics

![Validation loss and Macro-F1 per parcel per epoch, seed 0, dots at the checkpoint](figures/validation_curves.png)

Checkpoint epochs over seeds 0/1/2, and the best validation Macro-F1 any epoch reached (seed 0):

| Arm | Checkpoint epochs, 100 / 20 / 5 % | Validation F1 at checkpoint / at best, 100 % | 5 % | Head size |
|---|---|---|---|---|
| TerraMind v1 large | 3/2/2, 2/2/4, 3/2/2 | 0.568 / 0.568 | 0.364 / 0.444 | 39.47 M |
| THOR v1 large | 3/4/4, 3/4/4, 3/4/3 | 0.524 / 0.537 | 0.315 / 0.422 | 39.47 M |
| Prithvi-EO-2.0 600M | 3/2/3, 2/1/3, 2/2/2 | 0.537 / 0.537 | 0.309 / 0.431 | 48.90 M |
| TESSERA v2 Medium | 10/9/24, 5/6/8, 5/2/4 | 0.662 / 0.676 | 0.601 / 0.608 | 0.20 M |
| AlphaEarth v1 | 17/25/22, 9/9/10, 3/6/9 | 0.549 / 0.563 | 0.434 / 0.472 | 0.17 M |
| Raw S2 + S1 | 25/35/44, 7/9/10, 10/6/9 | 0.658 / 0.661 | 0.569 / 0.569 | 0.22 M |

- **The token-grid heads memorise their training parcels.**
  - Their training loss falls to 0.02 to 0.44 by epoch 45, and their validation loss is lowest at epochs 1 to 4, then climbs to 1.2 to 2.3.
  - At K = 100 % their validation F1 also collapses in the last epochs (THOR to 0.38 at epoch 45). That comes after every checkpoint and changes nothing in the test scores.
- **The small heads stay stable.** TESSERA, AlphaEarth and the raw bands keep a flat validation F1 for 30 epochs or more, and their checkpoint is within 0.02 of their best epoch, with two exceptions: the raw bands at 20 % (0.594 against 0.638 for seed 0, which is why seed 0 is the lowest of the three there) and AlphaEarth at 5 % (0.434 against 0.472).

## Analysis

**1. Classifying each parcel once is a stronger crop reading than voting over a segmentation, for the 10 m embeddings
and the raw bands.**
- **The gain holds across arms and K, and it concentrates where the segmentation route was weakest:** parcels under 1 ha and the small-field classes (potatoes, fresh vegetables, orchards). No vote got a single fresh-vegetable or orchard parcel right at K = 100 or 5 %.
- **The 10 m rows are the clean comparison.** TESSERA and AlphaEarth use the same MLP in both routes; what changes is whether the pixels are averaged before the classifier or the decisions after it, and whether the loss counts parcels or pixels.
- **The parcel loss weighs each parcel equally, as parcel Macro-F1 does.** The pixel loss lets large fields dominate, so the segmentation route learns small-field classes poorly.
- **Averaging the embedding over a parcel also removes pixel noise and mixed border pixels.** This design cannot tell how much each of the two contributes (Next steps).

**2. Under the same head, frozen TESSERA adds little over the raw bands when labels are plentiful, and about 0.04 when
they are scarce.**
- **At 100 and 20 % the gap (0.015, 0.018) is inside the band treated as a tie in the other reports.** At 5 % (0.036) it is clear of the seed spread.
- **A light classifier on raw parcel time series is the standard baseline for frozen embeddings,** and here it is a strong one. The encoder pays only when labels are scarce.
- **The crop-only workflow hid this,** because its baseline was a U-Net from scratch: its vote (0.553 at 100 %) is 0.09 below the same raw bands under a parcel MLP.
- **For the paper, a parcel-level classifier on raw bands is the baseline** a frozen-embedding claim has to beat.

**3. AlphaEarth's 64-d embedding holds less crop information than the 168 raw values.**
- It is 0.08 to 0.10 below the raw bands at every K, though flatter in K than every arm but TESSERA.
- The parcel head lifts it over its own crop-only vote, so the earlier gap to TESSERA (0.12 per parcel at 100 %) narrows only a little (0.11).

**4. The token-grid rows say little about the encoders. Two explanations remain, and this design cannot separate them.**
- **The checkpoint is not the cause.** At their best validation epoch the token-grid heads still sit 0.09 to 0.12 below the raw bands at 100 % (0.537 to 0.568 against 0.661) and 0.13 to 0.15 below at 5 % (0.422 to 0.444 against 0.569).
- **The head overfits.**
  - The squeeze of four layers of 12,288 (or 15,360) inputs to 768 each holds about 38 M (or 47 M) of the head's 39 M (or 49 M) weights.
  - In the crop-only decoder the same squeeze is shared across every token of 4,898 chips. Here it gets one training example per parcel: 86,909 at 100 %, 4,354 at 5 %. It memorises them within a few epochs.
- **The tokens are coarse.**
  - A 160 m token covers 2.56 ha, so a parcel of 1 ha is averaged from a bilinear blend of the one to four tokens around it, and those also describe its neighbours. The size bins fit this: the token-grid heads come close to the raw bands above 5 ha and fall far below them under 1 ha.
  - The crop-only decoder, which sees the same tokens, may learn to read sub-token layout from the token channels. A parcel average cannot.

**For the thesis.**
- **Crop type with declared parcels:** read it from a parcel classifier, not from a vote over a segmentation map. Here that classifier is 0.05 to 0.07 better for TESSERA.
- **The panoptic setting of RQ1.1** still needs the segmentation route, since the fields must be found first. The parcel head could then classify each field the border head proposes, a design not yet tested.

## Caveats

- **One draw, three seeds.** The ranges are training noise for a fixed draw and fixed features, not intervals. Differences under about 0.01 to 0.02 are treated as ties.
- **The crop-only reference is one fit at its lowest validation loss**, and its own validation pixel F1 says how far it sits from its best epoch. Read these per arm, as direction only:
  - **U-Net from scratch and AlphaEarth:** checkpointed at or near their best (U-Net 0.625 at its best at 100 %; AlphaEarth at 5 % at its best). Their gains are not a checkpoint effect.
  - **TESSERA:** at 100 % and 20 % within 0.013 of its best. At 5 % it was checkpointed at epoch 5, at 0.515 against a best of 0.558. Up to about 0.04 of its +0.071 at 5 % may come from that early checkpoint.
  - **Token-grid models:** checkpointed at epochs 8 to 15, 0.02 to 0.08 below their best (TerraMind at 5 %: 0.428 against 0.505). A reference at its best would be stronger, so their head minus vote deficits are understated, not overstated.
- **Loss weighting and feature averaging are confounded** (Analysis 1).
- **The baseline row compares different models.** The raw bands go to an MLP, while the crop-only baseline is a ResNet-18 U-Net trained end to end. Only the 10 m rows compare the same classifier on pixels and on parcel means.
- **The head needs declared outlines.** It gives no pixel map and does not apply to finding fields (Setup).
- **No flip and rotation augmentation**, unlike the crop-only fits. The parcel vectors are computed once per chip.
- **Token-grid features are stretched bilinearly before averaging.** Area-weighted token pooling, or the last layer only, were not tried.

## Next steps

- **Token-grid arms with a small head.** Refit only the three token-grid arms on the saved parcel features, with a linear probe or a squeeze of about 64 per layer, at K = 100 %, seed 0, minutes per fit, on the hub.
  - If parcels above 5 ha reach the raw bands' level and those under 1 ha stay low, the token size is the cause.
  - If every size bin rises, the head was.
  - This changes the four-layer head agreed for this run, so it waits for the user.
- **Separate loss weighting from averaging.** Refit the 10 m arms and the raw bands on the saved features with each parcel weighted by its pixel count, which recreates the pixel loss's weighting.
- **Intervals.** Repeated draws with bootstrap intervals, as for the main workflow, before any of these differences enter the thesis or the paper.
- **The main workflow.** Whether a parcel classification stage joins it is a separate decision of the user. If it does, the 10 m arms and the raw bands carry over as they are; the token-grid arms need the first step settled.

## Reproduce

    poetry run pytest -q experiments/2026-12-09_parcel_classification/test_pooling.py
    ssh -n utwente-hpc 'cd ~/ExplainedGMF4Agri && TIME=0-12:00:00 bash scripts/cluster/submit.sh experiments/2026-12-09_parcel_classification/experiment.yaml EE_2021_rev'
    bash scripts/cluster/pull_results.sh 2026-12-09_parcel_classification EE_2021_rev
    poetry run python experiments/2026-12-09_parcel_classification/report.py --chips EE_2021_rev

The parcel vectors are kept in `results/2026-12-09_parcel_classification/EE_2021_rev/<arm>/features/` (13 GB for
TerraMind and THOR, 16 GB for Prithvi, under 60 MB for the others), on the cluster and the hub.
