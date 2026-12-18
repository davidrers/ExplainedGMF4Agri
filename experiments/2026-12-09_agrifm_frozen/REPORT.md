# Frozen AgriFM as a token-grid arm: report, 10 December 2026

**Answer.** Frozen AgriFM reaches **0.581 test Macro-F1 per pixel and 0.515 per parcel** on all of Estonia at
K = 100 %, with the same decoder as the other token-grid arms. In the ranking it sits beside Prithvi-EO-2.0 (0.580 / 0.535) and THOR
(0.594 / 0.516). It falls clearly below TerraMind (0.661 / 0.583), TESSERA v2 (0.618 / 0.602) and the U-Net
trained from scratch (0.616 / 0.553). The tie with Prithvi, the only other arm that also sees Sentinel-2 alone,
rests on one class. Prithvi does not learn potatoes at all (F1 0.001). Over the other 19 classes AgriFM averages
0.576 against Prithvi's 0.611, and per parcel it is 0.020 below Prithvi even with potatoes counted. This is one
draw and one seed, so differences of 0.01 to 0.02 are within the noise. The 0.03 to 0.08 gaps to TerraMind,
TESSERA and the baseline are not. On this evidence AgriFM gives the main workflow nothing that its arms do not
already provide. The ranking above is per pixel with all labels, the one setting where frozen
TerraMind leads. Per parcel at K = 100 %, and at K = 20 and 5 %, frozen TESSERA v2 leads and the U-Net is
usually second (`docs/phase1/results_estonia/REPORT.md`).

## Setup

| | |
|---|---|
| Question | Does frozen AgriFM, given the token-grid decoder, map Estonia's crops as well as the main workflow's token-grid arms? (README.md) |
| Arm | `agrifm_s2`: AgriFM's Sentinel-2 stem and Video Swin backbone, 87.7 M parameters, frozen and loaded strictly from the released checkpoint. Input: the twelve monthly composites in ten bands, under AgriFM's statistics. Each of its four stage outputs (40, 80, 160 and 320 m, temporal tokens on channels) feeds a 1 x 1 projection of 1.45 M parameters into the token-grid UNet decoder (12,869,376) and head (1,300); 14.3 M parameters are trainable. Trained end to end with the encoder frozen |
| Reference | The main workflow's six arms at the same cell, `results/kshot/EE_2021_rev/*/P100_draw0_seed0` (45 epochs, 16 October 2026), read without being refitted. All seven cells share the chip manifest (SHA-256 `6ecaae27...`), the split, the 20 classes and the 34,610 test parcels |
| Chip set | `EE_2021_rev`, split `blocks4_buf1600_seed0__6b0eb4cb`: 4,898 training, 769 validation, 1,475 test chips; 86,909 training parcels; 34,610 test parcels |
| Protocol | K = 100 %, draw 0, seed 0, 45 epochs, checkpoint of lowest validation loss; the token-grid arms' training settings (AdamW, lr 1e-4, weight decay 0.05, head dropout 0.1, cross-entropy, effective batch 4, D4 augmentation, 16-bit mixed precision) |
| Run | UT HPC, job 884660, commit `0653afb`; 1 h 11 min wall time, of which 1.11 h was fitting; peak GPU memory 2.0 GB; no feature cache. It ran without failure. A pilot on `EE_2021_rev_mini` on the hub (0.115 Macro-F1 on 9 test chips) and the gate checks of `check_agrifm.py` came first (README) |

## Results

### Headline

![Test Macro-F1 per pixel and per parcel at K = 100 %](figures/macro_f1.png)

| Arm | Input | Pixel Macro-F1 | mIoU | Pixel accuracy | Parcel Macro-F1 | Parcel kappa | Checkpoint epoch |
|---|---|---|---|---|---|---|---|
| **AgriFM** | S2, 10 bands | **0.581** | **0.471** | **0.772** | **0.515** | **0.650** | **24** |
| TerraMind v1 large | S2 + S1 | 0.661 | 0.570 | 0.830 | 0.583 | 0.698 | 13 |
| THOR v1 large | S2 + S1 | 0.594 | 0.490 | 0.790 | 0.516 | 0.650 | 7 |
| Prithvi-EO-2.0 600M TL | S2, 6 bands | 0.580 | 0.479 | 0.792 | 0.535 | 0.661 | 7 |
| TESSERA v2 Medium + MLP | S2 + S1 | 0.618 | 0.515 | 0.788 | 0.602 | 0.709 | 34 |
| AlphaEarth v1 + MLP | its embedding | 0.523 | 0.410 | 0.738 | 0.484 | 0.637 | 20 |
| U-Net from scratch | S2 + S1 | 0.616 | 0.512 | 0.794 | 0.553 | 0.676 | 32 |

AgriFM is fifth of seven per pixel, a thousandth above Prithvi, and sixth per parcel, a thousandth below THOR.
Its pixel accuracy is below every arm except AlphaEarth. That is the sign of a weaker model on the large
classes, not of a different trade-off between large and small classes.

### Differences

All arms share the same draw, seed and parcels, so each difference is between two single fits.

| AgriFM minus | Pixel Macro-F1 | Parcel Macro-F1 |
|---|---|---|
| TerraMind | -0.080 | -0.068 |
| THOR | -0.013 | -0.001 |
| Prithvi | +0.001 | -0.020 |
| TESSERA v2 | -0.037 | -0.087 |
| AlphaEarth | +0.058 | +0.032 |
| U-Net from scratch | -0.034 | -0.037 |

Within the 0.01 to 0.02 band that earlier experiments treat as a tie, AgriFM ties Prithvi and THOR per pixel,
and ties THOR per parcel. It loses to TerraMind, TESSERA and the baseline both per pixel and per parcel, and it
beats AlphaEarth.

### Training dynamics

![Validation loss and Macro-F1 per epoch](figures/validation_curves.png)

| Arm | Checkpoint epoch / best validation F1 epoch | Validation Macro-F1 at the checkpoint / best epoch / last epoch |
|---|---|---|
| **AgriFM** | **24 / 42** | **0.594 / 0.612 / 0.593** |
| TerraMind | 13 / 28 | 0.659 / 0.676 / 0.667 |
| THOR | 7 / 44 | 0.580 / 0.643 / 0.643 |
| Prithvi | 7 / 33 | 0.586 / 0.639 / 0.623 |
| TESSERA v2 | 34 / 41 | 0.610 / 0.622 / 0.610 |
| AlphaEarth | 20 / 40 | 0.516 / 0.530 / 0.500 |
| U-Net from scratch | 32 / 32 | 0.625 / 0.625 / 0.600 |

AgriFM's validation loss falls to about 0.72 to 0.76 by epoch 10 and then stays flat for the remaining 35
epochs. Prithvi's and THOR's turn upward after epoch 7 to 10, Prithvi's reaching 1.0. AgriFM's validation
Macro-F1 climbs slowly to 0.612 at epoch 42. The checkpoint rule therefore costs AgriFM little: 0.018 of
validation Macro-F1, against 0.053 for Prithvi and 0.063 for THOR. At each arm's best validation epoch, AgriFM
(0.612) is 0.027 below Prithvi (0.639) and 0.031 below THOR (0.643). The ties per pixel are thus partly an
effect of the checkpoint criterion, which costs Prithvi and THOR more than AgriFM. That criterion is one of the
open choices that move the numbers.

### Per class

![Per-class test F1 per pixel, every arm](figures/per_class_f1.png)

![Per-class difference, AgriFM minus the token-grid arms and the baseline](figures/per_class_diff.png)

The colour of the difference figure saturates at ±0.25, so the one extreme cell, potatoes against Prithvi at
+0.68, does not wash out the rest; the values written in are exact.

Some arm learns 18 of the 20 classes; fresh vegetables and orchards are zero for all seven. Of those 18,
AgriFM ranks sixth or seventh of seven on 10: grassland, winter wheat, spring barley, oats, clover, winter
rapeseed, peas, winter barley, rye and spring rapeseed. Its best placings are third on buckwheat and fourth on
legumes harvested green. It beats TerraMind on no class. The largest losses fall on a consistent group, all of
them against every token-grid arm and the baseline:

* **rye**, 0.628 against 0.78 to 0.85, a deficit of 0.15 to 0.22;
* **oats**, 0.482 against 0.56 to 0.69;
* **spring rapeseed**, 0.652 against 0.73 to 0.83;
* **clover**, 0.425 against 0.47 to 0.55, last of all seven arms;
* **spring barley** and **spring wheat**, 0.02 to 0.12 below.

The classes where AgriFM wins against Prithvi are potatoes (+0.68, from Prithvi's collapse to 0.001), maize,
buckwheat, beans and legumes harvested green, the last four by 0.00 to 0.03. AgriFM's own potato F1 (0.679) is
below that of TerraMind, TESSERA, AlphaEarth and the U-Net.

## Analysis

**The tie with Prithvi is Prithvi's anomaly, not AgriFM's strength.** Prithvi is the like-for-like comparison:
both read Sentinel-2 alone (D24), and they share the decoder and training settings. Their pixel Macro-F1
agrees to a thousandth only because Prithvi scores zero on potatoes: had it matched AgriFM's 0.679 there, its
macro mean would be 0.034 higher.
Leave that class out and Prithvi leads by 0.035. On the 17 classes that either arm learns, AgriFM wins 5, four of
them by 0.03 or less. Per parcel, potatoes included, Prithvi still leads by 0.020. AgriFM even reads ten bands
to Prithvi's six, so the gap does not come from spectral input.

**The losses concentrate on crops told apart by when things happen in the season.** Rye against winter wheat,
spring cereals against one another, spring against winter rapeseed, clover against the grass and legume
classes: these depend on sowing, emergence and harvest dates more than on the spectrum at peak growth. The
structural difference between AgriFM and the other token-grid arms lies on exactly that axis. TerraMind, THOR
and Prithvi hand the decoder one feature map per month, twelve stacked on channels. AgriFM's stem groups four
months into one token (January to April, May to August, September to December), and each patch merging then
averages the remaining tokens in pairs. Its 40 m level therefore carries three temporal tokens, its 80 m level
two, and its 160 m and 320 m levels one. This is a hypothesis that fits the pattern. Nothing in this run
isolates it; a probe of the frozen features by month would.

**Pretraining on agriculture did not translate into frozen crop-type features here.** AgriFM's pretraining
target is the land-cover fractions of a whole scene, with cropland as one class of eight (desk study, section
2). It was never trained to tell crop types apart, and its own downstream results all come from fine-tuning.
The gate checks on the pilot already pointed this way. A linear probe of the frozen features beat the same
network with random weights clearly only at 320 m, and the averaged composites matched or beat it at 80 and
160 m. Before the run I expected AgriFM to land below the token-grid arms' 0.58 to 0.66. It landed at 0.581, at
the bottom edge of that range rather than below it, so the warning was only half borne out. The probe ran on 9
test chips and was weak evidence either way.

**The native 40 m level helps the edges a little, if at all.** AgriFM's pyramid has real 40 m and 80 m content,
where the ViT arms upsample 160 m tokens. Its boundary mIoU (0.088) is slightly above TerraMind's (0.083),
Prithvi's (0.084) and THOR's (0.067), and below the 10 m arms' and the baseline's (0.109 to 0.123). The margin
over the ViT arms is small and comes from one fit.

**Cost is not a concern.** Run end to end with the encoder frozen, AgriFM fitted in 1.1 hours on one RTX PRO
6000 with 2 GB of GPU memory and no feature cache. That is comparable to the cached arms. As a frozen arm it is
cheap; it is simply not better.

## Caveats

* **One draw, one seed, one budget.** Differences under about 0.02 are within the spread seen elsewhere in the
  project; no interval is computed. Only K = 100 % was run, as a method check. Lower budgets could order the
  arms differently, as they do for Prithvi and AlphaEarth in the main grid.
* **Checkpoint criterion.** The epoch of lowest validation loss decides the token-grid arms' scores (pipeline.md
  section 10 and the open choices in CLAUDE.md). A Macro-F1 criterion would, on validation, widen AgriFM's gap
  to Prithvi and THOR to about 0.03.
* **Smaller trainable stack.** The decoder and head match the other token-grid arms to the parameter (D21), but
  AgriFM's 1 x 1 projection neck has 1.45 M parameters, against the 40.4 M and 49.8 M of their
  `ChannelBottleneck` and interpolation necks. In total, 14.3 M parameters are trainable against 53.3 to 62.7 M.
  This probably explains part of AgriFM's flat validation loss. Whether a larger neck would raise its score is
  untested; the U-Net baseline, at 14.8 M parameters, shows that this size is not limiting in itself.
* **Not AgriFM's recipe.** The run uses the main workflow's training settings and a frozen encoder. AgriFM's
  authors fine-tune the whole model, with a 2 px stem for 20 m outputs, and none of their published results uses
  frozen features. This experiment measures AgriFM in the main workflow's setting (D29), not at its best.
* **Unconfirmed details of the weights.** The axis order of the stored stem kernel is taken as (frames, rows,
  columns), as in every patch embedding of the released file. The released loading path itself loads nothing
  from the released checkpoint, so there is no reference forward pass to compare against. The strict load,
  pretrained features that differ clearly from random ones, and a result well above AlphaEarth's make a broken
  load unlikely, but do not prove the axis order.
* **Inputs differ from pretraining.** AgriFM saw single-date scenes (16 frames drawn at random from a year,
  apparently not cloud-masked) and here receives cloud-screened monthly medians. Under its own statistics, our
  normalised inputs average about -0.9.

## Next steps

* **Nothing here argues for adding AgriFM to the main workflow.** Adding it would be your decision, on the
  instruction "add to the main workflow", and this result does not support it.
* **Fine-tuned AgriFM**, as an experiment, would test the setting its authors use. The arm exists, so the change is
  small: a copy of the arm with the encoder trainable, as in `experiments/2026-10-15_kshot_finetune`. By the fine-tuning experiment of
  October (`experiments/2026-10-15_kshot_finetune`), the token-grid arms gained about 0.01 in validation when
  fine-tuned, with the test score following the checkpoint, so a large gain would be specific to AgriFM.
* **A temporal probe**, to test the hypothesis above: the same linear probe on the 40 m features of each of
  AgriFM's three temporal tokens, compared with Prithvi's monthly features, on the classes that lose most (rye,
  oats, spring rapeseed). It needs no fit and runs on the hub.
* **Not worth running**: lower budgets, more seeds, or the two-head workflow for AgriFM, unless one of the two
  steps above changes the picture.
