# Parcel calibration and MC-dropout uncertainty: TESSERA v2 and PRUE, Estonia 2021

3 December 2026. Two-head workflow cells at K = 100 %, all 34,610 test parcels of `EE_2021_rev` (1,475 chips),
temperatures fitted on the 17,421 validation parcels (769 chips). Nothing retrained.

## The answer

1. **Overall, both models are already calibrated per parcel.** Uncalibrated parcel ECE is 0.015 for TESSERA and
   0.013 for PRUE, both slightly *under*confident. Temperature scaling (T = 0.96 and 0.98, a slight sharpening)
   brings TESSERA to 0.011 and leaves PRUE at 0.013; the intervals overlap, and Brier and NLL do not move at the
   third decimal.
2. **The overall figure hides opposite errors that one temperature cannot fix.** Parcels predicted as grassland
   (56 % of all parcels) are overconfident by 0.03; most crop classes are underconfident by 0.05 to 0.23
   (potatoes -0.21 to -0.23, rye -0.18 to -0.20, spring wheat -0.18 to -0.20). Parcels under 0.5 ha (14 % of the parcels) are
   overconfident by 0.13 to 0.15; parcels over 5 ha underconfident by about 0.04. Temperature scaling makes the
   small parcels slightly worse. Crops the models never predict (orchards, fresh vegetables) go to grassland with
   a mean confidence of 0.64 to 0.79: **confidently wrong**.
3. **MC dropout gives a usable per-parcel uncertainty, but in Estonia it adds nothing to the softmax.**
   Misclassified parcels have a median aleatoric uncertainty 3.2 to 3.3 times and a median epistemic one 3.4 to
   4.0 times that of correct ones, yet
   `1 - confidence` finds them at least as well (AUROC 0.842 against 0.831 for the epistemic part, TESSERA;
   0.837 against 0.813, PRUE). Epistemic and aleatoric uncertainty rank the parcels almost alike (Spearman
   0.91 to 0.93). MC averaging makes calibration slightly worse (ECE 0.024 and 0.019, more underconfident).
4. **How the dropout masks are drawn decides whether MC dropout works per parcel.** With PyTorch's default, an
   independent mask per pixel, the noise averages out over a parcel's pixels: the median epistemic uncertainty is
   about 47 times smaller and finds the errors far worse (AUROC 0.71). One mask per pass, shared by every pixel (one
   sampled network per pass), is the correct form for a parcel. 30 passes suffice (Spearman 0.992 against 50).

Both models behave alike throughout; TESSERA is no worse calibrated than the network trained on the raw imagery.
This matches Lehmann et al. (2026): in-domain, GFM and non-GFM encoders are equally calibrated. Whether
epistemic uncertainty earns its place should be judged under shift (transfer), where it is meant to act.

## Setup

| Item | Value |
|---|---|
| Models | `results/2026-11-09_borders_all_arms/EE_2021_rev/{tessera_v2_medium,unet_b7_s2s1}/P100_draw0_seed0/best.pt`: frozen TESSERA v2 Medium + PRUE's U-Net; PRUE's U-Net from ImageNet on S2 + S1 |
| Pixel to parcel | soft vote: mean pixel softmax over the parcel's labelled pixels (the D28 pixels), pooled over the chips of the partition |
| Calibration | one temperature per model on the parcel vector, fitted by NLL on the validation parcels; the class never changes |
| MC dropout | the crop head's dropout (0.2, 0.2 and 0.2 for TESSERA, 0.2, 0.2 and 0.1 for PRUE), 50 passes, one channel mask per layer and pass shared by every pixel; per-pixel masks run beside it |
| Scores | ECE (15 bins, each parcel once), area-weighted ECE, class-wise ECE, Brier, NLL, confidence minus accuracy; 95 % intervals from 1,000 bootstraps of the 127 test blocks; AUROC for error detection, AURC |
| Chain check | passed: TESSERA 99.86 % of pixels, 99.89 % of parcels, parcel Macro-F1 0.6211 (= `results.json`); PRUE 99.92 %, 99.93 %, 0.6290 (0.6289) |
| Runtime | hub A4000: TESSERA 114 min (the encoder on the composites), PRUE 20 min |

The soft vote agrees with the D28 hard vote on 98.95 % (TESSERA) and 99.07 % (PRUE) of the parcels, and scores
a slightly higher parcel Macro-F1 (0.6234 against 0.6211; 0.6320 against 0.6290).

## Figures

### Reliability diagrams, uncalibrated and calibrated

![Parcel reliability diagrams](figures/01_reliability_parcels.png)

Accuracy per confidence bin (bars), the gap to the bin's mean confidence (hatched), and the parcels per bin
(below, log scale). All six panels lie on the diagonal within a few points. Where the bars rise above the
diagonal the parcels are underconfident: both models in the middle bins, uncalibrated. Temperature scaling
closes most of TESSERA's gap; MC dropout widens it.

![Reliability curves overlaid](figures/02_reliability_overlay.png)

The four versions on one axis per model. They differ by less than the bootstrap interval in most bins.

![Pixel against parcel](figures/03_pixel_vs_parcel.png)

Pixels are slightly overconfident (ECE 0.025 and 0.024); the parcel soft vote is slightly underconfident (0.015
and 0.013). Averaging over a parcel lowers the confidence a little while the majority makes the class more often
right.

### Where calibration fails

![Subgroups](figures/10_subgroups.png)

Left: each predicted class, its mean confidence against the share of its parcels that really are the class.
Grassland sits below the diagonal (overconfident) and carries 56 % of the parcels, so it dominates the overall
ECE; nearly every crop sits above it (underconfident), most of all potatoes, rye, spring wheat and clover.
Right: confidence minus accuracy by parcel size. Small parcels are overconfident by 0.13 to 0.15, large ones
underconfident; one temperature moves all parcels the same way and cannot correct both.

### MC dropout uncertainty

![Correct against misclassified](figures/04_uncertainty_correct_vs_wrong.png)

Aleatoric (left) and epistemic (right) uncertainty of correct and misclassified parcels. Both separate the two
groups (aleatoric medians 0.38 against 1.25 nats for TESSERA; epistemic 0.0075 against 0.025), with a wide
overlap. On average the epistemic part is 38 to 44 times smaller than the aleatoric one.

![Accuracy-rejection](figures/05_accuracy_rejection.png)

Accuracy of the parcels kept when the most uncertain are set aside. All four scores lie close together and well
below the oracle; `1 - confidence` is on top or level with the best. Rejecting the most uncertain 20 % raises
accuracy from 0.81 to 0.89 (TESSERA) and 0.81 to 0.90 (PRUE).

![By class](figures/06_by_class.png)

Per reference class: error rate, mean aleatoric and mean epistemic uncertainty. The classes the models never get
right (orchards, fresh vegetables, dried pulses, alfalfa) do not carry the highest uncertainty: their parcels are
read as grassland or green legumes with confidence 0.6 to 0.8. Potatoes and fresh vegetables carry the highest
epistemic uncertainty, winter rapeseed and grassland the lowest.

![By size](figures/07_by_size.png)

Parcels under 0.5 ha are wrong 38 % of the time against 14 to 17 % above, and carry the highest uncertainty of
both kinds.

![MC variants](figures/08_mc_variants.png)

The two ways of drawing masks. Per-pixel masks give a median epistemic uncertainty of 0.0002 nats against 0.0097
for shared masks, and an AUROC for error detection of 0.71 against 0.81 to 0.83.

![Maps, TESSERA](figures/09_maps_tessera_v2_medium.png)

![Maps, PRUE](figures/09_maps_unet_b7_s2s1.png)

Three test chips per model, each parcel one value: correct or not (by the MC mean), temperature-scaled
confidence (dark: low), and the aleatoric and epistemic uncertainty of MC dropout (dark: high). Many
misclassified parcels are dark in all three, but some are pale: confidently wrong, as the per-class figure
explains. The two uncertainty maps look alike because in Estonia the aleatoric part is almost the whole
uncertainty and the two rank the parcels alike; note the scales, about 0 to 2.3 nats for the aleatoric part against about 0.002 to 0.1 for the epistemic one.

## Tables

Full tables in [figures/tables.md](figures/tables.md); the main ones:

| Model | version | T | ECE | ECE, area-weighted | Brier | NLL | confidence - accuracy |
|---|---|---|---|---|---|---|---|
| TESSERA v2 | uncalibrated | | 0.015 [0.011, 0.022] | 0.048 [0.039, 0.056] | 0.279 | 0.642 | -0.015 |
| TESSERA v2 | temperature-scaled | 0.957 | 0.011 [0.008, 0.017] | 0.037 [0.029, 0.045] | 0.278 | 0.642 | -0.003 |
| TESSERA v2 | MC dropout | | 0.024 [0.016, 0.031] | 0.057 [0.049, 0.065] | 0.279 | 0.644 | -0.024 |
| PRUE | uncalibrated | | 0.013 [0.010, 0.019] | 0.044 [0.035, 0.053] | 0.275 | 0.639 | -0.010 |
| PRUE | temperature-scaled | 0.980 | 0.013 [0.009, 0.019] | 0.039 [0.031, 0.048] | 0.274 | 0.639 | -0.004 |
| PRUE | MC dropout | | 0.019 [0.014, 0.025] | 0.054 [0.045, 0.063] | 0.275 | 0.640 | -0.018 |

| Model | score | AUROC, error detection | AURC |
|---|---|---|---|
| TESSERA v2 | 1 - confidence (temperature-scaled) | 0.842 | 0.059 |
| TESSERA v2 | total entropy (MC) | 0.836 | 0.060 |
| TESSERA v2 | aleatoric (MC) | 0.835 | 0.060 |
| TESSERA v2 | epistemic (MC) | 0.831 | 0.060 |
| PRUE | 1 - confidence (temperature-scaled) | 0.837 | 0.058 |
| PRUE | total entropy (MC) | 0.831 | 0.059 |
| PRUE | aleatoric (MC) | 0.831 | 0.059 |
| PRUE | epistemic (MC) | 0.813 | 0.063 |

## Analysis

**Why the models are calibrated overall.** Both were trained with cross-entropy on whole chips, and the
checkpoint was chosen on validation; the soft vote then averages many pixels, which tempers the slight pixel
overconfidence into slight parcel underconfidence. The ECE near 0.013 is real but is mostly the calibration of
grassland, which is half of the test parcels.

**Why one temperature is not enough.** The miscalibration has two structures, by class and by size, of opposite
sign. Grassland is the default class the models fall back to: crops they cannot separate (orchards, fresh
vegetables, green legumes, clover, potatoes) are absorbed into it, so a grassland prediction is right less often
than its confidence says. The crops that survive are predicted only when the signal is clear, and are right more
often than their confidence says. Small parcels have few pixels, many of them mixed at the border, and a soft
vote over fewer than 50 pixels is less reliable than its confidence. A calibrator that depends on the predicted
class (vector scaling) and on the parcel's size is the direct remedy, and the validation parcels are enough to
fit it.

**What MC dropout adds.** In Estonia, little. Dropout sits only in the crop head, after a frozen encoder and a
trained U-Net, so the sampled networks differ only in the last two layers: their disagreement follows the
softmax's own doubt (epistemic and aleatoric uncertainty correlate at 0.91 to 0.93), and the test parcels come
from the same country and year as the training parcels, where epistemic uncertainty has nothing extra to see.
The decomposition is still valid and costs nothing beyond 30 passes of a small head, and its epistemic part is
the quantity that should grow under transfer.

**How the three uncertainties relate.** The total uncertainty is the aleatoric plus the epistemic part. The
epistemic part is a median 2.1 % of the total for TESSERA and 2.2 % for PRUE (95th percentile 4.5 and 5.4 %), so
aleatoric and total rank the parcels identically (Spearman 1.000), and the total is practically the entropy of
one network without MC (Spearman 0.999 and 0.998), the same information as `1 - confidence`. The epistemic part
is what MC dropout adds beyond one network, and it is not a substitute for the total: of two misclassified TESSERA parcels, a 6.7 ha one the
model cannot read (every pass spread over many crops, top class about 0.15) has the highest total uncertainty
of the test partition and an epistemic one at the 98th percentile, while a 4.9 ha one the passes mostly call
green legumes, at a top probability swinging from 0.37 to 0.83, has the highest epistemic and a total at the
93rd percentile. The aleatoric part says how ambiguous the parcel's signal is to every sampled network (the
first parcel), the epistemic part how much the sampled networks disagree (the second); each parcel carries its
calibrated confidence and both parts.

**The two mask variants.** Gal and Ghahramani's MC dropout samples one network per pass. Applied to a parcel,
that network must score all its pixels; PyTorch's per-element masks instead give every pixel its own network,
and averaging 100 pixels then averages 100 networks, which shrinks the spread by about the number of pixels.
The per-pixel variant is the right one for per-pixel uncertainty and the wrong one for a parcel. Shared masks
are consistent with how the head was trained: the head is a stack of 1 x 1 convolutions, so each pixel's mask
has the same distribution under both variants and every pixel's MC prediction is unchanged; only the correlation
of the masks across pixels differs, and with it the parcel-level quantity.

## Caveats

- One country and one year, in-domain: the test blocks are spatially separate but drawn from the same population
  as the training chips. Calibration and the value of epistemic uncertainty under shift are not tested here.
- One draw and one seed per model, K = 100 % only.
- The temperature is fitted on the validation partition, which also chose the checkpoint. With one parameter
  and 17,421 parcels the effect is small, but it is not zero.
- ECE with equal-width bins counts each parcel once; small parcels are 14 % of the parcels but a far smaller
  share of the area. Area-weighted ECE (0.04 to 0.05) is reported beside it.
- `1 - confidence` is scored on the errors of the temperature-scaled soft vote, the MC scores on the errors of
  the MC mean; the two error sets differ by a few hundred parcels, which matters when the AUROC gap is 0.01.
- MC dropout covers the crop head only; delineation confidence is not addressed.
- Parcels are the declared parcels, not the fields the border head draws.

## Next steps

1. **Class- and size-aware calibration**: vector scaling on the parcel log-probabilities, and a temperature that
   depends on the parcel's pixel count, fitted on the validation parcels; scored with the same diagrams and the
   per-class and per-size breakdown.
2. **Under shift, with no fit**: apply the same two Estonian models to Latvian chips (`LV_2021`, exported on the
   same grid with S1; its own 20-class scheme shares 15 classes with Estonia's by name, 16 with spring and summer
   rapeseed), scored on the parcels of the shared classes. Calibration fitted in Estonia, tested in Latvia: does
   it hold, and does the epistemic part now separate errors better than the softmax? Latvia still needs a block
   split, and S1 covers about 11,500 of its chips.
3. **For Phase 3**: the per-parcel table (`test_parcel_table.csv`: class, calibrated confidence, second class,
   aleatoric and epistemic uncertainty) is ready to feed the report's context document.
