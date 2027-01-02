# Cross-zone transfer and zone models against the EU model: report, 22 December 2026

> **Report of 22 December 2026, TESSERA against the raw bands, restored on 2 January 2027** (text unchanged, from commit 34a31c4).
> Its TESSERA and raw-band results are still valid. Out of date: section 6, the U-Net results and the remarks that the other
> models are not ready. The comparison of all eight models is in [REPORT.md](REPORT.md).

TESSERA v2 at k = 10, 50 and 250 parcels per species against its fair baseline, the raw bands under the same
classifier and training. The report of 18 December (commit 94d939d) had the U-Net at k = 10 as its only baseline; this
version adds the raw bands at every k (section 5) and the first fits of the corrected rerun of the other arms
(section 6: 7 of 360 fits, TerraMind's EU model only). TESSERA's own results are unchanged. Figures: `figures_raw/` for
the new sections, `figures_transfer/` and `figures_tessera_unet/` for the others.

## Answer

- **TESSERA against the raw bands.** With everything but the input equal, TESSERA scores higher at every k: 0.406,
  0.460 and 0.512 against 0.317, 0.391 and 0.470 for the zones' own models (k = 10, 50, 250), and 0.380, 0.407 and
  0.460 against 0.259, 0.313 and 0.393 for the EU model. On the same draw and zone it is ahead in 79 of 81 own-model
  comparisons and in all 81 of the EU model. The lead shrinks as labels grow. On average TESSERA with 50 parcels per
  species does about as well as the raw bands with 250.
- **TESSERA also transfers better.** Between climate groups it loses 0.23 to 0.27 of the target's own score, the raw
  bands 0.41 to 0.42; within a group 0.11 to 0.14 against 0.18 to 0.21. At k = 50 and 250 the absolute drop is smaller
  too (between groups 0.115 and 0.131 against 0.162 and 0.194). At k = 10 the absolute drops are close.
- **Cross-zone transfer (Q2).** A TESSERA zone model used in another zone keeps most of its value when the two zones
  share a climate group, and loses more when they do not. The mean loss against the target zone's own model is 0.11
  to 0.14 within a group and 0.23 to 0.27 between groups (k = 10, 50, 250). Part of that gap is the cold zone 24,
  which lies only in between-group pairs and is the weakest zone. Without it, between-group pairs lose 0.19 to 0.22,
  about 1.6 times the within-group loss, and the contrast holds for 6 or 7 of the 8 other source zones. The costly
  direction is subtropical to temperate (0.23 to 0.28); between the three temperate zones (17, 20, 21) the loss is
  0.06 to 0.10. Zone 24 is apart both ways: its model loses 0.33 to 0.53 elsewhere, and the others lose 0.26 to 0.36
  there at k = 250.
- **A neighbour can beat the home model.** In 4 of the 9 zones a foreign zone model scores above the zone's own
  model at k = 250, clearly in two: zone 13's model on zones 12 (+0.044) and 14 (+0.036). In zones 15 (zone 13's
  model, +0.003) and 21 (zone 20's, +0.017) the margin is within draw noise.
- **Zone model against the EU model (Q4).** At the same k per species, each zone's own model beats the EU model on
  that zone by 0.026, 0.053 and 0.052 parcel Macro-F1 on average (loss 0.04, 0.09 and 0.10). The EU model loses
  most where the zone holds little of its sample and lies in one country (13 Spain, 17 Bulgaria: loss 0.17 to 0.23).
  It loses less than the average foreign zone model, though not less than every one: at k = 50 zones 17's and 20's
  models lose less abroad (0.03, 0.05 against 0.09), at k = 250 zone 13's (0.07 against 0.10).
- **Every model on all of Europe.** On the EU test set (all 9 zones' test parcels pooled) the EU model scores 0.438,
  0.462 and 0.526: second, fourth and third of the ten models. At k = 50 the models of zones 20 and 17 beat it in each
  of the 3 draws (by 0.03 to 0.10); at k = 250 the best zone models are within draw noise of it. So the spread sample
  is not clearly better for Europe as a whole than the labels of one arable zone, and at k = 50 it is worse than two of
  them. Which zone does best is read off the test set here, so this shows that one consistent source can match the
  spread sample, not which source to choose.
- **Which crops travel.** Between climate groups the cereals lose most: barley by 0.18 to 0.23 F1, wheat by 0.13 to
  0.17, oats by 0.10 to 0.17. Within a group the loss per crop is 0.02 to 0.12. Grassland and forage legumes lose
  under every kind of transfer, the EU model included. Maize is the only crop the EU model gains.
- **The other arms are not ready.** The rerun with equal parcels per update has finished 7 of its 360 fits. It lifts
  TerraMind's EU model from 0.096 to 0.201 at k = 50 and from 0.121 to 0.284 at k = 250, still below the raw bands
  (0.313 and 0.393). THOR, Prithvi and the U-Net have no corrected fit yet. The U-Net numbers in this report come from
  the first grid's schedule and hold at k = 10 only.
- **How sure.** Three draws per cell and one test set, no interval yet. For TESSERA the within-against-between contrast
  holds in each draw at every k (within 0.11 to 0.16, between 0.20 to 0.31), and 21 or 22 of the 26 within-group pairs lie
  below the between-group mean. A single cell of the matrix moves by 0.06 between draws (median range, up to 0.25),
  so the pattern is solid and single cells are not.

## Setup

| | |
|---|---|
| Questions | **Q2:** how much does a zone model lose in another zone, within and between climate groups? **Q4:** does a model trained on its own zone's labels beat one trained on the same number of labels spread over all 9 zones? And how does each model do on all of Europe? (`docs/phase1/paper/transfer_plan.md`, section 0) |
| Models | One per GAEZ zone (11, 12, 13, 14, 15, 17, 20, 21, 24), trained on its zone's pool. One EU model on all 9 pools together, ignoring zones and countries. Each at k = 10, 50 and 250 parcels per species (9 species), 3 nested draws spread evenly over the pool (`draw.py`); every model trains on the same parcels |
| Arms | **TESSERA v2 Medium**, frozen, with 12-09's parcel-mean MLP (0.20 M trainable), at every k. **Raw bands** (baseline): the 168 monthly S2 + S1 values TESSERA's encoder and the U-Net also start from, averaged per parcel, under the same MLP (0.22 M), at every k. **U-Net from scratch** (ResNet-18, S2 + S1, 15 M trainable, decoder features averaged per parcel) at k = 10 only: at k = 50 and 250 it did not train under the first grid's schedule (appendix A1). TerraMind, THOR, Prithvi and the U-Net are being rerun (section 6) |
| Training | 10,000 updates per fit, no validation label in the fit, the last state scored (decision 14). TESSERA, the raw bands and the rerun take 32 labelled parcels per update; the U-Net of the first grid took 4 chips, about 4 labelled parcels at k ≥ 50 |
| Tests | Every zone model on all 9 zones' test sets: 9 at home, 72 across zones, per k and draw. The home scores and the EU model's are the grid's; the 72 cross-zone tests reload each zone model's stored last state, without a refit (`crosszone.py`, appendix A3) |
| Score | Parcel Macro-F1 over the test zone's supported species (decision 11; zone 11 without rapeseed), parcel overall accuracy beside it. **Loss** (decision 15) = 1 − score in the target zone / the target zone's own model's score at the same k, on the means of the 3 draws, with the absolute drop beside it. Negative: the foreign model does better |
| EU test set | All 9 zones' test parcels pooled (1,273,868; zone 21 holds half), Macro-F1 over the 9 species. Beside it, the mean of a model's 9 zone scores, each zone weighted equally |
| Climate groups | GAEZ v5 classes: subtropical (11, 12, 13, 14, 15), temperate (17, 20, 21), cold (24). 26 zone pairs lie within a group, 46 between |
| Figures | `report_transfer.py` writes `figures_transfer/` (sections 1 to 4), `report_raw.py` writes `figures_raw/` (sections 5 and 6). Each holds its figures, `scores.csv` and `tables.md`, where the numbers come from |

## 1. The whole picture

![Every zone model and the EU model on every zone, per k](figures_transfer/fig1_matrix.png)

*How to read it.* A row is a model, a column a test zone. The number is the parcel Macro-F1. The colour compares it
with the column's own model (the framed diagonal): white is as good, red is worse, blue is better. The lines mark the
three climate groups, so the blocks along the diagonal are transfers within a group. The last row is the EU model.

- **The blocks along the diagonal are pale, the rest is red.** Transfer within a climate group costs little; between
  groups it costs more. The temperate block (17, 20, 21) is nearly white.
- **The zone 24 row and column are the darkest.** The cold zone's model fails elsewhere, and other models fail
  there. Zone 24 is 91 % grassland in its test set, and its own model is the weakest (0.20 to 0.32).
- **The zone 11 row is dark too.** Zone 11's model (Portugal and Spain, 78 % grassland) is weak at home (0.30 to
  0.38) and loses more abroad.
- **Some cells are blue.** Zone 13's model beats the own models of zones 12 and 14; zone 20's beats zone 21's.
- **The EU row is pale nearly everywhere,** except zones 11, 13 and 17, where it is clearly red, and zone 24 at
  k ≤ 50, where it is blue.

## 2. Cross-zone transfer (Q2)

### Within and between climate groups

![The loss of every foreign zone model and of the EU model, per k](figures_transfer/fig2_within_between.png)

| TESSERA, mean over pairs | k = 10 | k = 50 | k = 250 |
|---|---|---|---|
| Within a group (26 pairs): loss / drop | 0.14 / 0.063 | 0.11 / 0.056 | 0.13 / 0.072 |
| Between groups (46 pairs): loss / drop | 0.27 / 0.117 | 0.23 / 0.115 | 0.26 / 0.131 |
| EU model (9 zones): loss / drop | 0.04 / 0.026 | 0.09 / 0.053 | 0.10 / 0.052 |
| Pairs where the foreign model beats the own one: within / between | 5 / 4 | 6 / 8 | 5 / 1 |

| Loss by climate group pair (trained on → tested on) | pairs | k = 10 | k = 50 | k = 250 |
|---|---|---|---|---|
| temperate → temperate | 6 | 0.09 | 0.06 | 0.10 |
| subtropical → subtropical | 20 | 0.16 | 0.13 | 0.14 |
| temperate → subtropical | 15 | 0.16 | 0.11 | 0.18 |
| subtropical → temperate | 15 | 0.28 | 0.28 | 0.23 |
| subtropical → cold | 5 | 0.36 | 0.26 | 0.36 |
| temperate → cold | 3 | 0.01 | −0.07 | 0.26 |
| cold → subtropical | 5 | 0.53 | 0.45 | 0.40 |
| cold → temperate | 3 | 0.52 | 0.48 | 0.33 |

- **Crossing a climate boundary costs about 1.6 times the within-group loss.** The raw means (0.25 against 0.13) put
  it near twice, but zone 24 sits in 16 of the 46 between-group pairs and in none of the within-group ones, and it is
  the weakest zone both as source and as target. Without it, between-group pairs lose 0.19 to 0.22 (absolute drop
  0.105 to 0.120) against 0.11 to 0.14 (0.056 to 0.072) within a group. Paired by source zone, the between-group loss
  exceeds the within-group loss for 6 or 7 of the 8 sources (not for zone 12's model); paired by target zone, for 5
  to 7 of 8 (`tables.md`). The U-Net at k = 10 gives the same ratio (0.33 against 0.22, 1.5 times).
- **More labels do not shrink it.** The loss is about the same at k = 10 and k = 250, in both kinds of pair: what
  the source zone teaches the model stays specific to that zone, however many labels it has.
- **Transfer is asymmetric.** Temperate models lose 0.11 to 0.18 in the subtropical zones, about what subtropical
  models lose among themselves (0.13 to 0.16). Subtropical models lose 0.23 to 0.28 in the temperate ones. Outside
  zone 24, the boundary is costly mainly in the subtropical-to-temperate direction.
- **The cold zone takes little from the temperate zones at small k.** Temperate models do as well as zone 24's own at
  k ≤ 50 (loss 0.01 and −0.07), because its own model is weak there; at k = 250 its own model pulls ahead (0.26).
- **The EU model loses less than the average foreign model of either kind.** Its sample holds labels from the
  target zone, at least 3.7 % of them. Single foreign models can do better: zones 17's and 20's lose 0.03 and 0.05
  abroad at k = 50 and zone 13's 0.07 at k = 250, against the EU model's 0.09 and 0.10.

### TESSERA against the U-Net at k = 10

This compares TESSERA with the U-Net of the first grid (4 chips per update). It will be replaced by the rerun; the
comparison with the raw bands, at every k, is in section 5.

![Score abroad against home score, and the mean loss, for both arms at k = 10](figures_transfer/fig3_tessera_unet.png)

*How to read it.* (a) Each point is a zone pair: on x the target zone's own model, on y a foreign zone model on the
same zone. On the dashed line nothing is lost. A model whose points lie higher at the same x keeps more of its home
score abroad: the plan's "accuracy on the line" reading (Miller et al. 2021). The lines are least-squares fits.
(b) The mean loss of each kind of model.

| k = 10 | TESSERA | U-Net |
|---|---|---|
| Own model, mean over the 9 zones | 0.406 | 0.234 |
| Within a group (26 pairs): loss / drop | 0.14 / 0.063 | 0.22 / 0.055 |
| Between groups (46 pairs): loss / drop | 0.27 / 0.117 | 0.36 / 0.093 |
| EU model (9 zones): loss / drop | 0.04 / 0.026 | 0.22 / 0.056 |
| Fitted line at a home score of 0.25 / 0.35 | 0.215 / 0.275 | 0.162 / 0.205 |

| Pairs where TESSERA loses less than the U-Net | relative (loss) | absolute (drop) |
|---|---|---|
| within a group | 18 of 26 | 13 of 26 |
| between groups | 34 of 46 | 15 of 46 |
| EU model | 9 of 9 | 7 of 9 |

- **Relative to its home score, TESSERA loses less,** within a group, between groups, and most of all with the EU
  model (0.04 against 0.22).
- **At the same home score it keeps 0.05 to 0.07 more** on the fitted lines, where the two arms' home scores overlap
  (0.19 to 0.38). Equal home scores come from different zones for the two arms, though: TESSERA's lowest are zones
  24, 11, 12 and 14, the U-Net's highest are 13, 17, 20 and 21.
- **In absolute Macro-F1 the two lose about as much.** TESSERA drops less in only 13 of 26 within-group pairs and 15 of
  46 between-group pairs. Its lead abroad is mostly the lead it already has at home (+0.17). Of the plan's two
  promises, label efficiency holds clearly at k = 10; robustness holds in relative terms only.
- **The U-Net shows the same climate pattern:** 0.22 within a group, 0.36 between groups, in each of the 3 draws
  (0.19 to 0.22 against 0.31 to 0.41). The climate boundary is in the data, not in the encoder.
- **The U-Net's EU model loses far more than TESSERA's** (0.22 against 0.04; behind its zone models in 8 of 9 zones,
  by 0.056 on average). A network trained from scratch learns less from labels spread thinly over many zones than a
  small head on a frozen embedding does.
- **Only k = 10.** At k ≥ 50 the U-Net did not train under the schedule (appendix A1), so its losses there would be
  ratios of unconverged scores.

### The best foreign model for each zone

The model of another zone that scores highest on each zone, and what it is worth in that zone's own labels. k\* reads
the foreign model's score off the zone's own curve over k (10, 50, 250, log-linear between them): the number of local
parcels per species that would give the same score.

| Zone | k = 50: own / best foreign (loss) | k\* | k = 250: own / best foreign (loss) | k\* |
|---|---|---|---|---|
| 11 | 0.327 / zone 13 0.325 (+0.01) | 44 | 0.375 / zone 13 0.361 (+0.04) | 159 |
| 12 | 0.352 / zone 17 0.387 (−0.10) | >250 | 0.383 / zone 13 0.427 (−0.11) | >250 |
| 13 | 0.560 / zone 14 0.486 (+0.13) | <10 | 0.634 / zone 14 0.541 (+0.15) | 31 |
| 14 | 0.405 / zone 13 0.438 (−0.08) | 139 | 0.457 / zone 13 0.493 (−0.08) | >250 |
| 15 | 0.477 / zone 17 0.493 (−0.03) | 84 | 0.528 / zone 13 0.531 (−0.01) | >250 |
| 17 | 0.607 / zone 20 0.551 (+0.09) | <10 | 0.641 / zone 20 0.568 (+0.11) | <10 |
| 20 | 0.650 / zone 17 0.609 (+0.06) | 27 | 0.686 / zone 17 0.625 (+0.09) | 34 |
| 21 | 0.543 / zone 20 0.580 (−0.07) | >250 | 0.580 / zone 20 0.597 (−0.03) | >250 |
| 24 | 0.221 / zone 20 0.249 (−0.13) | 78 | 0.322 / zone 21 0.255 (+0.21) | 86 |

- **Three zones supply the best foreign model in 15 of the 18 cells:** 13 (Spain), 17 (Bulgaria) and 20 (Czechia,
  Germany, Slovakia). They are the three zones with the least grassland and the most cereals in their parcels (33 to
  38 % grassland, against 59 to 91 % elsewhere), and their own models score highest (0.56 to 0.69).
- **Where a neighbour beats the home model,** the home model is weak or its zone is mixed: zones 12, 14 and 15 score
  0.35 to 0.53 at home, and zone 21 spans 16 countries. Only zones 12 and 14 are clear cases (by 0.04 at k = 250); in
  15 and 21 the margin is within draw noise.
- **The zones that serve others well are not served well themselves.** Zones 13 and 17 lose 0.09 to 0.15 to their
  best neighbour, and the k\* there is below 10 to 31: a few local labels beat any foreign model.
- k\* is unstable where the own curve is flat (zones 12, 14, 15, 21: the own model gains 0.03 to 0.05 from k = 50
  to 250), so read its direction, not its value.

## 3. Zone model against the EU model (Q4)

### On each zone

![Each zone's own model against the EU model on that zone](figures_transfer/fig4_eu_vs_zone.png)

![Each zone's own model and the EU model on that zone, against k](figures_tessera_unet/curves.png)

*How to read it.* One panel per zone: parcel Macro-F1 against k (log axis), the zone's own model solid, the EU model
dashed, the band the range of the 3 draws, last state. TESSERA in red, the U-Net in grey. The U-Net's points at k = 50
and 250 are floors, since those fits did not train (appendix A1). The figure is the one of the report of 17 December.

- **In zones 13 and 17 the two lines run parallel,** about 0.10 to 0.12 apart at every k: more labels do not close
  the gap there.
- **In zone 21 they nearly coincide** (within 0.04), and **in zone 24 the EU line lies above** at k ≤ 50 and is
  overtaken at k = 250.
- **In 7 of the 9 zones the EU line rises less from k = 10 to 250 than the own one** (by 0.01 to 0.07; in zones 11
  and 13 the two rise alike). That fits the dilution reading: of each added parcel per species, a zone receives only
  its share of the EU sample, and the mean gap widens from 0.026 at k = 10 to 0.053 at k = 50.

| Zone, share of the EU sample | k = 10: own / EU (loss) | k = 50 | k = 250 |
|---|---|---|---|
| 21, 48.1 % | 0.476 / 0.490 (−0.03) | 0.543 / 0.504 (+0.07) | 0.580 / 0.568 (+0.02) |
| 20, 11.2 % | 0.545 / 0.528 (+0.03) | 0.650 / 0.575 (+0.12) | 0.686 / 0.631 (+0.08) |
| 24, 9.2 % | 0.195 / 0.257 (−0.32) | 0.221 / 0.272 (−0.23) | 0.322 / 0.311 (+0.03) |
| 12, 8.5 % | 0.325 / 0.325 (−0.00) | 0.352 / 0.326 (+0.07) | 0.383 / 0.368 (+0.04) |
| 15, 5.6 % | 0.428 / 0.422 (+0.02) | 0.477 / 0.412 (+0.14) | 0.528 / 0.477 (+0.10) |
| 14, 5.3 % | 0.320 / 0.310 (+0.03) | 0.405 / 0.352 (+0.13) | 0.457 / 0.416 (+0.09) |
| 11, 4.5 % | 0.300 / 0.234 (+0.22) | 0.327 / 0.293 (+0.10) | 0.375 / 0.313 (+0.16) |
| 17, 4.0 % | 0.568 / 0.468 (+0.18) | 0.607 / 0.483 (+0.20) | 0.641 / 0.532 (+0.17) |
| 13, 3.7 % | 0.497 / 0.383 (+0.23) | 0.560 / 0.446 (+0.20) | 0.634 / 0.519 (+0.18) |
| **Mean, absolute drop** | **0.026** | **0.053** | **0.052** |

- **The own model wins in 6 of 9 zones at k = 10, 8 at k = 50 and all 9 at k = 250.** The loss is 0.04, 0.09 and
  0.10 on average. In 25 and 23 of the 27 zone-draw pairs at k = 50 and 250 the EU model is behind.
- **The smaller a zone's share of the EU sample, the more the EU model loses there.** The EU draw spreads each
  species' k parcels over the land where it grows, so zone 21 gets 48 % of them and zone 13 only 3.7 %: at k = 250
  that is 9 parcels per species from zone 13. Spearman's correlation of the gap with the share is +0.77, +0.48 and
  +0.78 (p = 0.015, 0.19 and 0.013; 9 zones).
- **Share alone does not explain the largest losses.** Zones 13 and 17 lose most at every k, and each lies mostly in
  one country (Spain 99 %, Bulgaria 84 %), where the climate and one national labelling scheme coincide.
- **Zone 24 gains at k ≤ 50,** because the EU sample over-represents its grassland (31 % of the EU sample's
  grassland) and lends it maize and wheat from other zones, mostly its neighbour zone 21.
- **The foreign labels are worth few local ones.** Read off each zone's own curve, the EU model at k = 250 is worth
  18 to 211 local parcels per species. That is more than the 9 to 120 it draws from the zone in 8 of 9 zones, so
  foreign labels add something, but 200 or more foreign parcels add about as much as 9 to 90 local ones
  (`figures_tessera_unet/kstar_home.png`; report of 17 December, commit ab9e495, section 4).

### On all of Europe

![Every model on the EU test set and averaged over the 9 zones](figures_transfer/fig5_eu_testset.png)

| TESSERA | k = 10: EU test set / mean of zones | k = 50 | k = 250 |
|---|---|---|---|
| EU model | 0.438 / 0.380 | 0.462 / 0.407 | 0.526 / 0.460 |
| Zone 20 model | **0.447** / 0.365 | **0.526** / 0.435 | **0.545** / 0.450 |
| Zone 17 model | 0.414 / 0.373 | 0.513 / **0.443** | 0.522 / 0.459 |
| Zone 13 model | 0.387 / 0.359 | 0.460 / 0.406 | 0.527 / **0.476** |
| Zone 15 model | 0.425 / 0.376 | 0.450 / 0.409 | 0.496 / 0.444 |
| Zone 21 model | 0.412 / 0.342 | 0.488 / 0.401 | 0.493 / 0.404 |
| Zone 24 model | 0.244 / 0.200 | 0.312 / 0.255 | 0.414 / 0.332 |
| Draw-to-draw sd of the EU model, EU test set | 0.007 | 0.026 | 0.012 |

The other zone models (11, 12, 14) score below the EU model everywhere; all rows are in `tables.md`.

- **The EU model ranks near the top, not first.** Of the ten models it is second, fourth and third on the pooled
  test set (k = 10, 50, 250), and first, fourth and second on the mean over zones.
- **At k = 50 two zone models beat it clearly.** Zone 20's and zone 17's models score above it on the pooled test set
  in each of the 3 draws (by 0.03 to 0.10), and lead on the mean over zones too (zone 17 by 0.036). The EU model is
  also least stable there (sd 0.026).
- **At k = 250 the margins are within noise.** Zone 20's +0.019 on the pooled set and zone 13's +0.016 on the mean
  over zones change sign between draws.
- **The pooled score favours models that do well in zone 21,** which holds half the parcels: zone 20's model beats
  zone 21's own there.
- **What it says about the EU sample.** At these budgets a spread sample over Europe is not clearly better for Europe
  as a whole than k parcels per species from one arable zone (13, 17 or 20), and at k = 50 it is worse than two of
  them. The best zone is picked here on the test set, so this shows that one consistent source can match the spread
  sample, not which source to choose in advance.

## 4. Which crops travel

![Per-species F1 change under each kind of transfer, per k](figures_transfer/fig6_species.png)

*How to read it.* Each cell is the mean, over zone pairs and draws, of a crop's F1 in the target zone under a foreign
model minus its F1 under the target's own model. Only target zones where the crop is supported count.

- **Cereals are the most climate-bound.** Between climate groups barley loses 0.18 to 0.23, wheat 0.13 to 0.17 and
  oats 0.10 to 0.17; within a group they lose 0.03 to 0.11. Their calendar shifts with climate (autumn or spring
  sowing, earlier harvest in the south), and a model that sees fixed months learns the calendar of its zone.
- **Grassland and forage legumes lose under every kind of transfer,** the EU model included (−0.08 to −0.14). They are
  national categories as much as crops (permanent grassland, temporary grass, clover-grass mixtures), so a model learns
  its source's definition. Grassland transfers well within a group at k ≥ 50 (−0.05), where the definitions are
  closer.
- **Maize travels best.** It loses only 0.05 to 0.08 under any foreign zone model and gains under the EU model
  (+0.01 to +0.08): it looks alike across Europe, and pooled examples help.
- **Rapeseed loses under the EU model at k ≥ 50 (−0.07 to −0.11)** as much as between groups: the EU sample's
  rapeseed comes 74 % from the temperate zones 20 and 21, whose season differs from the subtropical one.
- **Potatoes, dry pulses and oats are weak everywhere** (mean own-model F1 0.26 to 0.28 at k = 250), so their small
  changes say little.

## 5. TESSERA against the raw bands

The raw-band arm is TESSERA's arm with the encoder taken out: the same parcels, draws, classifier, 32 parcels per
update and 10,000 updates. What separates the two is the frozen embedding.

### In each zone

![TESSERA and the raw bands in each zone, own and EU model, against k](figures_raw/fig1_curves.png)

*How to read it.* One panel per zone: parcel Macro-F1 against k (log axis). Red is TESSERA, blue the raw bands; solid
is the zone's own model, dashed the EU model on that zone. Bands are the range of the 3 draws.

| Mean over the 9 zones | k = 10: TESSERA / raw | k = 50 | k = 250 |
|---|---|---|---|
| Zone's own model | 0.406 / 0.317 (+0.089) | 0.460 / 0.391 (+0.069) | 0.512 / 0.470 (+0.041) |
| EU model | 0.380 / 0.259 (+0.120) | 0.407 / 0.313 (+0.094) | 0.460 / 0.393 (+0.067) |
| Own minus EU, TESSERA | 0.026 | 0.053 | 0.052 |
| Own minus EU, raw bands | 0.058 | 0.078 | 0.078 |

- **TESSERA is ahead in nearly every comparison.** The raw bands win 2 of the 81 own-model comparisons, zone 11 at
  k = 250 (+0.026) and zone 24 at k = 50 (+0.008), each in one draw, and none of the EU model's.
- **The lead is a saving in labels.** TESSERA's own models at k = 10 match the raw bands at k = 50 (0.406 against
  0.391), and at k = 50 they match them at k = 250 (0.460 against 0.470): about five times fewer labels. For the EU
  model it is more: TESSERA at k = 50 (0.407) is above the raw bands at k = 250 (0.393).
- **It narrows with k,** from 0.089 to 0.041. In zone 11 the two meet at k = 250 (0.375 and 0.374). On Estonia, at
  larger budgets, they tied (`experiments/2026-12-09_parcel_classification`).
- **Spreading the labels over Europe costs the raw bands more.** Their own models beat the EU model in all 9 zones at
  every k, by 0.058 to 0.078, against 0.026 to 0.053 for TESSERA. So the answer to Q4 does not depend on the input;
  its size does.
- **At k = 10 the lead is largest for rapeseed** (+0.17 F1, own models), then grassland (+0.11), barley and maize
  (+0.10). At k = 250 it is 0.02 to 0.06 for every crop.

### Across zones

![Mean loss and drop outside the zone, TESSERA and the raw bands, per k](figures_raw/fig2_transfer.png)

*How to read it.* The top row is the loss relative to the target zone's own model of the same arm, the bottom row the
same loss in Macro-F1. Lower is better.

| Loss / drop | k = 10: TESSERA | raw | k = 50: TESSERA | raw | k = 250: TESSERA | raw |
|---|---|---|---|---|---|---|
| Within a group (26 pairs) | 0.14 / 0.063 | 0.21 / 0.072 | 0.11 / 0.056 | 0.18 / 0.076 | 0.13 / 0.072 | 0.20 / 0.100 |
| Between groups (46 pairs) | 0.27 / 0.117 | 0.41 / 0.131 | 0.23 / 0.115 | 0.41 / 0.162 | 0.26 / 0.131 | 0.42 / 0.194 |
| EU model (9 zones) | 0.04 / 0.026 | 0.17 / 0.058 | 0.09 / 0.053 | 0.19 / 0.078 | 0.10 / 0.052 | 0.16 / 0.078 |

| Pairs where TESSERA loses less: relative / absolute | k = 10 | k = 50 | k = 250 |
|---|---|---|---|
| Within a group, of 26 | 20 / 14 | 20 / 16 | 21 / 20 |
| Between groups, of 46 | 42 / 29 | 46 / 42 | 46 / 44 |
| EU model, of 9 | 8 / 8 | 9 / 8 | 9 / 9 |

- **At k ≥ 50 TESSERA is more robust in both senses.** Between climate groups it loses less than the raw bands in all
  46 pairs in relative terms and in 42 and 44 of them in Macro-F1. At k = 10 the relative advantage is as clear, but
  the absolute one is small (29 of 46 pairs).
- **The lead therefore grows abroad.** At k = 250 TESSERA leads by 0.041 at home, 0.068 in another zone of the same
  climate group and 0.104 in another group.
- **More labels help the raw bands at home more than abroad.** From k = 10 to 250 their drop between groups rises from
  0.131 to 0.194, while TESSERA's goes from 0.117 to 0.131.
- **At the same home score TESSERA keeps more,** by 0.04 to 0.08 on the fitted lines at home scores of 0.3 to 0.6
  (`tables.md`).
- **Both show the climate boundary.** Without zone 24, between-group pairs lose 1.5 to 1.9 times the within-group loss
  with the raw bands and 1.6 to 1.7 times with TESSERA. The embedding lowers the cost of crossing it and does not
  remove it.

## 6. The rerun of the other arms so far

In the first grid an update of TerraMind, THOR, Prithvi and the U-Net held 4 chips, which at k ≥ 50 means about 4
labelled parcels against TESSERA's 32, and their EU models did not train. The rerun gives every arm 32 labelled
parcels per update for 10,000 updates (README, "Parcels-first batches"). On 22 December, 7 of its 360 fits are
finished, all TerraMind's EU model.

| TerraMind, EU model, mean over the 9 zones | draws | first grid | rerun | raw bands | TESSERA |
|---|---|---|---|---|---|
| k = 10 | 1 of 3 | 0.123 | 0.100 | 0.248 | 0.376 |
| k = 50 | 3 of 3 | 0.096 | 0.201 | 0.313 | 0.407 |
| k = 250 | 3 of 3 | 0.121 | 0.284 | 0.393 | 0.460 |

All columns use the same draws, so the k = 10 row is draw 0 alone.

- **The schedule was part of the problem at k ≥ 50:** with 32 parcels per update TerraMind's EU model scores more than
  twice as high.
- **It is not all of it.** TerraMind stays 0.11 below the raw bands at both budgets. It now fits its training parcels
  (final training loss 0.00 to 0.08), and its validation loss is lowest at the first check, update 2,000, in all 7
  fits, so more updates would not help it. A likely reason is size: it trains 53 M weights on 90 to 2,250 parcels,
  against 0.2 M for the other two arms. That is a reading, not a tested cause.
- **Nothing can be said yet** about TerraMind's zone models, its transfer, THOR, Prithvi or the U-Net.

## Analysis

**Q2, agro-climatic shift.** For the frozen TESSERA embedding, climate is the main line along which transfer fails.
Inside a climate group a zone model keeps about 87 % of the target's own score; across groups about 80 % without
the cold zone and 75 % with it. The loss
does not shrink with more labels, with TESSERA or with the raw bands, so it is a property of the source zone, not of label scarcity: the head learns the
crop calendars of its zone, and the embedding does not make those calendars interchangeable. The temperate zones
behave almost as one domain. The cold zone is a domain of its own, both because of its climate and because it is
almost all grassland.

**Q4, label scope.** A model trained on its own zone's k parcels per species beats one trained on k parcels per
species spread over Europe, by about 0.05 Macro-F1 at k ≥ 50, with the largest losses in small, single-country zones.
Most of that is dilution: a small zone gets 9 to 14 of the EU sample's 250 parcels per species. The rest is how
different the zone is (Spain's zone 13, Bulgaria's zone 17) and how national the class is (grassland, forage legumes). The raw bands give the same answer with a larger gap (0.058 to 0.078),
so it does not hinge on the embedding.

**Both questions together.** The EU model sits between the own model and the foreign ones: it loses 0.04 to 0.10,
against 0.11 to 0.14 for a neighbour in the same group and 0.23 to 0.27 for a model from another group. It is the
safer choice for a zone with no labels of its own than a foreign model taken at random. It is not clearly the best
model for Europe, though: at k = 50 two single-zone models (20, 17) beat it on all of Europe's test parcels in every
draw, and at k = 250 the best zone models tie with it. What makes a source zone good is not its size (zone 21's pool is the largest, and its model loses 0.13 to 0.24
abroad, about the average of the nine) but, it seems, a crop mix rich in arable classes and a consistent labelling scheme. That is a reading, not a
tested cause.

**What the embedding adds.** Two things, on the evidence against the raw bands. It saves labels: about five times
fewer for the same score at home. And it makes a model less tied to the place it was trained in: the smaller loss
abroad holds in relative terms at every k, and in absolute Macro-F1 clearly from k = 50. The comparison isolates the
frozen encoder, because the classifier, parcels and training are the same.

**For the paper.** Q2's core claim, that crossing a climate boundary costs more than staying inside one, holds at every
budget for TESSERA and for the raw bands, and for the U-Net at k = 10: about 1.5 to 1.9 times as much without the cold
zone. Both of the plan's promises, label efficiency and robustness, now hold for TESSERA against a baseline trained the
same way, with one limit: at k = 10 the robustness is mostly relative. The report of 18 December called robustness
relative only, from the U-Net at k = 10. The raw bands agree at that budget and show more at the larger ones. Whether
other GFMs share this needs the rerun.

## Caveats

- **One GFM.** Only TESSERA is complete, so nothing here is about GFMs in general. TerraMind has 7 corrected fits, THOR
  and Prithvi none (section 6).
- **The raw-band baseline has no spatial context.** It sees parcel means only. A network that reads texture and
  surroundings, the U-Net, still has to be compared fairly at k ≥ 50.
- **The U-Net only at k = 10.** At k ≥ 50 its fits did not converge (appendix A1), so its scores there are floors and
  its losses ratios of floors. Its k = 10 scores come from the same schedule and will be replaced.
- **Three draws, one test set.** No interval for test sampling yet. A block bootstrap over the test blocks, on the
  stored predictions, would give one without a refit.
- **The loss divides by the own model's score.** Where that score is low (zone 24 at 0.20 to 0.32, zone 11 at 0.30
  to 0.38) the ratio swings widely; the absolute drop stands beside it in every table.
- **Climate group and country coincide** in zones 13 (Spain) and 17 (Bulgaria), and the cold group is one zone. The
  design cannot separate climate from national labelling there.
- **The pooled EU test set is half zone 21.** 2,062 parcels that straddle two zones' test chips appear in both
  zones' sets (0.16 %).
- **The last state, not the best one.** TESSERA overfits after update 2,000; the validation-chosen state scores about
  0.01 higher and shrinks the EU model's gap at k ≤ 50 by up to 0.02 (appendix A2). Cross-zone tests exist for the
  last state only, since only its weights were kept.
- **One year, 2021,** and the 19 countries sampled in the 9 zones.

## Next steps

1. **Intervals:** a block bootstrap over each zone's test blocks for the matrix, the within-against-between contrast and
   the EU test set.
2. **The rerun,** running on the cluster: TerraMind, THOR, Prithvi and the U-Net with 32 labelled parcels per update,
   zone and EU models at every k (360 fits). The estimate is 17 to 23 days on two GPUs, before the loader speed-up of
   22 December has been timed. Their cross-zone tests then run from the stored states as here, and sections 2, 5 and 6
   become one comparison of all arms.
3. **What makes a good source zone:** the crop mix and labelling scheme reading above could be tested by refitting
   zone 21's model on its arable-rich countries only, or by scoring with grassland left out.
4. **Equal total labels:** the EU model at 9k parcels per species against the zone models at k (minutes for TESSERA).

An entry in `pipeline.md` section 11 can be proposed once the rerun is complete.

## Appendix

### A1. Did the fits train?

![Final training loss of every fit against the labelled parcels per update](figures_tessera_unet/convergence.png)

| Final training loss (mean over fits; chance ln 9 = 2.20) | k = 10 | k = 50 | k = 250 |
|---|---|---|---|
| TESSERA, zone models | 0.001 | 0.007 | 0.055 |
| TESSERA, EU model | 0.000 | 0.008 | 0.056 |
| Raw bands, zone models | 0.001 | 0.012 | 0.097 |
| Raw bands, EU model | 0.006 | 0.010 | 0.107 |
| U-Net, zone models | 0.61 | 1.33 | 1.41 |
| U-Net, EU model | 0.40 | 1.66 | 1.82 |

TESSERA and the raw bands fit every training set (the figure shows TESSERA and the U-Net). The U-Net trains at k = 10 (loss 0.27 to 0.82 in eight zone pools and the EU pool,
1.04 in zone 11) and stalls at k ≥ 50, where an update of 4 chips sees about 4 labelled parcels; its
validation-chosen state falls at update 8,000 to 10,000, so it was still learning when stopped.

### A2. The validation check

![Validation-chosen state against last state](figures_tessera_unet/valcheck.png)

| Validation-chosen minus last, parcel Macro-F1 | k = 10 | k = 50 | k = 250 | chosen update (median) |
|---|---|---|---|---|
| TESSERA | +0.009 | +0.015 | +0.011 | 2,000 at every k |
| U-Net | −0.016 | −0.002 | +0.012 | 3,999 / 9,999 / 7,999 |

The raw bands gain about as much from the validation-chosen state (+0.007, +0.010 and +0.014, over all 9 species), so
the choice of state does not affect section 5.

On the validation-chosen state TESSERA's EU-minus-zone gap is −0.018, −0.035 and −0.052 (k = 10, 50, 250), against
−0.026, −0.053 and −0.052 on the last state: same sign, slightly smaller at k ≤ 50.

### A3. The cross-zone tests reproduce the grid

`crosszone.py` reloads each zone model's last state, stored in float16, and predicts all 9 zones. On the home zone
it gives the same class as the grid on at least 99.97 % of the parcels for TESSERA (at most 93 of a zone's parcels
change in one fit), 99.96 % for the raw bands and 99.91 % for the U-Net (at most 276 of zone 21's 640,001). The home scores in this report are
the grid's; the 72 cross-zone tests per k and draw come from the reloaded states. A first U-Net pass agreed on only
11 % of the home parcels: the core datamodule normalises the image in a hook that runs only under a Lightning
trainer, and the pass ran without one. It was discarded, and the check now runs on each home zone as soon as it is
scored.

### A4. The U-Net's matrix at k = 10

![The U-Net's matrix at k = 10](figures_transfer/figA_unet_matrix.png)

### A5. Where the EU sample comes from

| Share of the EU sample at k = 250, by species | 11 | 12 | 13 | 14 | 15 | 17 | 20 | 21 | 24 |
|---|---|---|---|---|---|---|---|---|---|
| all species (mean) | 4.5 % | 8.5 % | 3.7 % | 5.3 % | 5.6 % | 4.0 % | 11.2 % | 48.1 % | 9.2 % |
| wheat | 5 % | 10 % | 5 % | 6 % | 6 % | 5 % | 11 % | 48 % | 4 % |
| barley | 5 % | 7 % | 4 % | 7 % | 5 % | 4 % | 9 % | 47 % | 13 % |
| oats | 6 % | 7 % | 3 % | 6 % | 4 % | 3 % | 9 % | 49 % | 13 % |
| maize | 4 % | 11 % | 3 % | 4 % | 7 % | 5 % | 15 % | 51 % | 1 % |
| rapeseed | 1 % | 6 % | 4 % | 2 % | 5 % | 4 % | 16 % | 58 % | 3 % |
| potatoes | 3 % | 7 % | 2 % | 4 % | 6 % | 3 % | 11 % | 52 % | 12 % |
| dry pulses | 6 % | 11 % | 4 % | 6 % | 7 % | 4 % | 10 % | 49 % | 3 % |
| forage legumes | 5 % | 11 % | 5 % | 7 % | 7 % | 5 % | 13 % | 44 % | 3 % |
| grassland | 5 % | 7 % | 3 % | 4 % | 4 % | 3 % | 7 % | 36 % | 31 % |

### A6. Species mix of each zone's test parcels (%)

| Zone | wheat | barley | oats | maize | rapeseed | potatoes | dry pulses | forage legumes | grassland |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 2.6 | 4.4 | 4.7 | 5.6 | 0.0 | 0.8 | 1.8 | 2.3 | 77.8 |
| 12 | 5.2 | 5.1 | 3.2 | 11.4 | 0.7 | 1.0 | 1.8 | 7.8 | 63.9 |
| 13 | 27.5 | 24.7 | 3.7 | 2.5 | 1.0 | 0.2 | 1.6 | 5.8 | 33.0 |
| 14 | 12.8 | 14.8 | 4.1 | 2.6 | 0.5 | 0.8 | 1.5 | 3.8 | 59.2 |
| 15 | 10.7 | 6.1 | 1.4 | 5.4 | 0.7 | 0.3 | 0.9 | 4.5 | 70.0 |
| 17 | 29.5 | 4.6 | 0.6 | 15.6 | 2.5 | 0.7 | 0.8 | 7.5 | 38.2 |
| 20 | 23.4 | 10.9 | 1.6 | 14.7 | 5.8 | 1.7 | 1.5 | 5.4 | 35.0 |
| 21 | 7.0 | 5.4 | 2.3 | 9.6 | 1.4 | 2.3 | 0.7 | 2.1 | 69.4 |
| 24 | 0.5 | 4.6 | 2.4 | 0.3 | 0.2 | 0.6 | 0.1 | 0.2 | 91.0 |

Grassland weighs much more on overall accuracy than on Macro-F1, which is why the OA gaps in `tables.md` are larger:
without grassland parcels, TESSERA's EU-minus-zone OA gap falls from −0.060, −0.089, −0.066 to +0.010, −0.041,
−0.038 (report of 17 December, commit ab9e495, section 5).

### A7. Runs

The grid: UT HPC cluster, `itc-gpu`, 10 to 13 December 2026 (README). TESSERA in one job, 13.3 h, mostly encoding
43,528 chips; U-Net in 5 jobs plus 3 reruns of 52 fits after a node's shared-memory failure. The cross-zone tests:
the JupyterHub, 18 December 2026, `crosszone.py`; TESSERA's 81 zone models in 2.6 min on the stored features, the
U-Net's 27 zone models at k = 10 in 39 min on the RTX A4000, each test chip read once and passed through all 27.

The raw bands: the JupyterHub, 21 December 2026 (`raw.yaml`), 90 fits of about 30 s; their 81 zone models on every zone,
22 December, in 3.4 min. The rerun (`p32.yaml`): UT HPC, jobs 908418 to 908457 since 21 December; the 7 fits of section
6 took 1.1 to 1.3 h at k = 250 and 50 and 2.4 h at k = 10. The loader change for the jobs still waiting leaves every
batch and loss of a fit as it was (README, "Long loader rounds").
