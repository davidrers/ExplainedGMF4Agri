# Zone models against the EU model, TESSERA v2 and the U-Net baseline: report, 17 December 2026

**Answer.**
- **TESSERA, local labels win.** At the same budget of k parcels per species, TESSERA's zone model classifies its own
  zone's parcels better than the EU model. The margin is 0.026, 0.053 and 0.052 parcel Macro-F1 at k = 10, 50 and 250
  (9 zones × 3 draws). At k = 250 the zone model wins in all 9 zones, and on average the EU model at k = 250 scores
  what a zone model scores at k = 50 (0.460 both).
- **Where the EU model loses.** The loss is concentrated in zones that hold little of the EU sample and lie mostly in
  one country. Zones 13 (Spain) and 17 (Bulgaria) lose 0.10 to 0.12 at every k. Zone 21 holds 48 % of the EU sample
  and loses about 0.01. Zone 24 gains 0.05 to 0.06 at k ≤ 50, where the EU sample over-represents its grassland and
  lends it maize and wheat from other zones.
- **The EU model's worth in local labels.** At k = 250 the EU model is worth 18 to 211 zone labels per species,
  depending on the zone. In 8 of 9 zones that is more than the 9 to 120 parcels per species it draws from that zone:
  labels from elsewhere add something, but one local label is worth many foreign ones.
- **TESSERA against the U-Net.** TESSERA beats the U-Net in all 162 paired cells, by 0.13 to 0.21. But the U-Net did
  not train at k ≥ 50 under this schedule: its final training loss is 1.3 to 1.8, against 2.2 for guessing. Its
  numbers there are a floor, and TESSERA's margin is an upper bound. The U-Net's zone-versus-EU gap can be read only
  at k = 10, where it points the same way as TESSERA's (−0.056, EU model behind in 8 of 9 zones).
- **How sure.** TESSERA's gap at k ≥ 50 holds in 25 and 23 of the 27 zone-draw pairs. Its spread over the 3 draws
  is 0.02 to 0.03. On the validation-chosen state instead of the last one, the gap is 0.018, 0.035 and 0.052: same
  direction, slightly smaller at k ≤ 50. There is no interval for test sampling yet.

## Scope: why only TESSERA and the U-Net

The grid ran all five arms under the agreed schedule: 10,000 updates; batches of 4 chips for the decoder arms and the
U-Net; 32 parcels for TESSERA's parcel head.
- **The problem.** The spread draw puts about one drawn parcel in each training chip (0.86 to 1.07 in every EU cell).
  An update of 4 chips therefore sees about 4 labelled parcels in the EU pool, but up to 12 in a dense zone pool
  (zone 13 at k = 250).
- **The effect.** At k = 50 and 250, the EU models of TerraMind, THOR and Prithvi end near chance in training loss.
- **The check.** A diagnostic refit of TerraMind's EU model at k = 250 with 13 chips per update, about 12 parcels
  (job 890452, README "Convergence check"), reached training loss 0.14. Its parcel Macro-F1 rose to 0.288, from 0.100
  at 4 chips; the zone models score 0.266. The three token-grid arms therefore wait for a decision on a rerun with
  equal parcels per update.
- **TESSERA is not affected.** Its head sees 32 parcels per update and trains in every cell.
- **The U-Net is affected like the token-grid arms.** It is reported here, as asked, because it is the baseline.
  Every U-Net number below is read against its convergence (section 1).

## Setup

| | |
|---|---|
| Question | At a fixed budget of k parcels per species, does a model trained on its own zone's labels classify that zone's parcels better than a model trained on labels spread over all 9 zones? How do TESSERA and the U-Net compare? (README; Q4 of `docs/phase1/paper/transfer_plan.md`) |
| Arms | **TESSERA v2 Medium**, frozen, run on the S2 + S1 composites; 12-09's parcel-mean MLP (512, 256; 0.2 M trainable) on the parcel-averaged 128-d embedding; batches of 32 parcels; AdamW, learning rate 1e-3, weight decay 0.05. **U-Net from scratch**: ResNet-18 U-Net on the 168 stacked S2 + S1 bands, decoder features stretched to 10 m and averaged per parcel, the same parcel MLP; 15.0 M trainable, everything trained; batches of 4 chips; AdamW, learning rate 1e-3, weight decay 0.05 |
| Models | One per zone (11, 12, 13, 14, 15, 17, 20, 21, 24), each trained on its zone's pool. One EU model trained on all 9 pools together, ignoring zones and countries |
| Draw | k = 10, 50, 250 parcels per species, 9 species. Spread evenly over the pool's blocks, one parcel per block per round, nested, 3 draws (`draw.py`, decision 18). Every model trains on the same parcels |
| Chip set | `EU_2021_zones9`: 64,972 chips in 19 countries (41,286 training, 4,394 validation, 19,292 test). Test parcels per zone: 11: 77,641; 12: 77,239; 13: 91,377; 14: 101,586; 15: 84,978; 17: 39,139; 20: 92,302; 21: 640,001; 24: 69,605 |
| Protocol | 10,000 updates per fit at a constant learning rate; the last state is scored, and the state of lowest validation loss (checked every 2,000 updates) is the check. Parcel Macro-F1 over each zone's supported species (decision 11; zone 11 without rapeseed), with parcel overall accuracy (OA) beside it. Zone models are tested at home, the EU model on all 9 zones, on the same parcels (`paired_ok` true for all 810 rows) |
| Runs | UT HPC cluster, `itc-gpu`, 10 to 13 December 2026. TESSERA: one job, 13.3 h, mostly encoding 43,528 chips, at commit 1120c9e. U-Net: 5 jobs at 1120c9e, of which 2 failed on a node's shared-memory cleanup after 1.7 h. Their 52 fits were rerun in 3 jobs (9.2 to 10.6 h) at 3f5599a and 919581a, with an automatic restart of a fit hit by that failure. Neither commit changes a fit. Mean fit time: TESSERA 8 s, U-Net 0.49 h |
| Figures | `report.py --arms tessera_v2_medium unet_r18_scratch_s2s1 --out figures_tessera_unet` (scores, `paired_diff.png`, `valcheck.png`, `tables.md`), then `report_tessera_unet.py` (the other figures and `analysis.md`, where every table below comes from) |

## Results

### 1. Did the fits train?

![Final training loss of every fit against the labelled parcels per update](figures_tessera_unet/convergence.png)

| Final training loss (mean over fits; chance ln 9 = 2.20) | k = 10 | k = 50 | k = 250 |
|---|---|---|---|
| TESSERA, zone models | 0.001 | 0.007 | 0.055 |
| TESSERA, EU model | 0.000 | 0.008 | 0.056 |
| U-Net, zone models | 0.61 | 1.33 | 1.41 |
| U-Net, EU model | 0.40 | 1.66 | 1.82 |

- **TESSERA fits every training set, in every pool.** At k = 10 and 50 it memorises it.
- **The U-Net trains at k = 10.** Its loss there is 0.27 to 0.82 in eight zone pools and the EU pool, and 1.04 in
  zone 11.
- **At k = 50 and 250 the U-Net stalls.** Its loss stays between 1.1 and 1.8 in seven zone pools and in the EU pool.
  Only zones 13 and 17 come down, to 0.8 to 0.9; zone 13 is the densest pool, with about 12 parcels per update.
- **It was still learning when stopped.** The U-Net's validation-chosen state at k = 50 and 250 falls at update 8,000
  to 10,000 (median), which points to unfinished training rather than overfitting.
- **Its EU model gets worse with more labels.** Between k = 50 and 250 the U-Net EU model's score falls in 6 of the 9
  zones. That is the mark of a fit that has not converged: 250 parcels per species are spread over five times as many
  chips, and the same 10,000 updates of about 4 parcels cover them more thinly.

**Reading:** the TESSERA comparison is clean at every k. The U-Net's comparison is clean at k = 10 only. At k ≥ 50
its scores are a floor, and its zone-versus-EU gap mixes scope with convergence.

### 2. Zone model against EU model

![Zone model and EU model per zone](figures_tessera_unet/curves.png)

![EU model minus zone model per zone and draw](figures_tessera_unet/paired_diff.png)

| Arm | k | zone model | EU model | EU − zone | range over zones | zones with EU behind | zone-draw pairs with EU behind | OA, EU − zone |
|---|---|---|---|---|---|---|---|---|
| TESSERA | 10 | 0.406 | 0.380 | **−0.026** | −0.114 to +0.062 | 6 of 9 | 18 of 27 | −0.060 |
| TESSERA | 50 | 0.460 | 0.407 | **−0.053** | −0.124 to +0.051 | 8 of 9 | 25 of 27 | −0.089 |
| TESSERA | 250 | 0.512 | 0.460 | **−0.052** | −0.115 to −0.011 | 9 of 9 | 23 of 27 | −0.066 |
| U-Net | 10 | 0.234 | 0.178 | **−0.056** | −0.143 to +0.006 | 8 of 9 | 24 of 27 | −0.129 |
| U-Net | 50 | 0.327 | 0.265 | (−0.062) | −0.162 to −0.012 | 9 of 9 | 25 of 27 | −0.026 |
| U-Net | 250 | 0.379 | 0.249 | (−0.130) | −0.291 to −0.039 | 9 of 9 | 27 of 27 | −0.240 |

Parentheses mark the U-Net cells that are not converged.

**Spread over the 3 draws** (standard deviation of the 9-zone mean):

| Arm | k = 10 (zone / EU / gap) | k = 50 (zone / EU / gap) | k = 250 (zone / EU / gap) |
|---|---|---|---|
| TESSERA | 0.009 / 0.009 / 0.012 | 0.002 / 0.031 / 0.029 | 0.001 / 0.020 / 0.019 |

**TESSERA per zone, zone model / EU model, with the EU model's gap** (mean of 3 draws):

| Zone | GAEZ class, main countries | Share of the EU sample | k = 10 | k = 50 | k = 250 |
|---|---|---|---|---|---|
| 11 | Subtropics mod. cool, sub-humid; PT, ES | 4.5 % | 0.300 / 0.234 (−0.066) | 0.327 / 0.293 (−0.034) | 0.375 / 0.313 (−0.061) |
| 12 | Subtropics mod. cool, humid; IT, FR | 8.5 % | 0.325 / 0.325 (+0.000) | 0.352 / 0.326 (−0.026) | 0.383 / 0.368 (−0.015) |
| 13 | Subtropics cool, semi-arid; ES 99 % | 3.7 % | 0.497 / 0.383 (−0.114) | 0.560 / 0.446 (−0.114) | 0.634 / 0.519 (−0.115) |
| 14 | Subtropics cool, sub-humid; ES, IT | 5.3 % | 0.320 / 0.310 (−0.010) | 0.405 / 0.352 (−0.053) | 0.457 / 0.416 (−0.041) |
| 15 | Subtropics cool, humid; FR, IT | 5.6 % | 0.428 / 0.422 (−0.007) | 0.477 / 0.412 (−0.065) | 0.528 / 0.477 (−0.050) |
| 17 | Temperate moderate, moist; BG 84 % | 4.0 % | 0.568 / 0.468 (−0.100) | 0.607 / 0.483 (−0.124) | 0.641 / 0.532 (−0.109) |
| 20 | Temperate cool, moist; CZ, DE, SK | 11.2 % | 0.545 / 0.528 (−0.017) | 0.650 / 0.575 (−0.076) | 0.686 / 0.631 (−0.055) |
| 21 | Temperate cool, wet; 16 countries | 48.1 % | 0.476 / 0.490 (+0.014) | 0.543 / 0.504 (−0.039) | 0.580 / 0.568 (−0.011) |
| 24 | Cold, wet; FI, SE | 9.2 % | 0.195 / 0.257 (+0.062) | 0.221 / 0.272 (+0.051) | 0.322 / 0.311 (−0.011) |

- **Size of the effect.** For TESSERA the zone model's advantage grows from k = 10 to k = 50 and then stays at about
  0.05. That is roughly a tenth of the zone model's score.
- **At k = 10 the gap is small and varies by zone.** With 10 parcels per species every model is short of data, and
  the EU model's 90 parcels per species come mostly from zone 21.
- **Stable zone models, variable EU model.** The zone models hardly vary between draws (standard deviation 0.001 to
  0.009). The EU model varies ten to twenty times more at k ≥ 50 (0.02 to 0.03), so which European parcels it gets
  matters, as the next sections show.
- **OA falls more than Macro-F1** (−0.06 to −0.09 for TESSERA). Most of that is grassland, section 5.

### 3. Where the EU model loses

![EU model minus zone model against the zone's share of the EU sample](figures_tessera_unet/home_share.png)

The EU draw spreads each species' k parcels evenly over the land where it grows. A zone therefore gets parcels in
proportion to the land where each species grows, not an equal share per zone:

| Zone | 11 | 12 | 13 | 14 | 15 | 17 | 20 | 21 | 24 |
|---|---|---|---|---|---|---|---|---|---|
| Share of the EU sample, k = 250 | 4.5 % | 8.5 % | 3.7 % | 5.3 % | 5.6 % | 4.0 % | 11.2 % | 48.1 % | 9.2 % |
| Parcels per species from the zone, k = 250 (mean over species) | 11 | 21 | 9 | 13 | 14 | 10 | 28 | 120 | 23 |

The share differs by species, because each species is spread over its own land:

| Share of the EU sample at k = 250, by species | 11 | 12 | 13 | 14 | 15 | 17 | 20 | 21 | 24 |
|---|---|---|---|---|---|---|---|---|---|
| wheat | 5 % | 10 % | 5 % | 6 % | 6 % | 5 % | 11 % | 48 % | 4 % |
| barley | 5 % | 7 % | 4 % | 7 % | 5 % | 4 % | 9 % | 47 % | 13 % |
| oats | 6 % | 7 % | 3 % | 6 % | 4 % | 3 % | 9 % | 49 % | 13 % |
| maize | 4 % | 11 % | 3 % | 4 % | 7 % | 5 % | 15 % | 51 % | 1 % |
| rapeseed | 1 % | 6 % | 4 % | 2 % | 5 % | 4 % | 16 % | 58 % | 3 % |
| potatoes | 3 % | 7 % | 2 % | 4 % | 6 % | 3 % | 11 % | 52 % | 12 % |
| dry pulses | 6 % | 11 % | 4 % | 6 % | 7 % | 4 % | 10 % | 49 % | 3 % |
| forage legumes | 5 % | 11 % | 5 % | 7 % | 7 % | 5 % | 13 % | 44 % | 3 % |
| grassland | 5 % | 7 % | 3 % | 4 % | 4 % | 3 % | 7 % | 36 % | 31 % |

| Spearman correlation of EU − zone with the zone's share (9 zones) | k = 10 | k = 50 | k = 250 |
|---|---|---|---|
| TESSERA | +0.77 | +0.48 | +0.78 |
| U-Net | +0.70 | +0.70 | +0.70 |

- **The smaller a zone's share, the more the EU model loses there.** The relation holds for both arms. With 9 zones,
  TESSERA's rank correlations of 0.77 and 0.78 (k = 10 and 250) have p = 0.015 and 0.013, the U-Net's 0.70 has
  p = 0.036, and TESSERA's 0.48 at k = 50 (p = 0.19) is not significant.
- **Share alone does not explain the largest losses.** Zones 13 and 17 lose most at every k, and both lie mostly in
  one country: zone 13 in Spain (99 % of its pool), zone 17 in Bulgaria (84 %). There the zone's climate and its one
  national labelling system coincide, and this design cannot tell them apart.
- **Zone 24 does better than its 9 % share suggests, for two reasons.** Its own pool is the hardest of the nine:
  grassland is 91 % of its test parcels, maize, dry pulses and forage legumes are rare, and its zone model reaches
  only 0.20 to 0.32.
  - **Over-represented where it is common.** Zone 24 holds 31 % of the EU sample's grassland, over three times its
    average share of 9 %, and 12 to 13 % of its barley, oats and potatoes. Grassland F1 is +0.13 there at k ≤ 50.
  - **Real borrowing where it is rare.** It holds 1 % of the EU sample's maize and 4 % of its wheat, yet maize gains
    +0.23 and +0.35 at k = 10 and 50, and wheat +0.12. That learning comes from other zones, mostly zone 21, its
    neighbour (both mostly Finland and Sweden).

### 4. What the EU model is worth in local labels

![The EU model in zone labels against the zone labels it holds](figures_tessera_unet/kstar_home.png)

k\* is the EU model's score read off the zone model's curve (log-linear between k = 10, 50 and 250): the number of
local parcels per species that would give a zone model the same score. "Home" is the number of parcels per species
the EU sample draws from that zone: the zone's share times k, averaged over species. Per species it varies (previous
table). In zone 24 at k = 250 it is about 78 for grassland but 3 for maize, so there k\* overstates what foreign
labels are worth: part of it is home grassland.

| Zone | k = 50: home / k\* (mean curve) / k\* per draw | k = 250: home / k\* (mean curve) / k\* per draw |
|---|---|---|
| 11 | 2 / <10 / 17, <10, 44 | 11 / 22 / 121, <10, 42 |
| 12 | 4 / 11 / 11, <10, 16 | 21 / 113 / 61, 58, >250 |
| 13 | 2 / <10 / <10, <10, <10 | 9 / 18 / 11, 36, 18 |
| 14 | 3 / 18 / 40, <10, 23 | 13 / 71 / 52, 55, 245 |
| 15 | 3 / <10 / 26, <10, <10 | 14 / 51 / 95, <10, >250 |
| 17 | 2 / <10 / <10, <10, <10 | 10 / <10 / <10, <10, 16 |
| 20 | 6 / 16 / 21, <10, 19 | 28 / 37 / 37, 26, 50 |
| 21 | 24 / 19 / <10, 25, 29 | 120 / 151 / >250, 138, 107 |
| 24 | 5 / 113 / >250, 24, 112 | 23 / 211 / >250, 123, 184 |

- **At k = 250 the EU model is worth more than its home labels.** k\* exceeds the home parcels on the mean curve in 8
  of 9 zones (not zone 17), and in 21 of the 27 zone-draw pairs. The 200 or more foreign parcels per species
  therefore add something beyond the zone's own share.
- **But they add little.** In zone 13 the EU model holds 9 local and 241 foreign parcels per species and is worth 18
  local ones, so the 241 foreign parcels are worth about 9 local ones. In zone 20, 222 foreign parcels add about 9;
  in zone 12, about 90. Only in zone 24 do foreign labels seem to come close to local ones, and even there part of
  the effect is its over-represented home grassland.
- **At k = 50, k\* is below 10 in 4 zones.** Ten local parcels per species beat the whole EU model there. 12 of the
  27 pairs cannot be resolved because the zone curve starts at k = 10.
- **k\* is noisy per draw.** The zone curves are flat (0.06 to 0.14 between k = 10 and 250), so a small
  change in the EU score moves k\* a lot: zone 15 at k = 250 reads 95, below 10 and above 250 in its three draws.
  Read the mean curve, and the direction rather than the value.

### 5. Which crops

![Per-species F1 of TESSERA's EU model minus its zone model](figures_tessera_unet/species_diff.png)

| TESSERA, F1 zone model / EU model (EU − zone), mean over supported zones and draws | k = 10 | k = 50 | k = 250 |
|---|---|---|---|
| wheat | 0.510 / 0.563 (+0.053) | 0.598 / 0.565 (−0.033) | 0.644 / 0.603 (−0.041) |
| barley | 0.432 / 0.401 (−0.031) | 0.564 / 0.481 (−0.083) | 0.623 / 0.562 (−0.061) |
| oats | 0.160 / 0.137 (−0.022) | 0.196 / 0.167 (−0.029) | 0.281 / 0.212 (−0.069) |
| maize | 0.671 / 0.681 (+0.010) | 0.663 / 0.739 (+0.076) | 0.718 / 0.733 (+0.015) |
| rapeseed | 0.607 / 0.622 (+0.015) | 0.645 / 0.535 (−0.110) | 0.702 / 0.633 (−0.069) |
| potatoes | 0.176 / 0.176 (−0.000) | 0.223 / 0.193 (−0.029) | 0.259 / 0.230 (−0.029) |
| dry pulses | 0.167 / 0.123 (−0.044) | 0.234 / 0.186 (−0.048) | 0.269 / 0.248 (−0.021) |
| forage legumes | 0.256 / 0.171 (−0.085) | 0.297 / 0.199 (−0.098) | 0.351 / 0.247 (−0.104) |
| grassland | 0.708 / 0.585 (−0.123) | 0.757 / 0.622 (−0.135) | 0.794 / 0.703 (−0.091) |

- **Grassland and forage legumes lose most** under the EU model, about 0.1 at every k. Zone 17 stands out, at −0.26
  to −0.44 for both. Both classes are national categories as much as crops: what a country files as permanent
  grassland, temporary grass or clover-grass mix differs. A model that learns them from 19 countries at once learns a
  blurred class.
- **Maize gains** under the EU model at every k, by up to +0.35 in zone 24, where maize is rare. Wheat gains at
  k = 10. These are crops that look alike across Europe, where foreign examples transfer.
- **Rapeseed** loses at k = 50 in the subtropical zones 13 to 15 (−0.19 to −0.24). A likely reason is that its
  season there differs from that of the northern rapeseed, which dominates the EU sample (zones 20 and 21 hold 74 %
  of its EU parcels).
- **Grassland drives most of the OA drop.** Grassland is 33 to 91 % of each zone's test parcels (77.8 % in zone 11,
  91.0 % in zone 24, 33.0 % in zone 13), so it weighs on OA much more than on Macro-F1, which counts each species
  once. The check on TESSERA's stored predictions:

  | TESSERA, EU − zone, mean over zones and draws | k = 10 | k = 50 | k = 250 |
  |---|---|---|---|
  | OA, all test parcels | −0.060 | −0.089 | −0.066 |
  | OA, grassland parcels left out | +0.010 | −0.041 | −0.038 |
  | Grassland recall | −0.144 | −0.157 | −0.118 |
  | Share of parcels predicted as grassland | −0.067 | −0.070 | −0.052 |

  The EU model calls fewer parcels grassland and misses about 0.12 to 0.16 more of the true grassland. Without
  grassland the OA gap halves at k ≥ 50 and vanishes at k = 10.
- **Weak species stay weak in both models.** Oats, potatoes, dry pulses and forage legumes stay below 0.36 F1 even
  for the zone model at k = 250. Most of the remaining error lies there, whatever the scope.

### 6. TESSERA against the U-Net

![TESSERA minus U-Net per zone](figures_tessera_unet/arm_diff.png)

| Model | k | TESSERA | U-Net | TESSERA − U-Net | cells with TESSERA ahead |
|---|---|---|---|---|---|
| zone | 10 | 0.406 | 0.234 | +0.172 | 27 of 27 |
| zone | 50 | 0.460 | 0.327 | (+0.133) | 27 of 27 |
| zone | 250 | 0.512 | 0.379 | (+0.133) | 27 of 27 |
| EU | 10 | 0.380 | 0.178 | +0.202 | 27 of 27 |
| EU | 50 | 0.407 | 0.265 | (+0.142) | 27 of 27 |
| EU | 250 | 0.460 | 0.249 | (+0.210) | 27 of 27 |

- **TESSERA wins every cell.** Its margin is 0.17 to 0.20 at k = 10, where both arms trained.
- **The k ≥ 50 margins are upper bounds,** since the U-Net had not converged there.
- **The gap is wider than in Estonia.** In the crop-only workflow at K = 5 % (about 4,000 parcels, 45 epochs),
  TESSERA led the U-Net by 0.056 per parcel.
- **Part of the gap is the network, not only the encoder.** The comparison also mixes the head and the update size:
  a parcel-mean MLP fed 32 parcels per update against a decoder with a parcel head fed about 4.
- **End-to-end training from few parcel labels is a known weak point of the U-Net.** In
  `experiments/2026-12-10_parcel_head_on_decoder`, its parcel head at K = 5 % fell 0.16 below a parcel MLP on the raw
  bands.
- **What remains clear.** At k = 10, where both arms trained, the frozen embedding gives a 10 m parcel classifier
  that learns from 10 parcels per species what the U-Net from scratch cannot. How large the gap is at larger budgets
  needs a U-Net that converges.

### 7. The validation check

![Validation-chosen state against last state](figures_tessera_unet/valcheck.png)

| Validation-chosen minus last, parcel Macro-F1 | k = 10 | k = 50 | k = 250 | chosen update (median) |
|---|---|---|---|---|
| TESSERA | +0.009 | +0.015 | +0.011 | 2,000 at every k |
| U-Net | −0.016 | −0.002 | +0.012 | 3,999 / 9,999 / 7,999 |

- **TESSERA overfits under this schedule.** Its validation loss is lowest at the first check, update 2,000, in 68 of
  the 90 fits, and rises after it. The state chosen there scores about 0.01 above the last state.
- **The paired gap shrinks a little at k ≤ 50 but keeps its sign.** On the validation-chosen state TESSERA's EU − zone
  gap is −0.018, −0.035 and −0.052 at k = 10, 50 and 250, against −0.026, −0.053 and −0.052 on the last state. The EU
  model gains more from the earlier state than the zone models at small k, so the last state overstates the zone
  models' lead by up to 0.02 there. At k = 250 it is unchanged.
- **The U-Net's chosen update falls late** at k ≥ 50, consistent with unfinished training (section 1).

## Analysis

**For Q4, with the frozen embedding that trains cleanly:**
- **Labels from the target zone beat the same number of labels spread over Europe.** Over the 9 zones the zone model
  leads by about 0.05 parcel Macro-F1 at k = 50 and 250 (0.035 at k = 50 on the validation-chosen state). That is
  the price of a pan-European naive sample at a fixed
  budget, measured on parcels the two models share.
- **Most of it is dilution of local labels.** The EU sample follows land, so a small zone gets 4 to 6 % of it: 9 to
  14 parcels per species at k = 250. The EU model behaves like a zone model with somewhat more than those local
  parcels. Its foreign parcels count for something (k\* above home in 8 of 9 zones), but far less than local ones.
- **The rest is how different a zone is.** The losses are largest where the zone is one country with its own climate
  and labelling (Spain's zone 13, Bulgaria's zone 17), and in the classes whose meaning is national (grassland,
  forage legumes). Crops that look alike across Europe (maize, and wheat at low k) gain from the wider sample.
- **The EU model is close to the zone model only where the zone dominates or borrows.** Zone 21 dominates the sample.
  Zone 24 is over-represented in grassland, its main class, and borrows maize and wheat from other zones.

**What this does not show:**
- **Not that the EU model is a bad choice.** It is one model for nine zones. A zone model needs its own k parcels per
  species in every zone, nine times the labels in all. At equal total labels (one EU model at 9k against nine zone
  models at k each) the comparison could differ, and these runs do not make it. They compare one model per zone
  against one model at the same per-species budget.
- **Not the U-Net's answer.** At k = 10, where it trained, the U-Net agrees in direction (−0.056, EU behind in 8 of 9
  zones), with a larger gap than TESSERA (−0.026). At larger budgets its gaps are set by convergence.

**Against the token-grid diagnostic:** TerraMind's EU model at k = 250 with about 12 parcels per update scored 0.288
against its zone models' 0.266. But zone 21's model was itself unconverged (0.147), and without zone 21 the gap is
−0.002. The token-grid arms' answer is open until they are rerun with equal parcels per update.

## Caveats

- **Three draws, one test set.** The spread above is between draws only. Test sampling, with parcels clustered in
  blocks, adds variance that is not measured. The predictions are stored, so a block bootstrap over test blocks would
  give intervals without a refit.
- **The U-Net is not converged at k ≥ 50, and partly not at k = 10** (zone 11, loss 1.04). Every U-Net number at
  k ≥ 50 is a floor.
- **TESSERA against U-Net is not encoder against scratch alone:** the head and the parcels per update differ too.
- **TESSERA's scored state overfits:** about 0.01 below the validation-chosen state. The EU model loses more to it at
  k ≤ 50, so on that state the gap is 0.008 and 0.018 smaller at k = 10 and 50 (section 7).
- **Single-country zones.** In zones 13 and 17 the zone shift and the national labelling shift coincide.
- **Thin supports.** Zone 24's maize, dry pulses and forage legumes have 11 to 19 test blocks. Zone 11 is scored
  without rapeseed (18 test parcels), and its pool holds only 102 rapeseed parcels, so it takes all it has at k = 250.
  Zone 24 does the same for maize (213), dry pulses (198) and forage legumes (164).
- **One sampling design.** The EU sample follows land (zone 21 is 48 %). A sample with an equal share per zone
  (option C of the planning, not run) would give small zones more local labels and likely a smaller gap there.
- **One year (2021)** and the 19 countries' samples of the 9 zones, not all of Europe's cropland.

## Next steps

1. **The rerun decision, still open.** Should TerraMind, THOR, Prithvi and the U-Net be refitted, zone and EU models
   at every k, with about 12 labelled parcels per update (360 fits, about 5 to 7 days on the cluster)? The U-Net needs
   it most. Even at 12 parcels per update it ends at loss 0.92 in zone 13, so it may also need more updates or another
   learning rate. That would be a change to decision 14 and is the user's call.
2. **Intervals.** A block bootstrap over each zone's test blocks, on the stored predictions, for the EU − zone gap and
   for TESSERA − U-Net.
3. **Separating share from scope.** An EU sample with an equal share per zone (option C), at least for TESSERA, which
   costs minutes. It tells how much of the gap is dilution of local labels and how much is the zone being different.
4. **Equal total labels.** The EU model at 9k parcels per species against the zone models at k, to compare at equal
   labelling cost. For TESSERA this costs minutes, but it needs a new EU draw beyond rank 250.
5. **Cross-zone tests (Q2)** from the stored last states, without refits, once the arms to report are settled.

An entry in `pipeline.md` section 11 can be proposed once the rerun question is settled.
