# Do frozen foundation models need fewer labels, and do they travel better across climates? Final report, 2 January 2027

All runs are finished: eight models on the same parcels, 720 fits. This report replaces the version of 22 December 2026
(commit 34a31c4), which had TESSERA and the raw bands complete and 7 of the 360 rerun fits. That version, with the longer
TESSERA analysis, is kept as [REPORT_tessera_raw.md](REPORT_tessera_raw.md); its scores are unchanged here.

## Answer

- **One of the six foundation models does better than the raw bands: TESSERA.** With labels from the zone itself it scores
  0.406, 0.460 and 0.512 parcel Macro-F1 at k = 10, 50 and 250 labelled parcels per crop, against 0.317, 0.391 and 0.470
  for the raw bands. AlphaEarth, Prithvi, AgriFM, TerraMind and THOR score below the raw bands at every k, with both
  kinds of labels.
- **TESSERA needs fewer labels.** The raw bands need about 70 parcels per crop to match TESSERA with 10, and about 200 to
  match it with 50.
- **TESSERA also depends less on where the labels come from.** Labels from all of Europe instead of the zone cost it 4 to
  10 % of its score, and the raw bands 16 to 19 %. Labels from another climate group cost it 23 to 27 %, and the raw bands
  41 to 42 %.
- **The other five do not show this.** With Europe-wide labels they also lose slightly less Macro-F1 than the raw bands, but
  so does the U-Net trained from scratch, which has no pretraining. They have less to lose, because they start lower.
- **Small fields explain part of the low scores of the four patch models** (Prithvi, AgriFM, TerraMind, THOR). On fields
  above 10 ha TerraMind and Prithvi come within 0.03 of the raw bands; below 1 ha they are 0.15 to 0.16 behind.
- **What this does not say.** The patch models were trained with a large decoder, the other three inputs with a small
  classifier. So this compares complete pipelines. It does not show that the features of the patch models are worse.

## Setup

| | |
|---|---|
| Questions | Does a frozen foundation model need fewer labels than a model on the raw bands? Does it lose less when the labels come from all of Europe, or from another climate? |
| Labels | k = 10, 50 or 250 parcels for each of 9 crops, 3 nested draws. **Own:** from the zone that is tested. **EU:** the same number from all 9 zones together, without regard to climate. Every model trains on the same parcels |
| Test | 9 GAEZ zones in 19 countries, 2021: 1.27 million parcels, the same for every model. Score: parcel Macro-F1 over the crops each zone supports (zone 11 without rapeseed), averaged over the 9 zones and 3 draws |
| Small classifier (about 0.2 M trained weights) | **TESSERA v2**, **AlphaEarth** and the **raw bands** (168 monthly Sentinel-1 and -2 values). Each is averaged over the parcel and goes into the same MLP |
| Decoder and classifier | **Prithvi** (62.9 M trained weights), **TerraMind** and **THOR** (53.4 M each), **AgriFM** (14.5 M): frozen encoder, trained decoder, decoder output averaged over the parcel. **U-Net from scratch** (15.0 M): the same, with its own encoder trained as well |
| Inputs | Sentinel-2 and Sentinel-1, except Prithvi and AgriFM (Sentinel-2 only) and AlphaEarth (its published yearly embedding) |
| Training | 10,000 updates of 32 labelled parcels for every model; no validation label is used; the last state is scored |
| Figures | `report_all.py` writes `figures_all/`; all numbers are in [figures_all/tables.md](figures_all/tables.md) |

## 1. Who needs fewer labels?

![Parcel Macro-F1 against the number of labelled parcels per crop, for the eight models](figures_all/fig1_labels.png)

*How to read it.* One line per model; higher is better. Left: trained on labels of the tested zone. Right: on as many
labels from all of Europe. The bands show the range of the three draws. The four patch models share the green colour.

| Parcel Macro-F1 | own, k = 10 | k = 50 | k = 250 | EU, k = 10 | k = 50 | k = 250 |
|---|---|---|---|---|---|---|
| **TESSERA v2** | **0.406** | **0.460** | **0.512** | **0.380** | **0.407** | **0.460** |
| Raw bands | 0.317 | 0.391 | 0.470 | 0.259 | 0.313 | 0.393 |
| AlphaEarth | 0.292 | 0.349 | 0.397 | 0.249 | 0.298 | 0.350 |
| U-Net from scratch | 0.237 | 0.316 | 0.404 | 0.191 | 0.254 | 0.347 |
| Prithvi | 0.195 | 0.290 | 0.351 | 0.138 | 0.245 | 0.294 |
| AgriFM | 0.192 | 0.275 | 0.353 | 0.156 | 0.224 | 0.285 |
| TerraMind | 0.156 | 0.255 | 0.342 | 0.128 | 0.201 | 0.284 |
| THOR | 0.154 | 0.246 | 0.310 | 0.128 | 0.208 | 0.262 |

- **TESSERA leads at every k.** On the same zone and draw it beats the raw bands in 79 of 81 comparisons with own labels
  and in all 81 with EU labels. Its lead shrinks as labels grow, from 0.089 to 0.041.
- **The five other foundation models do not save labels.** With 250 parcels per crop, AlphaEarth reaches what the raw
  bands reach with about 57. Prithvi and AgriFM reach what they reach with about 20, TerraMind with about 17, and THOR
  with fewer than 10.
- **The four patch models also stay below the U-Net from scratch** on average, at every k and with both kinds of labels.
  Single comparisons go the other way, most often for Prithvi with EU labels at k = 50 (10 of 27).
- **It is not one zone or one crop.** At k = 250 with own labels, TESSERA is first and the raw bands are second in all 9
  zones and for all 9 crops, although in zone 11 the two are level (0.375 and 0.374).

## 2. What do labels from all of Europe cost?

![Score with the zone's own labels and with Europe-wide labels, per model and k](figures_all/fig2_origin.png)

*How to read it.* The filled dot is the score with the zone's own labels, the open dot the score with as many labels from
all of Europe. The number is the difference. A good model is far to the right **and** has a short line.

| Cost of EU labels: Macro-F1 (share of the own score) | k = 10 | k = 50 | k = 250 |
|---|---|---|---|
| **TESSERA v2** | 0.026 (4 %) | 0.053 (9 %) | 0.052 (10 %) |
| Raw bands | 0.058 (17 %) | 0.078 (19 %) | 0.078 (16 %) |
| AlphaEarth | 0.043 (11 %) | 0.051 (13 %) | 0.047 (11 %) |
| U-Net from scratch | 0.046 (16 %) | 0.062 (18 %) | 0.057 (13 %) |
| Prithvi | 0.057 (26 %) | 0.045 (13 %) | 0.056 (15 %) |
| AgriFM | 0.037 (16 %) | 0.051 (15 %) | 0.068 (18 %) |
| TerraMind | 0.028 (14 %) | 0.054 (18 %) | 0.058 (16 %) |
| THOR | 0.026 (11 %) | 0.038 (14 %) | 0.048 (14 %) |

- **Own labels are better for every model at every k,** on average. This result does not depend on the model.
- **TESSERA is the only one that combines a high score with a small cost.** With Europe-wide labels it does about as well
  as the raw bands with the zone's own labels: 0.380, 0.407 and 0.460 against 0.317, 0.391 and 0.470.
- **A short line alone proves nothing.** The raw bands lose the most Macro-F1 at every k, so every foundation model seems
  more robust. But the U-Net also loses less than the raw bands without any pretraining, and THOR has one of the shortest
  lines because it scores low everywhere. As a share of the score, Prithvi at k = 10 (26 %) and AgriFM at k = 250 (18 %)
  even lose more than the raw bands.
- **The patch models should not be ranked on this.** Their cost changes as much between draws as between models
  (TerraMind at k = 10: 0.008 to 0.057).

## 3. Does field size explain the patch models?

![Score minus the raw bands' score by field size, zone models at k = 250](figures_all/fig3_field_size.png)

*How to read it.* Each line is a model's score minus the raw bands' score on fields of that size; zero is as good as the
raw bands. Own labels, k = 250, over the 7 zones that have enough fields in every size class.

- **The gap closes on large fields for TerraMind and Prithvi,** from −0.16 and −0.15 below 1 ha to −0.02 and −0.03 above
  10 ha. THOR (−0.19 to −0.08) and AgriFM (−0.14 to −0.08) recover only part of it.
- **A likely reason is the size of their patches.** One patch of TerraMind or THOR (160 m) covers 2.6 ha and one of Prithvi
  (140 m) 2.0 ha, more than most fields here: 54 % of the test parcels in this figure are below 1 ha. AgriFM has finer
  levels, from 40 m, and its line is flatter.
- **It is not the whole reason.** Even above 10 ha none of the four passes the raw bands, and TESSERA is 0.04 above them.

## 4. What do labels from another climate cost?

Only TESSERA, AlphaEarth and the raw bands were tested this way. Each zone's model was scored on the other 8 zones,
without training it again.

![Score on the own zone, on another zone of the same climate group and on a zone of another group](figures_all/fig4_climate.png)

*How to read it.* From right to left: trained on the tested zone, on another zone of the same climate group, and on a zone
of another climate group. The percentage is the loss from the first to the last.

| Score (loss) | k | own zone | same climate group | another climate group |
|---|---|---|---|---|
| **TESSERA v2** | 10 | 0.406 | 0.347 (14 %) | 0.287 (27 %) |
| | 50 | 0.460 | 0.408 (11 %) | 0.342 (23 %) |
| | 250 | 0.512 | 0.440 (13 %) | 0.380 (26 %) |
| Raw bands | 10 | 0.317 | 0.247 (21 %) | 0.184 (41 %) |
| | 50 | 0.391 | 0.313 (18 %) | 0.230 (41 %) |
| | 250 | 0.470 | 0.372 (20 %) | 0.275 (42 %) |
| AlphaEarth | 10 | 0.292 | 0.241 (15 %) | 0.178 (37 %) |
| | 50 | 0.349 | 0.280 (19 %) | 0.213 (37 %) |
| | 250 | 0.397 | 0.316 (20 %) | 0.220 (44 %) |

- **Changing climate costs every model more than changing zone within a climate.** The ratio stays at 1.5 to 1.9 without
  the cold zone 24, which is the weakest zone and lies only in pairs of different climate.
- **TESSERA loses clearly less,** and its lead over the raw bands grows with the distance: at k = 250 it is 0.041 in the
  own zone, 0.068 within the climate group and 0.104 in another group.
- **AlphaEarth travels like the raw bands.** So this advantage is TESSERA's, not one of embeddings in general.
- **More labels do not reduce the loss.** It is about the same at k = 10 and k = 250 for TESSERA and the raw bands.

## 5. TESSERA in detail

![Every TESSERA zone model and the EU model on every zone, per k](figures_transfer/fig1_matrix.png)

*How to read it.* A row is a model, a column a test zone, the number the score. White is as good as the zone's own model
(framed), red is worse, blue is better.

- **The temperate zones (17, 20, 21) behave almost as one:** their models lose 6 to 10 % among themselves.
- **The cold zone (24) is apart.** Its model loses 33 to 53 % elsewhere.
- **A neighbour can be better than the own model.** At k = 250 zone 13's model (Spain) beats the own models of zones 12
  and 14 by 0.04.
- **The EU model loses most in zones 13 (Spain) and 17 (Bulgaria),** 17 to 23 %. Each holds only 4 % of the EU labels and
  lies mostly in one country.

![Per-crop F1 change under each kind of transfer, TESSERA](figures_transfer/fig6_species.png)

- **Cereals depend most on climate.** Between climate groups barley loses 0.18 to 0.23 F1, wheat 0.13 to 0.17 and oats
  0.10 to 0.17. Their calendar shifts with the climate.
- **Maize travels best,** with a loss of 0.05 to 0.08, and it gains from Europe-wide labels.
- **Grassland and forage legumes lose with every kind of foreign label.** They are partly national categories.

[REPORT_tessera_raw.md](REPORT_tessera_raw.md) has the rest: the best foreign model per zone, the scores on all of Europe's parcels and the
paired comparisons.

## Analysis

**Label number.** The advantage at few labels belongs to TESSERA. It cannot be stated for frozen foundation models as a
group: in this experiment five of six need more labels than the raw bands for the same score.

**Label origin.** The same holds for climate. TESSERA's embedding makes a model less tied to the place of its labels, in
all three tests (Europe-wide labels, another zone, another climate). It does not remove the cost of crossing a climate
boundary. AlphaEarth, the other embedding under the same classifier, shows no such advantage between climate groups.

**Why TESSERA and not the others?** Two differences are mixed here. TESSERA reads the monthly series of each 10 m pixel,
and its features go into a small classifier. The patch models describe areas of 40 to 320 m and need a large decoder,
trained on only 90 to 2,250 parcels. Field size explains part of their gap. The number of trained weights is probably not
the main cause: AgriFM trains about as many as the U-Net and still scores below it, although it lacks the radar input the
U-Net has. The experiment cannot separate these causes.

**For the IGARSS paper.** The two questions of the introduction now have a clear answer, but it is "TESSERA does, the
others do not", not "GFMs do". The paper should state the number of models for each claim, and say in the methods that
the two groups of models differ in decoder and resolution.

## Caveats

- **Pipelines, not encoders.** See the last point of the answer. This is the most important limit for the paper.
- **Transfer to other zones is tested for three models only.** Nothing can be said about the patch models or the U-Net
  there. The U-Net's transfer scores of 18 December came from the first grid's schedule and are no longer used.
- **Three draws, one training seed per draw, one year (2021).** No interval is computed. The main differences are far
  larger than the range of the draws; the order within the patch models is not certain.
- **Europe-wide labels include some of the tested zone:** nearly half come from zone 21, and 4 to 11 % from each of the
  others (appendix A3).
- **The relative loss divides by the own score,** so it reacts strongly where that score is low. Both forms are shown.
- **Climate and country coincide** in zones 13 (Spain) and 17 (Bulgaria), and the cold group is a single zone.

## Next steps

1. **The small classifier on the patch models' features:** average the frozen features of TerraMind, THOR, Prithvi and
   AgriFM over each parcel and train the same MLP as for TESSERA. It would show whether the features or the decoder cause
   the gap, and it is the check a reviewer is most likely to ask for. The features must be computed again once, since
   the cluster deletes them after each job.
2. **The other zones for the patch models and the U-Net,** from the stored model states, without training again. This would
   extend section 4 from three to eight models.
3. **The `AlphaEarth` branch** (`worktree-alphaearth-zones`, commit 95125d4) holds the code and report of the AlphaEarth
   runs and is not merged into `main` yet.

## Appendix

### A1. Did the models train?

Yes. The final training loss is below 0.1 on average for every model and k, where chance is 2.20, with two exceptions at
k = 250: AlphaEarth (0.115) and the U-Net (0.230, at most 0.394), which fits its parcels less tightly. The first grid
had 4 image chips per update, and its patch and U-Net models did not learn from Europe-wide labels at k of 50 and more. The
rerun has 32 labelled parcels per update, as the small classifier has:

| First grid / rerun | own, k = 10 | k = 50 | k = 250 | EU, k = 10 | k = 50 | k = 250 |
|---|---|---|---|---|---|---|
| U-Net from scratch | 0.234 / 0.237 | 0.327 / 0.316 | 0.379 / 0.404 | 0.178 / 0.191 | 0.265 / 0.254 | 0.249 / 0.347 |
| Prithvi | 0.181 / 0.195 | 0.253 / 0.290 | 0.310 / 0.351 | 0.163 / 0.138 | 0.176 / 0.245 | 0.213 / 0.294 |
| TerraMind | 0.147 / 0.156 | 0.207 / 0.255 | 0.281 / 0.342 | 0.129 / 0.128 | 0.096 / 0.201 | 0.120 / 0.284 |
| THOR | 0.145 / 0.154 | 0.207 / 0.246 | 0.262 / 0.310 | 0.126 / 0.128 | 0.157 / 0.208 | 0.131 / 0.262 |

### A2. Checks

- **Same test:** every fit is scored on the same parcels with the same reference crops (checked by hash in `report_all.py`),
  and every model trains on the same drawn parcels.
- **Same numbers:** the scores of TESSERA, the raw bands and AlphaEarth equal those of their earlier reports in all 2,430
  cases.
- **The choice of training state does not change the answer.** With the state of lowest validation loss instead of the last
  one, TESSERA stays first and the raw bands second at every k. The patch models stay below the U-Net
  (`figures_all/tables.md`).
- **Stored states:** reloaded for the tests on other zones, they give the same class on the home zone for at least 99.96 %
  of the parcels, for all three models.

### A3. Where the EU sample comes from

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

### A4. Species mix of each zone's test parcels (%)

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

### A5. Runs

- **Small classifier:** TESSERA on the cluster (10 to 13 December, 13.3 h, mostly encoding), the raw bands and AlphaEarth on
  the JupyterHub (21 and 25 December, about 30 s per fit).
- **Rerun** (`p32.yaml`): cluster jobs 908418 to 908457, 21 to 31 December, 360 fits, 684 GPU-hours, all completed.
- **AgriFM** ([its folder](../2026-12-30_agrifm_zones/README.md)): cluster jobs 928417 to 928426, 31 December to 1 January,
  90 fits, 42 GPU-hours, all completed.
