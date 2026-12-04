# XAI on crop-only TESSERA in Portugal, with Estonia as reference and Portugal's U-Net baseline: report, 4 December 2026

**Answer.**

- **Portugal, against its own AUC map.** For fields Portugal's TESSERA model predicts correctly, its window ranking
  agrees with what separates the crop in Portugal's data for **3 of 12 species**: grassland, oats and vineyards. It
  partly agrees for 5 (wheat, maize, vegetables, soy, dry pulses) and does not agree for olive, orchards, barley and
  fallow. Properties carry no species-specific signal: pooled over species, the ranking follows the species' own map
  no better than the other species' maps (−0.05). The two property agreements (maize, dry pulses) are close to chance.
  Estonia's crop-only arm, the same architecture, agrees on windows for 4 of 11 species and on properties for 1. In
  both countries the model's timing agrees for a quarter to a third of the crops, and the property rarely.
- **Does the evidence move with the season (Q5)? Mostly not.** The crops' green season comes 3 months earlier in
  Portugal for wheat, barley, oats and grassland, and 4 for dry pulses (their NDVI peaks in March or February, against
  June in Estonia). Maize peaks in August in both.
  - **Wheat** is the only crop whose evidence moves the right way under all three methods: 1.0 to 1.4 months earlier,
    less than half the green season's shift.
  - **Maize**, whose season does not move, keeps its evidence in July to August.
  - **Oats, barley, grassland and dry pulses** move little, or the methods disagree on the direction.

  The model keeps its evidence in late spring and early summer in both zones. In Portugal that is when the winter
  cereals' NDVI falls after the March peak. This shift test was added after the first zone test, and the AUC maps
  turned out to be a poor seasonal reference: they move with each country's competitors as much as with the crop.
- **Portugal's U-Net baseline.** The baseline is much weaker than TESSERA: pixel Macro-F1 0.315 against 0.457. It gets
  250 of the 465 explained fields right. **On the same 233 fields, it follows Portugal's AUC map more closely than
  TESSERA at every level**:

  | level | own minus other maps, U-Net | TESSERA |
  |---|---|---|
  | windows | +0.45 | +0.33 |
  | properties | +0.11 | −0.05 |
  | cells | +0.17 | +0.01 |

  This is the Estonian pattern again: the model that reads raw bands lines up better with what single blocks separate.
  The two models also rely on the same windows for the same field (Spearman 0.71, against 0.41 with other fields of
  the species).

All chain checks pass, and every explanation adds up. Everything rests on one fit per model. 18 parcels had been
sampled twice; removing the second copies changed no verdict.

## Setup

| | |
|---|---|
| Models | **Portugal TESSERA**: frozen TESSERA v2 Medium + per-pixel MLP, K = 100 %, 21 species (`experiments/2026-12-03_transfer_pt_fr`), pixel Macro-F1 0.457, parcel 0.348. **Estonia TESSERA**: the main workflow's crop-only arm, same architecture, 20 classes summed into species, 0.618 / 0.603. **Portugal U-Net**: ResNet-18 U-Net from scratch on the 168 monthly S2 + S1 channels, K = 100 %, 0.315 / 0.219. No retraining |
| Fields | **Portugal**: test fields TESSERA predicts correctly, at most 40 per species and 3 per species and chip: **465** fields in 73 chips, after removing 18 second copies of parcels that cross a chip edge; 455 also right by the explained score, 420 in the 13 species with an AUC map. **Estonia**: the focused run's sample, **428** after removing 12 second copies; 417 right by the crop-only model's score. **U-Net**: Portugal's fields, 250 right by its score, 235 in species with a map |
| Blocks, score | as `experiments/2026-11-26_xai_tessera_blocks`: 10 three-month windows, 6 band groups, NDVI and NDMI (the index swap), 80 window × property cells; the field-interior mean of log p(species) |
| AUC maps | each country's own, from its training fields: Portugal 58,191 fields, 13 species with 200 or more (`auc_map_crop.py`); Estonia the focused run's. Each map is one species against the rest of its own country |
| Reference | each country's species-balanced training mean. The U-Net's equals TESSERA's on the 12 shared inputs (largest difference 0.0) |
| Methods | occlusion; SHAP (12 months, 16 permutations, summed to windows; 6 band groups exact); IG (32 steps); drop for TESSERA (a missing frame). The U-Net as in `experiments/2026-12-03_xai_unet_baseline`: no drop, the atmospheric bands B01 and B09 as a seventh SHAP player, whole-chip occlusion beside field scope |
| Runs | hub RTX A4000, 3 and 4 December 2026, shared with the other session's training: Portugal TESSERA and U-Net side by side (about 2.5 hours each), then Estonia (4 hours). Commits `9d92f2c`, `20f643a`, `ccb18f1` and this one |

## Checks

| Check | Result |
|---|---|
| Chain against the stored predictions, 300 test chips (pass ≥ 99.0 % pixels and ≥ 99.5 % parcels, set before) | Portugal TESSERA **99.85 % / 99.87 %**; Estonia TESSERA **99.63 % / 99.93 %**; Portugal U-Net **99.994 % / 100 %** |
| Test scores recomputed from the stored predictions (`metrics_crop.py`) | equal to the logged pixel Macro-F1 for all three, and to Estonia's stored parcel Macro-F1 (0.6027 against 0.6022) |
| SHAP: the parts add up to the total | exact for every chip (largest gap 0.0000) |
| IG completeness, median over chips | TESSERA Portugal 0.18 %, Estonia 0.20 %; U-Net 0.28 % |
| One copy per parcel | 18 parcels in Portugal's sample and 12 in Estonia's crossed a chip edge and were sampled in both chips. The copy with more interior pixels is kept. **No verdict changed** for either Portuguese model |
| U-Net, field against whole chip | the same block ranking (Spearman 0.85 to 0.98). But hiding only the field's pixels gives 54 to 88 % of the fall that hiding the whole chip does: in Portugal the U-Net reads more of the surroundings than in Estonia (96 to 103 %), most for grassland (54 %) and vegetables (56 to 66 %). The verdicts rest on rankings, so they hold; the U-Net's field-scope evidence is understated |
| U-Net, atmospheric bands | 5 % of the band-group SHAP; hiding them all year costs nothing (median fall 0.00) |

## Results

### Portugal: TESSERA against Portugal's AUC map

![Verdict, Portugal TESSERA](figures/PT/verdict.png)

**What it shows.** Per species and level: the consensus ranking's Spearman with the species' own AUC map minus with
the other species' maps (dot, 95 % interval over fields). At the right, the share of fields whose top block is a main
AUC cue. *Agrees*: the interval is above 0 and the share is at least half; *partly*: one of the two.

| species | F1 (pixel) | fields | windows (hit; chance) | properties (hit; chance) | cells (hit; chance) |
|---|---|---|---|---|---|
| grassland | 0.90 | 40 | **agrees** (85 %; 20 %) | partly (50 %; 12 %) | **agrees** (53 %; 3 %) |
| vineyards | 0.70 | 38 | **agrees** (50 %; 20 %) | does not (0 %; 12 %) | does not (0 %; 3 %) |
| oats | 0.21 | 39 | **agrees** (77 %; 30 %) | does not (8 %; 25 %) | does not (18 %; 5 %) |
| maize | 0.84 | 38 | partly (13 %; 10 %) | agrees (100 %; 62 %) | partly (42 %; 6 %) |
| vegetables | 0.46 | 36 | partly (39 %; 10 %) | partly (89 %; 25 %) | partly (33 %; 3 %) |
| wheat | 0.53 | 40 | partly (10 %; 10 %) | does not (0 %; 12 %) | does not (0 %; 1 %) |
| soy | 0.27 | 18 | partly (67 %; 20 %) | does not (0 %; 12 %) | does not (6 %; 3 %) |
| dry pulses | 0.17 | 17 | partly (29 %; 20 %) | agrees (53 %; 38 %) | partly (18 %; 7 %) |
| olive | 0.70 | 38 | does not (32 %; 20 %) | does not (34 %; 38 %) | does not (11 %; 4 %) |
| orchards | 0.48 | 38 | does not (24 %; 20 %) | does not (0 %; 12 %) | does not (0 %; 3 %) |
| barley | 0.50 | 33 | does not (9 %; 40 %) | does not (27 %; 50 %) | does not (3 %; 9 %) |
| fallow | 0.08 | 40 | does not (20 %; 20 %) | does not (30 %; 25 %) | does not (0 %; 4 %) |

Triticale (5 fields) is left out. Potatoes, sunflower, forage legumes and rapeseed have no Portuguese map (under 200
training fields).

**What it means.**

- **Timing agrees for grassland, vineyards and oats.** Grassland's evidence sits in June to September, where its AUC
  is highest (red-edge in summer). Vineyards' has two peaks, spring (by occlusion) and autumn (by SHAP); the autumn
  one is where radar VH separates them best. Oats' sits in April to June, within the spring windows where radar VV
  separates them.
- **Property agreements are uninformative.** Maize's 100 % is against a chance of 62 %: five of the eight properties
  are main cues for maize in July to September. Dry pulses' 53 % is against 38 %. Pooled over species, the property
  ranking follows the own map no better than the other species' maps (consensus −0.05, occlusion −0.08).
- **Permanent crops and barley disagree.** Olive and orchards are separated in the data by spring radar (orchards) or
  autumn SWIR and VH (olive). The model's evidence for them is small (occlusion falls of 0.2 to 0.4 log units, against
  2 for oats) and spread over the year. Barley's best AUC is in July to September in the visible bands, probably
  after harvest. The model reads barley in the growing season, May to July.
- **By method,** the windows by SHAP and occlusion follow the map best (pooled own minus other +0.24 and +0.18), IG
  less (+0.12), drop least (+0.03). In Estonia drop agrees best (below).
- **Confident fields** (p ≥ 0.95, 70 fields) agree more: windows hit 54 % against 30 % for other maps. They are
  mostly maize (27), vineyards (14) and vegetables (12), so this is partly a species mix.

Per species, with each method's windows, months and properties against the AUC and the monthly NDVI:
[SPECIES_PT.md](SPECIES_PT.md). One confident field per species: [FIELD_CASES_PT.md](FIELD_CASES_PT.md). The main
window of a field has a median AUC of 0.75, the species' best 0.80 and a typical window 0.75: TESSERA's main window
in Portugal is a typical window, not the best one.

### Estonia: the crop-only arm as reference

![Verdict, Estonia crop-only TESSERA](figures/EE/verdict.png)

| species | windows (hit) | properties (hit) | cells (hit) |
|---|---|---|---|
| rapeseed | **agrees** (95 %) | partly (3 %) | partly (0 %) |
| potatoes | **agrees** (97 %) | partly (14 %) | partly (19 %) |
| rye | **agrees** (58 %) | partly (6 %) | partly (6 %) |
| dry pulses | **agrees** (63 %) | does not (5 %) | partly (0 %) |
| maize | partly (66 %) | **agrees** (82 %; chance 12 %) | **agrees** (66 %) |
| wheat | partly (0 %) | does not (45 %) | **agrees** (53 %) |
| buckwheat | partly (20 %) | partly (20 %) | partly (0 %) |
| oats | partly (33 %) | does not (0 %) | partly (0 %) |
| barley | does not (3 %) | partly (8 %) | does not (0 %) |
| forage legumes | does not (0 %) | does not (3 %) | does not (0 %) |
| grassland | does not (23 %) | does not (7 %) | does not (0 %) |

The crop-only arm reads Estonia much as the two-head TESSERA of the focused run did: potatoes and rapeseed agree on
windows in both, and grassland, forage legumes and barley fail in both. Unlike in Portugal, the property ranking has
some specific signal (pooled +0.15), and **drop** agrees best of the methods (windows hit 61 % against 39 % for other
maps). The main window of a field has a median AUC of 0.79 (best 0.85, typical 0.77). Per species:
[SPECIES_EE.md](SPECIES_EE.md), with dense 2021 NDVI; field cases: [FIELD_CASES_EE.md](FIELD_CASES_EE.md).

### Does the evidence move with each zone's season? (Q5)

Six species have a map in both countries: barley, dry pulses, grassland, maize, oats and wheat. Estonia's fields are
also required to be right by its crop-only model's stored predictions, as Portugal's sample was drawn.

![The same crop in two zones](figures/zones_profiles.png)

**What it shows.** Per species, Estonia on the left and Portugal on the right. The line is the model's mean window
ranking (consensus, left axis); the bars are the country's own AUC per window (right axis, darker = main windows); the
dashed line is the other country's AUC for the same species. Windows are labelled by their first month.

**The season's shift (added after the first test below, which reacts to competitor-driven dips in a map).** Per field,
the centre month of its positive evidence: the windows' centre months weighted by their evidence. It is compared
between the two countries against two references:

- **The crop's own season:** the month of its median NDVI peak in each country's training fields, from the composites
  the model reads.
- **The AUC map's centre, by the same weighting:** the windows' centre months weighted by the AUC above the map's
  lowest window. A map whose range is under 0.10 has no clear peak, and its shift is not read.

![Shift of the evidence from Estonia to Portugal](figures/zones_shift.png)

| species | NDVI peak, EE → PT (shift) | AUC map range; shift | occlusion, EE → PT | SHAP | drop |
|---|---|---|---|---|---|
| wheat | Jun → Mar (−3) | 0.20 / 0.10; no clear peak in PT | Jul → May/Jun (−1.4 [−1.9, −1.0]) | −1.2 [−1.5, −1.0] | −1.0 [−1.3, −0.6] |
| oats | Jun → Mar (−3) | 0.15 / 0.07; no clear peak in PT | Jun → May/Jun (−0.6 [−0.9, −0.3]) | +0.2 [+0.1, +0.4] | −0.5 [−0.9, −0.1] |
| barley | Jun → Mar (−3) | 0.17 / 0.18; +0.0 | May/Jun → May/Jun (+0.1 [−0.3, +0.4]) | +1.1 [+0.9, +1.4] | −0.7 [−1.1, −0.4] |
| grassland | Jun → Mar (−3) | 0.08 / 0.09; no clear peak | Jun/Jul → Jul (+0.4 [+0.0, +0.7]) | +0.6 [+0.3, +0.9] | −0.6 [−1.0, −0.1] |
| dry pulses | Jun → Feb (−4) | 0.17 / 0.12; +1.3 | Jun → May/Jun (−0.7 [−1.3, −0.1]) | +0.1 [−0.2, +0.5] | −0.9 [−1.6, −0.2] |
| maize | Aug → Aug (0) | 0.24 / 0.29; +1.3 | Jul/Aug → Jul (−0.4 [−0.5, −0.2]) | −0.4 [−0.6, −0.3] | −0.2 [−0.5, +0.0] |

**What it means.**

- **Against the crop's season, only wheat moves, and not far.** Its green peak comes 3 months earlier in Portugal. Its
  evidence moves 1.0 to 1.4 months earlier, under every method.
- **Maize matches.** Its season does not move; its evidence moves by two weeks at most.
- **Oats, barley, grassland and dry pulses barely follow.** Their seasons move 3 to 4 months. Their evidence moves at
  most 0.9 month earlier, and the methods disagree on the direction for barley and grassland.
- **Where the evidence sits.** In both countries the model keeps it in late spring and early summer, May to July. In
  Portugal that is after the winter cereals' green peak: wheat's NDVI falls from 0.80 in March to 0.24 in June, when
  the crop ripens. The model may read ripening and harvest rather than the green peak, and that timing differs less
  between the zones. This is an interpretation, not a test.
- **The AUC maps are no clean clock.** By the same weighting, their centres do not move earlier for any crop with a
  clear peak. Portugal's wheat and oats maps are nearly flat (ranges 0.10 and 0.07). The maize and dry pulses maps
  move later, pulled by competitor effects such as Estonian maize's bare soil in spring.

**The stricter test: does a field's whole ranking follow its own country's map more than the other's?**

![Own map against the other country's map](figures/zones.png)

| species | maps alike (Spearman EE vs PT) | Estonia's fields: own − other | Portugal's fields: own − other |
|---|---|---|---|
| wheat | +0.41 | **+0.60** [+0.51, +0.68] | +0.02 [−0.11, +0.14] |
| barley | +0.79 | **+0.28** [+0.26, +0.31] | −0.28 [−0.34, −0.22] |
| maize | +0.31 | −0.64 [−0.68, −0.60] | **+0.27** [+0.21, +0.33] |
| grassland | +0.21 | −0.83 [−0.91, −0.75] | **+0.33** [+0.22, +0.43] |
| oats | +0.12 | −0.10 [−0.23, +0.03] | −0.08 [−0.15, −0.01] |
| dry pulses | +0.33 | −0.16 [−0.25, −0.06] | +0.03 [−0.26, +0.33] |

No species follows its own map in both countries. This test reacts to every bump in a map, and many bumps come from the
competitors, not the crop. **Example:** Estonian maize puts its evidence in July to September, Estonia's best window.
Its profile still correlates better with Portugal's map. Estonia's maize map dips in June to August, when maize and the
cereals are green together, and the model's smooth summer profile does not follow the dip. Portugal's map has no dip.
The centre-month shift above is the better reading of the season; this test is a check that the whole profile does
not simply copy one country's map.

### Portugal's U-Net baseline

![Verdict, Portugal U-Net](figures/PT_unet/verdict.png)

**The same fields for both models** (`same_fields.py`): 233 fields both get right, in 9 species with 10 or more.

| species | fields | windows: TESSERA / U-Net | properties: TESSERA / U-Net | cells: TESSERA / U-Net |
|---|---|---|---|---|
| vineyards | 38 | **agrees** / **agrees** | does not / does not | does not / partly |
| oats | 17 | **agrees** / **agrees** | does not / partly | does not / **agrees** |
| grassland | 34 | **agrees** / partly | partly / does not | **agrees** / does not |
| vegetables | 24 | **agrees** / partly | partly / does not | partly / partly |
| wheat | 20 | partly / **agrees** | does not / partly | does not / **agrees** |
| barley | 11 | does not / **agrees** | does not / **agrees** | does not / partly |
| maize | 36 | partly / partly | **agrees** / **agrees** | partly / **agrees** |
| olive | 26 | partly / does not | partly / partly | does not / partly |
| orchards | 27 | does not / partly | does not / does not | does not / does not |

Pooled over these fields (own minus other maps, 95 % interval):

| level | TESSERA | U-Net |
|---|---|---|
| windows | +0.33 [+0.28, +0.38] | **+0.45** [+0.41, +0.50] |
| properties | −0.05 [−0.10, +0.00] | **+0.11** [+0.06, +0.17] |
| cells | +0.01 [−0.02, +0.04] | **+0.17** [+0.15, +0.20] |

**What it means.**

- **Same fields, different crops.** Counted by species, the two models tie on windows (4 of 9 each) and the U-Net is
  ahead on properties (2 against 1) and cells (3 against 1). On properties, maize agrees for both but is uninformative
  (chance 62 %), so the informative difference is barley alone (chance 50 %). They agree for different crops: wheat and barley only
  for the U-Net, grassland and vegetables only for TESSERA.
- **The U-Net follows the map more strongly.** Pooled over the same fields, its ranking follows Portugal's AUC map more
  strongly at every level, and only its property ranking carries a species-specific signal. Estonia showed the same:
  the U-Net reads the raw bands the AUC map is built from; TESSERA reads them through its encoder.
- **The comparison is fair.** The U-Net is right on fewer fields (F1 0.315). Its own verdicts
  (`figures/PT_unet/tables.md`) are on the fields both models get right, and so are the numbers above.

**Do the two models rely on the same blocks for the same field?**

![TESSERA against the U-Net, per field](figures/PT_unet/models.png)

| level | Spearman, same field | other fields of the species | same minus other | same top block (chance) |
|---|---|---|---|---|
| windows (consensus) | 0.71 | 0.41 | **+0.18** [+0.15, +0.22] | 40 % (10 %) |
| windows (occlusion) | 0.61 | 0.41 | +0.15 [+0.11, +0.19] | 33 % (10 %) |
| properties (occlusion) | 0.20 | 0.16 | +0.05 [+0.02, +0.07] | 31 % (12 %) |
| cells (occlusion) | 0.24 | 0.12 | +0.10 [+0.08, +0.11] | 11 % (1 %) |

248 fields both models get right. **They largely share the windows of a field, beyond the crop's typical pattern,
and much less the properties.** The correlations are lower than in Estonia (windows 0.71 against 0.84 there), from
a lower base: other fields of the same species correlate at 0.41 in Portugal, 0.70 in Estonia. The sharing is strongest
for vineyards (+0.45), olive (+0.44) and orchards (+0.23). For maize, oats and potatoes it is no more than the crop's
typical pattern (+0.04 or less). Per species: [SPECIES_PT_unet.md](SPECIES_PT_unet.md); field cases:
[FIELD_CASES_PT_unet.md](FIELD_CASES_PT_unet.md). The U-Net's main window has a median AUC of 0.78 (best 0.80,
typical 0.75), above a typical window for 84 % of the fields.

## Caveats

- **One fit per model**, no seeds: no seed-to-seed spread to judge differences against.
- **Portugal's models are weak.** TESSERA reaches a pixel Macro-F1 of 0.457, the U-Net 0.315. Explanations are only on
  fields they get right, and for several species (oats F1 0.21, dry pulses 0.17, soy 0.27) those are a selected few.
- **Each AUC map is the species against the rest of its own country.** Portugal's rest is olive, vineyards and
  orchards; Estonia's is cereals and grassland. A difference between the two maps is part season, part competitors.
- **The centre-month test and its NDVI reference were added after the first zone test**, because that test reacted to
  competitor-driven dips. They were not fixed in advance; read them as exploratory.
- **Estonia's fields were drawn by the two-head model's stored predictions**, Portugal's by its own crop-only model's.
  Estonia's verdicts use the crop-only model's explained score; the zone tests also require its stored predictions.
  Estonia's fields remain conditioned on the two-head model being right too.
- **No dense NDVI for Portugal.** Panel (d) of its species pages shows the monthly composites the model reads.
- **Duplicated parcels in the earlier Estonian runs.** The 12 second copies in Estonia's sample are also in
  `experiments/2026-11-26_xai_tessera_blocks` and `experiments/2026-12-03_xai_unet_baseline`. Those reports were not
  rechecked; in Portugal, removing 18 such copies changed no verdict.

## Next steps

- Recheck the two earlier Estonian reports with one copy per parcel (12 fields of 440; rye loses 5 of its 40).
- Pull dense 2021 Sentinel-2 curves for Portugal's classes, as for Estonia, for the species pages.
- Repeat on France once its in-country model is trained, and on a second seed where a verdict is close.
- An entry in `pipeline.md` section 11, if wanted: proposed, not written.
