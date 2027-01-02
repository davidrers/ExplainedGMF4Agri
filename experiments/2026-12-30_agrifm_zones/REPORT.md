# AgriFM on the zone and Europe-wide labels: report, 2 January 2027

**Answer.** No, frozen AgriFM does not depend less on labels or on their origin than a model on the raw bands. On average
it scores below the raw bands and the U-Net trained from scratch at every number of labels, with the zone's own labels and with
Europe-wide labels. It is level with Prithvi, the other model that sees Sentinel-2 only. All eight models are compared in the
[final report of the zone/EU experiment](../2026-12-10_zone_eu_parcel/REPORT.md); this page adds only what concerns AgriFM.

## Setup

| | |
|---|---|
| Question | Does frozen AgriFM depend less than the raw bands on how many labels there are and on the climate zone they come from? |
| Model | AgriFM, encoder frozen; trained: projection, decoder and parcel classifier, 14,492,169 weights |
| Protocol | That of the other patch models: 9 zones and Europe, k = 10, 50 and 250 parcels per crop, 3 draws, 10,000 updates of 32 parcels, last state scored |
| Runs | UT HPC, jobs 928417 to 928426, commit `c162673`, 31 December 2026 to 1 January 2027: 90 fits, all completed, 42 GPU-hours, about 0.42 h per fit |

## Results

![Parcel Macro-F1 against the number of labelled parcels per crop, for the eight models](../2026-12-10_zone_eu_parcel/figures_all/fig1_labels.png)

| Parcel Macro-F1, mean over 9 zones and 3 draws | own, k = 10 | k = 50 | k = 250 | EU, k = 10 | k = 50 | k = 250 |
|---|---|---|---|---|---|---|
| **AgriFM** | **0.192** | **0.275** | **0.353** | **0.156** | **0.224** | **0.285** |
| Prithvi | 0.195 | 0.290 | 0.351 | 0.138 | 0.245 | 0.294 |
| U-Net from scratch | 0.237 | 0.316 | 0.404 | 0.191 | 0.254 | 0.347 |
| Raw bands | 0.317 | 0.391 | 0.470 | 0.259 | 0.313 | 0.393 |
| TESSERA v2 | 0.406 | 0.460 | 0.512 | 0.380 | 0.407 | 0.460 |

- **Number of labels.** AgriFM with 250 parcels per crop reaches what the raw bands reach with about 22. It beats them in
  none of the 81 comparisons with own labels and in 2 of 81 with Europe-wide labels.
- **Origin of the labels.** Europe-wide labels cost it 0.037, 0.051 and 0.068 Macro-F1 (16, 15 and 18 % of its score). The
  raw bands lose 0.058, 0.078 and 0.078 (17, 19 and 16 %). As a share of the score the two are alike.
- **Field size.** At k = 250 it is 0.14 behind the raw bands on fields below 1 ha and 0.08 behind above 10 ha. It recovers
  less on large fields than TerraMind and Prithvi, so small fields explain only part of its gap.
- **Training.** The final training loss is 0.000, 0.026 and 0.079 on average. The validation loss is lowest at the
  first check, update 2,000, in 85 of the 90 fits. Scoring that state instead lowers AgriFM by 0.005 to 0.024.

## Caveats

- AgriFM has no radar input, unlike the U-Net and the raw bands.
- It has a large decoder where TESSERA and the raw bands have a small classifier, so this tests the whole pipeline and not
  only its features.
- Its models were not tested on other zones. The stored states allow it without training again.

## Next steps

Those of the final report: the small classifier on the frozen features of the patch models, AgriFM among them, and the tests
on other zones. The figures come from `report_all.py` in the zone/EU folder, so this folder has no `report.py`.
