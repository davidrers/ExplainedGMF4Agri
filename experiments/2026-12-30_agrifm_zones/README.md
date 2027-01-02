# AgriFM on the zone and Europe-wide label samples, 30 December 2026

For the IGARSS 2027 paper on transferability (`docs/phase1/paper/IGARSS/transferability_gfm`), whose workflow figure
includes AgriFM. Nothing in the main workflow is edited, and nothing in the two experiments this one builds on.

**Question.** Does frozen AgriFM (Li et al. 2026) depend less than a model on the raw bands on how many labels there
are and on the climate zone they come from, as `experiments/2026-12-10_zone_eu_parcel` asks of the other models?

**What it varies.** One arm, `agrifm_s2`, on the pools (nine GAEZ zones and the EU), budgets (k = 10, 50, 250 parcels
per crop) and three draws of that experiment: 90 fits. `experiment.yaml` is its `p32.yaml`, the run of TerraMind, THOR
and Prithvi, with another name and arm, so the parcels, the 32 parcels per update, the 10,000 updates, the parcel
classifier and the scoring are theirs. The encoder, its input (twelve monthly Sentinel-2 composites, ten bands, its own
statistics) and its projection neck are those of `experiments/2026-12-09_agrifm_frozen`. Trainable: 14,492,169 (neck
1,454,208, decoder 12,869,376, parcel classifier 168,585), against 53 to 63 million for the other patch models.

**Route.** From cached features, where the Estonian run ran the encoder at every step. The four levels lie on four
grids, which the cache does not hold, so `run.py` stores them as one vector per chip and variant (1,756,160 values,
3.5 MB in float16, against 13.5 MB for TerraMind) and cuts it back into the four levels before the neck. Both imported
experiments' files are used as they are.

**Checks before the run.** `test_agrifm_zones.py`: the vector gives the same pyramid as the four maps; only the
projections are trainable; the spec differs from `p32.yaml` in name and arm alone; on real chips, in three
orientations, the cached route gives the encoder, neck and decoder run directly (cosine above 0.9999). `pilot.yaml` runs
the whole path on `EU_2021_zones9_mini`.

**How to run.**

    poetry run pytest -q experiments/2026-12-30_agrifm_zones/test_agrifm_zones.py
    poetry run python experiments/2026-12-30_agrifm_zones/run.py -e experiments/2026-12-30_agrifm_zones/pilot.yaml --chips data/eurocrops_chips/EU_2021_zones9_mini
    CPUS=16 bash scripts/cluster/submit.sh experiments/2026-12-30_agrifm_zones/experiment.yaml EU_2021_zones9 agrifm_s2@EU agrifm_s2@21 ...   # cluster, one job per pool

**Results.** `results/2026-12-30_agrifm_zones/EU_2021_zones9/`. The other models' are in
`results/2026-12-10_zone_eu_parcel*/`.

**Outcome** ([REPORT.md](REPORT.md), 2 January 2027). No. AgriFM scores 0.192, 0.275 and 0.353 parcel Macro-F1 with the
zone's own labels (k = 10, 50, 250) and 0.156, 0.224 and 0.285 with as many from all of Europe, below the raw bands (0.317,
0.391, 0.470 and 0.259, 0.313, 0.393) and the U-Net from scratch at every k. The comparison of all eight models is the
[final report of the zone/EU experiment](../2026-12-10_zone_eu_parcel/REPORT.md).
