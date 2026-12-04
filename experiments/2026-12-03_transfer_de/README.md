# Germany in country, the transfer plan's country model, 3 December 2026

Nothing in the main workflow (`src/`, `configs/`, `scripts/`, `tests/`) is edited for this experiment.

**Question.** How do the frozen GFMs and the U-Net from scratch map Germany's crops at K = 100, 20 and 5 %, when
the labels are spread over all of Germany's labelled land and training and test are stratified on the 21 species of
the transfer plan? This is the first country outside Estonia, and the in-country (home) score of the German model
of the transfer matrices (`docs/research/transferability/transfer_plan.md`).

**Data.** The sample "country DE" of the transfer draw (`docs/research/transferability/samples.csv`), exported into
`data/eurocrops_chips/DE_2021_transfer/` (Sentinel-2 under the `revised` screening, Sentinel-1 RTC, masks of
`scripts/hub/build_sample_masks.py`):

* **Spread:** whole blocks of 4 x 4 chips taken along a space-filling curve over the labelled land. EuroCrops has
  2021 labels for three of the 16 German states: Brandenburg, North Rhine-Westphalia and Lower Saxony. Each state's
  share of the training and test land is within 4.1 points of its share of the labelled land (states assigned
  roughly from block position).
* **Stratified:** the draw kept, of 500 spread candidates, the one closest to Germany's crop mix. On the 21 species
  the training blocks are within 0.4 points of Germany for every species and the test blocks within 0.6 (total
  variation 1.1 % and 1.5 %). Every species with 1 % or more of Germany has at least 353 test parcels. Soy (3 test
  parcels), buckwheat (12) and vineyards (0) are too rare in Germany to be scored by the plan's rule (30 parcels).
* **Roles:** 73 training blocks (1,074 chips), 11 validation (166), 50 test (695). The 274 chips of the export that
  belong only to zone samples are left out.
* **Labels:** the 21 species as classes. Germany's labels name only the group on 0.22 % of their labelled pixels
  (a bare "cereal", "legumes"); they are ignored, so the plan's two-level loss is not needed here.
* **Buffer:** training parcels with a pixel within 1,600 m of a held-out block are withheld from training, as in
  the main workflow. Held out are the model's validation blocks and every test block of the transfer draw, in any
  country, so that the German model's later tests on other countries' and zones' test sets stay clean as well.

`build_chipset.py` writes the chip set the runner reads, `data/eurocrops_chips/DE_2021_transfer_country/`: links
to the export's imagery and parcel rasters, its own masks (group-only codes to the ignore index), `manifest.json`
with statistics of 200 training chips, `s1_rtc.json`, `chip_parcels.parquet` and the split
`splits/country_DE__<hash>/`. It never writes into `DE_2021_transfer`. `--mini` writes the pilot
`DE_2021_transfer_country_mini` (two training blocks, one validation, one test).

**What it varies.** Only the data. The arms are those of the main workflow's `kshot.yaml`, unchanged, less
AlphaEarth, whose tiles cover only Estonia and Latvia: TerraMind v1 large and THOR v1 large on S2 + S1, Prithvi-EO-2.0
600M TL on S2, TESSERA v2 Medium on S2 + S1, all frozen with their trained decoders, and the ResNet-18 U-Net from
scratch on S2 + S1 as the baseline. 45 epochs, checkpoint of lowest validation loss, draw 0, seed 0. `smoke.yaml`
runs every arm for one epoch on the pilot.

**How to run.**

    poetry run python experiments/2026-12-03_transfer_de/build_chipset.py --workers 16            # hub, once
    poetry run python scripts/run_kshot.py -e experiments/2026-12-03_transfer_de/smoke.yaml --chips data/eurocrops_chips/DE_2021_transfer_country_mini
    bash scripts/cluster/push_data.sh eurocrops_chips/DE_2021_transfer_country                    # links, beside DE_2021_transfer
    bash scripts/cluster/submit.sh experiments/2026-12-03_transfer_de/experiment.yaml DE_2021_transfer_country

**Results.** `results/transfer_de/DE_2021_transfer_country/`.

**Report.** `poetry run python experiments/2026-12-03_transfer_de/report.py --chips DE_2021_transfer_country`
(the runner's scores) and `supported.py --chips DE_2021_transfer_country` (rescored from the stored predictions
on the plan's species with support, decision 11), then `REPORT.md`.

**Outcome** (4 December 2026, [REPORT.md](REPORT.md)). On the 17 species with support, frozen TESSERA v2 maps
Germany best at every budget: Macro-F1 per pixel 0.715, 0.681 and 0.626 at K = 100, 20 and 5 %, per parcel
0.695, 0.663 and 0.602. TerraMind ties it per pixel at K = 100 % (0.711) but falls, with THOR and Prithvi, below
the U-Net from scratch (0.675, 0.574, 0.543) at 20 % and 5 %. The ranking is Estonia's. One draw and one seed.
