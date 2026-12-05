# Portugal and France in country, the transfer plan's country models, 3 December 2026

Nothing in the main workflow (`src/`, `configs/`, `scripts/`, `tests/`) is edited for this experiment.

**Question.** As `experiments/2026-12-03_transfer_de` asks for Germany: how do the frozen GFMs and the U-Net from
scratch map Portugal's and France's crops at K = 100, 20 and 5 %, with the labels spread over the country and training
and test stratified on the 21 species of the transfer plan (`docs/research/transferability/transfer_plan.md`)? These
are the in-country (home) scores of two more country models of the transfer matrices, one Mediterranean.

**Data.** The samples "country PT" and "country FR" of the transfer draw (`docs/research/transferability/samples.csv`),
exported into `data/eurocrops_chips/{PT,FR}_2021_transfer/`. Each training sample holds about 250,000 ha of labels,
like every model of the plan: Portugal 1,475 training chips, 201 validation, 679 test; France 1,073, 154, 745.
`build_chipset.py`, a copy of the German one with the country as an argument, writes
`data/eurocrops_chips/{PT,FR}_2021_transfer_country/` the same way: links to the export's imagery, masks with the
group-only codes ignored, manifest with training-chip statistics, parcel table, and a split with the 1,600 m buffer
around every test block of the draw and the model's validation blocks.

Labels that name only the group are ignored, as in Germany, in place of the plan's two-level loss. They are larger
here: 1.45 % of the labelled pixels of Portugal's export folder ("permanent crops" and the like) and 2.38 % of
France's (mostly a bare "legumes", and mixed grains). In the chip sets themselves: Portugal 1.45 %, France
2.42 %. The buffer withholds 6.2 % of Portugal's training parcels (8.9 % of their pixels) and 2.8 % of France's.

**What it varies.** Only the data. The arms are those of `experiments/2026-12-03_transfer_de`, unchanged: TESSERA v2
Medium and the U-Net from scratch, then TerraMind v1 large, THOR v1 large and Prithvi-EO-2.0 600M TL, all frozen with
their decoders. 45 epochs, checkpoint of lowest validation loss, draw 0, seed 0.

**Where it runs.** TESSERA v2 and the U-Net on the hub, whose RAM holds their inputs between epochs. The three
token-grid arms need 190 to 310 GB of features per country each, read again every epoch from the network drive on the
hub, so they run on the cluster.

**How to run.**

    poetry run python experiments/2026-12-03_transfer_pt_fr/build_chipset.py --country PT --workers 12
    poetry run python experiments/2026-12-03_transfer_pt_fr/build_chipset.py --country FR --workers 12
    poetry run python scripts/run_kshot.py -e experiments/2026-12-03_transfer_pt_fr/experiment.yaml \
        --chips data/eurocrops_chips/PT_2021_transfer_country --arms tessera_v2_medium unet_r18_scratch_s2s1    # hub
    bash scripts/cluster/push_data.sh eurocrops_chips/PT_2021_transfer_country
    TIME=06:00:00 bash scripts/cluster/submit.sh experiments/2026-12-03_transfer_pt_fr/experiment.yaml PT_2021_transfer_country \
        terramind_v1_large_s2s1 thor_v1_large_s2s1 prithvi_eo_v2_600_tl                                          # cluster

and the same for FR.

**Results.** `results/transfer_pt_fr/{PT,FR}_2021_transfer_country/`.

**Report.** `report.py`, `supported.py` (the plan's supported species), `parcel_size.py` (scores by parcel size,
and on the species shared with other countries) and `confusions.py`, each with `--chips <set> --out
experiments/2026-12-03_transfer_pt_fr/figures/<CC>` (absolute), then `REPORT.md`; its Reproduce section has the full
commands.

**Outcome** ([REPORT.md](REPORT.md), 5 December 2026). Frozen TESSERA v2 maps both countries best at every budget.
France on all 21 species: pixel 0.672, 0.635, 0.569 at K = 100, 20, 5 %, parcel 0.645, 0.616, 0.541. Behind it,
TerraMind is second per pixel at 100 and 20 %. At 5 % the U-Net is second, as in Germany, and the token-grid models
are 0.08 to 0.16 below it on test; their best validation epochs are still 0.06 to 0.08 below the U-Net's
checkpoint. Portugal on its 15
supported species: TESSERA 0.464, 0.389, 0.379 per pixel and 0.342, 0.303, 0.287 per parcel, 0.07 to 0.12 per pixel
above the rest, which are bunched within 0.05. Portugal is hard for every model. Half its test parcels are under
0.2 ha, which pulls its parcel scores 0.07 to 0.12 below its pixel scores. But on the 12 species shared with Germany
and France and on parcels of 1 ha or more, TESSERA still scores 0.469 per parcel there against 0.727 in France and
0.762 in Germany. Grassland, half the parcels, absorbs the minor arable crops.
