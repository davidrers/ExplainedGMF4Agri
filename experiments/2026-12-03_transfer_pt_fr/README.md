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

**Report.** `poetry run python experiments/2026-12-03_transfer_pt_fr/report.py --chips PT_2021_transfer_country`
(and FR), then `REPORT.md`.

**Outcome.** Pending.
