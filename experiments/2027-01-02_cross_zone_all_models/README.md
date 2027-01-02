# Every model tested outside its zone, 2 January 2027

**Question.** How much does each model lose when its labels come from another zone, or from all of Europe, and in which
zones? The graphs of the TESSERA report of 22 December (`experiments/2026-12-10_zone_eu_parcel/REPORT_tessera_raw.md`)
with all eight models, at k = 250.

**What is new.** TESSERA, AlphaEarth and the raw bands had been tested on other zones. `run.py` does the same for the
U-Net, AgriFM, TerraMind, THOR and Prithvi, from their stored states: no model is trained again. Each test chip goes once
through the frozen encoder and then through the model's 27 decoders (9 zones x 3 draws). Nothing of the earlier
experiments or of the main workflow is changed.

**How to run.**

    poetry run python experiments/2027-01-02_cross_zone_all_models/run.py --chips data/eurocrops_chips/EU_2021_zones9 --arms <arm>
    poetry run python experiments/2027-01-02_cross_zone_all_models/report.py

**Results.** `results/2027-01-02_cross_zone_all_models/EU_2021_zones9/<arm>/<zone>/k250_draw<d>/`.
