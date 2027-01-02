# First paper runs: zone models and the EU model, decoder + parcel classification network, 10 December 2026

Nothing in the main workflow (`src/`, `configs/`, `scripts/`, `tests/`) is edited for it.

**Question.** At a fixed budget of k parcels per species, does a model trained on labels from its own GAEZ zone
classify that zone's parcels better than a model trained on labels spread over all of Europe? And how do the frozen
GFMs and the U-Net from scratch compare on both? This is Q4 of `docs/phase1/paper/transfer_plan.md` (decisions 13, 16,
18, 19, user 10 December 2026). The zone models' tests on each other's zones (Q2) wait for the analysis of these runs.

**The models.**

| Model | Pool its k parcels per species are drawn from | Tested on |
|---|---|---|
| Zone Z, for each of the 9 zones 11, 12, 13, 14, 15, 17, 20, 21, 24 | the trainable parcels of zone Z | zone Z's test set |
| EU | the trainable parcels of all 9 zones, ignoring zones and countries | each zone's test set |

- **Budgets:** k = 10, 50 and 250 parcels per species (decision 2), with 3 draws.
- **Arms:** TerraMind v1 large (S2 + S1), THOR v1 large (S2 + S1), Prithvi-EO-2.0 600M TL, TESSERA v2 Medium and the
  U-Net from scratch: the crop-only arms of `configs/arms/`, unchanged. AlphaEarth is left out because its tiles are
  not downloaded outside Estonia.
- **Size:** 10 pools × 3 budgets × 3 draws × 5 arms = **450 fits**.

**The draw** (`draw.py`, decision 18):
- **Stratified by species:** each of the 9 species is drawn on its own with the same k. A species with fewer parcels
  than k in the pool takes all it has.
- **Spread evenly:** a parcel is placed in the block (4 × 4 chips) of the chip holding most of its pixels. The blocks
  holding the species are laid along a Hilbert curve (one of eight orientations, drawn at random) and visited at the
  points of a mixed-radix (2, 5, 5, …) van der Corput sequence from a random start. The first 10, 50 and 250 visits
  are therefore each an evenly spaced systematic sample along the curve, spread over the whole pool, and each block
  has the same chance to come early.
- **One parcel per block at a time:** a block gives a second parcel only once every block holding the species has
  given one.
- **Nested and shared:** budget k takes the first k parcels of the order. There are three draws from three random
  starts, and every model trains on the same parcels.
- **Tests** (`test_draw.py`): the curve and the sequence, nesting, one parcel per block per round, equal chance per
  block over 3,000 seeds, and spread above 1.3 times a random pick.

**The network** (decision 14): the decoder + parcel classification network of
`experiments/2026-12-10_parcel_head_on_decoder`.
- **Token-grid arms:** the crop-only neck and 12.9 M UNet decoder on the cached frozen features, in all eight D4
  variants for training.
- **U-Net:** its own encoder and decoder, trained from scratch.
- **Pooling and head, for both:** the decoder's features stretched to 10 m and averaged over each parcel, the parcel
  MLP (512, 256), and one loss term per parcel. `parcel_task.py` is 12-10's file; the only change is that the training
  loaders keep their workers between epochs.
- **TESSERA v2:** it has no spatial decoder in its pipeline, so its version is 12-09's parcel-mean MLP on the frozen
  embedding (`tessera_head.py`). Each chip is encoded once and pooled per parcel into `<arm>/features/`; the MLP takes
  batches of 32 parcels.

**The schedule** (decision 14):
- **Training:** 10,000 optimiser steps for every fit, whatever the budget; the token-grid arms and the U-Net use
  batches of 4 chips.
- **Scoring:** no validation label enters a fit, and the last state is scored.
- **The validation check:** every 2,000 steps the pool's validation parcels are scored. The state of lowest validation
  loss is scored beside the last one as the check, then its checkpoint is deleted.

**Scoring.**
- **Metrics:** parcel Macro-F1 (primary) and parcel overall accuracy. There is no pixel score, since each parcel gets
  one prediction.
- **One parcel set per zone:** a zone's test parcels are pooled over that zone's test chips only, so zone Z's model
  and the EU model are scored on the same parcels with the same pixels (`summary.csv`'s `paired_ok` checks it).
- **Supported species:** the headline score is computed in `report.py` over the species each zone supports (decision
  11; zone 11 without rapeseed).

**The chip set** (`build_chipset.py`, hub only): `data/eurocrops_chips/EU_2021_zones9/`, every exported chip of the 9
zones in 19 countries.
- **Chips:** 64,972 in all, 41,286 training, 4,394 validation and 19,292 test.
- **What each chip holds:** links to the `<CC>_2021_transfer` composites, masks on the 9 species, parcel ids made
  unique across countries, and one split.
- **Zones:** a chip's zone is its cell's climatic class (decision 3).
- **Roles:** a block's role is that of the draw. It is a test block where the export marks it as test, a training
  block where any sample drew it for training (313 blocks are validation blocks in one sample and training blocks in
  another; decision 6), and a validation block otherwise.
- **Buffer:** 1,600 m around every test and validation block; it withholds 233,118 training parcels (9.5 %).
- **One class per parcel piece:** overlapping polygons give 5 parcel pieces in Italy and Lithuania pixels of two
  classes. The piece keeps its majority class and the other pixels are ignored, 8 pixels in all (on a tie, the whole
  piece). The networks require one class per parcel. `--repair` applied the rule to the 5 chips after the first build.
- **Draw:** 2,223,160 trainable parcels; `draws.parquet` sha256 `a3bc9cd71be1`. Pools match section 0 of the plan
  within the buffer, and the cells short of 250 are the plan's: zone 11 rapeseed (102 parcels), zone 24 maize (213),
  dry pulses (198) and forage legumes (164). Counts in `draw_counts.csv`, maps in `figures/draw_maps.png`.
- **Pilot:** `EU_2021_zones9_mini`, two training blocks, one validation block and one test block per zone.

**How to run.**

    poetry run python experiments/2026-12-10_zone_eu_parcel/build_chipset.py [--mini]          # hub, once
    poetry run python experiments/2026-12-10_zone_eu_parcel/draw.py --chips data/eurocrops_chips/EU_2021_zones9
    poetry run pytest -q experiments/2026-12-10_zone_eu_parcel/
    poetry run python experiments/2026-12-10_zone_eu_parcel/run.py \
        -e experiments/2026-12-10_zone_eu_parcel/pilot.yaml --chips data/eurocrops_chips/EU_2021_zones9_mini
    bash scripts/cluster/submit.sh experiments/2026-12-10_zone_eu_parcel/experiment.yaml EU_2021_zones9 \
        terramind_v1_large_s2s1@EU terramind_v1_large_s2s1@21+24 ...     # one job per arm and group of pools
    poetry run python experiments/2026-12-10_zone_eu_parcel/run.py \
        -e experiments/2026-12-10_zone_eu_parcel/experiment.yaml --chips data/eurocrops_chips/EU_2021_zones9 --summarise

- **Jobs:** a job is an arm and a list of pools (`<arm>@<pool>[+<pool>]`; `+`, since `sbatch --export` splits on commas). It encodes its own chips into the node's
  scratch: the training chips of its fits in eight variants, and the validation and test chips once. TESSERA runs as
  one job over all pools.
- **The 21 jobs:** for each token-grid arm, five jobs: `EU`, `21`, `20+24`, `11+12+13` and `14+15+17`. Each is
  about 6 to 8 GPU-hours on the cluster, with a node cache of at most 1.6 TB (Prithvi, EU) plus its copied chips.
  The U-Net gets the same five; TESSERA gets one job, encoding 43,528 chips once (about 9 hours at 0.74 s per chip)
  and fitting its 90 small heads.
- **Draws on the cluster:** `draws.parquet` sits in the chip set's split folder, so the chip set is pushed to the
  cluster after `draw.py` has run.

**Results.** `results/2026-12-10_zone_eu_parcel/EU_2021_zones9/<arm>/<pool>/k<k>_draw<d>/` holds:
- `results.json`: drawn parcels and hectares per species, the history, both rules' scores per test zone, and
  provenance with the draws' SHA-256;
- `predictions.npz`: zone, parcel, reference, both rules' probabilities, pixels;
- `last_state.pt`: the last trainable state in float16, kept so that later tests on other zones need no refit.

`summary.csv` has one row per fit and test zone.

**Report.** `report.py` writes `figures/` once the results are in, and `REPORT.md` is written from them. Since
18 December 2026 the report covers the cross-zone tests too:
`crosszone.py --arm tessera_v2_medium` and `crosszone.py --arm unet_r18_scratch_s2s1 --k 10` (hub) score every zone
model on all 9 zones from its stored `last_state.pt`, into `results/2026-12-10_zone_eu_parcel_cross/`, and
`report_transfer.py` writes `figures_transfer/` (figures, `scores.csv`, `tables.md`).

**Convergence check, 13 December 2026.** Under the agreed schedule (10,000 updates of 4 chips) the token-grid arms
and the U-Net do not fit the EU pool at k = 50 and 250: TerraMind's final training loss is 2.11 and 2.12 there
(chance ln 9 = 2.20), against 1.41 and 1.24 for the zone models on average. The spread draw rarely puts two drawn
parcels in one chip (0.86 to 1.07 per training chip in every EU cell), so an update of 4 chips sees about 4
labelled parcels in the EU pool and up to 12 in the densest zone pool (zone 13 at k = 250, 3.0 per chip).
`diag_batch.yaml` (arm `arms/terramind_v1_large_s2s1_b13.yaml`) refits TerraMind's EU model at k = 250, draw 0,
with the same 10,000 updates but 13 chips per update, about 12 parcels (job 890452, fit 0.61 h,
`results/2026-12-10_zone_eu_parcel_diag/`):

| Parcel Macro-F1, last state, k = 250, draw 0 | z11 | z12 | z13 | z14 | z15 | z17 | z20 | z21 | z24 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Zone model, 4 chips | 0.220 | 0.227 | 0.341 | 0.211 | 0.310 | 0.434 | 0.376 | 0.147 | 0.127 | 0.266 |
| EU model, 4 chips | 0.045 | 0.111 | 0.070 | 0.069 | 0.108 | 0.124 | 0.162 | 0.134 | 0.077 | 0.100 |
| EU model, 13 chips | 0.151 | 0.254 | 0.303 | 0.240 | 0.314 | 0.359 | 0.405 | 0.358 | 0.207 | 0.288 |

Its training loss falls to 0.14 (quarter means 2.31, 1.19, 0.41, 0.21, 0.10), while its validation loss rises from
1.79 at step 2,000 to 2.66 at the end, at a validation Macro-F1 of 0.30 to 0.34. The EU-minus-zone gap of the grid
at k of 50 and more is therefore mostly a schedule artefact: it measures which fits trained, not where the labels
came from. Zone 21's own model (0.147) is unconverged too, so a fair comparison needs the same number of labelled
parcels per update in every fit. TESSERA's head (32 parcels per update) converges in every cell and is not affected.

**Parcels-first batches, 21 December 2026** (user: the same labelled parcels per update for every arm, option A).
A spec's `batch_parcels: 32` makes every update of a chip-based arm hold 32 drawn parcels, as TESSERA's does:
- **The batch** (`parcel_task.ParcelBatchSampler`, built by `run.parcel_sampler`): each pass shuffles the fit's drawn
  parcels with a generator seeded by the draw and takes them 32 at a time, the last partial batch dropped, as
  `tessera_head.fit` does. The update loads every training chip holding a piece of its 32 parcels (the chip table
  says which; about 35 chips in the EU pool), each chip once.
- **The mask** of each loaded chip keeps only those 32 parcels; other drawn parcels in the chip wait for their own
  update.
- **The loss**: the pieces of each parcel are joined into one mean over all its training pixels, and the loss is the
  plain mean cross-entropy over the 32 parcels, the form of the validation and test passes and of TESSERA's loop
  (the grid weighted each chip piece by its share of the parcel instead).
- **One update per batch** (`accumulate_grad_batches` 1 for every arm, Prithvi's 2 included); the rest as the grid:
  10,000 updates, the last state scored, the validation-chosen state as the check.
- **Off by default**: the grid's specs have no `batch_parcels`, so their path is unchanged.
- **Checks** (`test_parcel_batches.py`): every batch holds exactly its parcels and all their chips, each parcel at most
  once a pass, seeded; on the zone pilot set, the loaded chips hold every labelled pixel of the targets, as the chip
  table counts them; the training loss is the plain cross-entropy of the whole-parcel means.

`p32_timing.yaml` is the timing test before a rerun: one fit per chip-based arm on the hardest cell, the EU model at
k = 250, draw 0 (2,250 parcels in 2,439 training chips), into `results/2026-12-10_zone_eu_parcel_p32timing/`. Each
`results.json` adds `chips_per_update` (mean, min, max), `timing` (seconds per update, the loader's share) and
`peak_gpu_gb` to the fit time and the training-loss history. `p32_pilot.yaml` checked the path on the hub
(`EU_2021_zones9_mini`, U-Net and TerraMind, 60 updates).

**The rerun** (`p32.yaml`, user, 21 December 2026). The timing test's four jobs were cancelled while still queued, and
the full rerun went in instead: TerraMind, THOR, Prithvi and the U-Net, every pool, k and draw (360 fits), 32 parcels
per update, 10,000 updates, into `results/2026-12-10_zone_eu_parcel_p32/`. One job per arm and pool (40 jobs, 4 days'
limit), the EU jobs submitted first; with `largest_k_first` every job runs its k = 250 fits first, so the first
results give the cost of the dearest cell. TESSERA's 90 fits of the first grid (32 parcels per update, 10,000 updates)
stand as its arm.

**Long loader rounds, 22 December 2026** (user; speed only, `updates_per_round: 500` in `p32.yaml`). The first seven
fits (TerraMind, EU) took 1.1 to 1.3 h at k = 250 and 50 and 2.4 h at k = 10, waiting for the loader 70 to 87 % of the
time. The loader restarted after each pass over the parcels and gives batch j of a pass to worker j, so at k = 10
(2 batches a pass) 2 of its 16 workers did all the work. It now restarts every 500 updates. The parcels, chips and
random flips of every update stay the same: the flips came from each worker's generator, so the sampler now draws them
from those same streams. `check_rounds.py` runs one short fit both ways through Lightning: every batch, training loss
and validation loss is equal to the last digit, as they are between two runs of the old loader. A first version was
not: reading the worker streams reset the GPU generator that dropout draws from; that is fixed and has its own test.
Preparing two batches ahead per worker was dropped: two Prithvi jobs on one node would need about 146 GB of its 126 GB
of shared memory. The training-loss history now has one value per 500 updates instead of one per pass. The TerraMind
EU job (908418) ran with the old loader.

**Loader memory, 23 December 2026.** The U-Net's EU job lost its second fit twice to a killed loader worker. The
workers had grown to 8 to 11 GB each and filled the node: TerraTorch opens each raster and never closes it, and the open
files wait for Python's cyclic collector. `parcel_task.release_closed_files` now collects every 12 chip reads in each
worker, which holds a worker at 1.1 GB on the zone pilot set and leaves the images it reads as they were. Only the
end-to-end arm (the U-Net) is concerned; the cached arms close their files.

**The raw-band baseline** (`raw.yaml`, arm `arms/mlp_raw_s2s1.yaml`, `raw_bands.py`; user, 21 December 2026), on the
hub. TESSERA's arm with the encoder taken out: each chip's raw monthly S2 + S1 values (168 channels, month-major, the
U-Net's inputs) summed per parcel piece, each channel over its finite values as in 12-09, written to the chunk files
TESSERA's route uses, and fitted by `tessera_head.fit` with the same MLP, 32 parcels per update and 10,000 updates.
Every pool, k and draw (90 fits), into `results/2026-12-10_zone_eu_parcel_raw/`. On the zone pilot set: 0.05 s per
chip to pool with 16 processes, 32 s per fit.

*First outcome, 21 December 2026* (commit a8b7c6c; 90 fits, 162 scored cells, no failure; about 30 s per fit). TESSERA
leads the raw bands in every pool, k and zone on average, the gap closing as labels grow. Mean parcel Macro-F1 over
the 9 zones and 3 draws, last state:

| k | zone model, raw / TESSERA | EU model, raw / TESSERA |
|---|---|---|
| 10 | 0.314 / 0.403 | 0.257 / 0.377 |
| 50 | 0.388 / 0.457 | 0.310 / 0.403 |
| 250 | 0.468 / 0.509 | 0.390 / 0.456 |

These scores average all 9 species in every zone; REPORT.md leaves out species a zone does not support (rapeseed in zone
11), which moves them by up to 0.004 and one comparison.

Paired on the same draws, the raw bands win 3 of 81 zone-model cells (zone 11 at k = 250, zone 24 at k = 50) and none
of 81 EU-model cells. Pooling Europe costs the raw bands more than TESSERA (zone minus EU 0.057, 0.077, 0.079 against
0.026, 0.053, 0.053), so the embedding helps most where the climates are mixed. On Estonia (12-09, larger budgets) the
two tied; here, at 10 to 250 parcels per species, they do not. The schedule favours neither: the state of lowest
validation loss adds 0.007 to 0.014 to the raw bands and 0.009 to 0.015 to TESSERA, and leaves the ranking as it is.

*Across zones, 22 December 2026* (`crosszone.py --arm mlp_raw_s2s1 -e raw.yaml`, `report_raw.py`, `figures_raw/`; no
refit). TESSERA loses less abroad than the raw bands: 0.23 to 0.27 of the home score against 0.41 to 0.42 between
climate groups, 0.11 to 0.14 against 0.18 to 0.21 within one; from k = 50 in absolute Macro-F1 too. REPORT.md, sections
5 and 6 (the rerun's first 7 fits).

**Outcome, TESSERA and the U-Net** (report of 17 December 2026, commit ab9e495; superseded by the one below). At the same k parcels per species,
TESSERA's zone model beats the EU model on its own zone by 0.026, 0.053 and 0.052 parcel Macro-F1 at k = 10, 50 and
250, at k = 250 in all 9 zones. The loss is largest in zones that hold little of the EU sample and lie in one country
(13 Spain, 17 Bulgaria: about −0.11), small in zone 21 (48 % of the sample), and the EU model is ahead in zone 24 at
k ≤ 50. Grassland and forage legumes lose most, maize gains. At k = 250 the EU model is worth more local labels than it
holds from the zone in 8 of 9 zones, but far fewer than k. TESSERA beats the U-Net in all 162 cells (+0.13 to +0.21),
but the U-Net does not converge at k ≥ 50 under this schedule, so its numbers there are a floor. TerraMind, THOR and
Prithvi are not reported: their EU models did not train (convergence check above). The rerun of the token-grid arms
and the U-Net with equal parcels per update is still open.

**Outcome, cross-zone transfer and zone against EU** ([REPORT.md](REPORT.md), 18 December 2026). Every TESSERA zone
model (k = 10, 50, 250) and every U-Net zone model (k = 10) was scored on all 9 zones, without a refit. TESSERA loses
0.11 to 0.14 of the target zone's own score (decision 15) within a climate group and 0.23 to 0.27 between groups, at
every k and in every draw; without the cold zone 24, which lies only in between-group pairs, 0.19 to 0.22 (about 1.6
times), and the contrast holds paired by source zone in 6 or 7 of 8. Between the temperate zones only 0.06 to 0.10.
In 2 zones a neighbour's model clearly beats the own one at k = 250. The EU model loses 0.04 to 0.10, less than the
average foreign zone model; on the pooled EU test set it ranks 2nd to 4th of ten, two single-zone models (20, 17) beat
it in every draw at k = 50, and at k = 250 the best ones tie with it. Cereals are the most climate-bound crops, grassland and forage legumes lose under every transfer, maize
travels. At k = 10 TESSERA keeps a larger share of its home score abroad than the U-Net (0.14 against 0.22 within,
0.27 against 0.36 between) and more at the same home score, but loses as much absolute Macro-F1: its lead abroad is
mostly its lead at home.

**Outcome, all models** ([REPORT.md](REPORT.md), 2 January 2027; `report_all.py`, `figures_all/`). The rerun finished on 31
December (360 fits, no failure), AgriFM's 90 fits (`experiments/2026-12-30_agrifm_zones`) on 1 January. Only TESSERA beats
the raw bands: 0.406, 0.460 and 0.512 against 0.317, 0.391 and 0.470 with the zone's own labels (k = 10, 50, 250).
AlphaEarth (0.397 at k = 250), AgriFM (0.353), Prithvi (0.351), TerraMind (0.342) and THOR (0.310) stay below them at every
k with own and EU labels, and the four patch models also below the U-Net from scratch (0.404). TESSERA loses 4 to 10 % with
EU labels, the raw bands 16 to 19 %; the other models' smaller absolute losses go with low scores and are matched by the
U-Net, so they are no sign of pretraining. TerraMind and Prithvi come within 0.03 of the raw bands on fields above 10 ha.
The patch models differ from the others in decoder and resolution too, so this compares pipelines, not encoders. The
outcomes above that use the first grid's U-Net are superseded.
