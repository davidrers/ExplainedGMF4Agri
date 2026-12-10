# Parcel classification on mean-pooled frozen features, 9 December 2026

Nothing in the main workflow (`src/`, `configs/`, `scripts/`, `tests/`) is edited for it.

**Question.** Is a crop map better per parcel if each parcel is classified once, from the average of its frozen
features, than if it is segmented pixel by pixel and decided by a majority vote? For every GFM of the crop-only
workflow and for the raw bands, at K = 100, 20 and 5 %.

**Why it matters.**
- **It is the usual way to use frozen embeddings.** Freeze the encoder, reduce each sample to one vector, train a
  light classifier on it, and compare with the same classifier on the raw data (Peres & Pelletier with frozen
  TESSERA; the AlphaEarth crop studies; NeuCo-Bench). The thesis has measured only the segmentation route so far.
- **It separates the encoder from the decoder.** The crop-only workflow puts a 53 M parameter decoder on the
  token-grid models and a 0.2 M per-pixel MLP on the 10 m embeddings. Here every arm gets the same head.
- **It is the setting where declarations exist** (IACS, the EuroCrops benchmarks): the parcel outline is known at
  test time. The crop-only parcel score needs it too, to count each parcel's pixel votes; here features are averaged
  inside it before the classifier instead of decisions after it. The head gives no pixel map, so it does not apply
  to finding fields (RQ1.1's panoptic setting).

**What it varies.** Only the head (user, 9 December 2026). Kept from the crop-only workflow: chip set
`EE_2021_rev`, split `blocks4_buf1600_seed0__6b0eb4cb`, the per-class percentage draw (86,909, 17,390 and 4,354
training parcels at 100, 20 and 5 %; at least 332, 67 and 17 per class), the frozen encoders with their inputs and
normalisation, 45 epochs, the checkpoint of lowest validation loss, and the 34,610 test parcels with the same
scores (`gfm4agri.benchmark.parcel_metrics.score_parcels`).

| Arm (`arms_parcel/`) | Parcel vector |
|---|---|
| `terramind_v1_large_s2s1`, `thor_v1_large_s2s1` | the four cached encoder layers (12 months x 1,024 each, 49,152), tokens of 160 m stretched to 10 m and averaged over the parcel |
| `prithvi_eo_v2_600_tl` | the same, 12 months x 1,280 per layer (61,440), tokens of 140 m |
| `tessera_v2_medium` | the 128-d embedding (core raster cache) averaged over the parcel |
| `alphaearth_v1` | the 64-d embedding of the chip set averaged over the parcel |
| `mlp_raw_s2s1` (baseline) | the raw monthly S2 + S1 composites, 12 months x 14 bands = 168, averaged over the parcel |

- **Pooling** (`pooling.py`). A parcel's pixels are those that vote in the crop-only parcel score: its labelled
  pixels in the chips of one split, pooled over every chip it touches. The token grid is stretched to 10 m
  bilinearly and averaged without building the stretched map: each 10 m pixel is a fixed mix of at most four
  tokens (checked against `torch.nn.functional.interpolate` in `test_pooling.py`). A raw-band value that is NaN
  (a month never observed) leaves out only that pixel's value of that band.
- **Head** (`head.py`). The crop-only per-pixel MLP (512, 256; ReLU, batch norm, dropout 0.2) on the parcel vector.
  For the token-grid arms each layer is first squeezed to 768 features, as the crop-only `ChannelBottleneck`, and
  the four are concatenated. Inputs are standardised with every training parcel's statistics (no labels used).
  Cross-entropy counts each parcel once (the crop-only workflow counts pixels). AdamW, lr 1e-3, weight decay 0.05,
  batch 32 parcels, the same for every arm. No D4 augmentation.
- **Token features** are encoded once per chip (the identity variant of the core's `generate_embeddings`), about
  140 GB for TerraMind and THOR and 225 GB for Prithvi on a cluster node's scratch, deleted when the job ends.
- **Seeds 0, 1 and 2.** The features are extracted once per arm, so the extra seeds cost minutes. The reference is the
  crop-only grid (`results/kshot/EE_2021_rev/`, draw 0, one seed): the head's mean and seed range are set against
  that single fit, which shares only the draw.

**How to run.**

    poetry run pytest -q experiments/2026-12-09_parcel_classification/test_pooling.py
    poetry run python experiments/2026-12-09_parcel_classification/run.py \
        -e experiments/2026-12-09_parcel_classification/experiment.yaml --chips data/eurocrops_chips/EE_2021_rev_mini [--dry-run]
    bash scripts/cluster/submit.sh experiments/2026-12-09_parcel_classification/experiment.yaml EE_2021_rev   # cluster

**Results.** `results/2026-12-09_parcel_classification/<chip set>/<arm>/`: `features/<split>/` (the pooled vectors,
kept for later use), and per cell `P<k>_draw0_seed<s>/results.json` and `predictions_test.npz` (parcel id,
reference, prediction, probabilities); `summary.csv`.

**Report.** `poetry run python experiments/2026-12-09_parcel_classification/report.py --chips EE_2021_rev` writes
`figures/`; `REPORT.md` is written from them.

**Outcome** (10 December 2026, [REPORT.md](REPORT.md)).
- **Classifying each parcel once beats segmenting and voting for TESSERA v2, AlphaEarth and the raw bands.**
  - TESSERA v2 reaches 0.661, 0.625 and 0.573 parcel Macro-F1 at K = 100, 20 and 5 %, against its vote's 0.602, 0.574 and 0.502.
  - The gain sits in parcels under 1 ha and in small-field classes (potatoes, fresh vegetables, orchards).
- **Under the same head, the raw S2 + S1 bands (0.646, 0.607, 0.537) beat every crop-only vote and tie TESSERA at 100 and 20 %.**
  - TESSERA leads by 0.036 at 5 % only.
  - AlphaEarth sits 0.08 to 0.10 below the raw bands.
- **The token-grid models fall 0.10 to 0.24 below the raw bands.**
  - Their 39 to 49 M parameter head memorises the training parcels: validation loss is lowest at epochs 1 to 4.
  - Their gap sits in small parcels, so the token size may matter as much as the head.
  - Those rows say little about the encoders until a small-head refit on the saved features.
