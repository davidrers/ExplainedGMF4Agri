# Parcel classification head on the crop-only decoder, 10 December 2026

Nothing in the main workflow (`src/`, `configs/`, `scripts/`, `tests/`) is edited for it.

**Question.** If the crop-only pipeline is kept exactly as it is and only its segmentation head is replaced by a
parcel classification head, is the crop map better per parcel? The question is asked for the token-grid GFMs and the
U-Net baseline, at K = 100, 20 and 5 %.

**Why.**
- **The earlier parcel experiment dropped the decoder.** In `experiments/2026-12-09_parcel_classification` every
  arm's frozen features were averaged per parcel straight from the encoder. For the 10 m embeddings that helped
  (TESSERA v2 0.661 against its vote's 0.602 at K = 100 %). For the token-grid models it hurt: a 160 m token was only
  stretched bilinearly before averaging, so nothing unpacked what lies inside it, and the 39 to 49 M parameter head
  memorised its training parcels.
- **This run keeps the learned decoder** that turns tokens into 10 m maps and changes only the last step (user,
  10 December 2026).

**What it varies.** Only the head. Everything else comes from the crop-only arms of `configs/arms/`, unchanged:
- the chip set `EE_2021_rev` and the split `blocks4_buf1600_seed0__6b0eb4cb`;
- the per-class percentage draw, and the frozen encoders with their inputs and normalisation;
- for the token-grid arms: the cached features with all eight flip and rotation variants for training, and the neck
  (`ChannelBottleneck` + `LearnedInterpolateToPyramidal`) with the 12.9 M UNet decoder;
- for the baseline: the ResNet-18 U-Net from scratch;
- the optimiser, learning rate, weight decay, precision and effective batch of 4 chips, and 45 epochs.

The decoder is **trained again, end to end with the new head** (user, 10 December 2026).

| | Crop-only pipeline | This run |
|---|---|---|
| Head | 1 × 1 convolution on every pixel of the decoder output, scores stretched bilinearly to 10 m | decoder features stretched bilinearly to 10 m, averaged over each parcel's labelled pixels, classified by the parcel MLP (512, 256) of the earlier experiment |
| Loss | cross-entropy per pixel | cross-entropy per parcel: each chip's piece of a parcel weighted by its share of the parcel's training pixels |
| Checkpoint | lowest validation loss per pixel | lowest validation loss per parcel |
| Test | majority vote of the pixels of each parcel | one prediction per parcel from all its pixels in the test chips |

So "only the head" changes three things together: where the parcel outline enters (before the classifier, not after
it), how the loss weighs fields, and the checkpoint metric.

- **Arms:** `terramind_v1_large_s2s1`, `thor_v1_large_s2s1`, `prithvi_eo_v2_600_tl` and `unet_r18_scratch_s2s1`.
- **The 10 m arms are not rerun.** TESSERA v2 and AlphaEarth have no decoder in the crop-only pipeline (a per-pixel
  MLP on the embedding), so their "same pipeline, new head" run is the earlier experiment. A parcel average is the
  same whatever way the chip is flipped or rotated, so its lack of augmentation changes nothing.
- **Code:** `parcel_task.py` holds the model, the head and the data. The data subclasses the core's, only to return
  the parcel raster under the same flip and rotation as the mask. `run.py` is the runner, with the core's cache
  handling. `test_parcel_task.py` checks the pooling and the flip and rotation alignment on both data paths.

**How to run.**

    poetry run pytest -q experiments/2026-12-10_parcel_head_on_decoder/test_parcel_task.py
    poetry run python experiments/2026-12-10_parcel_head_on_decoder/run.py \
        -e experiments/2026-12-10_parcel_head_on_decoder/experiment.yaml --chips data/eurocrops_chips/EE_2021_rev_mini [--dry-run]
    TIME=1-00:00:00 bash scripts/cluster/submit.sh experiments/2026-12-10_parcel_head_on_decoder/experiment.yaml EE_2021_rev

On the cluster each token-grid job encodes its feature cache with all eight variants into the node's `/local`
(about 0.8 TB for TerraMind and THOR, 1.3 TB for Prithvi) and deletes it at the end, as the crop-only jobs do.

**Results.** `results/2026-12-10_parcel_head_on_decoder/<chip set>/<arm>/P<k>_draw0_seed0/`: `results.json` (parcel
scores, history, parameters, provenance), `predictions_test.npz` (parcel id, reference, prediction, probabilities,
pixels), the checkpoint and the logs; `summary.csv`.

**Report.** `poetry run python experiments/2026-12-10_parcel_head_on_decoder/report.py --chips EE_2021_rev` writes
`figures/`, and `REPORT.md` is written from them.

**Outcome** (10 December 2026, [REPORT.md](REPORT.md)).
- **Keeping the decoder rescues the token-grid models** from the parcel head without a decoder: +0.03 to +0.08 at
  K = 100 and 20 %.
- **At K = 100 % it matches or beats the crop-only vote:** TerraMind 0.582 against 0.583, THOR 0.577 against 0.516,
  Prithvi 0.566 against 0.535, U-Net 0.582 against 0.553.
- **The gain fades with fewer labels:** mixed at 20 %, below the vote for all four at 5 % (−0.025 to −0.055).
- **The low-K loss looks like training, not the head:** the token-grid fits are unfinished at epoch 45, and the
  U-Net trained end to end trails the raw-band parcel MLP by 0.16 at 5 %.
- **Nothing reaches** TESSERA's parcel head (0.651 / 0.629 / 0.582) or the raw-band parcel MLP.
- **With the decoder, TerraMind matches TESSERA on parcels above 5 ha** (0.754 against 0.750) but stays about 0.2
  below under 0.5 ha: the small-field gap is the 160 m tokens.
