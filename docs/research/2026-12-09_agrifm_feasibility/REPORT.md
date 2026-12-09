# Can AgriFM join the pipeline? A feasibility study

9 December 2026. A desk study of the code, the checkpoint and the paper; the smoke test beside it
(`agrifm_smoke.py`) is written but **has not run yet** (section 6). No fit was made and nothing in `src/`,
`configs/` or the protocol was touched.

**Update, 10 December 2026.** The smoke test was not run; `experiments/2026-12-09_agrifm_frozen/check_agrifm.py`
replaced it, on a trimmed copy of the encoder in that folder rather than on the upstream file. It confirms the
direct mapping (349 tensors loaded strictly, none missing or unexpected; the HLS and MODIS stems left out), the
pyramid of section 4 (384, 512, 512 and 1024 channels at 40, 80, 160 and 320 m), 16-bit features equal to 32-bit
ones, and the decoder of the token-grid arms to the parameter. Its linear probe on the pilot chips puts the
pretrained features above the same network at random weights clearly at 320 m only. The released loading path
itself was not run, so section 3 still rests on the key dump and the code. The experiment folder holds the
results.

## 1. The answer

**Feasible, and worth one experiment before any decision on the main workflow.**

- **In practice, yes.** The weights are public (381 MB, checksum verified) and hold a 91.5 M-parameter
  encoder: one Video Swin backbone shared by three sensor stems. The model code is plain PyTorch with timm
  and einops, both already in our lock. It can be vendored the way TESSERA v2 was, without mmcv or
  mmsegmentation. Our chips fit its pretraining format: 224 x 224 px at 10 m, the ten Sentinel-2 bands
  it uses, and a year of frames. By the architecture's arithmetic (to be confirmed by the smoke test,
  section 6), its four stages return a 56 / 28 / 14 / 7 feature pyramid (40, 80, 160 and 320 m). That
  is the grid the token-grid arms' UNet decoder already receives. A full-Estonia feature cache would
  take about 145 GB, against about 800 GB for TerraMind.
- **One trap.** Read against the checkpoint's keys, the released code does not load the released
  checkpoint (section 3). It would fail silently, leaving a randomly initialised encoder, so our own
  key mapping is required.
- **Scientifically, untested.** The authors never use AgriFM frozen. They fine-tune it end to end. Its
  pretraining target is the land-cover fractions of a whole 224 px scene, with cropland as one of eight
  classes. It never sees crop types or a per-pixel target. Its inputs were raw 5-day scenes, clouds
  included, while ours are cloud-screened monthly medians. Whether frozen AgriFM features separate 20
  Estonian crops can only be measured.

The September landscape note (`docs/research/gfm_landscape_2026.md`, section 3) excluded AgriFM
because Video Swin cannot take a 1 x 1 pixel time series, the EuroCropsML format of the time. The chip
pipeline removed that objection, so the exclusion no longer holds.

## 2. What AgriFM is

Li, W., Liang, S., Chen, K., et al. (11 authors), *AgriFM: A Multi-source Temporal Remote Sensing
Foundation Model for Agriculture Mapping*, arXiv 2505.21357 v3 (January 2026). The repository README
gives *Remote Sensing of Environment* 334, 115234 (2026), doi 10.1016/j.rse.2026.115234. The publisher
page could not be read to confirm it. The landscape note's "Wang et al." is wrong: Wenyuan Li is the
first author. Code: <https://github.com/flyakon/AgriFM> (Apache-2.0), read at commit `13f476e`.
Weights: <https://glass.hku.hk/casual/AgriFM/>.

| Item | Value | Source |
|---|---|---|
| Backbone | Video Swin, Swin-B widths: embed 128, depths 2-2-18-2, heads 4-8-16-32, window (8, 7, 7) | config; bias tables of 2,535 rows in the checkpoint |
| Stems | one 3D convolution per sensor, kernel = stride (4 frames, 4 px, 4 px): S2 (128, 10, 4, 4, 4), HLS L30 (128, 6, ...), MODIS (128, 7, ...) | checkpoint |
| Temporal downsampling | each patch merging halves the frames by averaging pairs, with the spatial 2 x 2 merge | code (`PatchMerging`, `mean_frame_down`) |
| Pretraining data | S2 (345,843 sequences, 10.3 M images, 2021 and 2022), HLS L30, MODIS; 224 x 224 px; global | paper, Table 1 |
| Frames | "16 temporally ordered frames" drawn at random from each annual sequence (section 2.1.3). The introduction says 3 to 32; the paper is inconsistent | paper |
| Objective | supervised: L1 on the fractions of eight GLC_FCS30D classes over the whole image (average-pooled last stage, MLP), with an EMA teacher against label noise; no masked modelling | paper |
| S2 bands | ten, in the order B2, B3, B4, **B8**, B5, B6, B7, B8A, B11, B12. **Inferred**: index 3 has NIR-like statistics (mean 5,207, std 2,973), and rs-embed reads the same order from the official example data. The paper lists B2 to B12 in numeric order | config statistics; rs-embed |
| Normalisation | z-score with the released S2 means and stds, on reflectance x 10,000. Blue has mean 4,179, so the pretraining scenes were evidently not cloud-masked | config |
| Downstream use by the authors | fine-tuned end to end (AdamW 6e-5, 50 epochs), with **2 px** spatial patches and a newly built stem; never frozen | config, paper |
| European evaluation | France only, 256 px tiles, EuroCrops labels: cropland, field boundary, a 16-class land-use task (mF1 60.49 in v3) | paper |

## 3. The loading trap

All 353 tensors of `AgriFM.pth` carry an `encoder.` prefix (`encoder.backbone.layers...`,
`encoder.S2_patch_emd.weights`). The released `PretrainingSwinTransformer3DEncoder` names its parts
`patch_emd.proj` and `backbone`. Its loader only strips `module.` and renames `S2_patch_emd` to
`patch_emd`. The released config also builds a (4, 2, 2) stem, while the checkpoint's stem is
(4, 4, 4). Loading is `strict=False`, so no key matches and nothing loads. Only a warning in the log
says so.

This rests on the key dump (every one of the 353 keys starts with `encoder.`, and no key of the
released module does) and on reading the loader. It has not been run. The smoke test (section 6) will
confirm it by running the released loading path and reporting the loaded count. Whether the OneDrive
copy of the weights differs from the GLASS copy was not checked.

The fix is a ten-line mapping, written out in `agrifm_smoke.py` (`direct_state`): strip `encoder.`,
map `S2_patch_emd.weights` and `.bias` onto the stem convolution, drop the HLS and MODIS stems, and
load strictly. Any integration should assert that no key is missing.

## 4. How it would fit our pipeline

**Input.** The ten bands are among the twelve in `_merged.tif` (B01 and B09 dropped). Our composites
are reflectance x 10,000 with the BOA offset removed, the scale the statistics assume. Under protocol
D24 AgriFM reads Sentinel-2 only, as Prithvi does: its other pretraining sensors, Landsat and MODIS,
are not in the chip set, and it was never pretrained on Sentinel-1.

**Time.** Twelve monthly composites enter as twelve frames. The stem groups four frames per token,
which gives three temporal tokens (January to April, May to August, September to December), then two,
then one. Sixteen random frames from a year, as in pretraining, give four, two, one and one, so the
sequence length is close. What differs is the frames themselves: median composites rather than single
dates. One detail: at the first merge, three tokens are padded to four with zeros and averaged. The
last token is therefore halved before a LayerNorm, which mostly removes the scale.

**Space and the decoder.** With the pretrained 4 px stem, the outputs of the four stages before their
patch merging should be as follows (arithmetic from the architecture, not yet measured):

| Stage | Channels (months on channels) | Grid | Ground size |
|---|---|---|---|
| 1 | 128 x 3 = 384 | 56 x 56 | 40 m |
| 2 | 256 x 2 = 512 | 28 x 28 | 80 m |
| 3 | 512 x 1 = 512 | 14 x 14 | 160 m |
| 4 | 1024 x 1 = 1024 | 7 x 7 | 320 m |

These are the four sizes TerraTorch's `LearnedInterpolateToPyramidal` makes from the 14 x 14 tokens of
TerraMind, THOR and Prithvi before the UNet decoder (x4, x2, x1, x0.5). AgriFM delivers them natively,
with real 40 m and 80 m content where the ViT arms have upsampled 160 m tokens. The released forward
returns each stage after its merging, one stage late. An integration should tap the outputs before
merging, as mmseg's Swin does. The smoke script's `pyramid` does this.

The released downstream recipe reaches 20 m by switching to a 2 px stem and training it. A frozen
encoder cannot do that, so 40 m is its finest level.

**Cost** (arithmetic, not yet measured). The cache point is the pyramid, in float16, about 3.5 MB per
chip. With every D4 variant of the training chips encoded, as for the ViT arms (a Swin is not
rotation-equivariant either), all of `EE_2021_rev` takes about 145 GB. The same arithmetic gives
798 GB for TerraMind, matching its recorded 0.8 TB.

The trainable input projections onto the UNet's widths (192, 384, 768, 768) are about 1.5 M parameters.
The token-grid arms' necks are 40.4 M (TerraMind, THOR) and 49.8 M (Prithvi), almost all
`ChannelBottleneck`. The decoder is the same 12,869,376 parameters in every token-grid arm, so AgriFM's
trainable stack would be about 14.3 M, against 53.3 M and 62.7 M (`results/kshot/EE_2021_rev`, K = 100 %).

**Code.** These pieces would live in the core only on the instruction "add to the main workflow":

1. Vendor the encoder classes from `video_swin_transformer.py` (about 600 lines, Apache-2.0 notice),
   plus the key mapping and a pre-merge pyramid forward.
2. Register them as a TerraTorch backbone, as THOR does through its extension, and add a
   `BackboneSpec` with the AgriFM statistics and `input_bands`.
3. Add a small neck that projects each level onto the decoder's widths, and an arm file in
   `configs/arms/` (and in `configs/arms_borders/` for the two-head workflow, with its fifth block
   to 10 m).
4. Add tests: strict loading with no missing key, the pyramid shapes, and the band order.

For an experiment, the same pieces go into `experiments/<date>_agrifm/` with a `run.py`, under the
two-instruction rule.

## 5. Decisions that are yours

1. **Resolution group and decoder.** Protocol D21 matches decoder capacity within a group with an
   identical 12.9 M decoder, and the necks in front of it already differ (40.4 M and 49.8 M).
   (a) The native pyramid enters the token-grid group's identical UNet decoder, with a per-level
   1 x 1 projection in place of `ChannelBottleneck` and `LearnedInterpolateToPyramidal`. This keeps
   D21's identical decoder. Its neck is far smaller, though (about 1.5 M against 40 to 50 M), and its
   finest level carries real 40 m content, so both would be stated with every result. (a') A
   capacity-matched variant of (a) widens the projection to about 40 M. That adds trainable spatial
   context the other arms do not have, and its parameters would be there only to match a count.
   (b) Only the 14 x 14 stage goes through the token-grid neck exactly as the ViTs' layers do. That
   matches the neck but discards what the model was built to give. (c) A "hierarchical" group of its
   own would be a protocol change. My recommendation is (a), with the neck difference declared.
2. **Scope.** An experiment only, an arm of the main workflow, or also the paper's transfer grid.
   AgriFM is the first seed of the paper's literature list
   (`docs/phase1/paper/literature/seed_list_status.md`), so reviewers may ask why it is absent.
3. **Frozen only.** Under D29 it stays frozen in the main workflow. Since the authors only fine-tune,
   a fine-tuned run would be the fair counterpart, as an experiment.

Proposed first step: an experiment on `EE_2021_rev_mini`, then all of `EE_2021_rev` at K = 100 %, in
the crop-only workflow, frozen, with decoder (a). Its question: do frozen AgriFM features reach the
token-grid arms (0.58 to 0.66 pixel Macro-F1 at K = 100 %)?

## 6. The smoke test, not yet run

`agrifm_smoke.py` fits nothing. It (1) runs the released loading path and reports how many tensors
load, (2) loads the checkpoint strictly through the direct mapping, (3) encodes pilot chips and
reports the pyramid shapes, the bf16 against fp32 agreement, seconds per chip and peak memory on the
A4000, and (4) runs a nearest-centroid check of 40 m and 160 m cells, comparing pretrained features
with the same network at random weights and with the raw composites. Step 4 tests that the weights
are meaningful; it is not a result.

It imports the model file from a clone of the upstream repository and has never been executed, so a
first-run error would be a bug in the script, not a finding about AgriFM. To run it:

```bash
git clone https://github.com/flyakon/AgriFM.git /tmp/agrifm_src     # read at 13f476e
poetry run python -I docs/research/2026-12-09_agrifm_feasibility/agrifm_smoke.py \
    --agrifm-src /tmp/agrifm_src --weights data/weights/agrifm/AgriFM.pth \
    --chips data/eurocrops_chips/EE_2021_rev_mini \
    --out docs/research/2026-12-09_agrifm_feasibility/smoke.json
```

The weights are already in `data/weights/agrifm/AgriFM.pth` (SHA-256 `3a8f4b43...d6a8`, as published).

## 7. Open points

- The weights licence is not stated. The README licenses "this project" under Apache-2.0, and the v3
  abstract says "codes and models are available".
- The band order is inferred, not documented. A wrong order would load and run without error. The
  smoke test's probe, and a permuted-order control if wanted, are the empirical check.
- The axis order inside the stored (4, 4, 4) stem kernel is taken to be (frames, rows, columns), as in
  every patch embedding of the released file. The class used in pretraining is not released.
- The pretraining years (S2 2021 and 2022) overlap ours, so any Estonian scenes it saw are of the
  same season. Labels were land cover, not crops, so this does not leak crop types.
