# Frozen AgriFM as a token-grid arm, 9 December 2026

Follows the desk study `docs/research/2026-12-09_agrifm_feasibility/REPORT.md`. Nothing in the main workflow
(`src/`, `configs/`, `scripts/`, `tests/`) is edited for it.

**Question.** Does AgriFM (Li et al., arXiv 2505.21357), a Video Swin foundation model pretrained for agriculture,
map Estonia's crops as well as the main workflow's token-grid arms when it is frozen, as they are (protocol D29),
and given the same decoder? It is a method check: K = 100 %, draw 0, seed 0, 45 epochs, crop map only.

**What it varies.** One arm, `agrifm_s2`, on `EE_2021_rev`:

* **Encoder.** AgriFM's Sentinel-2 stem and shared backbone (Swin-B widths, window 8 x 7 x 7, frames averaged in
  pairs at each merging; 87.7 M parameters), frozen, loaded strictly from the released `AgriFM.pth` (SHA-256
  `3a8f4b43...6d8a`) into `data/weights/agrifm/`. The released code does not load the released checkpoint: its
  keys carry an `encoder.` prefix the loader never strips and the stem is stored under another name and kernel,
  and the loader is not strict, so it ends with a random encoder and no error. `agrifm_arm.agrifm_state_dict`
  maps the keys.
* **Input.** The twelve monthly composites, AgriFM's ten bands in its order (B2, B3, B4, B8, B5, B6, B7, B8A,
  B11, B12; the order is read from its statistics, not documented), under its pretraining statistics; S2 only,
  the sensor it was pretrained on with these weights (D24). The stem's temporal kernel of 4 makes three temporal
  tokens, then two and one (AgriFM was pretrained on 16 frames, four tokens).
* **Features.** The four stage outputs before their patch merging, temporal tokens stacked on channels: 384
  channels at 40 m (56 x 56), 512 at 80 m, 512 at 160 m, 1024 at 320 m (after the final LayerNorm). This is the
  standard Swin pyramid; AgriFM's own head reads the final output and the merged outputs of the earlier stages,
  the first of them the bare stem.
* **Neck and decoder.** A 1 x 1 convolution, batch normalisation and GELU per level to 192, 384, 768 and 768
  channels (1.45 M parameters), the shapes `LearnedInterpolateToPyramidal` hands the UNet decoder in the other
  token-grid arms. The decoder (12,869,376) and the head (1,300) are theirs to the parameter (D21); the neck is
  smaller than their bottleneck and interpolation neck (40.4 M for TerraMind and THOR, 49.8 M for Prithvi), and
  its pyramid comes from the encoder rather than from one 160 m map. 14.3 M trainable in all.
* **Training.** The token-grid arms' settings (`configs/arms/prithvi_eo_v2_600_tl.yaml`): AdamW, lr 1e-4, weight
  decay 0.05, head dropout 0.1, cross-entropy, effective batch 4, D4 augmentation, 16-bit mixed precision, 45
  epochs, checkpoint of lowest validation loss. Not AgriFM's own fine-tuning recipe.
* **Route.** End to end with the encoder frozen, not from a feature cache: the four levels lie on four grids,
  which the cache (one grid for every layer) does not hold. The model is the same either way; the encoder simply
  runs at every step.

Where the differences live: `agrifm_swin.py` (the vendored encoder, Apache 2.0, `LICENSE.AgriFM`, its changes in
its docstring), `agrifm_arm.py` (weights, key map, TerraTorch backbone and neck, registry entry), `config_agrifm.py`
(the core's `load_arm` with the end-to-end route allowed for AgriFM), `arms_run/agrifm_s2.yaml` (outside `arms/`,
because the core tests check that folder against the core registry), and `run.py`, which registers all of it.

**Checks before the fits.** `check_agrifm.py` writes `check/<chip set>.json`: the strict load (349 tensors, none
missing or unexpected), the shapes, 16-bit against 32-bit features (cosine 1.000 at every level), the cost
(0.01 s per chip on the A4000), the parameter counts of the model as the fit builds it, and a linear probe per
cell on `EE_2021_rev_mini` against the same network at random weights and the composites themselves. On the pilot,
the pretrained features beat the random ones clearly at 320 m only and are matched by the averaged composites at
80 and 160 m, on 9 test chips; under the chip set's statistics instead of AgriFM's they are weaker
(`check/EE_2021_rev_mini_chips.json`).

**How to run.**

    poetry run python experiments/2026-12-09_agrifm_frozen/check_agrifm.py --chips data/eurocrops_chips/EE_2021_rev_mini
    poetry run python experiments/2026-12-09_agrifm_frozen/run.py -e experiments/2026-12-09_agrifm_frozen/experiment.yaml --chips data/eurocrops_chips/EE_2021_rev_mini   # hub
    bash scripts/cluster/submit.sh experiments/2026-12-09_agrifm_frozen/experiment.yaml EE_2021_rev                                                                   # cluster

The cluster needs the weights at `data/weights/agrifm/AgriFM.pth` in its clone (copied from the hub; the encoder
checks the SHA-256 at every load).

**Results.** `results/2026-12-09_agrifm_frozen/<set>/`. The reference is the main workflow's grid at 45 epochs,
`results/kshot/EE_2021_rev/*/P100_draw0_seed0`, which is not refitted.

**Report.** `poetry run python experiments/2026-12-09_agrifm_frozen/report.py --chips EE_2021_rev`, then
`REPORT.md`.

**Outcome** (10 December 2026, [REPORT.md](REPORT.md)). Frozen AgriFM scores 0.581 test Macro-F1 per pixel and
0.515 per parcel on all of Estonia at K = 100 % (one draw and seed). It ties Prithvi (0.580 / 0.535) and THOR
(0.594 / 0.516) and falls 0.03 to 0.08 below TerraMind, TESSERA v2 and the U-Net baseline. The tie with Prithvi,
the other arm on Sentinel-2 alone, comes from Prithvi's zero on potatoes. Without that class AgriFM trails it by
0.035, and per parcel by 0.020 even with it. AgriFM ranks sixth or seventh of seven arms on 10 of the 18 learned
classes. Its largest losses are on rye, oats, spring rapeseed, clover and the spring cereals: crops told apart
by timing, where its stem keeps only three temporal tokens at 40 m and one at 160 m (a hypothesis, untested).
Nothing here argues for adding it to the main workflow; fine-tuned AgriFM, the authors' own setting, is the open
follow-up.
