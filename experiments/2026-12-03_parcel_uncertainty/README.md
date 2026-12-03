# Parcel calibration and MC-dropout uncertainty, TESSERA v2 and PRUE, Estonia 2021, 3 December 2026

**Question.** Two parts of RQ2.2, for the crop type of each parcel:

1. **Calibration.** Is the confidence the model gives a parcel's crop type the probability that it is right, and
   does temperature scaling make it so? Reliability diagrams of uncalibrated and calibrated confidence.
2. **Predictive uncertainty.** Does MC dropout give each parcel an uncertainty, split into aleatoric and epistemic,
   that finds the misclassified parcels?

Both are read per parcel: the pixels' predictions are pooled into one probability vector per parcel.

**What is used.** The two-head workflow's cells at K = 100 % (`results/2026-11-09_borders_all_arms/EE_2021_rev`),
the checkpoints the XAI runs explain: **TESSERA v2** (frozen TESSERA v2 Medium + PRUE's U-Net) and the **baseline**
(PRUE's U-Net from ImageNet on S2 + S1). Nothing is retrained; the core is imported, not changed. All 769
validation and 1,475 test chips of `EE_2021_rev`.

## Design

| Choice | Decided |
|---|---|
| Pixel to parcel | **Soft vote**: a parcel's probability vector is the mean of the pixel softmax over its labelled pixels (`mask >= 0`, `parcels > 0`, the pixels of the D28 parcel score), pooled over every chip of the partition it touches. Its class is the argmax. The D28 hard vote is kept beside it, and how often the two agree is reported |
| Calibration | **Temperature scaling after pooling**: `softmax(log p / T)` on the parcel vector, one `T` per model fitted by NLL on the **validation parcels**; it never changes a parcel's class, so the calibrated and uncalibrated diagrams differ in confidence only. The whole test partition is scored. The validation partition also chose the checkpoint; for a one-parameter fit this is the usual practice (Guo et al. 2017), and it is stated |
| Calibration scores | per parcel, each counted once: ECE (15 equal-width bins, top label), ECE weighted by parcel area, class-wise ECE, Brier, NLL, confidence minus accuracy; 95 % intervals from 1,000 bootstraps of the test blocks. Pixel ECE beside it |
| MC dropout | the crop head's own dropout (0.2 after each of its two hidden layers; 0.2 for TESSERA and 0.1 for PRUE before the last convolution); the trunk has none and runs once per chip. **50 passes.** Batch norm and the EfficientNet's drop-connect stay in eval mode |
| MC variant | **shared** (primary): each pass is one sampled network, a channel mask per dropout layer drawn once per pass and used for every pixel of every chip, the same 50 networks for validation and test. **Per-pixel** (for comparison): PyTorch's `nn.Dropout`, an independent mask per element. Found on the pilot: with per-pixel masks the noise averages out within a parcel and its epistemic part is about ten times smaller |
| Uncertainty | per parcel, from the 50 pass vectors: total = H(mean), aleatoric = mean of H, epistemic = total - aleatoric (mutual information). Judged by error detection (AUROC), accuracy-rejection curves and AURC, against `1 - confidence` of the temperature-scaled vote; by class and by parcel size; convergence at 5 to 30 passes against 50 |
| Chain check | set before any run (`experiment.yaml`): on the test partition the deterministic pass must match the stored `predictions_test.npz` on ≥ 99.0 % of the labelled pixels and ≥ 99.5 % of the parcels' majority classes, and reproduce the parcel Macro-F1 of `results.json` within 0.005 |

TESSERA's input is rebuilt as in the XAI runs: the student run on the composites (bf16) and standardised with the
training-chip statistics the fit used (`reference/tessera_embedding_stats.json`, from
`experiments/2026-11-20_xai_tessera/step0.py`). PRUE's comes from the core's `StackChips`.

## Steps

| Step | What | Where |
|---|---|---|
| 1 | per-parcel sums, deterministic and both MC variants, validation and test; chain check | `predict.py` (GPU) |
| 2 | temperatures, calibration scores, uncertainty, figures, `figures/tables.md`, per-parcel tables | `report.py` (CPU) |
| all | both, detached | `run_hub.sh` |

Pilot (`EE_2021_rev_mini`, 16 validation and 9 test chips) on 3 December 2026: chain check passed for both models
(pixels 99.87 % and 99.94 %, parcels 100 %).

**Results.** `results/2026-12-03_parcel_uncertainty/EE_2021_rev/`: per model `{val,test}_parcels.npz`,
`chain.json`, `test_parcel_table.csv` (one row per test parcel: classes, confidences, uncertainties); `summary.json`.

**Outcome** (3 December 2026, [REPORT.md](REPORT.md)). Chain check passed for both models. Per parcel both are
already calibrated overall (ECE 0.015 TESSERA, 0.013 PRUE, slightly underconfident); one temperature (0.96, 0.98)
changes little. The overall figure hides opposite errors one temperature cannot fix: grassland predictions are
overconfident, most crops underconfident (potatoes, rye, spring wheat by about 0.2), small parcels (< 0.5 ha)
overconfident by 0.14; unpredicted crops go to grassland with confidence 0.6 to 0.8. MC dropout (shared masks)
gives a valid aleatoric and epistemic split, but in Estonia it finds errors no better than `1 - confidence` (AUROC
0.83 against 0.84). Per-pixel dropout masks collapse the parcel's epistemic part (median 47 times smaller,
AUROC 0.71). Next: class- and size-aware calibration; the same chain under transfer.
