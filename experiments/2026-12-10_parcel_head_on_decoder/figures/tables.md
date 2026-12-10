# Tables, parcel head on the crop-only decoder

## Test Macro-F1 per parcel, seed 0: the crop-only model with a parcel head, against the crop-only majority vote, the parcel head without a decoder (earlier run: seed 0, and the mean of seeds 0 to 2) and the two-head workflow's crop vote

| Arm | K | Decoder + parcel head | Crop-only vote | Minus vote | No decoder, seed 0 (mean) | Minus no decoder, seed 0 | Two-head vote |
|---|---|---|---|---|---|---|---|
| TerraMind v1 L | 100 % | 0.582 | 0.583 | -0.000 | 0.552 (0.545) | +0.031 | 0.531 |
| TerraMind v1 L | 20 % | 0.481 | 0.515 | -0.034 | 0.453 (0.467) | +0.028 | 0.442 |
| TerraMind v1 L | 5 % | 0.356 | 0.381 | -0.025 | 0.371 (0.328) | -0.016 | 0.251 |
| THOR v1 L | 100 % | 0.577 | 0.516 | +0.060 | 0.514 (0.520) | +0.063 | 0.507 |
| THOR v1 L | 20 % | 0.458 | 0.491 | -0.033 | 0.430 (0.445) | +0.028 | 0.463 |
| THOR v1 L | 5 % | 0.319 | 0.349 | -0.030 | 0.322 (0.312) | -0.003 | 0.282 |
| Prithvi-EO-2.0 600M | 100 % | 0.566 | 0.535 | +0.030 | 0.527 (0.521) | +0.039 | 0.513 |
| Prithvi-EO-2.0 600M | 20 % | 0.507 | 0.472 | +0.035 | 0.429 (0.413) | +0.079 | 0.425 |
| Prithvi-EO-2.0 600M | 5 % | 0.371 | 0.409 | -0.038 | 0.311 (0.300) | +0.060 | 0.277 |
| U-Net from scratch (baseline) | 100 % | 0.582 | 0.553 | +0.030 | 0.649 (0.646) | -0.067 | 0.629 |
| U-Net from scratch (baseline) | 20 % | 0.542 | 0.520 | +0.022 | 0.590 (0.607) | -0.049 | 0.596 |
| U-Net from scratch (baseline) | 5 % | 0.392 | 0.446 | -0.055 | 0.553 (0.537) | -0.162 | 0.550 |

For the U-Net row the "no decoder" columns hold the earlier run's parcel MLP on raw S2 + S1 means (the same bands, no network), not a U-Net without its decoder.

The 10 m arms (earlier run, seed 0; their crop-only pipeline has no decoder): TESSERA v2 M K = 100 %: 0.651 (vote 0.602); TESSERA v2 M K = 20 %: 0.629 (vote 0.574); TESSERA v2 M K = 5 %: 0.582 (vote 0.502); AlphaEarth v1 K = 100 %: 0.549 (vote 0.484); AlphaEarth v1 K = 20 %: 0.523 (vote 0.455); AlphaEarth v1 K = 5 %: 0.439 (vote 0.425)

## Accuracy and kappa per parcel, seed 0

| Arm | K | Head accuracy | Vote accuracy | Head kappa | Vote kappa |
|---|---|---|---|---|---|
| TerraMind v1 L | 100 % | 0.788 | 0.787 | 0.693 | 0.698 |
| TerraMind v1 L | 20 % | 0.744 | 0.742 | 0.634 | 0.639 |
| TerraMind v1 L | 5 % | 0.691 | 0.689 | 0.550 | 0.563 |
| THOR v1 L | 100 % | 0.770 | 0.753 | 0.673 | 0.650 |
| THOR v1 L | 20 % | 0.720 | 0.727 | 0.597 | 0.613 |
| THOR v1 L | 5 % | 0.674 | 0.673 | 0.529 | 0.540 |
| Prithvi-EO-2.0 600M | 100 % | 0.774 | 0.763 | 0.680 | 0.661 |
| Prithvi-EO-2.0 600M | 20 % | 0.739 | 0.723 | 0.631 | 0.609 |
| Prithvi-EO-2.0 600M | 5 % | 0.691 | 0.677 | 0.546 | 0.557 |
| U-Net from scratch (baseline) | 100 % | 0.786 | 0.772 | 0.696 | 0.676 |
| U-Net from scratch (baseline) | 20 % | 0.770 | 0.758 | 0.665 | 0.656 |
| U-Net from scratch (baseline) | 5 % | 0.708 | 0.723 | 0.569 | 0.600 |

## Fits

| Arm | K | Training parcels | Test parcels (crop-only) | Checkpoint epoch | Validation F1 there | Trainable | Fit (h) | Attempt |
|---|---|---|---|---|---|---|---|---|
| TerraMind v1 L | 100 % | 86909 | 34610 (34610) | 12 | 0.591 | 53.45 M | 1.01 | 1 |
| TerraMind v1 L | 20 % | 17390 | 34610 (34610) | 15 | 0.496 | 53.45 M | 0.93 | 1 |
| TerraMind v1 L | 5 % | 4354 | 34610 (34610) | 29 | 0.354 | 53.45 M | 0.66 | 1 |
| THOR v1 L | 100 % | 86909 | 34610 (34610) | 13 | 0.581 | 53.45 M | 1.04 | 1 |
| THOR v1 L | 20 % | 17390 | 34610 (34610) | 12 | 0.459 | 53.45 M | 0.93 | 1 |
| THOR v1 L | 5 % | 4354 | 34610 (34610) | 26 | 0.317 | 53.45 M | 0.64 | 1 |
| Prithvi-EO-2.0 600M | 100 % | 86909 | 34610 (34610) | 11 | 0.582 | 62.89 M | 1.93 | 1 |
| Prithvi-EO-2.0 600M | 20 % | 17390 | 34610 (34610) | 17 | 0.515 | 62.89 M | 1.69 | 1 |
| Prithvi-EO-2.0 600M | 5 % | 4354 | 34610 (34610) | 22 | 0.373 | 62.89 M | 0.76 | 2 |
| U-Net from scratch (baseline) | 100 % | 86909 | 34610 (34610) | 35 | 0.579 | 14.99 M | 1.67 | 1 |
| U-Net from scratch (baseline) | 20 % | 17390 | 34610 (34610) | 43 | 0.534 | 14.99 M | 1.51 | 1 |
| U-Net from scratch (baseline) | 5 % | 4354 | 34610 (34610) | 39 | 0.407 | 14.99 M | 1.06 | 1 |

## Macro-F1 per parcel by parcel size, seed 0: head / vote

| Arm | K | < 0.5 ha | 0.5-1 ha | 1-2 ha | 2-5 ha | > 5 ha |
|---|---|---|---|---|---|---|
| TerraMind v1 L | 100 % | 0.240 / 0.231 | 0.379 / 0.440 | 0.476 / 0.510 | 0.626 / 0.651 | 0.754 / 0.774 |
| TerraMind v1 L | 5 % | 0.142 / 0.123 | 0.191 / 0.212 | 0.270 / 0.291 | 0.363 / 0.389 | 0.437 / 0.518 |
| THOR v1 L | 100 % | 0.209 / 0.171 | 0.373 / 0.321 | 0.454 / 0.425 | 0.609 / 0.567 | 0.737 / 0.703 |
| THOR v1 L | 5 % | 0.122 / 0.120 | 0.179 / 0.190 | 0.247 / 0.269 | 0.336 / 0.347 | 0.392 / 0.471 |
| Prithvi-EO-2.0 600M | 100 % | 0.231 / 0.198 | 0.364 / 0.387 | 0.448 / 0.456 | 0.597 / 0.573 | 0.704 / 0.677 |
| Prithvi-EO-2.0 600M | 5 % | 0.151 / 0.133 | 0.213 / 0.254 | 0.287 / 0.338 | 0.371 / 0.419 | 0.446 / 0.543 |
| U-Net from scratch (baseline) | 100 % | 0.296 / 0.229 | 0.466 / 0.418 | 0.502 / 0.506 | 0.602 / 0.627 | 0.679 / 0.727 |
| U-Net from scratch (baseline) | 5 % | 0.155 / 0.178 | 0.285 / 0.335 | 0.337 / 0.401 | 0.405 / 0.473 | 0.470 / 0.554 |
| TESSERA v2 M (earlier run) | 100 % | 0.451 / 0.369 | 0.523 / 0.528 | 0.569 / 0.578 | 0.660 / 0.659 | 0.750 / 0.748 |
| TESSERA v2 M (earlier run) | 5 % | 0.364 / 0.302 | 0.485 / 0.415 | 0.511 / 0.474 | 0.558 / 0.516 | 0.675 / 0.589 |
| AlphaEarth v1 (earlier run) | 100 % | 0.299 / 0.219 | 0.407 / 0.357 | 0.446 / 0.424 | 0.551 / 0.525 | 0.665 / 0.643 |
| AlphaEarth v1 (earlier run) | 5 % | 0.240 / 0.187 | 0.341 / 0.311 | 0.387 / 0.390 | 0.425 / 0.464 | 0.509 / 0.541 |

Parcels per bin: < 0.5 ha 4795, 0.5-1 ha 4203, 1-2 ha 5682, 2-5 ha 8647, > 5 ha 11283

Parcel sets, head against crop-only vote: terramind_v1_large_s2s1 100 %: both 34610, head only 0, vote only 0, same reference True; terramind_v1_large_s2s1 5 %: both 34610, head only 0, vote only 0, same reference True; thor_v1_large_s2s1 100 %: both 34610, head only 0, vote only 0, same reference True; thor_v1_large_s2s1 5 %: both 34610, head only 0, vote only 0, same reference True; prithvi_eo_v2_600_tl 100 %: both 34610, head only 0, vote only 0, same reference True; prithvi_eo_v2_600_tl 5 %: both 34610, head only 0, vote only 0, same reference True; unet_r18_scratch_s2s1 100 %: both 34610, head only 0, vote only 0, same reference True; unet_r18_scratch_s2s1 5 %: both 34610, head only 0, vote only 0, same reference True; tessera_v2_medium 100 %: both 34610, head only 0, vote only 0, same reference True; tessera_v2_medium 5 %: both 34610, head only 0, vote only 0, same reference True; alphaearth_v1 100 %: both 34610, head only 0, vote only 0, same reference True; alphaearth_v1 5 %: both 34610, head only 0, vote only 0, same reference True
