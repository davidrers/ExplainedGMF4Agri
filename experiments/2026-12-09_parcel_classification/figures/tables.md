# Tables, parcel classification

## Test Macro-F1 per parcel: classification head (mean of seeds 0 to 2, range) against the crop-only majority vote (seed 0) and the two-head workflow's crop head (seed 0)

| Arm | K | Head, mean (range) | Head, seed 0 | Crop-only vote | Head seed 0 minus vote | Two-head vote |
|---|---|---|---|---|---|---|
| TerraMind v1 L | 100 % | 0.545 (0.540 to 0.552) | 0.552 | 0.583 | -0.031 | 0.531 |
| TerraMind v1 L | 20 % | 0.467 (0.453 to 0.489) | 0.453 | 0.515 | -0.063 | 0.442 |
| TerraMind v1 L | 5 % | 0.328 (0.304 to 0.371) | 0.371 | 0.381 | -0.010 | 0.251 |
| THOR v1 L | 100 % | 0.520 (0.514 to 0.530) | 0.514 | 0.516 | -0.003 | 0.507 |
| THOR v1 L | 20 % | 0.445 (0.430 to 0.453) | 0.430 | 0.491 | -0.061 | 0.463 |
| THOR v1 L | 5 % | 0.312 (0.277 to 0.335) | 0.322 | 0.349 | -0.027 | 0.282 |
| Prithvi-EO-2.0 600M | 100 % | 0.521 (0.516 to 0.527) | 0.527 | 0.535 | -0.009 | 0.513 |
| Prithvi-EO-2.0 600M | 20 % | 0.413 (0.375 to 0.435) | 0.429 | 0.472 | -0.044 | 0.425 |
| Prithvi-EO-2.0 600M | 5 % | 0.300 (0.294 to 0.311) | 0.311 | 0.409 | -0.098 | 0.277 |
| TESSERA v2 M | 100 % | 0.661 (0.651 to 0.666) | 0.651 | 0.602 | +0.049 | 0.621 |
| TESSERA v2 M | 20 % | 0.625 (0.616 to 0.629) | 0.629 | 0.574 | +0.054 | 0.594 |
| TESSERA v2 M | 5 % | 0.573 (0.567 to 0.582) | 0.582 | 0.502 | +0.079 | 0.566 |
| AlphaEarth v1 | 100 % | 0.549 (0.542 to 0.556) | 0.549 | 0.484 | +0.065 | 0.520 |
| AlphaEarth v1 | 20 % | 0.513 (0.503 to 0.523) | 0.523 | 0.455 | +0.068 | 0.488 |
| AlphaEarth v1 | 5 % | 0.457 (0.439 to 0.474) | 0.439 | 0.425 | +0.015 | 0.457 |
| Raw S2 + S1 (baseline) | 100 % | 0.646 (0.642 to 0.649) | 0.649 | 0.553 | +0.096 | 0.629 |
| Raw S2 + S1 (baseline) | 20 % | 0.607 (0.590 to 0.620) | 0.590 | 0.520 | +0.071 | 0.596 |
| Raw S2 + S1 (baseline) | 5 % | 0.537 (0.524 to 0.553) | 0.553 | 0.446 | +0.107 | 0.550 |

## Accuracy and kappa per parcel (head: mean of seeds; crop-only: seed 0)

| Arm | K | Head accuracy | Vote accuracy | Head kappa | Vote kappa |
|---|---|---|---|---|---|
| TerraMind v1 L | 100 % | 0.760 | 0.787 | 0.654 | 0.698 |
| TerraMind v1 L | 20 % | 0.722 | 0.742 | 0.595 | 0.639 |
| TerraMind v1 L | 5 % | 0.672 | 0.689 | 0.524 | 0.563 |
| THOR v1 L | 100 % | 0.741 | 0.753 | 0.624 | 0.650 |
| THOR v1 L | 20 % | 0.710 | 0.727 | 0.572 | 0.613 |
| THOR v1 L | 5 % | 0.663 | 0.673 | 0.499 | 0.540 |
| Prithvi-EO-2.0 600M | 100 % | 0.745 | 0.763 | 0.630 | 0.661 |
| Prithvi-EO-2.0 600M | 20 % | 0.705 | 0.723 | 0.566 | 0.609 |
| Prithvi-EO-2.0 600M | 5 % | 0.662 | 0.677 | 0.505 | 0.557 |
| TESSERA v2 M | 100 % | 0.813 | 0.798 | 0.736 | 0.709 |
| TESSERA v2 M | 20 % | 0.796 | 0.784 | 0.711 | 0.687 |
| TESSERA v2 M | 5 % | 0.774 | 0.755 | 0.681 | 0.638 |
| AlphaEarth v1 | 100 % | 0.767 | 0.748 | 0.665 | 0.637 |
| AlphaEarth v1 | 20 % | 0.748 | 0.735 | 0.642 | 0.617 |
| AlphaEarth v1 | 5 % | 0.723 | 0.720 | 0.605 | 0.596 |
| Raw S2 + S1 (baseline) | 100 % | 0.808 | 0.772 | 0.725 | 0.676 |
| Raw S2 + S1 (baseline) | 20 % | 0.788 | 0.758 | 0.699 | 0.656 |
| Raw S2 + S1 (baseline) | 5 % | 0.752 | 0.723 | 0.645 | 0.600 |

## Fits: training and test parcels, checkpoint epochs (seeds 0/1/2), mean fit time, head size

| Arm | K | Training parcels | Test parcels (crop-only) | Checkpoint epochs | Fit (s) | Parameters |
|---|---|---|---|---|---|---|
| TerraMind v1 L | 100 % | 86909 | 34610 (34610) | 3/2/2 | 393 | 39.47 M |
| TerraMind v1 L | 20 % | 17390 | 34610 (34610) | 2/2/4 | 79 | 39.47 M |
| TerraMind v1 L | 5 % | 4354 | 34610 (34610) | 3/2/2 | 21 | 39.47 M |
| THOR v1 L | 100 % | 86909 | 34610 (34610) | 3/4/4 | 395 | 39.47 M |
| THOR v1 L | 20 % | 17390 | 34610 (34610) | 3/4/4 | 79 | 39.47 M |
| THOR v1 L | 5 % | 4354 | 34610 (34610) | 3/4/3 | 21 | 39.47 M |
| Prithvi-EO-2.0 600M | 100 % | 86909 | 34610 (34610) | 3/2/3 | 465 | 48.90 M |
| Prithvi-EO-2.0 600M | 20 % | 17390 | 34610 (34610) | 2/1/3 | 92 | 48.90 M |
| Prithvi-EO-2.0 600M | 5 % | 4354 | 34610 (34610) | 2/2/2 | 24 | 48.90 M |
| TESSERA v2 M | 100 % | 86909 | 34610 (34610) | 10/9/24 | 88 | 0.20 M |
| TESSERA v2 M | 20 % | 17390 | 34610 (34610) | 5/6/8 | 18 | 0.20 M |
| TESSERA v2 M | 5 % | 4354 | 34610 (34610) | 5/2/4 | 5 | 0.20 M |
| AlphaEarth v1 | 100 % | 86909 | 34610 (34610) | 17/25/22 | 91 | 0.17 M |
| AlphaEarth v1 | 20 % | 17390 | 34610 (34610) | 9/9/10 | 18 | 0.17 M |
| AlphaEarth v1 | 5 % | 4354 | 34610 (34610) | 3/6/9 | 4 | 0.17 M |
| Raw S2 + S1 (baseline) | 100 % | 86909 | 34610 (34610) | 25/35/44 | 88 | 0.22 M |
| Raw S2 + S1 (baseline) | 20 % | 17390 | 34610 (34610) | 7/9/10 | 17 | 0.22 M |
| Raw S2 + S1 (baseline) | 5 % | 4354 | 34610 (34610) | 10/6/9 | 4 | 0.22 M |

## Macro-F1 per parcel by parcel size, seed 0: head / vote

| Arm | K | < 0.5 ha | 0.5-1 ha | 1-2 ha | 2-5 ha | > 5 ha |
|---|---|---|---|---|---|---|
| TerraMind v1 L | 100 % | 0.177 / 0.231 | 0.314 / 0.440 | 0.441 / 0.510 | 0.597 / 0.651 | 0.736 / 0.774 |
| TerraMind v1 L | 5 % | 0.124 / 0.123 | 0.210 / 0.212 | 0.272 / 0.291 | 0.379 / 0.389 | 0.487 / 0.518 |
| THOR v1 L | 100 % | 0.174 / 0.171 | 0.277 / 0.321 | 0.369 / 0.425 | 0.521 / 0.567 | 0.696 / 0.703 |
| THOR v1 L | 5 % | 0.117 / 0.120 | 0.167 / 0.190 | 0.221 / 0.269 | 0.316 / 0.347 | 0.431 / 0.471 |
| Prithvi-EO-2.0 600M | 100 % | 0.178 / 0.198 | 0.294 / 0.387 | 0.412 / 0.456 | 0.553 / 0.573 | 0.689 / 0.677 |
| Prithvi-EO-2.0 600M | 5 % | 0.111 / 0.133 | 0.209 / 0.254 | 0.248 / 0.338 | 0.299 / 0.419 | 0.391 / 0.543 |
| TESSERA v2 M | 100 % | 0.451 / 0.369 | 0.523 / 0.528 | 0.569 / 0.578 | 0.660 / 0.659 | 0.750 / 0.748 |
| TESSERA v2 M | 5 % | 0.364 / 0.302 | 0.485 / 0.415 | 0.511 / 0.474 | 0.558 / 0.516 | 0.675 / 0.589 |
| AlphaEarth v1 | 100 % | 0.299 / 0.219 | 0.407 / 0.357 | 0.446 / 0.424 | 0.551 / 0.525 | 0.665 / 0.643 |
| AlphaEarth v1 | 5 % | 0.240 / 0.187 | 0.341 / 0.311 | 0.387 / 0.390 | 0.425 / 0.464 | 0.509 / 0.541 |
| Raw S2 + S1 (baseline) | 100 % | 0.430 / 0.229 | 0.534 / 0.418 | 0.574 / 0.506 | 0.663 / 0.627 | 0.753 / 0.727 |
| Raw S2 + S1 (baseline) | 5 % | 0.329 / 0.178 | 0.445 / 0.335 | 0.492 / 0.401 | 0.533 / 0.473 | 0.608 / 0.554 |

Parcels per bin: < 0.5 ha 4795, 0.5-1 ha 4203, 1-2 ha 5682, 2-5 ha 8647, > 5 ha 11283

Parcel sets, head against crop-only vote: terramind_v1_large_s2s1 100 %: both 34610, head only 0, vote only 0, same reference True; terramind_v1_large_s2s1 5 %: both 34610, head only 0, vote only 0, same reference True; thor_v1_large_s2s1 100 %: both 34610, head only 0, vote only 0, same reference True; thor_v1_large_s2s1 5 %: both 34610, head only 0, vote only 0, same reference True; prithvi_eo_v2_600_tl 100 %: both 34610, head only 0, vote only 0, same reference True; prithvi_eo_v2_600_tl 5 %: both 34610, head only 0, vote only 0, same reference True; tessera_v2_medium 100 %: both 34610, head only 0, vote only 0, same reference True; tessera_v2_medium 5 %: both 34610, head only 0, vote only 0, same reference True; alphaearth_v1 100 %: both 34610, head only 0, vote only 0, same reference True; alphaearth_v1 5 %: both 34610, head only 0, vote only 0, same reference True; mlp_raw_s2s1 100 %: both 34610, head only 0, vote only 0, same reference True; mlp_raw_s2s1 5 %: both 34610, head only 0, vote only 0, same reference True
