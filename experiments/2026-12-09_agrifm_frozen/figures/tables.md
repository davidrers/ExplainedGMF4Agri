**Test Macro-F1**, one fit per cell

| Arm | K = 100 % |
|---|---|
| AgriFM, S2 | 0.581 |
| TerraMind v1 L, S2+S1 | 0.661 |
| THOR v1 L, S2+S1 | 0.594 |
| Prithvi-EO-2.0 600M TL | 0.580 |
| TESSERA v2 + MLP | 0.618 |
| AlphaEarth + MLP | 0.523 |
| U-Net from scratch | 0.616 |

**Test mIoU**, one fit per cell

| Arm | K = 100 % |
|---|---|
| AgriFM, S2 | 0.471 |
| TerraMind v1 L, S2+S1 | 0.570 |
| THOR v1 L, S2+S1 | 0.490 |
| Prithvi-EO-2.0 600M TL | 0.479 |
| TESSERA v2 + MLP | 0.515 |
| AlphaEarth + MLP | 0.410 |
| U-Net from scratch | 0.512 |

**Test Macro-F1 per parcel**, one fit per cell

| Arm | K = 100 % |
|---|---|
| AgriFM, S2 | 0.515 |
| TerraMind v1 L, S2+S1 | 0.583 |
| THOR v1 L, S2+S1 | 0.516 |
| Prithvi-EO-2.0 600M TL | 0.535 |
| TESSERA v2 + MLP | 0.602 |
| AlphaEarth + MLP | 0.484 |
| U-Net from scratch | 0.553 |

**Difference in test Macro-F1**, first arm minus second, same draw and seed

| Pair | K = 100 % |
|---|---|
| AgriFM - TerraMind | -0.080 |
| AgriFM - THOR | -0.013 |
| AgriFM - Prithvi | +0.001 |
| AgriFM - U-Net | -0.034 |

**Epochs**, per fit: the checkpoint (lowest validation loss) / the highest validation Macro-F1

| Arm | K = 100 % |
|---|---|
| AgriFM, S2 | 24 / 42 |
| TerraMind v1 L, S2+S1 | 13 / 28 |
| THOR v1 L, S2+S1 | 7 / 44 |
| Prithvi-EO-2.0 600M TL | 7 / 33 |
| TESSERA v2 + MLP | 34 / 41 |
| AlphaEarth + MLP | 20 / 40 |
| U-Net from scratch | 32 / 32 |

**Validation Macro-F1** at the checkpoint / the best epoch / the last epoch, mean over fits

| Arm | K = 100 % |
|---|---|
| AgriFM, S2 | 0.594 / 0.612 / 0.593 |
| TerraMind v1 L, S2+S1 | 0.659 / 0.676 / 0.667 |
| THOR v1 L, S2+S1 | 0.580 / 0.643 / 0.643 |
| Prithvi-EO-2.0 600M TL | 0.586 / 0.639 / 0.623 |
| TESSERA v2 + MLP | 0.610 / 0.622 / 0.610 |
| AlphaEarth + MLP | 0.516 / 0.530 / 0.500 |
| U-Net from scratch | 0.625 / 0.625 / 0.600 |

**Run**

* Split blocks4_buf1600_seed0__6b0eb4cb: 4898 training, 769 validation, 1475 test chips.
* K = 100 %: 4898 training chips, 86,909 parcels (draw 0).
* This experiment: 1 fit(s), 1.11 GPU hours; commit 0653afb7.
* Reference cells (results/kshot): 6 fit(s), 7.31 GPU hours; commit 94f87ca5, b2b159cf.
* In all 7 fits, 8.4 GPU hours of fitting; machines cluster; commits 0653afb7, 94f87ca5, b2b159cf.
