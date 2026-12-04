**Test Macro-F1**, mean +- standard deviation (fits)

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.636 | 0.506 | 0.382 |
| THOR S2+S1 | 0.597 | 0.490 | 0.367 |
| Prithvi 600M | 0.579 | 0.451 | 0.361 |
| TESSERA v2 | 0.657 | 0.568 | 0.517 |
| U-Net from scratch | 0.620 | 0.514 | 0.493 |

**Test mIoU**, mean +- standard deviation (fits)

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.551 | 0.426 | 0.316 |
| THOR S2+S1 | 0.505 | 0.401 | 0.294 |
| Prithvi 600M | 0.495 | 0.383 | 0.301 |
| TESSERA v2 | 0.562 | 0.480 | 0.429 |
| U-Net from scratch | 0.531 | 0.441 | 0.417 |

**Test Macro-F1 per parcel**, mean +- standard deviation (fits)

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.562 | 0.468 | 0.349 |
| THOR S2+S1 | 0.532 | 0.437 | 0.335 |
| Prithvi 600M | 0.532 | 0.423 | 0.331 |
| TESSERA v2 | 0.642 | 0.614 | 0.565 |
| U-Net from scratch | 0.575 | 0.491 | 0.470 |

**Paired difference in test Macro-F1**, mean +- standard deviation (fits won by the first)

| Pair | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind - U-Net | +0.016 +- nan (1/1) | -0.007 +- nan (0/1) | -0.111 +- nan (0/1) |
| THOR - U-Net | -0.023 +- nan (0/1) | -0.023 +- nan (0/1) | -0.126 +- nan (0/1) |
| Prithvi - U-Net | -0.041 +- nan (0/1) | -0.063 +- nan (0/1) | -0.132 +- nan (0/1) |
| TESSERA v2 - U-Net | +0.037 +- nan (1/1) | +0.054 +- nan (1/1) | +0.024 +- nan (1/1) |

**Epochs**, per fit: the checkpoint (lowest validation loss) / the highest validation Macro-F1

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 19 / 42 | 15 / 42 | 11 / 40 |
| THOR S2+S1 | 27 / 42 | 15 / 35 | 9 / 38 |
| Prithvi 600M | 15 / 38 | 7 / 40 | 5 / 44 |
| TESSERA v2 | 37 / 33 | 19 / 17 | 12 / 35 |
| U-Net from scratch | 44 / 30 | 30 / 44 | 41 / 41 |

**Validation Macro-F1** at the checkpoint / the best epoch / the last epoch, mean over fits

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.569 / 0.613 / 0.598 | 0.471 / 0.514 / 0.505 | 0.360 / 0.418 / 0.393 |
| THOR S2+S1 | 0.543 / 0.556 / 0.552 | 0.461 / 0.473 / 0.454 | 0.339 / 0.380 / 0.359 |
| Prithvi 600M | 0.546 / 0.584 / 0.579 | 0.419 / 0.494 / 0.475 | 0.338 / 0.397 / 0.397 |
| TESSERA v2 | 0.648 / 0.657 / 0.642 | 0.558 / 0.591 / 0.589 | 0.530 / 0.569 / 0.558 |
| U-Net from scratch | 0.565 / 0.579 / 0.565 | 0.481 / 0.499 / 0.499 | 0.445 / 0.445 / 0.432 |

**Run**

* Split country_DE__2c05b49c: 1074 training, 166 validation, 695 test chips.
* K = 100 %: 1073 training chips, 80,096 parcels (draw 0).
* K = 20 %: 1036 training chips, 16,027 parcels (draw 0).
* K = 5 %: 940 training chips, 4,015 parcels (draw 0).
* 15 fits, 3.7 GPU hours of fitting; machines cluster; commits 4b288f0e.
