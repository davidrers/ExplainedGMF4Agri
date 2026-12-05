**Test Macro-F1**, mean +- standard deviation (fits)

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.631 | 0.533 | 0.326 |
| THOR S2+S1 | 0.599 | 0.460 | 0.298 |
| Prithvi 600M | 0.610 | 0.478 | 0.376 |
| TESSERA v2 | 0.672 | 0.635 | 0.569 |
| U-Net from scratch | 0.597 | 0.502 | 0.455 |

**Test mIoU**, mean +- standard deviation (fits)

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.525 | 0.428 | 0.261 |
| THOR S2+S1 | 0.487 | 0.356 | 0.237 |
| Prithvi 600M | 0.506 | 0.387 | 0.293 |
| TESSERA v2 | 0.565 | 0.529 | 0.469 |
| U-Net from scratch | 0.497 | 0.420 | 0.366 |

**Test Macro-F1 per parcel**, mean +- standard deviation (fits)

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.534 | 0.458 | 0.285 |
| THOR S2+S1 | 0.508 | 0.388 | 0.259 |
| Prithvi 600M | 0.537 | 0.422 | 0.336 |
| TESSERA v2 | 0.645 | 0.616 | 0.541 |
| U-Net from scratch | 0.535 | 0.459 | 0.424 |

**Paired difference in test Macro-F1**, mean +- standard deviation (fits won by the first)

| Pair | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind - U-Net | +0.034 +- nan (1/1) | +0.032 +- nan (1/1) | -0.129 +- nan (0/1) |
| THOR - U-Net | +0.002 +- nan (1/1) | -0.042 +- nan (0/1) | -0.157 +- nan (0/1) |
| Prithvi - U-Net | +0.013 +- nan (1/1) | -0.023 +- nan (0/1) | -0.079 +- nan (0/1) |
| TESSERA v2 - U-Net | +0.075 +- nan (1/1) | +0.133 +- nan (1/1) | +0.113 +- nan (1/1) |

**Epochs**, per fit: the checkpoint (lowest validation loss) / the highest validation Macro-F1

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 18 / 42 | 23 / 35 | 8 / 26 |
| THOR S2+S1 | 29 / 40 | 21 / 39 | 7 / 27 |
| Prithvi 600M | 21 / 39 | 13 / 36 | 11 / 36 |
| TESSERA v2 | 33 / 36 | 18 / 18 | 5 / 42 |
| U-Net from scratch | 42 / 44 | 29 / 43 | 39 / 43 |

**Validation Macro-F1** at the checkpoint / the best epoch / the last epoch, mean over fits

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.655 / 0.687 / 0.685 | 0.545 / 0.558 / 0.557 | 0.326 / 0.371 / 0.350 |
| THOR S2+S1 | 0.604 / 0.608 / 0.606 | 0.474 / 0.479 / 0.430 | 0.315 / 0.353 / 0.290 |
| Prithvi 600M | 0.643 / 0.666 / 0.660 | 0.474 / 0.541 / 0.512 | 0.366 / 0.373 / 0.353 |
| TESSERA v2 | 0.675 / 0.676 / 0.665 | 0.643 / 0.643 / 0.634 | 0.575 / 0.612 / 0.591 |
| U-Net from scratch | 0.608 / 0.627 / 0.627 | 0.496 / 0.528 / 0.502 | 0.430 / 0.451 / 0.444 |

**Run**

* Split country_FR__c7d13121: 1073 training, 154 validation, 745 test chips.
* K = 100 %: 1070 training chips, 84,410 parcels (draw 0).
* K = 20 %: 1040 training chips, 16,892 parcels (draw 0).
* K = 5 %: 931 training chips, 4,231 parcels (draw 0).
* 15 fits, 8.4 GPU hours of fitting; machines cluster, hub; commits 4b288f0e, ccb18f1b.
