# Scores on the species with support, DE_2021_transfer_country

Supported: at least 30 trainable parcels at K = 100 %, at least 30 test parcels in at least 5 test blocks. 17 of 21 species and 9 of 9 groups. The plan's list for 'country DE' (`crop_classes_support.csv`, counted on the sample before the buffer) has 17; the same species.

| Species | Group | Trainable parcels (K = 100 %) | Test parcels | Test blocks | Supported |
|---|---|--:|--:|--:|:-:|
| wheat | Cereals | 8,046 | 4,583 | 47 | yes |
| durum wheat | Cereals | 144 | 129 | 19 | yes |
| barley | Cereals | 5,111 | 3,176 | 49 | yes |
| rye | Cereals | 3,296 | 2,148 | 46 | yes |
| oats | Cereals | 608 | 419 | 44 | yes |
| triticale | Cereals | 1,940 | 1,058 | 46 | yes |
| maize | Maize | 13,191 | 8,707 | 50 | yes |
| rapeseed | Oilseeds | 1,924 | 975 | 41 | yes |
| sunflower | Oilseeds | 89 | 45 | 21 | yes |
| soy | Oilseeds | 14 | 3 | 1 |  |
| potatoes | Root crops | 1,664 | 1,031 | 42 | yes |
| sugar beet | Root crops | 1,567 | 857 | 29 | yes |
| dry pulses | Legumes | 520 | 371 | 33 | yes |
| forage legumes | Legumes | 928 | 627 | 45 | yes |
| grassland | Grassland | 38,328 | 24,300 | 50 | yes |
| fallow | Fallow | 1,067 | 581 | 41 | yes |
| vegetables | Vegetables and other arable crops | 672 | 459 | 38 | yes |
| buckwheat | Vegetables and other arable crops | 23 | 15 | 8 |  |
| orchards | Permanent crops | 964 | 440 | 40 | yes |
| olive | Permanent crops | 0 | 0 | 0 |  |
| vineyards | Permanent crops | 0 | 0 | 0 |  |

**Macro-F1 on the supported species, per pixel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.711 | 0.566 | 0.427 |
| THOR S2+S1 | 0.667 | 0.548 | 0.410 |
| Prithvi 600M | 0.647 | 0.504 | 0.403 |
| TESSERA v2 | 0.715 | 0.681 | 0.626 |
| U-Net from scratch | 0.675 | 0.574 | 0.543 |

**Macro-F1 on the supported species, per parcel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.628 | 0.523 | 0.390 |
| THOR S2+S1 | 0.595 | 0.488 | 0.374 |
| Prithvi 600M | 0.594 | 0.473 | 0.370 |
| TESSERA v2 | 0.695 | 0.663 | 0.602 |
| U-Net from scratch | 0.630 | 0.549 | 0.520 |

**Macro-F1 on every species with a test parcel, per pixel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.636 | 0.506 | 0.382 |
| THOR S2+S1 | 0.597 | 0.490 | 0.367 |
| Prithvi 600M | 0.579 | 0.451 | 0.361 |
| TESSERA v2 | 0.657 | 0.627 | 0.572 |
| U-Net from scratch | 0.620 | 0.514 | 0.493 |

**Macro-F1 on every species with a test parcel, per parcel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.562 | 0.468 | 0.349 |
| THOR S2+S1 | 0.532 | 0.437 | 0.335 |
| Prithvi 600M | 0.532 | 0.423 | 0.331 |
| TESSERA v2 | 0.642 | 0.614 | 0.565 |
| U-Net from scratch | 0.575 | 0.491 | 0.470 |

**Macro-F1 on the supported groups, per pixel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.741 | 0.610 | 0.516 |
| THOR S2+S1 | 0.704 | 0.574 | 0.500 |
| Prithvi 600M | 0.684 | 0.586 | 0.503 |
| TESSERA v2 | 0.772 | 0.740 | 0.699 |
| U-Net from scratch | 0.710 | 0.621 | 0.595 |

**Macro-F1 on the supported groups, per parcel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.655 | 0.569 | 0.481 |
| THOR S2+S1 | 0.627 | 0.521 | 0.463 |
| Prithvi 600M | 0.624 | 0.550 | 0.469 |
| TESSERA v2 | 0.724 | 0.697 | 0.653 |
| U-Net from scratch | 0.659 | 0.608 | 0.570 |

**Per-species F1 per parcel, K = 100 %** (training parcels drawn; all shown)

| Species | Parcels | TerraMind S2+S1 | THOR S2+S1 | Prithvi 600M | TESSERA v2 | U-Net from scratch |
|---|--:|--:|--:|--:|--:|--:|
| wheat | 8,046 | 0.88 | 0.85 | 0.85 | 0.91 | 0.90 |
| durum wheat | 144 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| barley | 5,111 | 0.86 | 0.83 | 0.86 | 0.92 | 0.88 |
| rye | 3,296 | 0.86 | 0.83 | 0.85 | 0.89 | 0.87 |
| oats | 608 | 0.49 | 0.43 | 0.48 | 0.67 | 0.32 |
| triticale | 1,940 | 0.70 | 0.58 | 0.58 | 0.70 | 0.69 |
| maize | 13,191 | 0.94 | 0.92 | 0.94 | 0.97 | 0.96 |
| rapeseed | 1,924 | 0.90 | 0.88 | 0.92 | 0.97 | 0.94 |
| sunflower | 89 | 0.48 | 0.53 | 0.50 | 0.63 | 0.58 |
| potatoes | 1,664 | 0.84 | 0.81 | 0.84 | 0.91 | 0.87 |
| sugar beet | 1,567 | 0.91 | 0.89 | 0.92 | 0.96 | 0.95 |
| dry pulses | 520 | 0.71 | 0.67 | 0.67 | 0.80 | 0.76 |
| forage legumes | 928 | 0.37 | 0.28 | 0.16 | 0.42 | 0.32 |
| grassland | 38,328 | 0.95 | 0.93 | 0.94 | 0.97 | 0.95 |
| fallow | 1,067 | 0.08 | 0.05 | 0.04 | 0.27 | 0.02 |
| vegetables | 672 | 0.55 | 0.49 | 0.52 | 0.72 | 0.52 |
| orchards | 964 | 0.17 | 0.13 | 0.03 | 0.11 | 0.18 |

**Per-species F1 per parcel, K = 20 %** (training parcels drawn; all shown)

| Species | Parcels | TerraMind S2+S1 | THOR S2+S1 | Prithvi 600M | TESSERA v2 | U-Net from scratch |
|---|--:|--:|--:|--:|--:|--:|
| wheat | 1,610 | 0.83 | 0.79 | 0.82 | 0.91 | 0.88 |
| durum wheat | 29 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| barley | 1,023 | 0.81 | 0.75 | 0.78 | 0.91 | 0.86 |
| rye | 660 | 0.79 | 0.73 | 0.79 | 0.85 | 0.83 |
| oats | 122 | 0.31 | 0.23 | 0.00 | 0.58 | 0.37 |
| triticale | 388 | 0.54 | 0.48 | 0.47 | 0.63 | 0.50 |
| maize | 2,639 | 0.92 | 0.88 | 0.91 | 0.96 | 0.95 |
| rapeseed | 385 | 0.86 | 0.81 | 0.87 | 0.97 | 0.94 |
| sunflower | 18 | 0.14 | 0.30 | 0.00 | 0.58 | 0.07 |
| potatoes | 333 | 0.78 | 0.72 | 0.74 | 0.91 | 0.83 |
| sugar beet | 314 | 0.87 | 0.82 | 0.86 | 0.95 | 0.92 |
| dry pulses | 104 | 0.59 | 0.54 | 0.48 | 0.80 | 0.66 |
| forage legumes | 186 | 0.22 | 0.14 | 0.17 | 0.32 | 0.19 |
| grassland | 7,666 | 0.93 | 0.89 | 0.93 | 0.96 | 0.95 |
| fallow | 214 | 0.00 | 0.00 | 0.00 | 0.20 | 0.00 |
| vegetables | 135 | 0.32 | 0.19 | 0.23 | 0.57 | 0.39 |
| orchards | 193 | 0.00 | 0.01 | 0.00 | 0.16 | 0.00 |

**Per-species F1 per parcel, K = 5 %** (training parcels drawn; blank where fewer than 10)

| Species | Parcels | TerraMind S2+S1 | THOR S2+S1 | Prithvi 600M | TESSERA v2 | U-Net from scratch |
|---|--:|--:|--:|--:|--:|--:|
| wheat | 403 | 0.75 | 0.72 | 0.73 | 0.88 | 0.87 |
| durum wheat | 8 |  |  |  |  |  |
| barley | 256 | 0.71 | 0.62 | 0.69 | 0.87 | 0.82 |
| rye | 165 | 0.67 | 0.65 | 0.68 | 0.81 | 0.79 |
| oats | 31 | 0.00 | 0.00 | 0.00 | 0.51 | 0.44 |
| triticale | 97 | 0.16 | 0.28 | 0.02 | 0.47 | 0.53 |
| maize | 660 | 0.86 | 0.84 | 0.86 | 0.96 | 0.95 |
| rapeseed | 97 | 0.80 | 0.72 | 0.78 | 0.97 | 0.92 |
| sunflower | 5 |  |  |  |  |  |
| potatoes | 84 | 0.59 | 0.54 | 0.63 | 0.84 | 0.78 |
| sugar beet | 79 | 0.77 | 0.67 | 0.74 | 0.93 | 0.89 |
| dry pulses | 26 | 0.35 | 0.37 | 0.22 | 0.73 | 0.54 |
| forage legumes | 47 | 0.07 | 0.07 | 0.03 | 0.42 | 0.13 |
| grassland | 1,917 | 0.91 | 0.88 | 0.90 | 0.96 | 0.94 |
| fallow | 54 | 0.00 | 0.00 | 0.00 | 0.17 | 0.00 |
| vegetables | 34 | 0.00 | 0.00 | 0.00 | 0.27 | 0.24 |
| orchards | 49 | 0.00 | 0.00 | 0.00 | 0.14 | 0.00 |
