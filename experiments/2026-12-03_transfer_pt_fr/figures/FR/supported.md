# Scores on the species with support, FR_2021_transfer_country

Supported: at least 30 trainable parcels at K = 100 %, at least 30 test parcels in at least 5 test blocks. 21 of 21 species and 9 of 9 groups. The plan's list for 'country FR' (`crop_classes_support.csv`, counted on the sample before the buffer) has 21; the same species.

| Species | Group | Trainable parcels (K = 100 %) | Test parcels | Test blocks | Supported |
|---|---|--:|--:|--:|:-:|
| wheat | Cereals | 9,777 | 7,429 | 45 | yes |
| durum wheat | Cereals | 501 | 588 | 25 | yes |
| barley | Cereals | 3,861 | 3,197 | 43 | yes |
| rye | Cereals | 130 | 115 | 28 | yes |
| oats | Cereals | 377 | 306 | 39 | yes |
| triticale | Cereals | 1,075 | 938 | 39 | yes |
| maize | Maize | 8,329 | 5,446 | 44 | yes |
| rapeseed | Oilseeds | 1,645 | 1,122 | 34 | yes |
| sunflower | Oilseeds | 1,477 | 1,112 | 28 | yes |
| soy | Oilseeds | 326 | 415 | 15 | yes |
| potatoes | Root crops | 466 | 310 | 35 | yes |
| sugar beet | Root crops | 536 | 508 | 13 | yes |
| dry pulses | Legumes | 835 | 856 | 38 | yes |
| forage legumes | Legumes | 2,267 | 1,827 | 44 | yes |
| grassland | Grassland | 38,451 | 34,463 | 49 | yes |
| fallow | Fallow | 6,487 | 5,123 | 49 | yes |
| vegetables | Vegetables and other arable crops | 876 | 476 | 41 | yes |
| buckwheat | Vegetables and other arable crops | 167 | 61 | 16 | yes |
| orchards | Permanent crops | 1,230 | 1,124 | 32 | yes |
| olive | Permanent crops | 89 | 258 | 5 | yes |
| vineyards | Permanent crops | 5,508 | 3,184 | 22 | yes |

**Macro-F1 on the supported species, per pixel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.631 | 0.533 | 0.326 |
| THOR S2+S1 | 0.599 | 0.460 | 0.298 |
| Prithvi 600M | 0.610 | 0.478 | 0.376 |
| TESSERA v2 | 0.672 | 0.635 | 0.569 |
| U-Net from scratch | 0.597 | 0.502 | 0.455 |

**Macro-F1 on the supported species, per parcel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.534 | 0.458 | 0.285 |
| THOR S2+S1 | 0.508 | 0.388 | 0.259 |
| Prithvi 600M | 0.537 | 0.422 | 0.336 |
| TESSERA v2 | 0.645 | 0.616 | 0.541 |
| U-Net from scratch | 0.535 | 0.459 | 0.424 |

**Macro-F1 on every species with a test parcel, per pixel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.631 | 0.533 | 0.326 |
| THOR S2+S1 | 0.599 | 0.460 | 0.298 |
| Prithvi 600M | 0.610 | 0.478 | 0.376 |
| TESSERA v2 | 0.672 | 0.635 | 0.569 |
| U-Net from scratch | 0.597 | 0.502 | 0.455 |

**Macro-F1 on every species with a test parcel, per parcel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.534 | 0.458 | 0.285 |
| THOR S2+S1 | 0.508 | 0.388 | 0.259 |
| Prithvi 600M | 0.537 | 0.422 | 0.336 |
| TESSERA v2 | 0.645 | 0.616 | 0.541 |
| U-Net from scratch | 0.535 | 0.459 | 0.424 |

**Macro-F1 on the supported groups, per pixel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.756 | 0.681 | 0.576 |
| THOR S2+S1 | 0.728 | 0.622 | 0.531 |
| Prithvi 600M | 0.733 | 0.648 | 0.574 |
| TESSERA v2 | 0.787 | 0.768 | 0.718 |
| U-Net from scratch | 0.734 | 0.670 | 0.631 |

**Macro-F1 on the supported groups, per parcel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.647 | 0.592 | 0.508 |
| THOR S2+S1 | 0.613 | 0.541 | 0.464 |
| Prithvi 600M | 0.641 | 0.571 | 0.510 |
| TESSERA v2 | 0.717 | 0.717 | 0.666 |
| U-Net from scratch | 0.650 | 0.610 | 0.571 |

**Per-species F1 per parcel, K = 100 %** (training parcels drawn; all shown)

| Species | Parcels | TerraMind S2+S1 | THOR S2+S1 | Prithvi 600M | TESSERA v2 | U-Net from scratch |
|---|--:|--:|--:|--:|--:|--:|
| wheat | 9,777 | 0.82 | 0.80 | 0.83 | 0.86 | 0.84 |
| durum wheat | 501 | 0.50 | 0.48 | 0.58 | 0.65 | 0.61 |
| barley | 3,861 | 0.77 | 0.71 | 0.79 | 0.85 | 0.79 |
| rye | 130 | 0.00 | 0.10 | 0.02 | 0.38 | 0.00 |
| oats | 377 | 0.31 | 0.25 | 0.34 | 0.36 | 0.22 |
| triticale | 1,075 | 0.60 | 0.55 | 0.57 | 0.58 | 0.57 |
| maize | 8,329 | 0.87 | 0.82 | 0.86 | 0.92 | 0.88 |
| rapeseed | 1,645 | 0.85 | 0.84 | 0.86 | 0.95 | 0.89 |
| sunflower | 1,477 | 0.80 | 0.73 | 0.81 | 0.86 | 0.76 |
| soy | 326 | 0.64 | 0.60 | 0.65 | 0.86 | 0.70 |
| potatoes | 466 | 0.59 | 0.59 | 0.62 | 0.70 | 0.57 |
| sugar beet | 536 | 0.83 | 0.81 | 0.85 | 0.93 | 0.89 |
| dry pulses | 835 | 0.54 | 0.54 | 0.55 | 0.72 | 0.57 |
| forage legumes | 2,267 | 0.48 | 0.40 | 0.44 | 0.62 | 0.51 |
| grassland | 38,451 | 0.91 | 0.89 | 0.90 | 0.91 | 0.91 |
| fallow | 6,487 | 0.10 | 0.08 | 0.09 | 0.11 | 0.08 |
| vegetables | 876 | 0.18 | 0.15 | 0.20 | 0.30 | 0.07 |
| buckwheat | 167 | 0.39 | 0.48 | 0.36 | 0.62 | 0.39 |
| orchards | 1,230 | 0.22 | 0.04 | 0.14 | 0.46 | 0.14 |
| olive | 89 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| vineyards | 5,508 | 0.84 | 0.79 | 0.83 | 0.89 | 0.85 |

**Per-species F1 per parcel, K = 20 %** (training parcels drawn; all shown)

| Species | Parcels | TerraMind S2+S1 | THOR S2+S1 | Prithvi 600M | TESSERA v2 | U-Net from scratch |
|---|--:|--:|--:|--:|--:|--:|
| wheat | 1,956 | 0.78 | 0.74 | 0.76 | 0.85 | 0.82 |
| durum wheat | 101 | 0.42 | 0.24 | 0.44 | 0.63 | 0.32 |
| barley | 773 | 0.71 | 0.60 | 0.67 | 0.84 | 0.75 |
| rye | 26 | 0.00 | 0.00 | 0.00 | 0.05 | 0.00 |
| oats | 76 | 0.16 | 0.10 | 0.03 | 0.29 | 0.00 |
| triticale | 215 | 0.45 | 0.35 | 0.41 | 0.54 | 0.58 |
| maize | 1,666 | 0.81 | 0.76 | 0.81 | 0.91 | 0.88 |
| rapeseed | 329 | 0.81 | 0.78 | 0.80 | 0.94 | 0.84 |
| sunflower | 296 | 0.74 | 0.66 | 0.71 | 0.80 | 0.78 |
| soy | 66 | 0.48 | 0.35 | 0.41 | 0.83 | 0.58 |
| potatoes | 94 | 0.53 | 0.44 | 0.48 | 0.66 | 0.55 |
| sugar beet | 108 | 0.79 | 0.69 | 0.80 | 0.93 | 0.85 |
| dry pulses | 167 | 0.43 | 0.35 | 0.44 | 0.66 | 0.52 |
| forage legumes | 454 | 0.35 | 0.27 | 0.34 | 0.58 | 0.40 |
| grassland | 7,691 | 0.89 | 0.87 | 0.89 | 0.92 | 0.90 |
| fallow | 1,298 | 0.11 | 0.04 | 0.05 | 0.20 | 0.02 |
| vegetables | 176 | 0.08 | 0.10 | 0.00 | 0.29 | 0.02 |
| buckwheat | 34 | 0.14 | 0.11 | 0.00 | 0.67 | 0.00 |
| orchards | 246 | 0.15 | 0.00 | 0.00 | 0.47 | 0.00 |
| olive | 18 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 |
| vineyards | 1,102 | 0.76 | 0.70 | 0.80 | 0.86 | 0.83 |

**Per-species F1 per parcel, K = 5 %** (training parcels drawn; blank where fewer than 10)

| Species | Parcels | TerraMind S2+S1 | THOR S2+S1 | Prithvi 600M | TESSERA v2 | U-Net from scratch |
|---|--:|--:|--:|--:|--:|--:|
| wheat | 489 | 0.70 | 0.67 | 0.73 | 0.84 | 0.80 |
| durum wheat | 26 | 0.02 | 0.00 | 0.30 | 0.53 | 0.46 |
| barley | 194 | 0.53 | 0.49 | 0.58 | 0.80 | 0.71 |
| rye | 7 |  |  |  |  |  |
| oats | 19 | 0.00 | 0.00 | 0.01 | 0.23 | 0.02 |
| triticale | 54 | 0.00 | 0.01 | 0.27 | 0.37 | 0.35 |
| maize | 417 | 0.76 | 0.68 | 0.74 | 0.92 | 0.84 |
| rapeseed | 83 | 0.70 | 0.66 | 0.71 | 0.92 | 0.81 |
| sunflower | 74 | 0.60 | 0.55 | 0.60 | 0.85 | 0.72 |
| soy | 17 | 0.00 | 0.00 | 0.29 | 0.85 | 0.53 |
| potatoes | 24 | 0.00 | 0.00 | 0.00 | 0.53 | 0.20 |
| sugar beet | 27 | 0.61 | 0.60 | 0.67 | 0.93 | 0.81 |
| dry pulses | 42 | 0.30 | 0.23 | 0.26 | 0.61 | 0.36 |
| forage legumes | 114 | 0.16 | 0.01 | 0.27 | 0.48 | 0.29 |
| grassland | 1,923 | 0.88 | 0.85 | 0.87 | 0.90 | 0.89 |
| fallow | 325 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 |
| vegetables | 44 | 0.00 | 0.00 | 0.00 | 0.20 | 0.00 |
| buckwheat | 9 |  |  |  |  |  |
| orchards | 62 | 0.00 | 0.00 | 0.00 | 0.09 | 0.00 |
| olive | 5 |  |  |  |  |  |
| vineyards | 276 | 0.74 | 0.69 | 0.75 | 0.85 | 0.80 |
