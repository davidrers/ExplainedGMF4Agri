# Scores on the species with support, PT_2021_transfer_country

Supported: at least 30 trainable parcels at K = 100 %, at least 30 test parcels in at least 5 test blocks. 15 of 21 species and 9 of 9 groups. The plan's list for 'country PT' (`crop_classes_support.csv`, counted on the sample before the buffer) has 15; the same species.

| Species | Group | Trainable parcels (K = 100 %) | Test parcels | Test blocks | Supported |
|---|---|--:|--:|--:|:-:|
| wheat | Cereals | 916 | 305 | 22 | yes |
| durum wheat | Cereals | 0 | 0 | 0 |  |
| barley | Cereals | 372 | 188 | 20 | yes |
| rye | Cereals | 0 | 0 | 0 |  |
| oats | Cereals | 3,525 | 2,164 | 45 | yes |
| triticale | Cereals | 221 | 82 | 15 | yes |
| maize | Maize | 14,479 | 4,892 | 38 | yes |
| rapeseed | Oilseeds | 6 | 5 | 2 |  |
| sunflower | Oilseeds | 126 | 47 | 4 |  |
| soy | Oilseeds | 415 | 341 | 26 | yes |
| potatoes | Root crops | 1,894 | 748 | 29 | yes |
| sugar beet | Root crops | 0 | 0 | 0 |  |
| dry pulses | Legumes | 1,553 | 798 | 43 | yes |
| forage legumes | Legumes | 134 | 38 | 12 | yes |
| grassland | Grassland | 105,238 | 61,170 | 50 | yes |
| fallow | Fallow | 6,832 | 5,047 | 45 | yes |
| vegetables | Vegetables and other arable crops | 1,342 | 474 | 31 | yes |
| buckwheat | Vegetables and other arable crops | 0 | 0 | 0 |  |
| orchards | Permanent crops | 24,386 | 11,526 | 48 | yes |
| olive | Permanent crops | 31,955 | 25,845 | 42 | yes |
| vineyards | Permanent crops | 13,783 | 9,735 | 42 | yes |

**Macro-F1 on the supported species, per pixel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.375 | 0.322 | 0.256 |
| THOR S2+S1 | 0.332 | 0.296 | 0.256 |
| Prithvi 600M | 0.337 | 0.290 | 0.252 |
| TESSERA v2 | 0.464 | 0.389 | 0.379 |
| U-Net from scratch | 0.336 | 0.296 | 0.258 |

**Macro-F1 on the supported species, per parcel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.270 | 0.228 | 0.187 |
| THOR S2+S1 | 0.222 | 0.211 | 0.173 |
| Prithvi 600M | 0.245 | 0.213 | 0.179 |
| TESSERA v2 | 0.342 | 0.303 | 0.287 |
| U-Net from scratch | 0.238 | 0.212 | 0.192 |

**Macro-F1 on every species with a test parcel, per pixel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.346 | 0.284 | 0.226 |
| THOR S2+S1 | 0.315 | 0.272 | 0.226 |
| Prithvi 600M | 0.298 | 0.256 | 0.222 |
| TESSERA v2 | 0.457 | 0.386 | 0.369 |
| U-Net from scratch | 0.315 | 0.271 | 0.228 |

**Macro-F1 on every species with a test parcel, per parcel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.246 | 0.201 | 0.165 |
| THOR S2+S1 | 0.210 | 0.189 | 0.153 |
| Prithvi 600M | 0.216 | 0.188 | 0.158 |
| TESSERA v2 | 0.348 | 0.301 | 0.282 |
| U-Net from scratch | 0.219 | 0.192 | 0.170 |

**Macro-F1 on the supported groups, per pixel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.435 | 0.387 | 0.330 |
| THOR S2+S1 | 0.413 | 0.396 | 0.356 |
| Prithvi 600M | 0.402 | 0.359 | 0.339 |
| TESSERA v2 | 0.516 | 0.487 | 0.464 |
| U-Net from scratch | 0.422 | 0.386 | 0.378 |

**Macro-F1 on the supported groups, per parcel**

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.302 | 0.277 | 0.243 |
| THOR S2+S1 | 0.269 | 0.263 | 0.250 |
| Prithvi 600M | 0.293 | 0.271 | 0.251 |
| TESSERA v2 | 0.355 | 0.340 | 0.327 |
| U-Net from scratch | 0.279 | 0.268 | 0.270 |

**Per-species F1 per parcel, K = 100 %** (training parcels drawn; all shown)

| Species | Parcels | TerraMind S2+S1 | THOR S2+S1 | Prithvi 600M | TESSERA v2 | U-Net from scratch |
|---|--:|--:|--:|--:|--:|--:|
| wheat | 916 | 0.26 | 0.25 | 0.18 | 0.41 | 0.24 |
| barley | 372 | 0.27 | 0.04 | 0.15 | 0.49 | 0.26 |
| oats | 3,525 | 0.13 | 0.10 | 0.11 | 0.14 | 0.07 |
| triticale | 221 | 0.21 | 0.11 | 0.17 | 0.11 | 0.00 |
| maize | 14,479 | 0.60 | 0.56 | 0.59 | 0.64 | 0.60 |
| soy | 415 | 0.01 | 0.01 | 0.00 | 0.16 | 0.00 |
| potatoes | 1,894 | 0.01 | 0.03 | 0.00 | 0.08 | 0.05 |
| dry pulses | 1,553 | 0.04 | 0.02 | 0.07 | 0.05 | 0.00 |
| forage legumes | 134 | 0.00 | 0.00 | 0.00 | 0.19 | 0.00 |
| grassland | 105,238 | 0.77 | 0.75 | 0.76 | 0.81 | 0.77 |
| fallow | 6,832 | 0.12 | 0.01 | 0.07 | 0.05 | 0.00 |
| vegetables | 1,342 | 0.18 | 0.15 | 0.19 | 0.30 | 0.17 |
| orchards | 24,386 | 0.35 | 0.37 | 0.37 | 0.46 | 0.36 |
| olive | 31,955 | 0.58 | 0.47 | 0.54 | 0.65 | 0.52 |
| vineyards | 13,783 | 0.52 | 0.47 | 0.46 | 0.57 | 0.54 |

**Per-species F1 per parcel, K = 20 %** (training parcels drawn; all shown)

| Species | Parcels | TerraMind S2+S1 | THOR S2+S1 | Prithvi 600M | TESSERA v2 | U-Net from scratch |
|---|--:|--:|--:|--:|--:|--:|
| wheat | 184 | 0.24 | 0.19 | 0.19 | 0.21 | 0.15 |
| barley | 75 | 0.18 | 0.08 | 0.03 | 0.28 | 0.18 |
| oats | 705 | 0.11 | 0.10 | 0.14 | 0.15 | 0.01 |
| triticale | 45 | 0.00 | 0.09 | 0.00 | 0.24 | 0.05 |
| maize | 2,896 | 0.56 | 0.54 | 0.58 | 0.64 | 0.59 |
| soy | 83 | 0.00 | 0.03 | 0.00 | 0.13 | 0.00 |
| potatoes | 379 | 0.00 | 0.01 | 0.00 | 0.05 | 0.05 |
| dry pulses | 311 | 0.04 | 0.06 | 0.01 | 0.05 | 0.00 |
| forage legumes | 27 | 0.00 | 0.00 | 0.00 | 0.10 | 0.00 |
| grassland | 21,048 | 0.75 | 0.73 | 0.75 | 0.80 | 0.77 |
| fallow | 1,367 | 0.03 | 0.01 | 0.02 | 0.00 | 0.00 |
| vegetables | 269 | 0.21 | 0.09 | 0.20 | 0.26 | 0.18 |
| orchards | 4,878 | 0.32 | 0.32 | 0.36 | 0.38 | 0.35 |
| olive | 6,391 | 0.55 | 0.51 | 0.50 | 0.65 | 0.46 |
| vineyards | 2,757 | 0.44 | 0.41 | 0.44 | 0.61 | 0.39 |

**Per-species F1 per parcel, K = 5 %** (training parcels drawn; blank where fewer than 10)

| Species | Parcels | TerraMind S2+S1 | THOR S2+S1 | Prithvi 600M | TESSERA v2 | U-Net from scratch |
|---|--:|--:|--:|--:|--:|--:|
| wheat | 46 | 0.19 | 0.15 | 0.00 | 0.35 | 0.00 |
| barley | 19 | 0.00 | 0.00 | 0.20 | 0.23 | 0.00 |
| oats | 177 | 0.10 | 0.08 | 0.12 | 0.20 | 0.11 |
| triticale | 12 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| maize | 724 | 0.54 | 0.53 | 0.54 | 0.63 | 0.58 |
| soy | 21 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 |
| potatoes | 95 | 0.00 | 0.07 | 0.00 | 0.06 | 0.05 |
| dry pulses | 78 | 0.00 | 0.01 | 0.00 | 0.03 | 0.00 |
| forage legumes | 7 |  |  |  |  |  |
| grassland | 5,262 | 0.73 | 0.70 | 0.73 | 0.80 | 0.76 |
| fallow | 342 | 0.04 | 0.07 | 0.03 | 0.03 | 0.00 |
| vegetables | 68 | 0.04 | 0.06 | 0.10 | 0.24 | 0.12 |
| orchards | 1,220 | 0.23 | 0.30 | 0.30 | 0.40 | 0.32 |
| olive | 1,598 | 0.50 | 0.32 | 0.50 | 0.65 | 0.52 |
| vineyards | 690 | 0.45 | 0.31 | 0.16 | 0.59 | 0.43 |
