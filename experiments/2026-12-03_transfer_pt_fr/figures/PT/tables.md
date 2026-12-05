**Test Macro-F1**, mean +- standard deviation (fits)

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.346 | 0.284 | 0.226 |
| THOR S2+S1 | 0.315 | 0.272 | 0.226 |
| Prithvi 600M | 0.298 | 0.256 | 0.222 |
| TESSERA v2 | 0.457 | 0.386 | 0.369 |
| U-Net from scratch | 0.315 | 0.271 | 0.228 |

**Test mIoU**, mean +- standard deviation (fits)

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.251 | 0.209 | 0.166 |
| THOR S2+S1 | 0.225 | 0.191 | 0.159 |
| Prithvi 600M | 0.218 | 0.189 | 0.160 |
| TESSERA v2 | 0.331 | 0.281 | 0.266 |
| U-Net from scratch | 0.229 | 0.195 | 0.167 |

**Test Macro-F1 per parcel**, mean +- standard deviation (fits)

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.246 | 0.201 | 0.165 |
| THOR S2+S1 | 0.210 | 0.189 | 0.153 |
| Prithvi 600M | 0.216 | 0.188 | 0.158 |
| TESSERA v2 | 0.348 | 0.301 | 0.282 |
| U-Net from scratch | 0.219 | 0.192 | 0.170 |

**Paired difference in test Macro-F1**, mean +- standard deviation (fits won by the first)

| Pair | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind - U-Net | +0.031 +- nan (1/1) | +0.013 +- nan (1/1) | -0.002 +- nan (0/1) |
| THOR - U-Net | +0.000 +- nan (1/1) | +0.000 +- nan (1/1) | -0.002 +- nan (0/1) |
| Prithvi - U-Net | -0.017 +- nan (0/1) | -0.015 +- nan (0/1) | -0.006 +- nan (0/1) |
| TESSERA v2 - U-Net | +0.142 +- nan (1/1) | +0.114 +- nan (1/1) | +0.141 +- nan (1/1) |

**Epochs**, per fit: the checkpoint (lowest validation loss) / the highest validation Macro-F1

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 21 / 43 | 17 / 38 | 15 / 32 |
| THOR S2+S1 | 22 / 44 | 26 / 40 | 24 / 32 |
| Prithvi 600M | 14 / 19 | 15 / 36 | 13 / 23 |
| TESSERA v2 | 44 / 42 | 23 / 40 | 23 / 42 |
| U-Net from scratch | 43 / 17 | 41 / 37 | 34 / 36 |

**Validation Macro-F1** at the checkpoint / the best epoch / the last epoch, mean over fits

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind S2+S1 | 0.375 / 0.434 / 0.409 | 0.324 / 0.355 / 0.342 | 0.270 / 0.295 / 0.264 |
| THOR S2+S1 | 0.300 / 0.393 / 0.393 | 0.302 / 0.325 / 0.324 | 0.233 / 0.244 / 0.220 |
| Prithvi 600M | 0.334 / 0.413 / 0.369 | 0.288 / 0.350 / 0.319 | 0.255 / 0.282 / 0.256 |
| TESSERA v2 | 0.490 / 0.496 / 0.490 | 0.404 / 0.424 / 0.399 | 0.343 / 0.378 / 0.334 |
| U-Net from scratch | 0.314 / 0.321 / 0.305 | 0.301 / 0.318 / 0.255 | 0.243 / 0.245 / 0.242 |

**Run**

* Split country_PT__99fb4fc5: 1475 training, 201 validation, 679 test chips.
* K = 100 %: 1466 training chips, 207,177 parcels (draw 0).
* K = 20 %: 1436 training chips, 41,443 parcels (draw 0).
* K = 5 %: 1324 training chips, 10,367 parcels (draw 0).
* 15 fits, 11.5 GPU hours of fitting; machines cluster, hub; commits 4b288f0e.
