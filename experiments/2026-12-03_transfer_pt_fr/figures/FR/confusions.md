# Parcel confusions, FR_2021_transfer_country

Per supported species: its test parcels, and the share the vote gives to each of the three most frequent classes (rows of the parcel confusion matrix).

**tessera_v2_medium, K = 100 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 7,429 | wheat 0.92, barley 0.02, durum wheat 0.02 |
| durum wheat | 588 | durum wheat 0.63, wheat 0.21, barley 0.13 |
| barley | 3,197 | barley 0.91, wheat 0.04, grassland 0.02 |
| rye | 115 | rye 0.26, triticale 0.22, grassland 0.17 |
| oats | 306 | oats 0.31, wheat 0.23, grassland 0.22 |
| triticale | 938 | triticale 0.46, wheat 0.40, barley 0.06 |
| maize | 5,446 | maize 0.97, grassland 0.02, wheat 0.01 |
| rapeseed | 1,122 | rapeseed 0.98, dry pulses 0.01, barley 0.00 |
| sunflower | 1,112 | sunflower 0.92, grassland 0.02, maize 0.02 |
| soy | 415 | soy 0.84, maize 0.08, grassland 0.03 |
| potatoes | 310 | potatoes 0.61, grassland 0.18, sunflower 0.07 |
| sugar beet | 508 | sugar beet 0.98, vegetables 0.01, maize 0.00 |
| dry pulses | 856 | dry pulses 0.65, grassland 0.17, sunflower 0.03 |
| forage legumes | 1,827 | forage legumes 0.55, grassland 0.40, vineyards 0.01 |
| grassland | 34,463 | grassland 0.98, maize 0.01, forage legumes 0.01 |
| fallow | 5,123 | grassland 0.55, wheat 0.12, maize 0.07 |
| vegetables | 476 | grassland 0.47, vegetables 0.21, maize 0.10 |
| buckwheat | 61 | buckwheat 0.74, grassland 0.11, maize 0.03 |
| orchards | 1,124 | grassland 0.64, orchards 0.30, vineyards 0.02 |
| olive | 258 | grassland 0.90, vineyards 0.06, fallow 0.03 |
| vineyards | 3,184 | vineyards 0.91, grassland 0.05, fallow 0.01 |

Parcels predicted / present per class: grassland 39,230 / 34,463, wheat 8,411 / 7,429, maize 5,985 / 5,446, barley 3,652 / 3,197, vineyards 3,397 / 3,184, forage legumes 1,369 / 1,827, sunflower 1,254 / 1,112, rapeseed 1,206 / 1,122, dry pulses 692 / 856, durum wheat 558 / 588, sugar beet 553 / 508, triticale 536 / 938, fallow 475 / 5,123, soy 399 / 415, orchards 354 / 1,124, potatoes 232 / 310, oats 231 / 306, vegetables 199 / 476, buckwheat 83 / 61, rye 42 / 115, olive 0 / 258.

**terramind_v1_large_s2s1, K = 100 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 7,429 | wheat 0.88, durum wheat 0.03, grassland 0.03 |
| durum wheat | 588 | durum wheat 0.72, wheat 0.17, barley 0.06 |
| barley | 3,197 | barley 0.83, wheat 0.06, grassland 0.04 |
| rye | 115 | wheat 0.30, triticale 0.28, barley 0.17 |
| oats | 306 | grassland 0.27, wheat 0.26, oats 0.22 |
| triticale | 938 | triticale 0.58, wheat 0.21, grassland 0.09 |
| maize | 5,446 | maize 0.92, grassland 0.03, wheat 0.01 |
| rapeseed | 1,122 | rapeseed 0.92, grassland 0.02, barley 0.01 |
| sunflower | 1,112 | sunflower 0.86, maize 0.04, grassland 0.03 |
| soy | 415 | soy 0.65, maize 0.19, sunflower 0.09 |
| potatoes | 310 | potatoes 0.57, grassland 0.18, maize 0.06 |
| sugar beet | 508 | sugar beet 0.92, wheat 0.02, potatoes 0.02 |
| dry pulses | 856 | dry pulses 0.45, grassland 0.14, barley 0.07 |
| forage legumes | 1,827 | forage legumes 0.44, grassland 0.44, barley 0.02 |
| grassland | 34,463 | grassland 0.95, wheat 0.01, forage legumes 0.01 |
| fallow | 5,123 | grassland 0.43, wheat 0.14, vineyards 0.08 |
| vegetables | 476 | grassland 0.41, maize 0.14, vegetables 0.12 |
| buckwheat | 61 | grassland 0.34, buckwheat 0.31, vegetables 0.11 |
| orchards | 1,124 | grassland 0.63, orchards 0.13, vineyards 0.07 |
| olive | 258 | grassland 0.80, vineyards 0.10, fallow 0.05 |
| vineyards | 3,184 | vineyards 0.89, fallow 0.04, grassland 0.03 |

Parcels predicted / present per class: grassland 37,910 / 34,463, wheat 8,453 / 7,429, maize 6,084 / 5,446, barley 3,710 / 3,197, vineyards 3,523 / 3,184, forage legumes 1,549 / 1,827, rapeseed 1,284 / 1,122, sunflower 1,282 / 1,112, durum wheat 1,114 / 588, triticale 900 / 938, fallow 619 / 5,123, sugar beet 611 / 508, dry pulses 571 / 856, soy 425 / 415, potatoes 289 / 310, orchards 203 / 1,124, vegetables 159 / 476, oats 133 / 306, buckwheat 37 / 61, rye 2 / 115, olive 0 / 258.

**unet_r18_scratch_s2s1, K = 100 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 7,429 | wheat 0.89, barley 0.03, grassland 0.03 |
| durum wheat | 588 | durum wheat 0.57, wheat 0.18, barley 0.11 |
| barley | 3,197 | barley 0.82, grassland 0.06, wheat 0.05 |
| rye | 115 | triticale 0.44, grassland 0.19, wheat 0.18 |
| oats | 306 | wheat 0.33, grassland 0.24, oats 0.16 |
| triticale | 938 | triticale 0.54, wheat 0.23, barley 0.11 |
| maize | 5,446 | maize 0.94, grassland 0.03, sunflower 0.01 |
| rapeseed | 1,122 | rapeseed 0.93, dry pulses 0.03, grassland 0.02 |
| sunflower | 1,112 | sunflower 0.91, maize 0.03, grassland 0.02 |
| soy | 415 | soy 0.57, sunflower 0.20, maize 0.14 |
| potatoes | 310 | potatoes 0.54, grassland 0.21, sunflower 0.11 |
| sugar beet | 508 | sugar beet 0.91, potatoes 0.02, maize 0.02 |
| dry pulses | 856 | dry pulses 0.53, grassland 0.18, sunflower 0.05 |
| forage legumes | 1,827 | grassland 0.48, forage legumes 0.42, dry pulses 0.02 |
| grassland | 34,463 | grassland 0.97, maize 0.01, wheat 0.01 |
| fallow | 5,123 | grassland 0.48, wheat 0.13, vineyards 0.11 |
| vegetables | 476 | grassland 0.36, vineyards 0.14, maize 0.14 |
| buckwheat | 61 | buckwheat 0.46, sunflower 0.23, grassland 0.15 |
| orchards | 1,124 | grassland 0.77, orchards 0.08, forage legumes 0.04 |
| olive | 258 | grassland 0.82, vineyards 0.10, fallow 0.07 |
| vineyards | 3,184 | vineyards 0.94, grassland 0.02, fallow 0.02 |

Parcels predicted / present per class: grassland 39,065 / 34,463, wheat 8,250 / 7,429, maize 6,153 / 5,446, vineyards 3,861 / 3,184, barley 3,452 / 3,197, sunflower 1,545 / 1,112, rapeseed 1,216 / 1,122, forage legumes 1,199 / 1,827, triticale 847 / 938, dry pulses 736 / 856, fallow 559 / 5,123, sugar beet 533 / 508, durum wheat 522 / 588, potatoes 280 / 310, soy 256 / 415, oats 134 / 306, orchards 125 / 1,124, buckwheat 84 / 61, vegetables 38 / 476, rye 3 / 115, olive 0 / 258.

**tessera_v2_medium, K = 5 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 7,429 | wheat 0.86, durum wheat 0.04, barley 0.04 |
| durum wheat | 588 | durum wheat 0.66, wheat 0.19, barley 0.12 |
| barley | 3,197 | barley 0.86, grassland 0.04, wheat 0.04 |
| rye | 115 | triticale 0.28, grassland 0.26, barley 0.24 |
| oats | 306 | grassland 0.32, wheat 0.24, barley 0.22 |
| triticale | 938 | wheat 0.43, triticale 0.26, barley 0.16 |
| maize | 5,446 | maize 0.96, grassland 0.03, wheat 0.00 |
| rapeseed | 1,122 | rapeseed 0.98, grassland 0.01, dry pulses 0.00 |
| sunflower | 1,112 | sunflower 0.89, grassland 0.04, maize 0.02 |
| soy | 415 | soy 0.82, maize 0.09, grassland 0.05 |
| potatoes | 310 | potatoes 0.37, grassland 0.20, sunflower 0.18 |
| sugar beet | 508 | sugar beet 0.93, vegetables 0.03, dry pulses 0.01 |
| dry pulses | 856 | dry pulses 0.54, grassland 0.15, sunflower 0.08 |
| forage legumes | 1,827 | grassland 0.60, forage legumes 0.36, dry pulses 0.01 |
| grassland | 34,463 | grassland 0.98, maize 0.00, wheat 0.00 |
| fallow | 5,123 | grassland 0.63, wheat 0.10, vineyards 0.08 |
| vegetables | 476 | grassland 0.46, vegetables 0.14, vineyards 0.11 |
| buckwheat | 61 | buckwheat 0.64, grassland 0.21, soy 0.10 |
| orchards | 1,124 | grassland 0.88, orchards 0.05, vineyards 0.05 |
| olive | 258 | grassland 0.88, vineyards 0.09, fallow 0.02 |
| vineyards | 3,184 | vineyards 0.90, grassland 0.09, maize 0.00 |

Parcels predicted / present per class: grassland 41,007 / 34,463, wheat 7,830 / 7,429, maize 5,875 / 5,446, barley 3,710 / 3,197, vineyards 3,535 / 3,184, rapeseed 1,248 / 1,122, sunflower 1,231 / 1,112, forage legumes 889 / 1,827, durum wheat 878 / 588, dry pulses 655 / 856, sugar beet 502 / 508, triticale 418 / 938, soy 378 / 415, vegetables 201 / 476, buckwheat 129 / 61, oats 122 / 306, potatoes 121 / 310, fallow 69 / 5,123, orchards 52 / 1,124, rye 7 / 115, olive 1 / 258.

**terramind_v1_large_s2s1, K = 5 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 7,429 | wheat 0.81, barley 0.09, grassland 0.06 |
| durum wheat | 588 | barley 0.41, wheat 0.37, forage legumes 0.08 |
| barley | 3,197 | barley 0.68, wheat 0.13, grassland 0.11 |
| rye | 115 | grassland 0.49, wheat 0.30, barley 0.14 |
| oats | 306 | grassland 0.35, wheat 0.35, barley 0.20 |
| triticale | 938 | wheat 0.58, grassland 0.28, barley 0.11 |
| maize | 5,446 | maize 0.84, grassland 0.08, sunflower 0.02 |
| rapeseed | 1,122 | rapeseed 0.71, wheat 0.09, barley 0.07 |
| sunflower | 1,112 | sunflower 0.76, maize 0.09, grassland 0.05 |
| soy | 415 | sunflower 0.38, maize 0.37, sugar beet 0.12 |
| potatoes | 310 | sugar beet 0.29, grassland 0.23, maize 0.21 |
| sugar beet | 508 | sugar beet 0.75, maize 0.10, wheat 0.05 |
| dry pulses | 856 | dry pulses 0.26, barley 0.21, grassland 0.19 |
| forage legumes | 1,827 | grassland 0.67, forage legumes 0.12, barley 0.06 |
| grassland | 34,463 | grassland 0.92, wheat 0.03, maize 0.02 |
| fallow | 5,123 | grassland 0.38, wheat 0.17, barley 0.12 |
| vegetables | 476 | grassland 0.40, maize 0.17, wheat 0.08 |
| buckwheat | 61 | grassland 0.34, sunflower 0.31, maize 0.23 |
| orchards | 1,124 | grassland 0.61, vineyards 0.11, maize 0.09 |
| olive | 258 | grassland 0.50, vineyards 0.33, barley 0.05 |
| vineyards | 3,184 | vineyards 0.83, barley 0.03, wheat 0.03 |

Parcels predicted / present per class: grassland 38,268 / 34,463, wheat 9,785 / 7,429, maize 6,543 / 5,446, barley 5,006 / 3,197, vineyards 4,012 / 3,184, sunflower 1,717 / 1,112, rapeseed 1,150 / 1,122, forage legumes 923 / 1,827, sugar beet 744 / 508, dry pulses 639 / 856, fallow 41 / 5,123, triticale 19 / 938, durum wheat 11 / 588, vegetables 0 / 476, buckwheat 0 / 61, orchards 0 / 1,124, olive 0 / 258, soy 0 / 415, potatoes 0 / 310, oats 0 / 306, rye 0 / 115.

**unet_r18_scratch_s2s1, K = 5 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 7,429 | wheat 0.91, grassland 0.03, barley 0.03 |
| durum wheat | 588 | durum wheat 0.44, wheat 0.35, barley 0.16 |
| barley | 3,197 | barley 0.71, wheat 0.14, grassland 0.07 |
| rye | 115 | wheat 0.39, grassland 0.29, barley 0.17 |
| oats | 306 | wheat 0.50, grassland 0.31, barley 0.06 |
| triticale | 938 | wheat 0.49, triticale 0.24, grassland 0.17 |
| maize | 5,446 | maize 0.92, grassland 0.04, wheat 0.01 |
| rapeseed | 1,122 | rapeseed 0.90, grassland 0.04, barley 0.03 |
| sunflower | 1,112 | sunflower 0.86, maize 0.06, vineyards 0.03 |
| soy | 415 | soy 0.39, maize 0.31, sunflower 0.22 |
| potatoes | 310 | sunflower 0.39, grassland 0.21, potatoes 0.13 |
| sugar beet | 508 | sugar beet 0.76, maize 0.16, potatoes 0.03 |
| dry pulses | 856 | dry pulses 0.27, grassland 0.18, rapeseed 0.14 |
| forage legumes | 1,827 | grassland 0.67, forage legumes 0.23, vineyards 0.04 |
| grassland | 34,463 | grassland 0.95, wheat 0.01, maize 0.01 |
| fallow | 5,123 | grassland 0.48, wheat 0.15, vineyards 0.12 |
| vegetables | 476 | grassland 0.45, vineyards 0.18, maize 0.17 |
| buckwheat | 61 | buckwheat 0.31, grassland 0.26, maize 0.20 |
| orchards | 1,124 | grassland 0.85, vineyards 0.04, maize 0.04 |
| olive | 258 | grassland 0.82, vineyards 0.09, wheat 0.04 |
| vineyards | 3,184 | vineyards 0.91, grassland 0.05, wheat 0.01 |

Parcels predicted / present per class: grassland 39,420 / 34,463, wheat 9,566 / 7,429, maize 6,516 / 5,446, vineyards 4,074 / 3,184, barley 3,219 / 3,197, sunflower 1,528 / 1,112, rapeseed 1,387 / 1,122, forage legumes 1,017 / 1,827, durum wheat 533 / 588, sugar beet 445 / 508, dry pulses 441 / 856, triticale 357 / 938, soy 197 / 415, potatoes 75 / 310, buckwheat 56 / 61, oats 14 / 306, fallow 10 / 5,123, rye 3 / 115, vegetables 0 / 476, olive 0 / 258, orchards 0 / 1,124.
