# Parcel confusions, PT_2021_transfer_country

Per supported species: its test parcels, and the share the vote gives to each of the three most frequent classes (rows of the parcel confusion matrix).

**tessera_v2_medium, K = 100 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 305 | grassland 0.44, wheat 0.34, oats 0.10 |
| barley | 188 | grassland 0.41, barley 0.35, wheat 0.17 |
| oats | 2,164 | grassland 0.75, oats 0.08, olive 0.05 |
| triticale | 82 | grassland 0.62, wheat 0.22, triticale 0.07 |
| maize | 4,892 | maize 0.62, grassland 0.22, orchards 0.08 |
| soy | 341 | grassland 0.41, olive 0.20, orchards 0.12 |
| potatoes | 748 | grassland 0.36, maize 0.25, orchards 0.17 |
| dry pulses | 798 | grassland 0.65, orchards 0.10, maize 0.09 |
| forage legumes | 38 | grassland 0.55, maize 0.21, forage legumes 0.11 |
| grassland | 61,170 | grassland 0.89, olive 0.05, orchards 0.04 |
| fallow | 5,047 | grassland 0.64, orchards 0.15, olive 0.12 |
| vegetables | 474 | grassland 0.30, vegetables 0.23, orchards 0.15 |
| orchards | 11,526 | orchards 0.54, grassland 0.29, olive 0.12 |
| olive | 25,845 | olive 0.59, grassland 0.27, orchards 0.12 |
| vineyards | 9,735 | vineyards 0.47, orchards 0.23, grassland 0.20 |

Parcels predicted / present per class: grassland 74,302 / 61,170, olive 21,231 / 25,845, orchards 15,775 / 11,526, vineyards 6,091 / 9,735, maize 4,618 / 4,892, fallow 306 / 5,047, oats 286 / 2,164, vegetables 229 / 474, wheat 207 / 305, dry pulses 86 / 798, barley 81 / 188, soy 75 / 341, potatoes 70 / 748, triticale 28 / 82, sunflower 15 / 47, forage legumes 4 / 38, rapeseed 1 / 5.

**terramind_v1_large_s2s1, K = 100 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 305 | grassland 0.31, wheat 0.22, oats 0.13 |
| barley | 188 | wheat 0.28, grassland 0.27, barley 0.23 |
| oats | 2,164 | grassland 0.61, olive 0.14, oats 0.09 |
| triticale | 82 | grassland 0.40, triticale 0.26, oats 0.15 |
| maize | 4,892 | maize 0.58, grassland 0.26, olive 0.07 |
| soy | 341 | grassland 0.55, olive 0.33, fallow 0.05 |
| potatoes | 748 | grassland 0.38, maize 0.19, olive 0.16 |
| dry pulses | 798 | grassland 0.54, olive 0.13, maize 0.09 |
| forage legumes | 38 | grassland 0.58, maize 0.21, olive 0.11 |
| grassland | 61,170 | grassland 0.81, olive 0.12, orchards 0.03 |
| fallow | 5,047 | grassland 0.48, olive 0.25, orchards 0.11 |
| vegetables | 474 | grassland 0.34, olive 0.21, vegetables 0.14 |
| orchards | 11,526 | orchards 0.31, grassland 0.30, olive 0.25 |
| olive | 25,845 | olive 0.63, grassland 0.26, orchards 0.06 |
| vineyards | 9,735 | vineyards 0.48, grassland 0.17, olive 0.16 |

Parcels predicted / present per class: grassland 67,823 / 61,170, olive 30,282 / 25,845, orchards 9,143 / 11,526, vineyards 8,044 / 9,735, maize 4,611 / 4,892, fallow 2,103 / 5,047, oats 580 / 2,164, vegetables 218 / 474, wheat 212 / 305, barley 144 / 188, triticale 120 / 82, dry pulses 99 / 798, sunflower 12 / 47, potatoes 8 / 748, soy 6 / 341, forage legumes 0 / 38, rapeseed 0 / 5.

**unet_r18_scratch_s2s1, K = 100 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 305 | grassland 0.54, wheat 0.21, oats 0.13 |
| barley | 188 | grassland 0.39, wheat 0.35, barley 0.18 |
| oats | 2,164 | grassland 0.78, olive 0.09, orchards 0.04 |
| triticale | 82 | grassland 0.54, oats 0.23, wheat 0.13 |
| maize | 4,892 | maize 0.48, grassland 0.35, vineyards 0.07 |
| soy | 341 | grassland 0.69, olive 0.17, orchards 0.06 |
| potatoes | 748 | grassland 0.41, vineyards 0.23, orchards 0.14 |
| dry pulses | 798 | grassland 0.69, vineyards 0.09, orchards 0.08 |
| forage legumes | 38 | grassland 0.71, orchards 0.11, vineyards 0.11 |
| grassland | 61,170 | grassland 0.89, olive 0.06, orchards 0.04 |
| fallow | 5,047 | grassland 0.64, orchards 0.16, olive 0.12 |
| vegetables | 474 | grassland 0.45, orchards 0.14, olive 0.11 |
| orchards | 11,526 | grassland 0.41, orchards 0.38, vineyards 0.11 |
| olive | 25,845 | olive 0.44, grassland 0.39, orchards 0.13 |
| vineyards | 9,735 | vineyards 0.53, grassland 0.23, orchards 0.16 |

Parcels predicted / present per class: grassland 79,500 / 61,170, olive 17,923 / 25,845, orchards 12,777 / 11,526, vineyards 9,442 / 9,735, maize 3,033 / 4,892, wheat 242 / 305, oats 226 / 2,164, vegetables 141 / 474, barley 72 / 188, potatoes 44 / 748, sunflower 5 / 47, fallow 0 / 5,047, soy 0 / 341, forage legumes 0 / 38, dry pulses 0 / 798, triticale 0 / 82, rapeseed 0 / 5.

**tessera_v2_medium, K = 5 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 305 | grassland 0.39, wheat 0.30, oats 0.18 |
| barley | 188 | grassland 0.39, wheat 0.32, barley 0.16 |
| oats | 2,164 | grassland 0.65, oats 0.13, olive 0.08 |
| triticale | 82 | grassland 0.45, oats 0.28, wheat 0.26 |
| maize | 4,892 | maize 0.64, grassland 0.20, vineyards 0.06 |
| soy | 341 | grassland 0.36, maize 0.25, olive 0.16 |
| potatoes | 748 | grassland 0.35, maize 0.23, vineyards 0.20 |
| dry pulses | 798 | grassland 0.54, maize 0.10, vineyards 0.09 |
| forage legumes | 38 | grassland 0.61, vineyards 0.18, maize 0.08 |
| grassland | 61,170 | grassland 0.88, olive 0.06, orchards 0.03 |
| fallow | 5,047 | grassland 0.62, olive 0.14, orchards 0.09 |
| vegetables | 474 | grassland 0.27, vegetables 0.20, olive 0.14 |
| orchards | 11,526 | orchards 0.35, grassland 0.32, olive 0.17 |
| olive | 25,845 | olive 0.62, grassland 0.26, orchards 0.07 |
| vineyards | 9,735 | vineyards 0.63, grassland 0.17, orchards 0.09 |

Parcels predicted / present per class: grassland 72,768 / 61,170, olive 23,431 / 25,845, vineyards 10,973 / 9,735, orchards 9,147 / 11,526, maize 5,194 / 4,892, oats 626 / 2,164, vegetables 345 / 474, fallow 278 / 5,047, dry pulses 260 / 798, wheat 214 / 305, barley 84 / 188, potatoes 46 / 748, triticale 19 / 82, sunflower 17 / 47, forage legumes 2 / 38, soy 1 / 341, rapeseed 0 / 5.

**terramind_v1_large_s2s1, K = 5 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 305 | grassland 0.41, wheat 0.18, oats 0.17 |
| barley | 188 | grassland 0.30, wheat 0.27, fallow 0.12 |
| oats | 2,164 | grassland 0.62, olive 0.18, oats 0.07 |
| triticale | 82 | grassland 0.52, oats 0.28, wheat 0.11 |
| maize | 4,892 | maize 0.53, grassland 0.29, olive 0.09 |
| soy | 341 | grassland 0.54, olive 0.30, orchards 0.08 |
| potatoes | 748 | grassland 0.45, maize 0.17, olive 0.16 |
| dry pulses | 798 | grassland 0.56, olive 0.14, maize 0.11 |
| forage legumes | 38 | grassland 0.58, maize 0.18, olive 0.11 |
| grassland | 61,170 | grassland 0.77, olive 0.15, orchards 0.04 |
| fallow | 5,047 | grassland 0.48, olive 0.29, orchards 0.11 |
| vegetables | 474 | grassland 0.39, olive 0.24, maize 0.13 |
| orchards | 11,526 | grassland 0.37, olive 0.29, orchards 0.20 |
| olive | 25,845 | olive 0.56, grassland 0.32, orchards 0.07 |
| vineyards | 9,735 | vineyards 0.40, grassland 0.21, olive 0.20 |

Parcels predicted / present per class: grassland 68,538 / 61,170, olive 31,628 / 25,845, orchards 8,160 / 11,526, vineyards 7,743 / 9,735, maize 4,733 / 4,892, fallow 1,308 / 5,047, oats 900 / 2,164, wheat 298 / 305, vegetables 94 / 474, barley 3 / 188, forage legumes 0 / 38, dry pulses 0 / 798, sunflower 0 / 47, soy 0 / 341, potatoes 0 / 748, triticale 0 / 82, rapeseed 0 / 5.

**unet_r18_scratch_s2s1, K = 5 %**

| Species | Test parcels | Read as |
|---|--:|---|
| wheat | 305 | grassland 0.45, oats 0.42, olive 0.09 |
| barley | 188 | oats 0.50, grassland 0.43, maize 0.03 |
| oats | 2,164 | grassland 0.66, olive 0.16, oats 0.08 |
| triticale | 82 | oats 0.61, grassland 0.38, maize 0.01 |
| maize | 4,892 | maize 0.59, grassland 0.25, olive 0.07 |
| soy | 341 | grassland 0.53, olive 0.29, orchards 0.09 |
| potatoes | 748 | grassland 0.34, orchards 0.18, olive 0.16 |
| dry pulses | 798 | grassland 0.59, olive 0.11, orchards 0.10 |
| forage legumes | 38 | grassland 0.63, maize 0.26, olive 0.05 |
| grassland | 61,170 | grassland 0.85, olive 0.08, orchards 0.05 |
| fallow | 5,047 | grassland 0.58, olive 0.18, orchards 0.16 |
| vegetables | 474 | grassland 0.35, olive 0.20, orchards 0.16 |
| orchards | 11,526 | grassland 0.38, orchards 0.35, olive 0.16 |
| olive | 25,845 | olive 0.48, grassland 0.38, orchards 0.12 |
| vineyards | 9,735 | vineyards 0.34, orchards 0.26, grassland 0.21 |

Parcels predicted / present per class: grassland 75,122 / 61,170, olive 21,951 / 25,845, orchards 14,008 / 11,526, vineyards 6,026 / 9,735, maize 5,051 / 4,892, oats 905 / 2,164, vegetables 269 / 474, potatoes 73 / 748, dry pulses 0 / 798, forage legumes 0 / 38, fallow 0 / 5,047, sunflower 0 / 47, soy 0 / 341, rapeseed 0 / 5, triticale 0 / 82, barley 0 / 188, wheat 0 / 305.
