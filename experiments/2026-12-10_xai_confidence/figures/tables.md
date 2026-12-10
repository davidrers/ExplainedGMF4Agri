# Tables

## Subset sizes per species

| species | TESSERA: all | TESSERA: ideal | TESSERA: rest | TESSERA: fixed | TESSERA: wrong | TESSERA: wrong_conf | TESSERA: wrong_unc | PRUE baseline: all | PRUE baseline: ideal | PRUE baseline: rest | PRUE baseline: fixed | PRUE baseline: wrong | PRUE baseline: wrong_conf | PRUE baseline: wrong_unc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| barley | 37 | 14 | 23 | 7 | 37 | 19 | 18 | 37 | 16 | 21 | 5 | 37 | 19 | 18 |
| buckwheat | 40 | 18 | 22 | 11 | 23 | 12 | 11 | 40 | 15 | 25 | 5 | 22 | 11 | 11 |
| dry pulses | 36 | 13 | 23 | 4 | 37 | 19 | 18 | 36 | 16 | 20 | 10 | 38 | 19 | 19 |
| forage legumes | 39 | 11 | 28 | 0 | 30 | 15 | 15 | 39 | 14 | 25 | 0 | 34 | 17 | 17 |
| grassland | 37 | 16 | 21 | 19 | 40 | 20 | 20 | 37 | 17 | 20 | 20 | 40 | 20 | 20 |
| maize | 37 | 15 | 22 | 15 | 5 | 3 | 2 | 37 | 14 | 23 | 12 | 8 | 4 | 4 |
| oats | 36 | 15 | 21 | 1 | 37 | 19 | 18 | 36 | 13 | 23 | 0 | 35 | 18 | 17 |
| potatoes | 37 | 14 | 23 | 0 | 18 | 9 | 9 | 37 | 15 | 22 | 0 | 21 | 11 | 10 |
| rapeseed | 40 | 16 | 24 | 30 | 35 | 18 | 17 | 40 | 16 | 24 | 26 | 37 | 19 | 18 |
| rye | 33 | 15 | 18 | 1 | 35 | 18 | 17 | 33 | 14 | 19 | 3 | 39 | 20 | 19 |
| wheat | 40 | 19 | 21 | 13 | 39 | 20 | 19 | 40 | 18 | 22 | 13 | 37 | 19 | 18 |

## Pooled agreement with the AUC map

| model | subset | fields | confidence (median) | aleatoric | epistemic | windows: hit / chance | windows: own − other | properties: hit / chance | properties: own − other |
|---|---|---|---|---|---|---|---|---|---|
| TESSERA | all correct | 412 | 0.870 | 0.717 | 0.0150 | 39% / 23% | +0.059 [+0.011, +0.105] | 22% / 25% | +0.158 [+0.125, +0.193] |
| TESSERA | ideal: confident and certain | 166 | 0.961 | 0.304 | 0.0066 | 40% / 23% | +0.065 [-0.012, +0.139] | 23% / 25% | +0.165 [+0.110, +0.217] |
| TESSERA | rest of the correct | 246 | 0.755 | 1.027 | 0.0230 | 38% / 23% | +0.055 [-0.005, +0.111] | 21% / 25% | +0.154 [+0.108, +0.198] |
| TESSERA | misclassified | 336 | 0.492 | 1.444 | 0.0278 | 18% / 24% | -0.098 [-0.146, -0.047] | 17% / 26% | +0.047 [+0.010, +0.084] |
| TESSERA | misclassified, confident half | 172 | 0.646 | 1.118 | 0.0217 | 16% / 24% | -0.125 [-0.192, -0.060] | 14% / 26% | +0.011 [-0.041, +0.063] |
| TESSERA | misclassified, uncertain half | 164 | 0.372 | 1.849 | 0.0402 | 21% / 24% | -0.071 [-0.145, +0.007] | 20% / 26% | +0.085 [+0.035, +0.133] |
| TESSERA | fixed thresholds (B) | 101 | 0.985 | 0.157 | 0.0044 | 50% / 24% | +0.100 [+0.004, +0.197] | 31% / 21% | +0.280 [+0.219, +0.339] |
| PRUE baseline | all correct | 412 | 0.883 | 0.630 | 0.0162 | 50% / 23% | +0.064 [+0.014, +0.114] | 35% / 25% | +0.321 [+0.286, +0.354] |
| PRUE baseline | ideal: confident and certain | 168 | 0.966 | 0.253 | 0.0069 | 55% / 23% | +0.057 [-0.025, +0.134] | 34% / 25% | +0.317 [+0.261, +0.371] |
| PRUE baseline | rest of the correct | 244 | 0.773 | 0.997 | 0.0264 | 47% / 22% | +0.069 [+0.004, +0.130] | 36% / 25% | +0.324 [+0.278, +0.366] |
| PRUE baseline | misclassified | 348 | 0.476 | 1.480 | 0.0374 | 30% / 24% | -0.046 [-0.097, +0.005] | 26% / 26% | +0.146 [+0.103, +0.191] |
| PRUE baseline | misclassified, confident half | 177 | 0.595 | 1.187 | 0.0281 | 27% / 24% | -0.062 [-0.134, +0.009] | 26% / 26% | +0.143 [+0.082, +0.201] |
| PRUE baseline | misclassified, uncertain half | 171 | 0.361 | 1.828 | 0.0522 | 33% / 24% | -0.030 [-0.105, +0.041] | 26% / 26% | +0.150 [+0.090, +0.203] |
| PRUE baseline | fixed thresholds (B) | 94 | 0.984 | 0.145 | 0.0039 | 55% / 25% | +0.024 [-0.100, +0.140] | 34% / 21% | +0.389 [+0.311, +0.460] |

## Noise

| model | subset | fields | methods agree, windows (Spearman) | methods agree, band groups | fields agree, windows | fields per group (median) | total evidence (log p) |
|---|---|---|---|---|---|---|---|
| TESSERA | all correct | 412 | +0.777 [+0.762, +0.792] | +0.590 [+0.557, +0.618] | +0.685 [+0.663, +0.706] | 37 | +3.566 [+3.347, +3.801] |
| TESSERA | ideal: confident and certain | 166 | +0.768 [+0.743, +0.791] | +0.597 [+0.554, +0.639] | +0.745 [+0.715, +0.772] | 15 | +3.767 [+3.377, +4.127] |
| TESSERA | rest of the correct | 246 | +0.783 [+0.763, +0.801] | +0.585 [+0.545, +0.624] | +0.665 [+0.636, +0.691] | 22 | +3.431 [+3.138, +3.721] |
| TESSERA | misclassified | 336 | +0.720 [+0.696, +0.743] | +0.602 [+0.568, +0.636] | +0.373 [+0.341, +0.404] | 12 | +0.090 [-0.166, +0.349] |
| TESSERA | misclassified, confident half | 172 | +0.708 [+0.673, +0.743] | +0.645 [+0.601, +0.686] | +0.349 [+0.301, +0.396] | 9 | -0.389 [-0.807, +0.011] |
| TESSERA | misclassified, uncertain half | 164 | +0.734 [+0.702, +0.765] | +0.557 [+0.500, +0.609] | +0.432 [+0.383, +0.480] | 8 | +0.592 [+0.325, +0.855] |
| TESSERA | fixed thresholds (B) | 101 | +0.742 [+0.712, +0.772] | +0.473 [+0.420, +0.525] | +0.808 [+0.779, +0.830] | 15 | +3.839 [+3.379, +4.339] |
| PRUE baseline | all correct | 412 | +0.848 [+0.835, +0.860] | +0.699 [+0.675, +0.723] | +0.708 [+0.687, +0.729] | 37 | +4.374 [+4.137, +4.629] |
| PRUE baseline | ideal: confident and certain | 168 | +0.849 [+0.831, +0.866] | +0.676 [+0.638, +0.711] | +0.817 [+0.801, +0.833] | 15 | +4.414 [+4.049, +4.777] |
| PRUE baseline | rest of the correct | 244 | +0.847 [+0.829, +0.864] | +0.715 [+0.682, +0.747] | +0.674 [+0.645, +0.702] | 22 | +4.347 [+4.024, +4.655] |
| PRUE baseline | misclassified | 348 | +0.774 [+0.752, +0.796] | +0.710 [+0.677, +0.743] | +0.373 [+0.340, +0.404] | 10 | +0.966 [+0.669, +1.255] |
| PRUE baseline | misclassified, confident half | 177 | +0.739 [+0.703, +0.774] | +0.677 [+0.627, +0.726] | +0.367 [+0.323, +0.412] | 7 | +0.434 [-0.011, +0.881] |
| PRUE baseline | misclassified, uncertain half | 171 | +0.810 [+0.784, +0.834] | +0.743 [+0.702, +0.780] | +0.449 [+0.400, +0.500] | 6 | +1.517 [+1.153, +1.877] |
| PRUE baseline | fixed thresholds (B) | 94 | +0.804 [+0.777, +0.832] | +0.689 [+0.638, +0.734] | +0.796 [+0.772, +0.818] | 13 | +4.379 [+3.954, +4.787] |

## Contrasts

| model | contrast | windows: hit | windows: own − other | properties: hit | properties: own − other | methods agree, windows | methods agree, band groups | fields agree, windows | total evidence |
|---|---|---|---|---|---|---|---|---|---|
| TESSERA | ideal: confident and certain − rest of the correct | +0.015 [-0.080, +0.110] | +0.010 [-0.086, +0.102] | +0.028 [-0.057, +0.108] | +0.011 [-0.060, +0.081] | -0.015 [-0.048, +0.016] | +0.012 [-0.051, +0.072] | +0.081 [+0.041, +0.118] | +0.336 [-0.128, +0.771] |
| PRUE baseline | ideal: confident and certain − rest of the correct | +0.082 [-0.017, +0.176] | -0.012 [-0.119, +0.091] | -0.025 [-0.121, +0.065] | -0.007 [-0.077, +0.065] | +0.002 [-0.023, +0.026] | -0.040 [-0.087, +0.008] | +0.143 [+0.110, +0.176] | +0.068 [-0.412, +0.544] |
| TESSERA | all correct − misclassified | +0.204 [+0.143, +0.266] | +0.157 [+0.092, +0.227] | +0.049 [-0.009, +0.103] | +0.111 [+0.061, +0.160] | +0.056 [+0.029, +0.084] | -0.012 [-0.058, +0.032] | +0.312 [+0.273, +0.349] | +3.476 [+3.160, +3.811] |
| PRUE baseline | all correct − misclassified | +0.209 [+0.139, +0.277] | +0.110 [+0.038, +0.181] | +0.093 [+0.027, +0.156] | +0.175 [+0.121, +0.225] | +0.074 [+0.049, +0.099] | -0.011 [-0.051, +0.031] | +0.335 [+0.301, +0.374] | +3.408 [+3.032, +3.797] |
| TESSERA | misclassified, confident half − misclassified, uncertain half | -0.045 [-0.129, +0.038] | -0.054 [-0.152, +0.048] | -0.062 [-0.141, +0.016] | -0.075 [-0.150, -0.001] | -0.026 [-0.073, +0.023] | +0.088 [+0.017, +0.157] | -0.083 [-0.151, -0.012] | -0.981 [-1.473, -0.507] |
| PRUE baseline | misclassified, confident half − misclassified, uncertain half | -0.062 [-0.155, +0.035] | -0.033 [-0.129, +0.065] | -0.003 [-0.093, +0.095] | -0.007 [-0.086, +0.074] | -0.072 [-0.117, -0.028] | -0.066 [-0.128, -0.004] | -0.083 [-0.150, -0.014] | -1.083 [-1.657, -0.498] |
| TESSERA | ideal: confident and certain − misclassified | +0.213 [+0.126, +0.300] | +0.163 [+0.074, +0.250] | +0.065 [-0.013, +0.143] | +0.118 [+0.050, +0.181] | +0.048 [+0.013, +0.081] | -0.005 [-0.064, +0.048] | +0.372 [+0.331, +0.415] | +3.677 [+3.216, +4.113] |
| PRUE baseline | ideal: confident and certain − misclassified | +0.258 [+0.170, +0.347] | +0.103 [+0.006, +0.199] | +0.078 [-0.008, +0.163] | +0.171 [+0.103, +0.238] | +0.076 [+0.048, +0.103] | -0.034 [-0.083, +0.015] | +0.444 [+0.408, +0.479] | +3.448 [+2.992, +3.910] |

## Contrasts at matched species and evidence

| model | contrast at matched species and evidence | methods agree, windows | methods agree, band groups | windows: own − other | windows: hit | properties: own − other | fields used (a / b), strata |
|---|---|---|---|---|---|---|---|
| TESSERA | all correct − misclassified | +0.024 [-0.019, +0.066] (raw +0.056) | -0.038 [-0.120, +0.037] (raw -0.012) | +0.045 [-0.039, +0.131] (raw +0.157) | +0.100 [-0.003, +0.205] (raw +0.204) | +0.074 [-0.002, +0.148] (raw +0.111) | 152 / 143, 13 |
| PRUE baseline | all correct − misclassified | +0.003 [-0.035, +0.041] (raw +0.074) | -0.010 [-0.075, +0.052] (raw -0.011) | -0.008 [-0.087, +0.075] (raw +0.110) | +0.117 [+0.028, +0.208] (raw +0.209) | +0.088 [+0.012, +0.167] (raw +0.175) | 117 / 111, 10 |
| TESSERA | ideal: confident and certain − misclassified | +0.027 [-0.028, +0.080] (raw +0.048) | +0.097 [-0.013, +0.211] (raw -0.005) | -0.104 [-0.230, +0.022] (raw +0.163) | -0.062 [-0.161, +0.039] (raw +0.213) | +0.109 [-0.015, +0.227] (raw +0.118) | 74 / 52, 8 |
| PRUE baseline | ideal: confident and certain − misclassified | +0.015 [-0.029, +0.061] (raw +0.076) | -0.055 [-0.124, +0.013] (raw -0.034) | -0.159 [-0.226, -0.087] (raw +0.103) | +0.053 [+0.000, +0.158] (raw +0.258) | +0.227 [+0.023, +0.423] (raw +0.171) | 46 / 19, 4 |
| TESSERA | misclassified, confident half − misclassified, uncertain half | -0.031 [-0.080, +0.017] (raw -0.026) | +0.056 [-0.017, +0.128] (raw +0.088) | -0.013 [-0.094, +0.074] (raw -0.054) | -0.011 [-0.094, +0.070] (raw -0.045) | -0.097 [-0.169, -0.025] (raw -0.075) | 133 / 125, 22 |
| PRUE baseline | misclassified, confident half − misclassified, uncertain half | -0.062 [-0.097, -0.026] (raw -0.072) | -0.083 [-0.144, -0.021] (raw -0.066) | -0.038 [-0.104, +0.032] (raw -0.033) | -0.039 [-0.123, +0.046] (raw -0.062) | +0.008 [-0.062, +0.077] (raw -0.007) | 160 / 158, 27 |
| TESSERA | ideal: confident and certain − rest of the correct | -0.028 [-0.060, +0.004] (raw -0.015) | +0.019 [-0.039, +0.076] (raw +0.012) | -0.070 [-0.127, -0.015] (raw +0.010) | -0.044 [-0.122, +0.040] (raw +0.015) | -0.064 [-0.119, -0.010] (raw +0.011) | 139 / 126, 21 |
| PRUE baseline | ideal: confident and certain − rest of the correct | -0.022 [-0.046, +0.001] (raw +0.002) | -0.012 [-0.069, +0.039] (raw -0.040) | -0.038 [-0.083, +0.005] (raw -0.012) | +0.086 [+0.005, +0.160] (raw +0.082) | -0.024 [-0.088, +0.039] (raw -0.007) | 118 / 148, 21 |

## Correct − misclassified under several matchings

| model | measure | raw | halves | thirds (main) | quarters | fifths | regression |
|---|---|---|---|---|---|---|---|
| TESSERA | methods agree, windows | +0.056 [+0.029, +0.084] | +0.032 [-0.035, +0.093] | +0.024 [-0.019, +0.066] | +0.044 [-0.021, +0.110] | +0.059 [+0.011, +0.111] | +0.020 [-0.014, +0.059] |
| TESSERA | methods agree, band groups | -0.012 [-0.058, +0.032] | +0.073 [-0.010, +0.156] | -0.038 [-0.120, +0.037] | +0.037 [-0.059, +0.131] | -0.019 [-0.125, +0.078] | -0.052 [-0.116, +0.019] |
| TESSERA | windows: hit | +0.204 [+0.143, +0.266] | +0.041 [-0.037, +0.130] | +0.100 [-0.003, +0.205] | +0.011 [-0.089, +0.127] | +0.071 [-0.038, +0.186] | +0.021 [-0.047, +0.098] |
| TESSERA | windows: own − other | +0.157 [+0.092, +0.227] | +0.047 [-0.071, +0.167] | +0.045 [-0.039, +0.131] | -0.077 [-0.206, +0.049] | -0.016 [-0.123, +0.080] | +0.054 [-0.023, +0.130] |
| TESSERA | properties: own − other | +0.111 [+0.061, +0.160] | +0.096 [+0.021, +0.175] | +0.074 [-0.002, +0.148] | +0.066 [-0.042, +0.167] | +0.097 [+0.014, +0.186] | -0.022 [-0.090, +0.049] |
| PRUE baseline | methods agree, windows | +0.074 [+0.049, +0.099] | -0.032 [-0.090, +0.036] | +0.003 [-0.035, +0.041] | -0.020 [-0.058, +0.021] | -0.011 [-0.059, +0.039] | +0.029 [-0.006, +0.062] |
| PRUE baseline | methods agree, band groups | -0.011 [-0.051, +0.031] | +0.004 [-0.055, +0.063] | -0.010 [-0.075, +0.052] | -0.059 [-0.119, +0.001] | -0.046 [-0.113, +0.025] | +0.004 [-0.051, +0.062] |
| PRUE baseline | windows: hit | +0.209 [+0.139, +0.277] | -0.055 [-0.173, +0.060] | +0.117 [+0.028, +0.208] | +0.082 [-0.129, +0.276] | -0.020 [-0.145, +0.112] | +0.016 [-0.059, +0.101] |
| PRUE baseline | windows: own − other | +0.110 [+0.038, +0.181] | -0.034 [-0.196, +0.138] | -0.008 [-0.087, +0.075] | +0.015 [-0.098, +0.125] | -0.102 [-0.196, -0.005] | -0.001 [-0.077, +0.077] |
| PRUE baseline | properties: own − other | +0.175 [+0.121, +0.225] | +0.182 [+0.020, +0.352] | +0.088 [+0.012, +0.167] | +0.056 [-0.099, +0.205] | +0.091 [-0.012, +0.192] | +0.038 [-0.040, +0.116] |

## Evidence for the true species in its main AUC windows (SHAP, log p)

| species | main AUC windows | TESSERA: correct | TESSERA: misclassified | PRUE baseline: correct | PRUE baseline: misclassified |
|---|---|---|---|---|---|
| barley | Jun-Aug, Jul-Sep | +1.27 [+1.02, +1.51] | -1.12 [-1.64, -0.62] | +0.57 [+0.31, +0.81] | -2.04 [-2.64, -1.48] |
| buckwheat | Jul-Sep, Aug-Oct | +5.99 [+5.62, +6.34] | +1.69 [+0.55, +2.85] | +8.97 [+8.66, +9.28] | +3.08 [+2.04, +4.19] |
| dry pulses | Mar-May, May-Jul | +3.44 [+3.24, +3.65] | -0.31 [-0.86, +0.25] | +5.17 [+5.01, +5.35] | +1.95 [+1.57, +2.36] |
| forage legumes | Aug-Oct, Sep-Nov | +0.69 [+0.42, +0.96] | -0.15 [-0.40, +0.07] | +1.59 [+1.29, +1.90] | +1.32 [+1.08, +1.57] |
| grassland | Jun-Aug, Jul-Sep, Aug-Oct, Sep-Nov, Oct-Dec | +2.28 [+1.83, +2.74] | +0.28 [-0.83, +1.32] | +5.16 [+4.81, +5.50] | +4.02 [+3.44, +4.56] |
| maize | Jul-Sep | +5.42 [+5.16, +5.65] | +0.46 [-0.62, +1.40] | +5.17 [+4.89, +5.43] | +0.11 [-0.71, +0.90] |
| oats | May-Jul, Jun-Aug | +5.09 [+4.70, +5.48] | +2.70 [+2.14, +3.24] | +5.31 [+4.82, +5.80] | +2.84 [+2.01, +3.65] |
| potatoes | Apr-Jun, May-Jul, Jun-Aug | +9.79 [+8.94, +10.63] | +0.81 [-2.41, +3.77] | +12.92 [+12.44, +13.38] | +6.02 [+3.13, +8.47] |
| rapeseed | May-Jul, Jun-Aug | +6.30 [+6.00, +6.59] | +1.94 [+0.83, +2.97] | +9.06 [+8.77, +9.34] | +1.63 [+0.39, +2.73] |
| rye | Apr-Jun, May-Jul | +0.25 [-0.03, +0.52] | -2.80 [-3.99, -1.71] | +1.62 [+1.23, +2.02] | -2.09 [-3.49, -0.84] |
| wheat | Apr-Jun, May-Jul | +0.63 [+0.31, +0.90] | -2.25 [-2.75, -1.80] | +0.81 [+0.51, +1.08] | -1.66 [-2.02, -1.32] |

## Dependence on confidence and uncertainty (within species)

| model | fields | rank within species of | windows: own − other | properties: own − other | methods agree, windows | methods agree, band groups | total evidence |
|---|---|---|---|---|---|---|---|
| TESSERA | all correct (412) | confidence | +0.02 [-0.09, +0.12] | +0.04 [-0.05, +0.13] | -0.07 [-0.17, +0.03] | -0.02 [-0.11, +0.08] | +0.12 [+0.03, +0.22] |
| TESSERA | all correct (412) | aleatoric | -0.02 [-0.12, +0.09] | -0.02 [-0.12, +0.07] | +0.10 [+0.00, +0.20] | +0.03 [-0.07, +0.13] | -0.12 [-0.21, -0.02] |
| TESSERA | all correct (412) | epistemic | -0.02 [-0.12, +0.09] | -0.00 [-0.11, +0.09] | +0.09 [-0.00, +0.19] | -0.00 [-0.09, +0.09] | -0.10 [-0.19, -0.01] |
| TESSERA | misclassified (336) | confidence | -0.05 [-0.16, +0.05] | -0.07 [-0.18, +0.02] | -0.05 [-0.15, +0.07] | +0.14 [+0.05, +0.23] | -0.25 [-0.35, -0.14] |
| TESSERA | misclassified (336) | aleatoric | +0.02 [-0.09, +0.11] | +0.11 [+0.01, +0.21] | +0.03 [-0.08, +0.14] | -0.16 [-0.26, -0.05] | +0.20 [+0.10, +0.31] |
| TESSERA | misclassified (336) | epistemic | +0.03 [-0.08, +0.11] | +0.15 [+0.03, +0.24] | +0.00 [-0.12, +0.11] | -0.13 [-0.22, -0.02] | +0.25 [+0.14, +0.35] |
| PRUE baseline | all correct (412) | confidence | +0.07 [-0.03, +0.16] | -0.00 [-0.10, +0.09] | -0.00 [-0.09, +0.09] | -0.13 [-0.22, -0.04] | +0.09 [-0.01, +0.18] |
| PRUE baseline | all correct (412) | aleatoric | -0.07 [-0.17, +0.03] | -0.01 [-0.09, +0.09] | +0.02 [-0.08, +0.11] | +0.13 [+0.04, +0.23] | -0.09 [-0.18, +0.02] |
| PRUE baseline | all correct (412) | epistemic | -0.04 [-0.14, +0.05] | -0.03 [-0.12, +0.08] | -0.00 [-0.09, +0.08] | +0.14 [+0.05, +0.24] | -0.06 [-0.15, +0.03] |
| PRUE baseline | misclassified (348) | confidence | -0.06 [-0.16, +0.04] | -0.02 [-0.12, +0.07] | -0.12 [-0.23, -0.02] | -0.04 [-0.15, +0.06] | -0.20 [-0.31, -0.09] |
| PRUE baseline | misclassified (348) | aleatoric | +0.05 [-0.05, +0.16] | -0.06 [-0.16, +0.05] | +0.13 [+0.03, +0.22] | -0.00 [-0.10, +0.10] | +0.16 [+0.05, +0.27] |
| PRUE baseline | misclassified (348) | epistemic | +0.07 [-0.04, +0.18] | -0.01 [-0.11, +0.10] | +0.11 [+0.00, +0.22] | -0.06 [-0.16, +0.03] | +0.20 [+0.10, +0.31] |

## Per species, TESSERA

| species | all: n | all: win hit | all: win own−oth | all: prop hit | all: methods (win) | ideal: n | ideal: win hit | ideal: win own−oth | ideal: prop hit | ideal: methods (win) | rest: n | rest: win hit | rest: win own−oth | rest: prop hit | rest: methods (win) | wrong: n | wrong: win hit | wrong: win own−oth | wrong: prop hit | wrong: methods (win) | chance (win / prop) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| barley | 37 | 3% | +0.02 | 16% | +0.82 | 14 | 7% | +0.07 | 29% | +0.84 | 23 | 0% | -0.01 | 9% | +0.81 | 37 | 3% | -0.29 | 24% | +0.77 | 20% / 50% |
| buckwheat | 40 | 15% | +0.44 | 25% | +0.91 | 18 | 6% | +0.38 | 11% | +0.92 | 22 | 23% | +0.49 | 36% | +0.91 | 23 | 9% | +0.12 | 30% | +0.85 | 20% / 25% |
| dry pulses | 36 | 42% | +0.23 | 6% | +0.79 | 13 | 38% | +0.14 | 0% | +0.73 | 23 | 43% | +0.29 | 9% | +0.82 | 37 | 8% | +0.16 | 8% | +0.63 | 20% / 25% |
| forage legumes | 39 | 0% | -0.73 | 13% | +0.75 | 11 | 0% | -0.90 | 9% | +0.76 | 28 | 0% | -0.66 | 14% | +0.75 | 30 | 3% | -0.36 | 13% | +0.66 | 20% / 25% |
| grassland | 37 | 22% | -0.73 | 8% | +0.71 | 16 | 12% | -0.83 | 0% | +0.69 | 21 | 29% | -0.65 | 14% | +0.73 | 40 | 25% | -0.51 | 8% | +0.64 | 50% / 25% |
| maize | 37 | 70% | +0.01 | 81% | +0.84 | 15 | 87% | +0.03 | 93% | +0.85 | 22 | 59% | -0.00 | 73% | +0.83 | 5 | 0% | -0.20 | 40% | +0.69 | 10% / 12% |
| oats | 36 | 53% | +0.15 | 0% | +0.75 | 15 | 40% | +0.13 | 0% | +0.73 | 21 | 62% | +0.17 | 0% | +0.75 | 37 | 35% | +0.22 | 3% | +0.68 | 20% / 25% |
| potatoes | 37 | 97% | +0.51 | 16% | +0.84 | 14 | 100% | +0.49 | 7% | +0.85 | 23 | 96% | +0.52 | 22% | +0.83 | 18 | 61% | +0.18 | 22% | +0.84 | 30% / 25% |
| rapeseed | 40 | 95% | +0.46 | 0% | +0.67 | 16 | 100% | +0.44 | 0% | +0.65 | 24 | 92% | +0.48 | 0% | +0.68 | 35 | 51% | +0.15 | 11% | +0.73 | 20% / 12% |
| rye | 33 | 21% | -0.04 | 21% | +0.63 | 15 | 27% | -0.01 | 13% | +0.61 | 18 | 17% | -0.07 | 28% | +0.66 | 35 | 9% | -0.15 | 11% | +0.74 | 20% / 25% |
| wheat | 40 | 10% | +0.28 | 52% | +0.81 | 19 | 21% | +0.43 | 79% | +0.79 | 21 | 0% | +0.15 | 29% | +0.83 | 39 | 0% | -0.26 | 41% | +0.78 | 20% / 25% |

## Per species, baseline

| species | all: n | all: win hit | all: win own−oth | all: prop hit | all: methods (win) | ideal: n | ideal: win hit | ideal: win own−oth | ideal: prop hit | ideal: methods (win) | rest: n | rest: win hit | rest: win own−oth | rest: prop hit | rest: methods (win) | wrong: n | wrong: win hit | wrong: win own−oth | wrong: prop hit | wrong: methods (win) | chance (win / prop) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| barley | 37 | 3% | -0.09 | 22% | +0.82 | 16 | 6% | +0.05 | 19% | +0.84 | 21 | 0% | -0.20 | 24% | +0.80 | 37 | 3% | -0.34 | 27% | +0.84 | 20% / 50% |
| buckwheat | 40 | 45% | +0.57 | 0% | +0.91 | 15 | 47% | +0.55 | 0% | +0.89 | 25 | 44% | +0.58 | 0% | +0.91 | 22 | 36% | +0.33 | 9% | +0.86 | 20% / 25% |
| dry pulses | 36 | 72% | +0.19 | 22% | +0.89 | 16 | 81% | +0.17 | 25% | +0.90 | 20 | 65% | +0.20 | 20% | +0.89 | 38 | 39% | +0.11 | 5% | +0.64 | 20% / 25% |
| forage legumes | 39 | 0% | -0.71 | 41% | +0.78 | 14 | 0% | -0.93 | 29% | +0.78 | 25 | 0% | -0.59 | 48% | +0.78 | 34 | 9% | -0.18 | 44% | +0.66 | 20% / 25% |
| grassland | 37 | 3% | -1.01 | 0% | +0.78 | 17 | 0% | -1.07 | 0% | +0.76 | 20 | 5% | -0.97 | 0% | +0.79 | 40 | 35% | -0.52 | 0% | +0.70 | 50% / 25% |
| maize | 37 | 76% | +0.12 | 97% | +0.93 | 14 | 86% | +0.16 | 100% | +0.94 | 23 | 70% | +0.10 | 96% | +0.92 | 8 | 0% | -0.20 | 38% | +0.87 | 10% / 12% |
| oats | 36 | 86% | +0.31 | 3% | +0.89 | 13 | 100% | +0.33 | 0% | +0.89 | 23 | 78% | +0.30 | 4% | +0.89 | 35 | 49% | +0.21 | 9% | +0.84 | 20% / 25% |
| potatoes | 37 | 100% | +0.47 | 78% | +0.95 | 15 | 100% | +0.45 | 73% | +0.97 | 22 | 100% | +0.48 | 82% | +0.94 | 21 | 76% | +0.30 | 62% | +0.88 | 30% / 25% |
| rapeseed | 40 | 100% | +0.33 | 20% | +0.73 | 16 | 100% | +0.34 | 6% | +0.71 | 24 | 100% | +0.32 | 29% | +0.74 | 37 | 32% | -0.06 | 24% | +0.80 | 20% / 12% |
| rye | 33 | 73% | +0.23 | 48% | +0.83 | 14 | 100% | +0.21 | 50% | +0.86 | 19 | 53% | +0.25 | 47% | +0.82 | 39 | 41% | +0.20 | 33% | +0.89 | 20% / 25% |
| wheat | 40 | 5% | +0.29 | 60% | +0.83 | 18 | 11% | +0.39 | 72% | +0.84 | 22 | 0% | +0.20 | 50% | +0.83 | 37 | 3% | -0.15 | 57% | +0.69 | 20% / 25% |

## Verdicts (secondary; n beside each)

| species | TESSERA, all, windows | TESSERA, all, properties | TESSERA, ideal, windows | TESSERA, ideal, properties | TESSERA, wrong, windows | TESSERA, wrong, properties | PRUE baseline, all, windows | PRUE baseline, all, properties | PRUE baseline, ideal, windows | PRUE baseline, ideal, properties | PRUE baseline, wrong, windows | PRUE baseline, wrong, properties |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| barley | does not agree (3%, n 37) | does not agree (16%, n 37) | does not agree (7%, n 14) | partly (29%, n 14) | does not agree (3%, n 37) | does not agree (24%, n 37) | does not agree (3%, n 37) | partly (22%, n 37) | does not agree (6%, n 16) | partly (19%, n 16) | does not agree (3%, n 37) | partly (27%, n 37) |
| buckwheat | partly (15%, n 40) | partly (25%, n 40) | partly (6%, n 18) | partly (11%, n 18) | does not agree (9%, n 23) | does not agree (30%, n 23) | partly (45%, n 40) | partly (0%, n 40) | partly (47%, n 15) | does not agree (0%, n 15) | partly (36%, n 22) | partly (9%, n 22) |
| dry pulses | partly (42%, n 36) | does not agree (6%, n 36) | does not agree (38%, n 13) | does not agree (0%, n 13) | partly (8%, n 37) | does not agree (8%, n 37) | agrees (72%, n 36) | does not agree (22%, n 36) | agrees (81%, n 16) | does not agree (25%, n 16) | partly (39%, n 38) | does not agree (5%, n 38) |
| forage legumes | does not agree (0%, n 39) | does not agree (13%, n 39) | does not agree (0%, n 11) | does not agree (9%, n 11) | does not agree (3%, n 30) | does not agree (13%, n 30) | does not agree (0%, n 39) | partly (41%, n 39) | does not agree (0%, n 14) | partly (29%, n 14) | does not agree (9%, n 34) | partly (44%, n 34) |
| grassland | does not agree (22%, n 37) | partly (8%, n 37) | does not agree (12%, n 16) | does not agree (0%, n 16) | does not agree (25%, n 40) | does not agree (8%, n 40) | does not agree (3%, n 37) | partly (0%, n 37) | does not agree (0%, n 17) | does not agree (0%, n 17) | does not agree (35%, n 40) | does not agree (0%, n 40) |
| maize | partly (70%, n 37) | agrees (81%, n 37) | agrees (87%, n 15) | agrees (93%, n 15) | does not agree (0%, n 5) | does not agree (40%, n 5) | agrees (76%, n 37) | agrees (97%, n 37) | agrees (86%, n 14) | agrees (100%, n 14) | does not agree (0%, n 8) | does not agree (38%, n 8) |
| oats | agrees (53%, n 36) | does not agree (0%, n 36) | partly (40%, n 15) | does not agree (0%, n 15) | partly (35%, n 37) | does not agree (3%, n 37) | agrees (86%, n 36) | does not agree (3%, n 36) | agrees (100%, n 13) | does not agree (0%, n 13) | partly (49%, n 35) | partly (9%, n 35) |
| potatoes | agrees (97%, n 37) | partly (16%, n 37) | agrees (100%, n 14) | partly (7%, n 14) | partly (61%, n 18) | does not agree (22%, n 18) | agrees (100%, n 37) | agrees (78%, n 37) | agrees (100%, n 15) | agrees (73%, n 15) | agrees (76%, n 21) | partly (62%, n 21) |
| rapeseed | agrees (95%, n 40) | partly (0%, n 40) | agrees (100%, n 16) | partly (0%, n 16) | agrees (51%, n 35) | does not agree (11%, n 35) | agrees (100%, n 40) | partly (20%, n 40) | agrees (100%, n 16) | partly (6%, n 16) | does not agree (32%, n 37) | does not agree (24%, n 37) |
| rye | does not agree (21%, n 33) | partly (21%, n 33) | does not agree (27%, n 15) | partly (13%, n 15) | does not agree (9%, n 35) | partly (11%, n 35) | agrees (73%, n 33) | partly (48%, n 33) | agrees (100%, n 14) | agrees (50%, n 14) | partly (41%, n 39) | partly (33%, n 39) |
| wheat | partly (10%, n 40) | agrees (52%, n 40) | partly (21%, n 19) | agrees (79%, n 19) | does not agree (0%, n 39) | partly (41%, n 39) | partly (5%, n 40) | agrees (60%, n 40) | partly (11%, n 18) | agrees (72%, n 18) | does not agree (3%, n 37) | agrees (57%, n 37) |

## Misclassified fields: the decision

| model | explanation | fields | windows: hit | windows: own − other | properties: hit | properties: own − other | methods agree, windows | total evidence |
|---|---|---|---|---|---|---|---|---|
| TESSERA | misclassified: evidence for the predicted species | 336 | 20% | -0.252 [-0.302, -0.200] | 18% | +0.003 [-0.035, +0.042] | +0.706 [+0.682, +0.727] | +1.955 [+1.791, +2.115] |
| TESSERA | misclassified: evidence for the true species | 336 | 18% | -0.098 [-0.146, -0.047] | 17% | +0.047 [+0.010, +0.084] | +0.720 [+0.696, +0.743] | +0.090 [-0.166, +0.349] |
| TESSERA | correct (all): evidence for the species | 412 | 39% | +0.059 [+0.011, +0.105] | 22% | +0.158 [+0.125, +0.193] | +0.777 [+0.762, +0.792] | +3.566 [+3.347, +3.801] |
| PRUE baseline | misclassified: evidence for the predicted species | 348 | 29% | -0.173 [-0.223, -0.119] | 23% | +0.180 [+0.142, +0.216] | +0.787 [+0.766, +0.806] | +2.790 [+2.599, +2.966] |
| PRUE baseline | misclassified: evidence for the true species | 348 | 30% | -0.046 [-0.097, +0.005] | 26% | +0.146 [+0.103, +0.191] | +0.774 [+0.752, +0.796] | +0.966 [+0.669, +1.255] |
| PRUE baseline | correct (all): evidence for the species | 412 | 50% | +0.064 [+0.014, +0.114] | 35% | +0.321 [+0.286, +0.354] | +0.848 [+0.835, +0.860] | +4.374 [+4.137, +4.629] |

## Misclassified fields: which map each explanation follows

| model | blocks | explanation | fields | Spearman with the true species' map | with the predicted species' map | true − predicted map | the two maps with each other |
|---|---|---|---|---|---|---|---|
| TESSERA | windows | evidence for the true species | 336 | -0.038 [-0.092, +0.015] | -0.035 [-0.085, +0.018] | -0.003 [-0.058, +0.055] | +0.267 [+0.211, +0.324] |
| TESSERA | windows | evidence for the predicted species | 336 | +0.120 [+0.064, +0.173] | -0.020 [-0.067, +0.029] | +0.140 [+0.082, +0.200] | +0.267 [+0.211, +0.324] |
| TESSERA | properties | evidence for the true species | 336 | +0.047 [+0.012, +0.081] | -0.015 [-0.053, +0.024] | +0.061 [+0.017, +0.106] | +0.118 [+0.067, +0.173] |
| TESSERA | properties | evidence for the predicted species | 336 | -0.066 [-0.104, -0.029] | -0.000 [-0.039, +0.038] | -0.066 [-0.116, -0.016] | +0.118 [+0.067, +0.173] |
| PRUE baseline | windows | evidence for the true species | 348 | +0.044 [-0.011, +0.098] | -0.041 [-0.089, +0.006] | +0.085 [+0.028, +0.145] | +0.275 [+0.221, +0.325] |
| PRUE baseline | windows | evidence for the predicted species | 348 | +0.115 [+0.062, +0.166] | +0.042 [-0.008, +0.094] | +0.073 [+0.016, +0.131] | +0.275 [+0.221, +0.325] |
| PRUE baseline | properties | evidence for the true species | 348 | +0.128 [+0.087, +0.169] | -0.080 [-0.121, -0.038] | +0.209 [+0.161, +0.261] | +0.122 [+0.072, +0.175] |
| PRUE baseline | properties | evidence for the predicted species | 348 | -0.074 [-0.113, -0.034] | +0.155 [+0.117, +0.191] | -0.229 [-0.276, -0.179] | +0.122 [+0.072, +0.175] |

## Misclassified fields: counts

- TESSERA: 368 misclassified fields sampled by the stored predictions, 363 explained after one copy per parcel, 27 of them right by the explained score (left out), 336 kept; 316 of these are also wrong in the uncertainty run.
- PRUE baseline: 374 misclassified fields sampled by the stored predictions, 371 explained after one copy per parcel, 23 of them right by the explained score (left out), 348 kept; 333 of these are also wrong in the uncertainty run.
