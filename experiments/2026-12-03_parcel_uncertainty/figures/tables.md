# Tables: parcel calibration and MC-dropout uncertainty (EE_2021_rev)

## Parcels and the soft vote

| Model | test parcels | val parcels | soft = hard vote | parcel Macro-F1, hard vote (D28) | soft vote | MC mean | accuracy, soft vote |
|---|---|---|---|---|---|---|---|
| TESSERA v2 | 34,610 | 17,421 | 98.95 % | 0.6211 | 0.6234 | 0.6237 | 0.8081 |
| PRUE (baseline) | 34,610 | 17,421 | 99.07 % | 0.6290 | 0.6320 | 0.6300 | 0.8137 |

## Calibration per parcel (test; 95 % block-bootstrap intervals)

| Model | version | T | ECE | ECE, area-weighted | class-wise ECE | Brier | NLL | confidence - accuracy |
|---|---|---|---|---|---|---|---|---|
| TESSERA v2 | Uncalibrated |  | 0.0152 [0.0105, 0.0219] | 0.0475 [0.0394, 0.0559] | 0.0057 [0.0055, 0.0066] | 0.2787 [0.2621, 0.2954] | 0.6424 [0.6042, 0.6802] | -0.0145 [-0.0212, -0.0068] |
| TESSERA v2 | Temperature-scaled | 0.957 | 0.0110 [0.0080, 0.0167] | 0.0371 [0.0293, 0.0452] | 0.0056 [0.0054, 0.0065] | 0.2784 [0.2617, 0.2950] | 0.6419 [0.6034, 0.6803] | -0.0030 [-0.0096, 0.0045] |
| TESSERA v2 | MC dropout |  | 0.0235 [0.0163, 0.0307] | 0.0568 [0.0485, 0.0651] | 0.0062 [0.0059, 0.0070] | 0.2792 [0.2626, 0.2959] | 0.6435 [0.6056, 0.6816] | -0.0235 [-0.0305, -0.0154] |
| TESSERA v2 | MC dropout + temperature | 0.923 | 0.0130 [0.0089, 0.0185] | 0.0374 [0.0296, 0.0455] | 0.0058 [0.0055, 0.0067] | 0.2782 [0.2616, 0.2949] | 0.6412 [0.6027, 0.6796] | -0.0025 [-0.0092, 0.0053] |
| PRUE (baseline) | Uncalibrated |  | 0.0130 [0.0103, 0.0192] | 0.0438 [0.0352, 0.0526] | 0.0058 [0.0056, 0.0067] | 0.2745 [0.2583, 0.2906] | 0.6388 [0.6012, 0.6773] | -0.0097 [-0.0163, -0.0026] |
| PRUE (baseline) | Temperature-scaled | 0.980 | 0.0132 [0.0094, 0.0187] | 0.0389 [0.0306, 0.0479] | 0.0057 [0.0055, 0.0067] | 0.2743 [0.2581, 0.2905] | 0.6389 [0.6009, 0.6776] | -0.0044 [-0.0110, 0.0026] |
| PRUE (baseline) | MC dropout |  | 0.0186 [0.0138, 0.0252] | 0.0542 [0.0453, 0.0630] | 0.0061 [0.0058, 0.0070] | 0.2751 [0.2590, 0.2914] | 0.6404 [0.6030, 0.6789] | -0.0184 [-0.0250, -0.0114] |
| PRUE (baseline) | MC dropout + temperature | 0.948 | 0.0156 [0.0117, 0.0211] | 0.0415 [0.0328, 0.0505] | 0.0060 [0.0057, 0.0070] | 0.2746 [0.2584, 0.2909] | 0.6398 [0.6016, 0.6785] | -0.0045 [-0.0110, 0.0023] |

Class-wise ECE averages the one-against-rest calibration of all 20 class probabilities, most of them near zero for any parcel, so it stays small; the per-class picture is in the predicted-class table below.

Per labelled pixel, uncalibrated: TESSERA v2 ECE 0.0250, PRUE (baseline) ECE 0.0239.

## Calibration per predicted class and per size class (temperature-scaled)

| Model | group | parcels | mean confidence | accuracy (precision) | confidence - accuracy |
|---|---|---|---|---|---|
| TESSERA v2 | predicted pasture_meadow_grassland_grass | 19,256 | 0.875 | 0.844 | +0.032 |
| TESSERA v2 | predicted winter_common_soft_wheat | 3,060 | 0.893 | 0.895 | -0.003 |
| TESSERA v2 | predicted spring_barley | 2,523 | 0.710 | 0.742 | -0.033 |
| TESSERA v2 | predicted legumes_harvested_green | 2,437 | 0.535 | 0.515 | +0.020 |
| TESSERA v2 | predicted oats | 1,525 | 0.552 | 0.634 | -0.082 |
| TESSERA v2 | predicted winter_rapeseed_rape | 1,278 | 0.944 | 0.936 | +0.008 |
| TESSERA v2 | predicted spring_common_soft_wheat | 862 | 0.643 | 0.820 | -0.177 |
| TESSERA v2 | predicted clover | 837 | 0.537 | 0.664 | -0.127 |
| TESSERA v2 | predicted peas | 805 | 0.766 | 0.846 | -0.080 |
| TESSERA v2 | predicted winter_barley | 445 | 0.853 | 0.935 | -0.082 |
| TESSERA v2 | predicted beans | 392 | 0.735 | 0.801 | -0.066 |
| TESSERA v2 | predicted potatoes | 266 | 0.543 | 0.771 | -0.227 |
| TESSERA v2 | predicted buckwheat | 239 | 0.793 | 0.887 | -0.094 |
| TESSERA v2 | predicted spring_rapeseed_rape | 229 | 0.721 | 0.856 | -0.135 |
| TESSERA v2 | predicted rye | 211 | 0.694 | 0.891 | -0.197 |
| TESSERA v2 | predicted grain_maize_corn_popcorn | 201 | 0.890 | 0.945 | -0.055 |
| TESSERA v2 | predicted alfalfa_lucerne | 38 | 0.498 | 0.605 | -0.108 |
| TESSERA v2 | 0-0.5 ha | 4,795 | 0.756 | 0.613 | +0.142 |
| TESSERA v2 | 0.5-1 ha | 4,203 | 0.821 | 0.825 | -0.004 |
| TESSERA v2 | 1-2 ha | 5,682 | 0.828 | 0.842 | -0.014 |
| TESSERA v2 | 2-5 ha | 8,647 | 0.810 | 0.837 | -0.027 |
| TESSERA v2 | 5-10 ha | 5,786 | 0.797 | 0.834 | -0.037 |
| TESSERA v2 | > 10 ha | 5,497 | 0.813 | 0.858 | -0.044 |
| PRUE (baseline) | predicted pasture_meadow_grassland_grass | 19,374 | 0.875 | 0.841 | +0.034 |
| PRUE (baseline) | predicted winter_common_soft_wheat | 3,044 | 0.890 | 0.903 | -0.012 |
| PRUE (baseline) | predicted spring_barley | 2,467 | 0.725 | 0.786 | -0.061 |
| PRUE (baseline) | predicted legumes_harvested_green | 2,269 | 0.536 | 0.524 | +0.011 |
| PRUE (baseline) | predicted oats | 1,604 | 0.569 | 0.642 | -0.073 |
| PRUE (baseline) | predicted winter_rapeseed_rape | 1,270 | 0.948 | 0.940 | +0.008 |
| PRUE (baseline) | predicted spring_common_soft_wheat | 874 | 0.605 | 0.804 | -0.200 |
| PRUE (baseline) | predicted clover | 856 | 0.555 | 0.666 | -0.111 |
| PRUE (baseline) | predicted peas | 799 | 0.834 | 0.886 | -0.052 |
| PRUE (baseline) | predicted winter_barley | 462 | 0.864 | 0.944 | -0.080 |
| PRUE (baseline) | predicted beans | 380 | 0.733 | 0.826 | -0.093 |
| PRUE (baseline) | predicted potatoes | 289 | 0.555 | 0.768 | -0.213 |
| PRUE (baseline) | predicted buckwheat | 252 | 0.762 | 0.841 | -0.079 |
| PRUE (baseline) | predicted spring_rapeseed_rape | 207 | 0.793 | 0.899 | -0.106 |
| PRUE (baseline) | predicted rye | 206 | 0.760 | 0.942 | -0.182 |
| PRUE (baseline) | predicted grain_maize_corn_popcorn | 204 | 0.880 | 0.926 | -0.046 |
| PRUE (baseline) | predicted alfalfa_lucerne | 39 | 0.536 | 0.436 | +0.100 |
| PRUE (baseline) | 0-0.5 ha | 4,795 | 0.770 | 0.621 | +0.149 |
| PRUE (baseline) | 0.5-1 ha | 4,203 | 0.828 | 0.834 | -0.007 |
| PRUE (baseline) | 1-2 ha | 5,682 | 0.828 | 0.848 | -0.020 |
| PRUE (baseline) | 2-5 ha | 8,647 | 0.812 | 0.841 | -0.030 |
| PRUE (baseline) | 5-10 ha | 5,786 | 0.800 | 0.840 | -0.040 |
| PRUE (baseline) | > 10 ha | 5,497 | 0.816 | 0.859 | -0.043 |

## Uncertainty: finding the misclassified parcels (test)

| Model | score | AUROC, error detection | AURC (lower is better) | mean, correct | mean, misclassified |
|---|---|---|---|---|---|
| TESSERA v2 | 1 - confidence (temperature-scaled) | 0.8420 | 0.0588 | 0.1422 | 0.4172 |
| TESSERA v2 | Total entropy (MC) | 0.8359 | 0.0598 | 0.5732 | 1.308 |
| TESSERA v2 | Aleatoric (MC) | 0.8352 | 0.0600 | 0.5609 | 1.277 |
| TESSERA v2 | Epistemic, mutual information (MC) | 0.8306 | 0.0602 | 0.01225 | 0.03113 |
| TESSERA v2 | oracle | 1 | 0.0197 | | |
| PRUE (baseline) | 1 - confidence (temperature-scaled) | 0.8370 | 0.0581 | 0.141 | 0.4077 |
| PRUE (baseline) | Total entropy (MC) | 0.8310 | 0.0593 | 0.5494 | 1.257 |
| PRUE (baseline) | Aleatoric (MC) | 0.8305 | 0.0594 | 0.536 | 1.222 |
| PRUE (baseline) | Epistemic, mutual information (MC) | 0.8129 | 0.0628 | 0.01345 | 0.03489 |
| PRUE (baseline) | oracle | 1 | 0.0185 | | |

## MC passes needed (epistemic uncertainty against 50 passes)

| Model | passes | Spearman | mean abs. difference / mean |
|---|---|---|---|
| TESSERA v2 | 5 | 0.9380 | 0.2933 |
| TESSERA v2 | 10 | 0.9735 | 0.1909 |
| TESSERA v2 | 20 | 0.9835 | 0.1178 |
| TESSERA v2 | 30 | 0.9922 | 0.0740 |
| PRUE (baseline) | 5 | 0.9185 | 0.3434 |
| PRUE (baseline) | 10 | 0.9661 | 0.2218 |
| PRUE (baseline) | 20 | 0.9861 | 0.1307 |
| PRUE (baseline) | 30 | 0.9921 | 0.0842 |

## The two MC variants (epistemic uncertainty per parcel)

| Model | variant | median | mean | AUROC, error detection |
|---|---|---|---|---|
| TESSERA v2 | shared mask per pass | 0.00969 | 0.0159 | 0.8306 |
| TESSERA v2 | independent mask per pixel | 0.000207 | 0.00123 | 0.7141 |
| PRUE (baseline) | shared mask per pass | 0.009 | 0.0174 | 0.8129 |
| PRUE (baseline) | independent mask per pixel | 0.000207 | 0.00121 | 0.7157 |
