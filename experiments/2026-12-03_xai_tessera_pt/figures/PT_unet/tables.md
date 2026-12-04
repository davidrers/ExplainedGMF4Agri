### Fields

465 explained, 250 also right by the explained score; 235 compared, in 9 species

### Checks per chip (largest SHAP efficiency gap; median IG completeness error)

| chips | SHAP months, largest gap | SHAP groups, largest gap | IG completeness, median over chips | seconds per field |
|---|---|---|---|---|
| 73 | 0.0000 | 0.0000 | 0.0028 | 16.5280 |

### Verdict per species (consensus of the methods; 95 % intervals over fields). agrees: the block ranking follows the species' own map more than the other species' maps (interval of the difference above 0) and the top block is a main cue for half the fields or more; partly: one of the two

| species | level | fields | verdict | hit | chance | hit, other maps | Spearman (median) | Spearman own - other |
|---|---|---|---|---|---|---|---|---|
| grassland | window | 34 | partly | 0.44 [0.29, 0.62] | 0.20 | 0.21 | 0.66 | +0.43 [+0.32, +0.54] |
| grassland | property | 34 | does not agree | 0.24 [0.12, 0.38] | 0.12 | 0.33 | 0.06 | -0.15 [-0.30, +0.00] |
| grassland | cell | 34 | does not agree | 0.32 [0.18, 0.47] | 0.03 | 0.08 | 0.12 | +0.03 [-0.04, +0.10] |
| olive | window | 27 | does not agree | 0.44 [0.26, 0.63] | 0.20 | 0.22 | 0.03 | +0.08 [-0.10, +0.23] |
| olive | property | 27 | partly | 0.81 [0.67, 0.93] | 0.38 | 0.43 | 0.02 | +0.04 [-0.05, +0.13] |
| olive | cell | 27 | partly | 0.33 [0.15, 0.52] | 0.04 | 0.00 | 0.16 | +0.17 [+0.05, +0.28] |
| wheat | window | 20 | agrees | 0.85 [0.65, 1.00] | 0.10 | 0.26 | 0.60 | +0.63 [+0.57, +0.69] |
| wheat | property | 20 | partly | 0.40 [0.20, 0.60] | 0.12 | 0.42 | 0.42 | +0.25 [+0.13, +0.36] |
| wheat | cell | 20 | agrees | 0.55 [0.35, 0.75] | 0.01 | 0.17 | 0.34 | +0.22 [+0.17, +0.26] |
| oats | window | 17 | agrees | 0.94 [0.82, 1.00] | 0.30 | 0.14 | 0.39 | +0.46 [+0.36, +0.56] |
| oats | property | 17 | partly | 0.24 [0.06, 0.47] | 0.25 | 0.32 | 0.50 | +0.36 [+0.25, +0.45] |
| oats | cell | 17 | agrees | 0.53 [0.29, 0.76] | 0.05 | 0.13 | 0.17 | +0.06 [+0.04, +0.09] |
| orchards | window | 27 | partly | 0.44 [0.26, 0.63] | 0.20 | 0.21 | 0.38 | +0.32 [+0.13, +0.48] |
| orchards | property | 27 | does not agree | 0.00 [0.00, 0.00] | 0.12 | 0.41 | -0.19 | -0.28 [-0.39, -0.16] |
| orchards | cell | 27 | does not agree | 0.04 [0.00, 0.11] | 0.03 | 0.05 | -0.05 | -0.02 [-0.06, +0.04] |
| maize | window | 36 | partly | 0.17 [0.06, 0.31] | 0.10 | 0.34 | 0.71 | +0.57 [+0.50, +0.64] |
| maize | property | 36 | agrees | 1.00 [1.00, 1.00] | 0.62 | 0.26 | 0.58 | +0.61 [+0.54, +0.66] |
| maize | cell | 36 | agrees | 0.50 [0.33, 0.67] | 0.06 | 0.17 | 0.43 | +0.48 [+0.43, +0.53] |
| vineyards | window | 38 | agrees | 0.55 [0.39, 0.71] | 0.20 | 0.22 | 0.57 | +0.72 [+0.61, +0.82] |
| vineyards | property | 38 | does not agree | 0.03 [0.00, 0.08] | 0.12 | 0.36 | 0.03 | +0.02 [-0.09, +0.12] |
| vineyards | cell | 38 | partly | 0.11 [0.03, 0.21] | 0.03 | 0.00 | 0.17 | +0.14 [+0.11, +0.17] |
| vegetables | window | 24 | partly | 0.42 [0.21, 0.62] | 0.10 | 0.23 | 0.58 | +0.36 [+0.27, +0.45] |
| vegetables | property | 24 | does not agree | 0.04 [0.00, 0.12] | 0.25 | 0.23 | -0.02 | -0.00 [-0.08, +0.07] |
| vegetables | cell | 24 | partly | 0.00 [0.00, 0.00] | 0.03 | 0.07 | 0.24 | +0.20 [+0.16, +0.25] |
| barley | window | 12 | agrees | 0.92 [0.75, 1.00] | 0.40 | 0.23 | 0.41 | +0.30 [+0.07, +0.48] |
| barley | property | 12 | agrees | 1.00 [1.00, 1.00] | 0.50 | 0.38 | 0.54 | +0.43 [+0.24, +0.60] |
| barley | cell | 12 | partly | 0.42 [0.17, 0.67] | 0.09 | 0.17 | 0.36 | +0.22 [+0.17, +0.28] |

### The same verdict rule for each method (in brackets: share of fields whose top block is a main cue; chance, the share of the blocks that are main cues; * = the hit is within 5 points of chance). SHAP (groups) ranks the 6 band groups only, with the main cues re-ranked among them

| species | window: Occlusion | window: SHAP | window: IG | property: Occlusion | property: IG | property: SHAP (groups) | cell: Occlusion | cell: IG |
|---|---|---|---|---|---|---|---|---|
| grassland | partly (44%; 20%) | partly (44%; 20%) | partly (41%; 20%) | no (32%; 12%) | no (35%; 12%) | no (35%; 17%) | partly (18%; 2%) | no (38%; 2%) |
| olive | no (22%; 20%) | no (41%; 20%) | no (37%; 20%) | partly (81%; 38%) | partly (78%; 38%) | agrees (89%; 50%) | partly (37%; 4%) | partly (41%; 4%) |
| wheat | agrees (80%; 10%) | agrees (75%; 10%) | agrees (85%; 10%) | partly (30%; 12%) | agrees (50%; 12%) | agrees (60%; 17%) | partly (40%; 1%) | agrees (65%; 1%) |
| oats | agrees (88%; 30%) | agrees (94%; 30%) | agrees (94%; 30%) | partly (12%; 25%) | partly (18%; 25%) | partly (29%; 17%) | partly (29%; 5%) | agrees (59%; 5%) |
| orchards | partly (44%; 20%) | partly (37%; 20%) | partly (33%; 20%) | no (0%; 12%) | no (4%; 12%) | no (0%; 17%) | no (0%; 2%) | no (4%; 2%) |
| maize | partly (28%; 10%) | partly (25%; 10%) | partly (19%; 10%) | agrees (100%; 62%) | agrees (94%; 62%) | agrees (100%; 50%) | agrees (61%; 6%) | agrees (61%; 6%) |
| vineyards | agrees (58%; 20%) | partly (45%; 20%) | agrees (53%; 20%) | no (5%; 12%) | no (5%; 12%) | no (8%; 17%) | partly (16%; 2%) | partly (5%; 2%) |
| vegetables | partly (25%; 10%) | partly (46%; 10%) | partly (46%; 10%) | no (4%; 25%) | no (8%; 25%) | no (17%; 33%) | partly (17%; 2%) | partly (0%; 2%) |
| barley | agrees (83%; 40%) | agrees (83%; 40%) | agrees (75%; 40%) | agrees (92%; 50%) | partly (92%; 50%) | agrees (75%; 50%) | partly (0%; 9%) | agrees (75%; 9%) |

### Every method, pooled over species (hit: share of fields whose top block is a main cue; diffuse: top block under 10 % of the field's total effect)

| level | method | fields | hit | hit, other maps | Spearman (median) | own - other (mean) | AUC gap (median) | diffuse |
|---|---|---|---|---|---|---|---|---|
| window | Consensus | 235.00 | 0.51 | 0.24 | 0.55 | 0.45 | 0.01 | 0.00 |
| window | Occlusion | 235.00 | 0.48 | 0.23 | 0.55 | 0.43 | 0.03 | 0.09 |
| window | SHAP | 235.00 | 0.49 | 0.23 | 0.56 | 0.44 | 0.02 | 0.00 |
| window | IG | 235.00 | 0.48 | 0.23 | 0.53 | 0.42 | 0.03 | 0.00 |
| property | Consensus | 235.00 | 0.39 | 0.34 | 0.14 | 0.11 | 0.03 | 0.00 |
| property | Occlusion | 235.00 | 0.39 | 0.35 | 0.17 | 0.09 | 0.03 | 0.11 |
| property | IG | 235.00 | 0.41 | 0.34 | 0.14 | 0.13 | 0.02 | 0.00 |
| property | SHAP (groups) | 235.00 | 0.45 | 0.35 | 0.20 | 0.16 | 0.02 | 0.00 |
| cell | Consensus | 235.00 | 0.29 | 0.09 | 0.21 | 0.17 | 0.05 | 0.00 |
| cell | Occlusion | 235.00 | 0.26 | 0.09 | 0.20 | 0.17 | 0.06 | 0.19 |
| cell | IG | 235.00 | 0.34 | 0.09 | 0.18 | 0.15 | 0.04 | 0.00 |

### Every method per species

| level | method | species | fields | hit | hit, other maps | Spearman (median) | own - other (mean) | AUC gap (median) | diffuse |
|---|---|---|---|---|---|---|---|---|---|
| window | Consensus | vegetables | 24.00 | 0.42 | 0.23 | 0.58 | 0.36 | 0.03 | 0.00 |
| window | Occlusion | vegetables | 24.00 | 0.25 | 0.23 | 0.56 | 0.36 | 0.03 | 0.12 |
| window | SHAP | vegetables | 24.00 | 0.46 | 0.23 | 0.58 | 0.40 | 0.03 | 0.00 |
| window | IG | vegetables | 24.00 | 0.46 | 0.23 | 0.57 | 0.33 | 0.03 | 0.00 |
| property | Consensus | vegetables | 24.00 | 0.04 | 0.23 | -0.02 | -0.00 | 0.03 | 0.00 |
| property | Occlusion | vegetables | 24.00 | 0.04 | 0.23 | 0.01 | -0.01 | 0.03 | 0.29 |
| property | IG | vegetables | 24.00 | 0.08 | 0.22 | 0.02 | 0.07 | 0.03 | 0.00 |
| property | SHAP (groups) | vegetables | 24.00 | 0.17 | 0.21 | 0.09 | 0.08 | 0.02 | 0.00 |
| cell | Consensus | vegetables | 24.00 | 0.00 | 0.07 | 0.24 | 0.20 | 0.06 | 0.00 |
| cell | Occlusion | vegetables | 24.00 | 0.17 | 0.14 | 0.18 | 0.16 | 0.04 | 0.46 |
| cell | IG | vegetables | 24.00 | 0.00 | 0.08 | 0.26 | 0.22 | 0.08 | 0.00 |
| window | Consensus | maize | 36.00 | 0.17 | 0.34 | 0.71 | 0.57 | 0.03 | 0.00 |
| window | Occlusion | maize | 36.00 | 0.28 | 0.33 | 0.73 | 0.59 | 0.03 | 0.00 |
| window | SHAP | maize | 36.00 | 0.25 | 0.33 | 0.71 | 0.59 | 0.03 | 0.00 |
| window | IG | maize | 36.00 | 0.19 | 0.33 | 0.68 | 0.55 | 0.03 | 0.00 |
| property | Consensus | maize | 36.00 | 1.00 | 0.26 | 0.58 | 0.61 | 0.01 | 0.00 |
| property | Occlusion | maize | 36.00 | 1.00 | 0.45 | 0.55 | 0.51 | 0.01 | 0.00 |
| property | IG | maize | 36.00 | 0.94 | 0.24 | 0.48 | 0.53 | 0.01 | 0.00 |
| property | SHAP (groups) | maize | 36.00 | 1.00 | 0.39 | 0.60 | 0.66 | 0.00 | 0.00 |
| cell | Consensus | maize | 36.00 | 0.50 | 0.17 | 0.43 | 0.48 | 0.02 | 0.00 |
| cell | Occlusion | maize | 36.00 | 0.61 | 0.26 | 0.42 | 0.44 | 0.01 | 0.00 |
| cell | IG | maize | 36.00 | 0.61 | 0.13 | 0.37 | 0.42 | 0.01 | 0.00 |
| window | Consensus | grassland | 34.00 | 0.44 | 0.21 | 0.66 | 0.43 | 0.03 | 0.00 |
| window | Occlusion | grassland | 34.00 | 0.44 | 0.19 | 0.73 | 0.48 | 0.03 | 0.06 |
| window | SHAP | grassland | 34.00 | 0.44 | 0.21 | 0.57 | 0.38 | 0.03 | 0.00 |
| window | IG | grassland | 34.00 | 0.41 | 0.22 | 0.38 | 0.33 | 0.03 | 0.00 |
| property | Consensus | grassland | 34.00 | 0.24 | 0.33 | 0.06 | -0.15 | 0.05 | 0.00 |
| property | Occlusion | grassland | 34.00 | 0.32 | 0.35 | 0.07 | -0.08 | 0.05 | 0.12 |
| property | IG | grassland | 34.00 | 0.35 | 0.38 | -0.14 | -0.19 | 0.05 | 0.00 |
| property | SHAP (groups) | grassland | 34.00 | 0.35 | 0.39 | -0.06 | -0.26 | 0.09 | 0.00 |
| cell | Consensus | grassland | 34.00 | 0.32 | 0.08 | 0.12 | 0.03 | 0.16 | 0.00 |
| cell | Occlusion | grassland | 34.00 | 0.18 | 0.08 | 0.11 | 0.09 | 0.16 | 0.26 |
| cell | IG | grassland | 34.00 | 0.38 | 0.13 | 0.06 | -0.03 | 0.13 | 0.00 |
| window | Consensus | wheat | 20.00 | 0.85 | 0.26 | 0.60 | 0.63 | 0.00 | 0.00 |
| window | Occlusion | wheat | 20.00 | 0.80 | 0.22 | 0.64 | 0.60 | 0.00 | 0.45 |
| window | SHAP | wheat | 20.00 | 0.75 | 0.26 | 0.61 | 0.63 | 0.00 | 0.00 |
| window | IG | wheat | 20.00 | 0.85 | 0.26 | 0.62 | 0.58 | 0.00 | 0.00 |
| property | Consensus | wheat | 20.00 | 0.40 | 0.42 | 0.42 | 0.25 | 0.02 | 0.00 |
| property | Occlusion | wheat | 20.00 | 0.30 | 0.33 | 0.27 | 0.16 | 0.02 | 0.40 |
| property | IG | wheat | 20.00 | 0.50 | 0.39 | 0.39 | 0.31 | 0.01 | 0.00 |
| property | SHAP (groups) | wheat | 20.00 | 0.60 | 0.33 | 0.37 | 0.27 | 0.00 | 0.00 |
| cell | Consensus | wheat | 20.00 | 0.55 | 0.17 | 0.34 | 0.22 | 0.00 | 0.00 |
| cell | Occlusion | wheat | 20.00 | 0.40 | 0.12 | 0.35 | 0.25 | 0.05 | 0.55 |
| cell | IG | wheat | 20.00 | 0.65 | 0.20 | 0.22 | 0.15 | 0.00 | 0.00 |
| window | Consensus | vineyards | 38.00 | 0.55 | 0.22 | 0.57 | 0.72 | 0.01 | 0.00 |
| window | Occlusion | vineyards | 38.00 | 0.58 | 0.22 | 0.54 | 0.56 | 0.01 | 0.08 |
| window | SHAP | vineyards | 38.00 | 0.45 | 0.22 | 0.59 | 0.71 | 0.04 | 0.00 |
| window | IG | vineyards | 38.00 | 0.53 | 0.21 | 0.59 | 0.76 | 0.01 | 0.00 |
| property | Consensus | vineyards | 38.00 | 0.03 | 0.36 | 0.03 | 0.02 | 0.05 | 0.00 |
| property | Occlusion | vineyards | 38.00 | 0.05 | 0.33 | 0.08 | 0.05 | 0.05 | 0.13 |
| property | IG | vineyards | 38.00 | 0.05 | 0.36 | -0.04 | -0.01 | 0.05 | 0.00 |
| property | SHAP (groups) | vineyards | 38.00 | 0.08 | 0.35 | -0.03 | 0.01 | 0.05 | 0.00 |
| cell | Consensus | vineyards | 38.00 | 0.11 | 0.00 | 0.17 | 0.14 | 0.13 | 0.00 |
| cell | Occlusion | vineyards | 38.00 | 0.16 | 0.00 | 0.19 | 0.16 | 0.13 | 0.13 |
| cell | IG | vineyards | 38.00 | 0.05 | 0.00 | 0.13 | 0.11 | 0.13 | 0.00 |
| window | Consensus | barley | 12.00 | 0.92 | 0.23 | 0.41 | 0.30 | 0.00 | 0.00 |
| window | Occlusion | barley | 12.00 | 0.83 | 0.22 | 0.43 | 0.29 | 0.00 | 0.17 |
| window | SHAP | barley | 12.00 | 0.83 | 0.22 | 0.47 | 0.34 | 0.00 | 0.00 |
| window | IG | barley | 12.00 | 0.75 | 0.27 | 0.30 | 0.22 | 0.00 | 0.00 |
| property | Consensus | barley | 12.00 | 1.00 | 0.38 | 0.54 | 0.43 | 0.00 | 0.00 |
| property | Occlusion | barley | 12.00 | 0.92 | 0.22 | 0.65 | 0.59 | 0.00 | 0.17 |
| property | IG | barley | 12.00 | 0.92 | 0.33 | 0.21 | 0.16 | 0.00 | 0.00 |
| property | SHAP (groups) | barley | 12.00 | 0.75 | 0.28 | 0.37 | 0.32 | 0.01 | 0.00 |
| cell | Consensus | barley | 12.00 | 0.42 | 0.17 | 0.36 | 0.22 | 0.06 | 0.00 |
| cell | Occlusion | barley | 12.00 | 0.00 | 0.07 | 0.39 | 0.28 | 0.06 | 0.42 |
| cell | IG | barley | 12.00 | 0.75 | 0.24 | 0.21 | 0.12 | 0.02 | 0.00 |
| window | Consensus | oats | 17.00 | 0.94 | 0.14 | 0.39 | 0.46 | 0.01 | 0.00 |
| window | Occlusion | oats | 17.00 | 0.88 | 0.21 | 0.50 | 0.47 | 0.00 | 0.06 |
| window | SHAP | oats | 17.00 | 0.94 | 0.12 | 0.35 | 0.44 | 0.01 | 0.00 |
| window | IG | oats | 17.00 | 0.94 | 0.14 | 0.41 | 0.43 | 0.01 | 0.00 |
| property | Consensus | oats | 17.00 | 0.24 | 0.32 | 0.50 | 0.36 | 0.02 | 0.00 |
| property | Occlusion | oats | 17.00 | 0.12 | 0.29 | 0.29 | 0.14 | 0.04 | 0.00 |
| property | IG | oats | 17.00 | 0.18 | 0.29 | 0.62 | 0.51 | 0.02 | 0.00 |
| property | SHAP (groups) | oats | 17.00 | 0.29 | 0.29 | 0.66 | 0.51 | 0.02 | 0.00 |
| cell | Consensus | oats | 17.00 | 0.53 | 0.13 | 0.17 | 0.06 | 0.01 | 0.00 |
| cell | Occlusion | oats | 17.00 | 0.29 | 0.08 | 0.10 | 0.04 | 0.12 | 0.24 |
| cell | IG | oats | 17.00 | 0.59 | 0.14 | 0.21 | 0.08 | 0.00 | 0.00 |
| window | Consensus | orchards | 27.00 | 0.44 | 0.21 | 0.38 | 0.32 | 0.03 | 0.00 |
| window | Occlusion | orchards | 27.00 | 0.44 | 0.21 | 0.42 | 0.26 | 0.03 | 0.00 |
| window | SHAP | orchards | 27.00 | 0.37 | 0.23 | 0.36 | 0.32 | 0.05 | 0.00 |
| window | IG | orchards | 27.00 | 0.33 | 0.20 | 0.31 | 0.33 | 0.05 | 0.00 |
| property | Consensus | orchards | 27.00 | 0.00 | 0.41 | -0.19 | -0.28 | 0.14 | 0.00 |
| property | Occlusion | orchards | 27.00 | 0.00 | 0.42 | -0.17 | -0.38 | 0.14 | 0.00 |
| property | IG | orchards | 27.00 | 0.04 | 0.41 | -0.05 | -0.04 | 0.14 | 0.00 |
| property | SHAP (groups) | orchards | 27.00 | 0.00 | 0.36 | 0.03 | -0.08 | 0.14 | 0.00 |
| cell | Consensus | orchards | 27.00 | 0.04 | 0.05 | -0.05 | -0.02 | 0.19 | 0.00 |
| cell | Occlusion | orchards | 27.00 | 0.00 | 0.03 | -0.08 | -0.06 | 0.19 | 0.00 |
| cell | IG | orchards | 27.00 | 0.04 | 0.05 | -0.03 | 0.03 | 0.19 | 0.00 |
| window | Consensus | olive | 27.00 | 0.44 | 0.22 | 0.03 | 0.08 | 0.02 | 0.00 |
| window | Occlusion | olive | 27.00 | 0.22 | 0.24 | 0.18 | 0.09 | 0.03 | 0.00 |
| window | SHAP | olive | 27.00 | 0.41 | 0.23 | 0.02 | 0.02 | 0.03 | 0.00 |
| window | IG | olive | 27.00 | 0.37 | 0.23 | -0.04 | 0.03 | 0.03 | 0.00 |
| property | Consensus | olive | 27.00 | 0.81 | 0.43 | 0.02 | 0.04 | 0.01 | 0.00 |
| property | Occlusion | olive | 27.00 | 0.81 | 0.43 | 0.00 | 0.04 | 0.01 | 0.00 |
| property | IG | olive | 27.00 | 0.78 | 0.42 | 0.05 | 0.05 | 0.01 | 0.00 |
| property | SHAP (groups) | olive | 27.00 | 0.89 | 0.42 | 0.20 | 0.20 | 0.01 | 0.00 |
| cell | Consensus | olive | 27.00 | 0.33 | 0.00 | 0.16 | 0.17 | 0.04 | 0.00 |
| cell | Occlusion | olive | 27.00 | 0.37 | 0.00 | 0.17 | 0.16 | 0.04 | 0.00 |
| cell | IG | olive | 27.00 | 0.41 | 0.00 | 0.16 | 0.15 | 0.04 | 0.00 |

### Only predictions with p >= 0.95

| level | method | fields | hit | hit, other maps | Spearman (median) | own - other (mean) | AUC gap (median) | diffuse |
|---|---|---|---|---|---|---|---|---|
| window | Consensus | 12.00 | 0.42 | 0.20 | 0.47 | 0.49 | 0.03 | 0.00 |
| window | Occlusion | 12.00 | 0.25 | 0.18 | 0.61 | 0.58 | 0.03 | 0.17 |
| window | SHAP | 12.00 | 0.50 | 0.21 | 0.23 | 0.35 | 0.02 | 0.00 |
| window | IG | 12.00 | 0.42 | 0.20 | 0.32 | 0.33 | 0.03 | 0.00 |
| property | Consensus | 12.00 | 0.50 | 0.43 | 0.02 | -0.14 | 0.03 | 0.00 |
| property | Occlusion | 12.00 | 0.58 | 0.45 | 0.07 | -0.11 | 0.01 | 0.25 |
| property | IG | 12.00 | 0.50 | 0.42 | 0.04 | -0.15 | 0.03 | 0.00 |
| property | SHAP (groups) | 12.00 | 0.58 | 0.42 | -0.14 | -0.21 | 0.01 | 0.00 |
| cell | Consensus | 12.00 | 0.25 | 0.02 | 0.18 | 0.18 | 0.05 | 0.00 |
| cell | Occlusion | 12.00 | 0.17 | 0.04 | 0.23 | 0.23 | 0.05 | 0.42 |
| cell | IG | 12.00 | 0.33 | 0.08 | 0.13 | 0.10 | 0.05 | 0.00 |

### Model level: each species' mean explanation

| species | level | method | top block | hit | Spearman | Spearman, other maps |
|---|---|---|---|---|---|---|
| grassland | window | Consensus | Jun-Aug | 1.00 | 0.92 | 0.16 |
| grassland | window | Occlusion | Jun-Aug | 1.00 | 0.83 | 0.20 |
| grassland | window | SHAP | Aug-Oct | 0.00 | 0.94 | 0.13 |
| grassland | window | IG | Aug-Oct | 0.00 | 0.78 | 0.11 |
| grassland | property | Consensus | VV | 0.00 | -0.12 | 0.25 |
| grassland | property | Occlusion | Visible | 0.00 | 0.50 | 0.11 |
| grassland | property | IG | Red-edge | 1.00 | -0.02 | 0.23 |
| grassland | property | SHAP (groups) | SWIR | 0.00 | -0.20 | 0.29 |
| grassland | cell | Consensus | Jun-Aug Red-edge | 1.00 | 0.28 | 0.19 |
| grassland | cell | Occlusion | Apr-Jun SWIR | 0.00 | 0.39 | 0.06 |
| grassland | cell | IG | Jul-Sep Red-edge | 1.00 | 0.06 | 0.26 |
| olive | window | Consensus | Oct-Dec | 1.00 | -0.02 | 0.01 |
| olive | window | Occlusion | Sep-Nov | 0.00 | 0.16 | 0.09 |
| olive | window | SHAP | Oct-Dec | 1.00 | -0.05 | 0.05 |
| olive | window | IG | Oct-Dec | 1.00 | -0.08 | 0.04 |
| olive | property | Consensus | Red-edge | 1.00 | 0.07 | 0.06 |
| olive | property | Occlusion | Red-edge | 1.00 | 0.14 | 0.17 |
| olive | property | IG | Red-edge | 1.00 | 0.17 | 0.04 |
| olive | property | SHAP (groups) | Red-edge | 1.00 | 0.26 | 0.14 |
| olive | cell | Consensus | Sep-Nov Red-edge | 0.00 | 0.29 | -0.02 |
| olive | cell | Occlusion | Sep-Nov Red-edge | 0.00 | 0.21 | 0.06 |
| olive | cell | IG | Sep-Nov Red-edge | 0.00 | 0.20 | -0.02 |
| wheat | window | Consensus | Mar-May | 1.00 | 0.77 | 0.02 |
| wheat | window | Occlusion | Mar-May | 1.00 | 0.81 | 0.06 |
| wheat | window | SHAP | Mar-May | 1.00 | 0.83 | 0.03 |
| wheat | window | IG | Mar-May | 1.00 | 0.76 | 0.03 |
| wheat | property | Consensus | VV | 1.00 | 0.67 | 0.16 |
| wheat | property | Occlusion | Visible | 0.00 | 0.19 | 0.11 |
| wheat | property | IG | VV | 1.00 | 0.38 | 0.04 |
| wheat | property | SHAP (groups) | VV | 1.00 | 0.43 | 0.11 |
| wheat | cell | Consensus | Mar-May VV | 1.00 | 0.42 | 0.12 |
| wheat | cell | Occlusion | Mar-May VV | 1.00 | 0.46 | 0.11 |
| wheat | cell | IG | Mar-May VV | 1.00 | 0.26 | 0.08 |
| oats | window | Consensus | Mar-May | 1.00 | 0.47 | -0.07 |
| oats | window | Occlusion | Mar-May | 1.00 | 0.58 | -0.03 |
| oats | window | SHAP | Feb-Apr | 1.00 | 0.37 | -0.12 |
| oats | window | IG | Feb-Apr | 1.00 | 0.26 | -0.13 |
| oats | property | Consensus | SWIR | 0.00 | 0.71 | 0.16 |
| oats | property | Occlusion | Visible | 0.00 | 0.14 | 0.16 |
| oats | property | IG | SWIR | 0.00 | 0.83 | 0.12 |
| oats | property | SHAP (groups) | SWIR | 0.00 | 0.83 | 0.18 |
| oats | cell | Consensus | Mar-May VV | 1.00 | 0.19 | 0.14 |
| oats | cell | Occlusion | Oct-Dec Visible | 0.00 | 0.16 | 0.12 |
| oats | cell | IG | Mar-May VV | 1.00 | 0.20 | 0.14 |
| orchards | window | Consensus | Apr-Jun | 1.00 | 0.65 | -0.07 |
| orchards | window | Occlusion | Apr-Jun | 1.00 | 0.76 | 0.16 |
| orchards | window | SHAP | Oct-Dec | 0.00 | 0.65 | -0.05 |
| orchards | window | IG | Oct-Dec | 0.00 | 0.62 | -0.11 |
| orchards | property | Consensus | Red-edge | 0.00 | -0.12 | 0.25 |
| orchards | property | Occlusion | Red-edge | 0.00 | -0.24 | 0.24 |
| orchards | property | IG | SWIR | 0.00 | 0.14 | 0.22 |
| orchards | property | SHAP (groups) | Visible | 0.00 | 0.09 | 0.25 |
| orchards | cell | Consensus | Feb-Apr NDVI | 0.00 | -0.02 | -0.03 |
| orchards | cell | Occlusion | Sep-Nov Visible | 0.00 | -0.11 | 0.05 |
| orchards | cell | IG | Apr-Jun SWIR | 0.00 | 0.06 | -0.05 |
| maize | window | Consensus | Jun-Aug | 0.00 | 0.68 | 0.21 |
| maize | window | Occlusion | Jun-Aug | 0.00 | 0.64 | 0.19 |
| maize | window | SHAP | Jun-Aug | 0.00 | 0.68 | 0.21 |
| maize | window | IG | Jun-Aug | 0.00 | 0.66 | 0.16 |
| maize | property | Consensus | Visible | 1.00 | 0.62 | -0.09 |
| maize | property | Occlusion | Red-edge | 1.00 | 0.62 | -0.05 |
| maize | property | IG | Visible | 1.00 | 0.52 | -0.09 |
| maize | property | SHAP (groups) | Red-edge | 1.00 | 0.60 | -0.08 |
| maize | cell | Consensus | Jun-Aug Visible | 0.00 | 0.46 | -0.11 |
| maize | cell | Occlusion | Jul-Sep Red-edge | 1.00 | 0.51 | -0.05 |
| maize | cell | IG | Jul-Sep Visible | 1.00 | 0.42 | -0.11 |
| vineyards | window | Consensus | Sep-Nov | 1.00 | 0.83 | -0.22 |
| vineyards | window | Occlusion | Sep-Nov | 1.00 | 0.66 | -0.08 |
| vineyards | window | SHAP | Sep-Nov | 1.00 | 0.84 | -0.27 |
| vineyards | window | IG | Sep-Nov | 1.00 | 0.84 | -0.27 |
| vineyards | property | Consensus | Visible | 0.00 | -0.10 | -0.04 |
| vineyards | property | Occlusion | Visible | 0.00 | -0.45 | 0.01 |
| vineyards | property | IG | Visible | 0.00 | -0.10 | -0.08 |
| vineyards | property | SHAP (groups) | Visible | 0.00 | 0.09 | -0.06 |
| vineyards | cell | Consensus | Sep-Nov VH | 1.00 | 0.25 | 0.04 |
| vineyards | cell | Occlusion | Sep-Nov Visible | 0.00 | 0.25 | 0.05 |
| vineyards | cell | IG | Sep-Nov Visible | 0.00 | 0.15 | -0.02 |
| vegetables | window | Consensus | Jun-Aug | 1.00 | 0.65 | 0.23 |
| vegetables | window | Occlusion | Jul-Sep | 0.00 | 0.66 | 0.22 |
| vegetables | window | SHAP | Jun-Aug | 1.00 | 0.62 | 0.22 |
| vegetables | window | IG | Jun-Aug | 1.00 | 0.62 | 0.22 |
| vegetables | property | Consensus | NDVI | 0.00 | 0.02 | -0.09 |
| vegetables | property | Occlusion | Visible | 0.00 | 0.02 | -0.03 |
| vegetables | property | IG | NDVI | 0.00 | 0.02 | -0.09 |
| vegetables | property | SHAP (groups) | Visible | 0.00 | -0.09 | -0.05 |
| vegetables | cell | Consensus | Mar-May NDVI | 0.00 | 0.38 | 0.04 |
| vegetables | cell | Occlusion | Jul-Sep Red-edge | 0.00 | 0.29 | 0.10 |
| vegetables | cell | IG | Jul-Sep Red-edge | 0.00 | 0.34 | 0.04 |
| barley | window | Consensus | Jul-Sep | 1.00 | 0.45 | 0.08 |
| barley | window | Occlusion | Jul-Sep | 1.00 | 0.53 | 0.05 |
| barley | window | SHAP | Jul-Sep | 1.00 | 0.58 | 0.08 |
| barley | window | IG | Jul-Sep | 1.00 | 0.58 | 0.08 |
| barley | property | Consensus | Red-edge | 1.00 | 0.71 | 0.04 |
| barley | property | Occlusion | Visible | 1.00 | 0.79 | 0.06 |
| barley | property | IG | Red-edge | 1.00 | 0.45 | 0.10 |
| barley | property | SHAP (groups) | Red-edge | 1.00 | 0.77 | 0.14 |
| barley | cell | Consensus | Jun-Aug Red-edge | 1.00 | 0.50 | 0.18 |
| barley | cell | Occlusion | Aug-Oct Visible | 0.00 | 0.54 | 0.16 |
| barley | cell | IG | Jun-Aug Red-edge | 1.00 | 0.27 | 0.14 |

### Context: occlusion of the field's own pixels against the whole chip (TESSERA's first run: largest window fall 2.65 against 2.75, ranking Spearman 0.99)

| species | level | largest fall, field only (median) | largest fall, whole chip (median) | share (field / chip, median) | same top block | ranking Spearman (median) |
|---|---|---|---|---|---|---|
| grassland | window | 0.59 | 1.30 | 0.54 | 0.68 | 0.87 |
| grassland | property | 0.43 | 1.08 | 0.60 | 0.82 | 0.85 |
| olive | window | 0.75 | 1.06 | 0.68 | 0.70 | 0.94 |
| olive | property | 1.89 | 2.92 | 0.88 | 0.81 | 0.93 |
| wheat | window | 0.43 | 0.68 | 0.65 | 0.80 | 0.91 |
| wheat | property | 0.49 | 0.66 | 0.69 | 0.65 | 0.94 |
| oats | window | 0.69 | 1.06 | 0.63 | 0.88 | 0.94 |
| oats | property | 0.57 | 0.85 | 0.74 | 0.76 | 0.95 |
| orchards | window | 0.98 | 1.27 | 0.81 | 0.63 | 0.94 |
| orchards | property | 1.84 | 2.47 | 0.84 | 0.67 | 0.95 |
| maize | window | 3.42 | 4.51 | 0.81 | 0.94 | 0.96 |
| maize | property | 1.47 | 2.13 | 0.76 | 0.86 | 0.98 |
| vineyards | window | 1.00 | 1.61 | 0.77 | 0.76 | 0.95 |
| vineyards | property | 1.03 | 1.55 | 0.64 | 0.84 | 0.98 |
| vegetables | window | 1.37 | 2.48 | 0.66 | 0.67 | 0.92 |
| vegetables | property | 0.62 | 1.00 | 0.56 | 0.75 | 0.90 |
| barley | window | 1.48 | 1.94 | 0.75 | 0.75 | 0.98 |
| barley | property | 2.98 | 3.41 | 0.82 | 0.92 | 0.98 |

### The atmospheric bands (B01, B09; not in the AUC map)

| SHAP share of the band-group game, median | occlusion fall when hidden all year, median |
|---|---|
| 0.05 | -0.00 |

### The Portuguese AUC map on the blocks (main = within 0.02 of the best)

| species | best cell | main windows | main properties | main cells | best NDVI | best EVI | best NDMI |
|---|---|---|---|---|---|---|---|
| grassland | Jul-Sep Red-edge (0.80) | Jun-Aug, Jul-Sep | Red-edge | 2 | 0.68 | 0.59 | 0.66 |
| olive | Oct-Dec SWIR (0.73) | Apr-Jun, Oct-Dec | Red-edge, SWIR, VH | 3 | 0.69 | 0.64 | 0.69 |
| wheat | Mar-May VV (0.78) | Mar-May | VV | 1 | 0.74 | 0.73 | 0.76 |
| oats | Mar-May VV (0.73) | Feb-Apr, Mar-May, Apr-Jun | VV, NDMI | 4 | 0.69 | 0.68 | 0.72 |
| orchards | Apr-Jun VV (0.80) | Mar-May, Apr-Jun | VV | 2 | 0.67 | 0.68 | 0.70 |
| maize | Jul-Sep NDVI (0.94) | Jul-Sep | Visible, Red-edge, SWIR, NDVI, NDMI | 5 | 0.94 | 0.93 | 0.93 |
| vineyards | Oct-Dec VH (0.82) | Sep-Nov, Oct-Dec | VH | 2 | 0.78 | 0.77 | 0.79 |
| vegetables | Jun-Aug VV (0.84) | Jun-Aug | Red-edge, VV | 2 | 0.77 | 0.78 | 0.77 |
| barley | Jul-Sep Visible (0.80) | Jun-Aug, Jul-Sep, Aug-Oct, Sep-Nov | Visible, Red-edge, VH, NDVI | 7 | 0.79 | 0.78 | 0.74 |
