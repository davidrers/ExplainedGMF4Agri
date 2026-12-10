# XAI against confidence and uncertainty, Estonia 2021: report, 10 December 2026

**Answer.** Two questions, both models (TESSERA v2 Medium + PRUE U-Net, and the PRUE baseline from ImageNet,
two-head workflow, K = 100 %):

1. **Do the explanations of confident, certain, correct fields agree more with the AUC map and show less noise?
   No.** Within each species, the ideal half of the correct fields (confidence at or above the species median,
   aleatoric and epistemic uncertainty at or below it) agrees with the AUC map as often as the rest:
   - **Top window a main AUC window:** TESSERA 40 % vs 38 %, baseline 55 % vs 47 %. Both intervals of the
     difference span 0.
   - **Methods agree on the windows:** −0.015 [−0.048, +0.016] and +0.002 [−0.023, +0.026].
   - **Dependence within species:** confidence, aleatoric and epistemic uncertainty each correlate with every
     agreement measure at |ρ| ≤ 0.14.
   - **The one difference:** ideal fields resemble each other more (+0.08, +0.14). Typical fields are the ones
     classified confidently, so this is largely selection.

   Among correct fields, how well an explanation matches the AUC map depends on the crop, not on the field's
   confidence.
2. **Are the explanations of misclassified fields noisier? Yes in the raw numbers, but this is largely what weak
   evidence does.** All figures below are for the explanation of the field's true crop:
   - **Raw:** the methods agree less (TESSERA 0.72 vs 0.78, baseline 0.77 vs 0.85). Fields of a species resemble
     each other less (0.37 vs 0.69 and 0.71). The top window is a main cue in 18 % and 30 % of fields, against
     39 % and 50 %; for TESSERA that is below chance (24 %).
   - **Why:** misclassified fields have almost no evidence for their true crop (log p 0.09 vs 3.57 for TESSERA, 0.97
     vs 4.37 for the baseline), and ranking near-zero attributions is noisy by construction.
   - **Same species, same evidence:** compared within the species and the same part of its evidence, the gap in
     the methods' agreement shrinks:
     - **Baseline:** from 0.074 to between −0.03 and +0.03, depending on how the fields are matched.
     - **TESSERA:** from 0.056 to between +0.02 and +0.06.
     - **Regression on species, evidence and its size:** +0.03 [−0.01, +0.06] and +0.02 [−0.01, +0.06].

     The weak evidence therefore explains roughly half (TESSERA) to all (baseline) of the extra noise.
   - **Agreement with the AUC map:** its gap also shrinks to no difference that holds across matchings. The share
     of hits ranges from −0.06 to +0.12.

**What the wrong decision rests on.** On the windows, the evidence for the crop the model *predicts* ranks the
*true* crop's key windows higher than the predicted crop's own (Spearman with the true crop's map minus with the
predicted crop's: +0.14 [+0.08, +0.20] TESSERA, +0.07 [+0.02, +0.13] baseline). For the cereals the evidence for the
true crop in its own main AUC windows is negative on misclassified fields, against positive on correct ones:
- wheat (April to June, May to July): −2.25 and −1.66 log p, against +0.63 and +0.81;
- rye: −2.80 and −2.09;
- barley: −1.12 and −2.04.

These fields look least like their crop where that crop is recognised. For the other crops the evidence in their
main windows is smaller on misclassified fields but stays positive.

**Confident against uncertain errors.** Confidently wrong fields have even less evidence for the true crop
(TESSERA −0.39 vs +0.59 log p). At the same species and evidence:
- **Baseline:** their explanations are noisier under every matching (methods −0.06 to −0.09; regression −0.075
  [−0.115, −0.033]; band groups about −0.08).
- **TESSERA:** about −0.03 under every matching, with intervals spanning 0 (regression −0.04 [−0.09, +0.01]).

In this in-domain setting, where the models are well calibrated (parcel ECE 0.015), confidence and uncertainty
therefore do not tell which correct explanations are closer to the data. The noise of an explanation mostly measures
how little evidence the field carries for the explained crop. Beyond that, only the baseline's confident errors are
noisier.

## Setup

| | |
|---|---|
| Models | TESSERA v2 Medium + PRUE's U-Net and PRUE from ImageNet (`unet_b7_s2s1`), two-head workflow, K = 100 %, draw 0, seed 0 (`results/2026-11-09_borders_all_arms`). The same checkpoints in the XAI runs and in the uncertainty run |
| Correct fields | the 412 fields of 11 species that both models predict correctly by the explained score, as in `experiments/2026-12-04_xai_tessera_vs_baseline/REPORT_EE.md`; their explanations are reused unchanged from `2026-11-26_xai_tessera_blocks` and `2026-12-03_xai_unet_baseline` |
| Confidence and uncertainty | per parcel, from `experiments/2026-12-03_parcel_uncertainty`: temperature-scaled confidence, aleatoric part and epistemic part (mutual information over MC-dropout passes); every one of the 440 XAI fields is in its table |
| Ideal subset (definition A) | per model and species: confidence ≥ species median, aleatoric and epistemic ≤ species median, class right in the uncertainty run. 166 TESSERA and 168 baseline fields, 11 to 19 per species. "Within each parcel" was read as within each species |
| Rest | the other correct fields (246 and 244): the main contrast, since the ideal fields are part of "all correct" |
| Fixed thresholds (B, side table) | confidence ≥ 0.9, aleatoric and epistemic at or below the median over all correct test parcels: 101 and 94 fields, mostly rapeseed, grassland, maize and wheat; none for potatoes or forage legumes |
| Misclassified fields | each model's own wrong test fields with at least 20 interior pixels, up to 40 per species, picked chip by chip as the source runs did (`sample_wrong.py`); kept if also wrong by the explained score (field-interior mean log p per species). 336 TESSERA and 348 baseline fields; 316 and 333 of them are also wrong in the uncertainty run. Few for maize (5 and 8) and potatoes (18 and 21). Each is split within its species at the median confidence into a confident and an uncertain half |
| Explanations of misclassified fields | the source modules imported unchanged (`explain_wrong.py`): 10 three-month windows, 8 properties, occlusion, SHAP (16 permutations on months, exact on band groups), IG (32 steps) from the same mean field; TESSERA also the drop. Each is explained twice: for the **true species** and for the **predicted species** (the top rival by the explained score) |
| Runs | hub RTX A4000, 10 December 2026. Baseline 79 chips, 15 s per field, 1.3 h; TESSERA 80 chips, 38 s per field, 3.6 h; the baseline's IG of the predicted species 16 min (`run_hub.sh`, then `run_rival.sh`) |

**Measures.** Every measure is computed per field, then averaged with a 95 % bootstrap interval.

| Measure | What it is |
|---|---|
| Hit | the top block of the consensus ranking (mean rank of occlusion, SHAP and IG) is a main AUC cue of the species |
| Own − other | Spearman of the consensus ranking with the species' own AUC map, minus the mean over the other species' maps |
| Methods agree | mean pairwise Spearman of occlusion, SHAP and IG on the windows; occlusion and SHAP on the six band groups (IG is left out there, as in the source runs) |
| Fields agree | mean Spearman of a field's window ranking with the other fields of the same species in the same subset. For misclassified fields the group is the same true and predicted species, so the groups are smaller (median 12 and 10 fields against 37) |
| Total evidence | the score of the field minus that of the mean field, for the explained species (log p) |
| Matched contrast | correct − misclassified, compared within strata of species × third of that species' total evidence (both groups pooled to set the thirds); strata with at least 3 fields of each; weighted by the misclassified fields; interval by resampling within strata |

## Checks

| Check | Result |
|---|---|
| The wrapper reproduces the source runs (first chip of each source sample, 21 fields, every stored array) | **equal**: largest difference 0 for every array except IG, which differs by at most 1.1e-5 |
| SHAP adds up (months and band groups), every chip | exact (largest gap 0.0) |
| IG completeness, median over chips | TESSERA 0.6 % (true species), 0.4 % (predicted species); baseline 0.2 % (both) |
| The baseline's IG of the predicted species: end point against the stored score | largest difference 9.3e-4 over 79 chips |

**A fault found and fixed.** The baseline's IG function (`2026-12-03_xai_unet_baseline/blocks_unet.py`) only takes
gradients for its first target and copies them to every other target. Asked for two targets, it therefore stored
the true species' attributions under the predicted species' label; the two columns were identical. It showed as a
methods' agreement of 0.22 on the predicted species. `ig_rival_unet.py` calls the same function with the one target
it handles, the predicted species, and the report reads the baseline's rival IG from there. The source runs passed a
single target and are not affected. Neither is TESSERA's function, which loops over its targets.

## Results

### By subset

![summary](figures/summary.png)

**What it shows.** One row per subset; per panel, the mean and 95 % interval for TESSERA (blue dots) and the
baseline (orange squares). From left: own − other on the windows and on the properties, with the share of hits at
the right of each; the methods' agreement on the windows and on the band groups; the agreement between fields of a
species.

**Reading.**
- **Ideal and rest:** the same in every panel except the last.
- **Misclassified:** lower in all panels but the methods' agreement on the band groups, which stays at 0.60 and 0.71
  in every subset.
- **Fixed thresholds:** look best on the AUC map, but this subset is mostly rapeseed, maize and grassland.

| model | subset | fields | confidence (median) | windows: hit / chance | windows: own − other | properties: hit / chance | properties: own − other |
|---|---|---|---|---|---|---|---|
| TESSERA | all correct | 412 | 0.870 | 39% / 23% | +0.059 [+0.011, +0.105] | 22% / 25% | +0.158 [+0.125, +0.193] |
| TESSERA | ideal | 166 | 0.961 | 40% / 23% | +0.065 [-0.012, +0.139] | 23% / 25% | +0.165 [+0.110, +0.217] |
| TESSERA | rest of the correct | 246 | 0.755 | 38% / 23% | +0.055 [-0.005, +0.111] | 21% / 25% | +0.154 [+0.108, +0.198] |
| TESSERA | misclassified | 336 | 0.492 | 18% / 24% | -0.098 [-0.146, -0.047] | 17% / 26% | +0.047 [+0.010, +0.084] |
| TESSERA | fixed thresholds (B) | 101 | 0.985 | 50% / 24% | +0.100 [+0.004, +0.197] | 31% / 21% | +0.280 [+0.219, +0.339] |
| baseline | all correct | 412 | 0.883 | 50% / 23% | +0.064 [+0.014, +0.114] | 35% / 25% | +0.321 [+0.286, +0.354] |
| baseline | ideal | 168 | 0.966 | 55% / 23% | +0.057 [-0.025, +0.134] | 34% / 25% | +0.317 [+0.261, +0.371] |
| baseline | rest of the correct | 244 | 0.773 | 47% / 22% | +0.069 [+0.004, +0.130] | 36% / 25% | +0.324 [+0.278, +0.366] |
| baseline | misclassified | 348 | 0.476 | 30% / 24% | -0.046 [-0.097, +0.005] | 26% / 26% | +0.146 [+0.103, +0.191] |
| baseline | fixed thresholds (B) | 94 | 0.984 | 55% / 25% | +0.024 [-0.100, +0.140] | 34% / 21% | +0.389 [+0.311, +0.460] |

| model | subset | methods agree, windows | methods agree, band groups | fields agree, windows | total evidence (log p) |
|---|---|---|---|---|---|
| TESSERA | all correct | +0.777 [+0.762, +0.792] | +0.590 [+0.557, +0.618] | +0.685 [+0.663, +0.706] | +3.57 [+3.35, +3.80] |
| TESSERA | ideal | +0.768 [+0.743, +0.791] | +0.597 [+0.554, +0.639] | +0.745 [+0.715, +0.772] | +3.77 [+3.38, +4.13] |
| TESSERA | rest of the correct | +0.783 [+0.763, +0.801] | +0.585 [+0.545, +0.624] | +0.665 [+0.636, +0.691] | +3.43 [+3.14, +3.72] |
| TESSERA | misclassified | +0.720 [+0.696, +0.743] | +0.602 [+0.568, +0.636] | +0.373 [+0.341, +0.404] | +0.09 [-0.17, +0.35] |
| baseline | all correct | +0.848 [+0.835, +0.860] | +0.699 [+0.675, +0.723] | +0.708 [+0.687, +0.729] | +4.37 [+4.14, +4.63] |
| baseline | ideal | +0.849 [+0.831, +0.866] | +0.676 [+0.638, +0.711] | +0.817 [+0.801, +0.833] | +4.41 [+4.05, +4.78] |
| baseline | rest of the correct | +0.847 [+0.829, +0.864] | +0.715 [+0.682, +0.747] | +0.674 [+0.645, +0.702] | +4.35 [+4.02, +4.66] |
| baseline | misclassified | +0.774 [+0.752, +0.796] | +0.710 [+0.677, +0.743] | +0.373 [+0.340, +0.404] | +0.97 [+0.67, +1.26] |

### Contrasts, raw and at the same species and evidence

| model | contrast | methods agree, windows | methods agree, band groups | windows: hit | windows: own − other | properties: own − other |
|---|---|---|---|---|---|---|
| TESSERA | ideal − rest, raw | -0.015 [-0.048, +0.016] | +0.012 [-0.051, +0.072] | +0.015 [-0.080, +0.110] | +0.010 [-0.086, +0.102] | +0.011 [-0.060, +0.081] |
| baseline | ideal − rest, raw | +0.002 [-0.023, +0.026] | -0.040 [-0.087, +0.008] | +0.082 [-0.017, +0.176] | -0.012 [-0.119, +0.091] | -0.007 [-0.077, +0.065] |
| TESSERA | correct − misclassified, raw | +0.056 [+0.029, +0.084] | -0.012 [-0.058, +0.032] | +0.204 [+0.143, +0.266] | +0.157 [+0.092, +0.227] | +0.111 [+0.061, +0.160] |
| baseline | correct − misclassified, raw | +0.074 [+0.049, +0.099] | -0.011 [-0.051, +0.031] | +0.209 [+0.139, +0.277] | +0.110 [+0.038, +0.181] | +0.175 [+0.121, +0.225] |
| TESSERA | correct − misclassified, matched (thirds) | +0.024 [-0.019, +0.066] | -0.038 [-0.120, +0.037] | +0.100 [-0.003, +0.205] | +0.045 [-0.039, +0.131] | +0.074 [-0.002, +0.148] |
| baseline | correct − misclassified, matched (thirds) | +0.003 [-0.035, +0.041] | -0.010 [-0.075, +0.052] | +0.117 [+0.028, +0.208] | -0.008 [-0.087, +0.075] | +0.088 [+0.012, +0.167] |
| TESSERA | confident − uncertain errors, matched | -0.031 [-0.080, +0.017] | +0.056 [-0.017, +0.128] | -0.011 [-0.094, +0.070] | -0.013 [-0.094, +0.074] | -0.097 [-0.169, -0.025] |
| baseline | confident − uncertain errors, matched | -0.062 [-0.097, -0.026] | -0.083 [-0.144, -0.021] | -0.039 [-0.123, +0.046] | -0.038 [-0.104, +0.032] | +0.008 [-0.062, +0.077] |

The matched correct − misclassified contrast uses the fields where the two groups overlap in evidence: 152
correct and 143 misclassified fields in 13 strata for TESSERA, 117 and 111 in 10 strata for the baseline. Matching
on evidence alone, without the species, gave the opposite sign for the hits. The evidence for the true crop is
mostly a property of the crop (median log p 0.7 for rye, 1.0 for wheat, 8.2 for potatoes on the baseline's correct
fields), so bins pooled over species compare rye with potatoes. Every contrast, with the ideal subset against
misclassified fields too, is in [REPORT_EE.md](REPORT_EE.md) and `figures/tables.md`.

**How much depends on the matching.** The same correct − misclassified contrast, matched on halves, thirds,
quarters and fifths of each species' evidence, and from one regression with species indicators, the evidence and its
size. The size term is there because the methods' agreement against evidence is V-shaped (figure further down).

![robustness](figures/matched_robustness.png)

| model | measure | raw | species × halves | × thirds (main) | × quarters | × fifths | regression |
|---|---|---|---|---|---|---|---|
| TESSERA | methods agree, windows | +0.056 [+0.029, +0.084] | +0.032 [-0.035, +0.093] | +0.024 [-0.019, +0.066] | +0.044 [-0.021, +0.110] | +0.059 [+0.011, +0.111] | +0.020 [-0.014, +0.059] |
| TESSERA | windows: hit | +0.204 [+0.143, +0.266] | +0.041 [-0.037, +0.130] | +0.100 [-0.003, +0.205] | +0.011 [-0.089, +0.127] | +0.071 [-0.038, +0.186] | +0.021 [-0.047, +0.098] |
| TESSERA | properties: own − other | +0.111 [+0.061, +0.160] | +0.096 [+0.021, +0.175] | +0.074 [-0.002, +0.148] | +0.066 [-0.042, +0.167] | +0.097 [+0.014, +0.186] | -0.022 [-0.090, +0.049] |
| baseline | methods agree, windows | +0.074 [+0.049, +0.099] | -0.032 [-0.090, +0.036] | +0.003 [-0.035, +0.041] | -0.020 [-0.058, +0.021] | -0.011 [-0.059, +0.039] | +0.029 [-0.006, +0.062] |
| baseline | windows: hit | +0.209 [+0.139, +0.277] | -0.055 [-0.173, +0.060] | +0.117 [+0.028, +0.208] | +0.082 [-0.129, +0.276] | -0.020 [-0.145, +0.112] | +0.016 [-0.059, +0.101] |
| baseline | properties: own − other | +0.175 [+0.121, +0.225] | +0.182 [+0.020, +0.352] | +0.088 [+0.012, +0.167] | +0.056 [-0.099, +0.205] | +0.091 [-0.012, +0.192] | +0.038 [-0.040, +0.116] |

**Reading.**
- **Every adjusted estimate is far below the raw gap.**
- **Methods' agreement:** the baseline's remaining gap scatters around 0. TESSERA's stays positive, +0.02 to +0.06,
  but only one of the five intervals excludes 0.
- **Hits:** swing from −0.06 to +0.12 with the matching.
- **Properties' own − other:** stays positive in the matchings (+0.06 to +0.18) and falls to about 0 in the
  regression.

None of the three holds as a difference beyond evidence. The band-group agreement and own − other on the windows
behave the same way (`figures/tables.md`).

**Evidence for the true crop in its main AUC windows** (SHAP summed over those windows, log p; mean and 95 %
interval):

| species | main AUC windows | TESSERA: correct | TESSERA: misclassified | baseline: correct | baseline: misclassified |
|---|---|---|---|---|---|
| barley | Jun-Aug, Jul-Sep | +1.27 [+1.02, +1.51] | -1.12 [-1.64, -0.62] | +0.57 [+0.31, +0.81] | -2.04 [-2.64, -1.48] |
| buckwheat | Jul-Sep, Aug-Oct | +5.99 [+5.62, +6.34] | +1.69 [+0.55, +2.85] | +8.97 [+8.66, +9.28] | +3.08 [+2.04, +4.19] |
| dry pulses | Mar-May, May-Jul | +3.44 [+3.24, +3.65] | -0.31 [-0.86, +0.25] | +5.17 [+5.01, +5.35] | +1.95 [+1.57, +2.36] |
| forage legumes | Aug-Oct, Sep-Nov | +0.69 [+0.42, +0.96] | -0.15 [-0.40, +0.07] | +1.59 [+1.29, +1.90] | +1.32 [+1.08, +1.57] |
| grassland | Jun-Aug to Oct-Dec | +2.28 [+1.83, +2.74] | +0.28 [-0.83, +1.32] | +5.16 [+4.81, +5.50] | +4.02 [+3.44, +4.56] |
| maize | Jul-Sep | +5.42 [+5.16, +5.65] | +0.46 [-0.62, +1.40] | +5.17 [+4.89, +5.43] | +0.11 [-0.71, +0.90] |
| oats | May-Jul, Jun-Aug | +5.09 [+4.70, +5.48] | +2.70 [+2.14, +3.24] | +5.31 [+4.82, +5.80] | +2.84 [+2.01, +3.65] |
| potatoes | Apr-Jun, May-Jul, Jun-Aug | +9.79 [+8.94, +10.63] | +0.81 [-2.41, +3.77] | +12.92 [+12.44, +13.38] | +6.02 [+3.13, +8.47] |
| rapeseed | May-Jul, Jun-Aug | +6.30 [+6.00, +6.59] | +1.94 [+0.83, +2.97] | +9.06 [+8.77, +9.34] | +1.63 [+0.39, +2.73] |
| rye | Apr-Jun, May-Jul | +0.25 [-0.03, +0.52] | -2.80 [-3.99, -1.71] | +1.62 [+1.23, +2.02] | -2.09 [-3.49, -0.84] |
| wheat | Apr-Jun, May-Jul | +0.63 [+0.31, +0.90] | -2.25 [-2.75, -1.80] | +0.81 [+0.51, +1.08] | -1.66 [-2.02, -1.32] |

**Reading.** In every species the misclassified fields carry much less evidence in their crop's main windows.
- **Negative for both models:** barley, rye and wheat.
- **Nearly 0 or not clear:** maize, dry pulses and forage legumes for TESSERA, maize for the baseline.
- **The baseline:** keeps more main-window evidence than TESSERA on misclassified grassland, forage legumes, dry
  pulses and potatoes.

![noise against evidence](figures/noise_vs_evidence.png)

**What it shows.** Correct (grey) and misclassified (red) fields, binned by the rank of their evidence for the true
crop within the species (fifths, both groups pooled). Rows: the methods' agreement on the windows, on the band
groups, and own − other on the windows; numbers are fields per point.

**Reading.**
- **Little overlap:** misclassified fields sit mostly in the lowest three fifths, correct fields in the upper
  three.
- **Where they overlap:** misclassified fields lie 0.05 to 0.07 lower on the methods' agreement, with overlapping
  intervals. The bins here are pooled fifths. Matched within species and evidence thirds (table above) the gap is
  +0.02 and +0.00.
- **Own − other on the windows:** lower for misclassified fields at every shared rank, but matched within species
  the difference is not clear (+0.05 TESSERA, −0.01 baseline), and neither is the hits' gap across matchings.

![noise against confidence](figures/noise_vs_confidence.png)

**What it shows.** Every explained field: the methods' agreement on the windows against confidence (top) and against
the total evidence for the true crop (bottom), coloured by subset, with the mean per sixth of the fields.

**Reading.**
- **Against confidence:** flat for both models.
- **Against evidence:** a V. The methods agree well where the evidence is strongly positive (correct fields) and
  where it is strongly negative (fields confidently pushed away from their crop). They scatter near zero, where
  rankings rest on small attributions.

### Per species

![per species](figures/species_summary.png)

**What it shows.** Per species and model: own − other on the windows and the methods' agreement on windows and band
groups, for the ideal subset (green), the rest of the correct (grey) and misclassified fields (red).

**Reading.**
- **Ideal and rest overlap in most species.** Where they part, the direction varies:
  - **Ideal higher:** TESSERA wheat (+0.43 vs +0.15 own − other on the windows; 79 % vs 29 % of property hits) and
    maize (87 % vs 59 % window hits); baseline rye (100 % vs 53 %), oats (100 % vs 78 %) and barley (own − other +0.05 vs −0.20).
  - **Ideal lower:** TESSERA oats (40 % vs 62 %) and buckwheat (6 % vs 23 %).

  With 11 to 19 fields per subset these differences are single fields, and pooled they cancel. The November finding
  (`2026-11-20_xai_tessera`, confidence sharpens agreement where it exists) shows here only for some crops.
- **Misclassified fields fall furthest on the windows** for wheat, rapeseed, barley, maize and buckwheat. For
  grassland and forage legumes, which disagree with their map on correct fields too, they rise towards 0.
  Misclassified grassland fields look like crops, so their window ranking resembles a crop's map more.

### What the wrong decision rests on

| model | blocks | explanation | Spearman with the true species' map | with the predicted species' map | true − predicted | the two maps with each other |
|---|---|---|---|---|---|---|
| TESSERA | windows | evidence for the true species | -0.038 [-0.092, +0.015] | -0.035 [-0.085, +0.018] | -0.003 [-0.058, +0.055] | +0.267 |
| TESSERA | windows | evidence for the predicted species | +0.120 [+0.064, +0.173] | -0.020 [-0.067, +0.029] | **+0.140 [+0.082, +0.200]** | +0.267 |
| TESSERA | properties | evidence for the true species | +0.047 [+0.012, +0.081] | -0.015 [-0.053, +0.024] | +0.061 [+0.017, +0.106] | +0.118 |
| TESSERA | properties | evidence for the predicted species | -0.066 [-0.104, -0.029] | -0.000 [-0.039, +0.038] | -0.066 [-0.116, -0.016] | +0.118 |
| baseline | windows | evidence for the true species | +0.044 [-0.011, +0.098] | -0.041 [-0.089, +0.006] | +0.085 [+0.028, +0.145] | +0.275 |
| baseline | windows | evidence for the predicted species | +0.115 [+0.062, +0.166] | +0.042 [-0.008, +0.094] | **+0.073 [+0.016, +0.131]** | +0.275 |
| baseline | properties | evidence for the true species | +0.128 [+0.087, +0.169] | -0.080 [-0.121, -0.038] | +0.209 [+0.161, +0.261] | +0.122 |
| baseline | properties | evidence for the predicted species | -0.074 [-0.113, -0.034] | +0.155 [+0.117, +0.191] | -0.229 [-0.276, -0.179] | +0.122 |

**Reading.**
- **Windows:** the evidence for the wrong crop lies in the windows that identify the true crop, for both models.
- **Properties, baseline:** a clean split. The evidence for each crop follows that crop's own band map (+0.13 and
  +0.16), so the baseline still reads each crop's bands while getting its timing wrong.
- **Properties, TESSERA:** a weaker version of the same split.
- **How explanations of the predicted crop look:** the methods agree on them about as well as on the correct
  fields' (0.71 and 0.79). Their total evidence is +1.96 and +2.79, smaller than on correct fields (+3.57, +4.37).

![wheat](figures/species/wheat.png)

**What it shows.** One species figure, wheat; the other ten are in [REPORT_EE.md](REPORT_EE.md).
- **Columns:** all correct, ideal and misclassified fields.
- **Rows:** windows (labelled by their first month) and properties.
- **Lines:** solid with dots for TESSERA, dotted with squares for the baseline, one colour per method. Each line is
  scaled by the same model and method on all correct fields of the species, so weaker evidence draws smaller. The
  misclassified column has its own y range.
- **Bars:** AUC on the right axis, darker for the main cues.
- **(g):** NDVI of the species' classes with each model's main window.
- **(h):** the numbers per subset.

**Reading.**
- **Correct and ideal fields:** wheat's evidence peaks in the June to August window, just after the main AUC
  windows (April to June, May to July), and the ideal fields draw the same shape higher.
- **Misclassified wheat:** for both models the evidence turns strongly negative in the windows starting in March,
  April and May, which hold wheat's main AUC windows. These fields look least like wheat exactly where wheat is
  recognised.

### Dependence within species

Spearman of a field's rank within its species (confidence, aleatoric, epistemic) against each measure:
- **On correct fields:** every value between −0.13 and +0.14. The largest are the total evidence against
  confidence for TESSERA (+0.12 [+0.03, +0.22]) and the baseline's band-group agreement against confidence (−0.13
  [−0.22, −0.04]) and against epistemic uncertainty (+0.14 [+0.05, +0.24]).
- **On misclassified fields:** confidence goes with *less* evidence for the true crop (−0.25 TESSERA, −0.20
  baseline), as expected: a confident error is one where the true crop has little support.

The full table is in [REPORT_EE.md](REPORT_EE.md).

## Analysis

**The ideal subset does not make the explanations more faithful to the data.**
- **Why nothing changes:** confidence and uncertainty sort the correct fields of a species by how strongly the
  model believes the class. They do not sort them by which evidence the model uses. The explanation of a correct
  field is already dominated by the crop's own pattern, and the AUC map is a crop-level reference, so the share of
  hits is fixed mostly by the crop:
  - always or nearly always for potatoes and rapeseed;
  - rarely, at or below chance, for grassland, forage legumes and barley (barley's hits are 3 % for both models).
- **What confidence does change:** how alike the fields of a species are. That is a property of the fields, not of
  their explanations' faithfulness.
- **The fixed thresholds** raise the hits only by changing the crop mix.

**Misclassified fields: mostly a signal-strength effect.**
- **The mechanism:** their true crop has little evidence, so the attributions are small and their rankings noisy.
- **What it explains:** the methods' disagreement and the gap to the AUC map, roughly half to all of each.
- **What is left at the same species and evidence:** no difference that holds across matchings. At most TESSERA's
  methods' agreement stays about 0.02 to 0.06 lower.

So the methods' agreement says little about an error beyond what the evidence for the true crop already says.

**Where the error shows is in the content of the explanation.**
- **Cereals:** the true crop's evidence turns negative in its main windows.
- **Decision windows:** the evidence for the predicted crop ranks the true crop's key windows first.

So an explanation of an error is not just noise. Its sign and its windows point at where the field departs from its
crop. That reading is diagnostic, and the methods' agreement cannot give it.

**Confident errors.** For the baseline, confidently wrong fields give noisier explanations under every matching and
in the regression. For TESSERA the difference points the same way but stays within noise. The confidently wrong fields are the uncertainty blind spot. Here their
explanations differ from the uncertain errors' mainly in having less evidence for the true crop. Telling them apart
by explanation alone would need a measure beyond the methods' agreement, for example the predicted crop's evidence
against the true crop's map.

**The two models.** The baseline agrees more with the AUC map than TESSERA on correct fields, as in
`2026-12-03_xai_unet_baseline`. On misclassified fields both lose about 0.20 of hits, and both show the same pattern
in the decision explanation. On misclassified fields the baseline keeps more evidence for the true crop in that
crop's main windows than TESSERA does. Confidence does not change either model's agreement.

## Caveats

- **Narrow range.** All fields here are correct for both models. The confidence of correct fields is high (median
  0.87), so the ideal and rest halves differ by 0.96 against 0.76 in median confidence. A larger effect could hide
  in fields of middling confidence that only one model gets right.
- **One filter, not three.** Confidence, aleatoric and epistemic uncertainty rank the correct fields almost alike
  (Spearman −0.97 and −0.85), and in Estonia the epistemic part is about 2 % of the total. Separate effects of the
  two kinds of uncertainty cannot be seen in-domain.
- **Relative confidence.** "Ideal" is relative within each species. The top half of oats starts near 0.7, of
  rapeseed near 0.99.
- **Fields agree.** The groups differ in size (ideal median 15 fields, rest 22, misclassified pairs 10 to 12), and
  confident fields are typical by selection. This measure is not used for the answer.
- **The matched contrast describes the overlap only:** a third of the fields, or less with finer strata. It is
  sensitive to the matching, so the answer rests on the range over matchings and the regression, not on one scheme.
  `noise_vs_evidence.png` bins pooled fifths without balancing species, so its gaps are larger than the matched
  ones.
- **Many intervals.** Some 40 intervals are reported in the contrast tables, and some exclude 0 by chance, for
  example TESSERA's ideal − rest at matched evidence on own − other (−0.07 [−0.13, −0.02]). Only patterns that hold
  across matchings are used above.
- **Small groups.** Maize has 5 and 8 misclassified fields; its misclassified panels are drawn but rest on very few
  fields. Potatoes have 18 and 21.
- **Defining wrong.** Misclassified means wrong by the explained score, not by the pixel majority. 27 and 23 sampled
  fields were right by the explained score and left out.
- **Scope.** One fit per model, Estonia only, in-domain, where calibration is good. Under shift, where calibration
  breaks, the link between confidence and explanation could be different.

## Next steps

- **Portugal.** Run the uncertainty step on the Portuguese test set (the XAI of
  `2026-12-04_xai_tessera_pt` exists) and repeat this comparison there, where calibration is expected to fail.
- **Explanations as an error signal.** Now that misclassified fields have explanations, test whether the predicted
  crop's agreement with the true crop's map, or the sign of the true crop's window evidence, detects errors beyond
  1 − confidence, in particular the confidently wrong fields.
- **Record the outcome.** The uncertainty section of `docs/phase2/explainability_setup.md` ("Empty for now") could
  record this outcome; proposed only, to be written once agreed.
