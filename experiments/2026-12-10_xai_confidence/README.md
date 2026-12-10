# XAI against confidence and uncertainty, Estonia 2021, 10 December 2026

**Question.** Do the explanations agree more with the AUC map, and are they less noisy, on the fields where the model
is confident and certain than on all correct fields, and are they noisier on misclassified fields? Both models of
`experiments/2026-12-04_xai_tessera_vs_baseline` (TESSERA and the PRUE baseline, two-head workflow, K = 100 %),
with the per-parcel confidence and uncertainty of `experiments/2026-12-03_parcel_uncertainty` (same checkpoints).

**Subsets, per model.** The user asked for the ideal case "within each parcel", read as **within each species**
(definition A, user 10 December 2026):

| Subset | Fields |
|---|---|
| all correct | the 412 fields both models predict correctly, as `REPORT_EE.md` of 2026-12-04 |
| ideal | per species: confidence at or above the species median, aleatoric and epistemic uncertainty at or below theirs, class right in the uncertainty run |
| rest | all correct minus ideal: the primary contrast, of similar size |
| misclassified | each model's own wrong test fields (species level, by the explained score), up to 40 per species, explained here; split per species at the median confidence into a confident and an uncertain half |
| fixed thresholds (B, side table) | confidence ≥ 0.9, aleatoric and epistemic at or below the median over all correctly predicted test parcels |

**What it varies.** Nothing in the models. The correct fields reuse the explanations already computed. The
misclassified fields are explained here with the source experiments' modules imported unchanged (same blocks,
methods, score, mean field and embedding statistics); the one difference is that IG is computed for two targets, the
true species (as before) and the top rival species, which for a misclassified field is the prediction. A pilot
re-explains the first chip of each source sample and asserts that every stored array equals the source run's. The
baseline's IG function takes its first target only, so its IG of the predicted species comes from a second pass
(`ig_rival_unet.py`, the function unchanged with that one target); the source runs used one target and are not
affected.

**Measures.** Agreement with the AUC map as before (top block a main cue; own map minus other maps). Noise: the
methods' agreement on the same field (occlusion, SHAP and IG on the windows; occlusion and SHAP on the band groups),
the agreement between fields of a species in the same subset, and the total evidence. Species figures show windows
and properties for all correct, ideal and misclassified fields side by side (no single-month panel), every line
scaled by the same model and method on all correct fields.

**How to run** (hub GPU: 1.3 h for the baseline, 3.6 h for TESSERA, 16 min for the baseline's second IG pass):

    poetry run python experiments/2026-12-10_xai_confidence/sample_wrong.py
    setsid nohup bash experiments/2026-12-10_xai_confidence/run_hub.sh > results/2026-12-10_xai_confidence/EE_2021_rev/logs/run.log 2>&1 &
    setsid nohup bash experiments/2026-12-10_xai_confidence/run_rival.sh >> results/2026-12-10_xai_confidence/EE_2021_rev/logs/run.log 2>&1 &   # after run_hub.sh
    CUDA_VISIBLE_DEVICES="" poetry run python experiments/2026-12-10_xai_confidence/report.py

**Results.** `results/2026-12-10_xai_confidence/EE_2021_rev/{tessera,unet}/{pilot,explain,rival}/` and
`unet/ig_rival/`.

**Report.** `report.py` writes `REPORT_EE.md` (per species and the tables) and `figures/`; `REPORT.md` holds the
answer and the analysis.

**Outcome** ([REPORT.md](REPORT.md), 10 December 2026).
- **Confident, certain, correct fields** do not give explanations closer to the AUC map, nor less noisy ones. Ideal
  against the rest within each species: top window a main cue 40 % vs 38 % (TESSERA) and 55 % vs 47 % (baseline);
  methods' agreement −0.015 and +0.002, all intervals spanning 0. Only the fields of a species resemble each other
  more.
- **Misclassified fields** are noisier and further from the AUC map in the raw numbers (methods 0.72 vs 0.78 and
  0.77 vs 0.85; hits 18 % and 30 % against 39 % and 50 %). This is largely their near-zero evidence for the true
  crop. At the same species and evidence the methods' gap shrinks to −0.03 to +0.03 (baseline) and +0.02 to +0.06
  (TESSERA) depending on the matching, and no AUC-map gap holds across matchings.
- **The wrong decision:** the evidence for the predicted crop ranks the true crop's key windows above its own (+0.14
  TESSERA, +0.07 baseline). For wheat, rye and barley the true crop's evidence in its main windows turns negative.
- **Confident errors:** the baseline's are noisier than its uncertain ones at the same evidence (regression −0.075
  [−0.115, −0.033]); TESSERA's are not clearly so.
- **Fault fixed:** the baseline's IG of a second target repeated the first; recomputed. The source runs are
  unaffected.
