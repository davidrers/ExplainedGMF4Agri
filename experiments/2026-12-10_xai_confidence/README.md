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
re-explains the first chip of each source sample and asserts that every stored array equals the source run's.

**Measures.** Agreement with the AUC map as before (top block a main cue; own map minus other maps). Noise: the
methods' agreement on the same field (occlusion, SHAP and IG on the windows; occlusion and SHAP on the band groups),
the agreement between fields of a species in the same subset, and the total evidence. Species figures show windows
and properties for all correct, ideal and misclassified fields side by side (no single-month panel), every line
scaled by the same model and method on all correct fields.

**How to run** (hub GPU, about 1.8 h for the baseline and 5.5 h for TESSERA):

    poetry run python experiments/2026-12-10_xai_confidence/sample_wrong.py
    setsid nohup bash experiments/2026-12-10_xai_confidence/run_hub.sh > results/2026-12-10_xai_confidence/EE_2021_rev/logs/run.log 2>&1 &
    poetry run python experiments/2026-12-10_xai_confidence/report.py

**Results.** `results/2026-12-10_xai_confidence/EE_2021_rev/{tessera,unet}/{pilot,explain,rival}/`.

**Report.** `report.py` writes `REPORT_EE.md` (per species and the tables) and `figures/`; `REPORT.md` holds the
answer and the analysis.

**Outcome.** Pending.
