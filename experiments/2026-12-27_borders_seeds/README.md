# TESSERA and the raw-band model with more training seeds

**Question.** On Estonia 2021 with all labels, TESSERA v2 Medium and the raw-band model (`unet_b7_s2s1`) are level in the
two-head workflow: border F1 0.868 for both, crop Macro-F1 0.645 against 0.655. Each was trained once. Does the order
hold over training runs, and how large is the spread? The panoptic paper (IGARSS 2027) rests on this comparison.

**Method.** The core's two-head workflow unchanged (`configs/experiments/kshot_borders.yaml`), K = 100 %, draw 0, seeds 1
and 2 for the two arms: four fits. Seed 0 is the stored run in `results/2026-11-09_borders_all_arms/EE_2021_rev/`.

**After the fits.** Apply the new checkpoints to the 18-country sample with
`experiments/2026-11-26_delineation_countries/predict_arms.py`, since the paper's transfer result has one run per model
as well.

```bash
poetry run python scripts/run_kshot.py -e experiments/2026-12-27_borders_seeds/experiment.yaml --chips data/eurocrops_chips/EE_2021_rev --dry-run
bash scripts/cluster/submit.sh experiments/2026-12-27_borders_seeds/experiment.yaml EE_2021_rev     # on the cluster
```

**Outcome.** Pending.
