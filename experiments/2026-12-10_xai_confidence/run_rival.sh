#!/usr/bin/env bash
# After run_hub.sh: IG of the predicted species for the baseline's misclassified fields (ig_rival_unet.py), then the
# report again. The baseline's IG function takes its first target only, so explain_wrong.py's second IG target for
# the baseline repeats the true species; TESSERA's needs no second pass.
#
#     setsid nohup bash experiments/2026-12-10_xai_confidence/run_rival.sh >> results/2026-12-10_xai_confidence/EE_2021_rev/logs/run.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXP=experiments/2026-12-10_xai_confidence
LOGS=results/2026-12-10_xai_confidence/EE_2021_rev/logs
echo "[hub $(date +%m-%d\ %H:%M:%S)] rival IG U"
poetry run python $EXP/ig_rival_unet.py >> $LOGS/ig_rival_U.log 2>&1 || { echo "rival IG U failed (log $LOGS/ig_rival_U.log)"; exit 1; }
echo "[hub $(date +%m-%d\ %H:%M:%S)] report"
CUDA_VISIBLE_DEVICES="" poetry run python $EXP/report.py > $LOGS/report.log 2>&1 || { echo "report failed (log $LOGS/report.log)"; exit 1; }
echo "[hub $(date +%m-%d\ %H:%M:%S)] rival done"
