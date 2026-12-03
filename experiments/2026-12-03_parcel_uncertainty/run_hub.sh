#!/usr/bin/env bash
# Step 1 on the hub GPU for both models (a partition already written is skipped, so a rerun resumes), then the report.
#
#     setsid nohup bash experiments/2026-12-03_parcel_uncertainty/run_hub.sh > results/2026-12-03_parcel_uncertainty/EE_2021_rev/run.log 2>&1 &
set -eu
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
EXP=experiments/2026-12-03_parcel_uncertainty
CHIPS=data/eurocrops_chips/${CHIPS:-EE_2021_rev}
cd $EXP
poetry run python predict.py --chips "../../$CHIPS" --workers 8
[ -f report.py ] && CUDA_VISIBLE_DEVICES="" poetry run python report.py --chips "$(basename $CHIPS)"
echo "[hub $(date +%m-%d\ %H:%M:%S)] all done"
