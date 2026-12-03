#!/usr/bin/env bash
# Every chip of the sample on the hub GPU (a chip already written is skipped, so a rerun resumes), then the outputs.
#
#     setsid nohup bash experiments/2026-12-03_xai_unet_baseline/run_hub.sh > results/.../logs/run.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXP=experiments/2026-12-03_xai_unet_baseline
OUT=results/2026-12-03_xai_unet_baseline/EE_2021_rev
LOGS=$OUT/logs
mkdir -p $LOGS
N=$(python3 -c "import json; print(len(json.load(open('$EXP/sample/chips.json'))))")
for attempt in 1 2 3 4 5; do
    poetry run python $EXP/blocks_unet.py >> $LOGS/explain.log 2>&1
    DONE=$(ls $OUT/explain/*.npz 2>/dev/null | grep -vc part)
    echo "[hub $(date +%m-%d\ %H:%M:%S)] attempt $attempt: $DONE of $N chips"
    [ "$DONE" -ge "$N" ] && break
    sleep 120
done
[ "$DONE" -ge "$N" ] || { echo "explain incomplete after 5 attempts"; exit 1; }
for s in compare_unet species_pages_unet field_cases_unet models; do
    echo "[hub $(date +%m-%d\ %H:%M:%S)] $s"
    CUDA_VISIBLE_DEVICES="" poetry run python $EXP/$s.py > $LOGS/$s.log 2>&1 || { echo "$s failed"; exit 1; }
done
echo "[hub $(date +%m-%d\ %H:%M:%S)] all done"
