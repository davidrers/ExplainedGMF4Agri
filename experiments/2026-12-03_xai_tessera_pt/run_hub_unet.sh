#!/usr/bin/env bash
# Portugal's U-Net baseline on the hub GPU: every chip of the Portuguese sample (a chip already written is skipped).
# The outputs (compare_unet_pt, species_pages_unet_pt, field_cases_unet_pt, models_pt) run once both Portuguese runs
# are complete.
#
#     setsid nohup bash experiments/2026-12-03_xai_tessera_pt/run_hub_unet.sh > results/.../run_unet.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXP=experiments/2026-12-03_xai_tessera_pt
OUT=results/2026-12-03_xai_tessera_pt/PT_unet
mkdir -p $OUT/logs
N=$(python3 -c "import json; print(len(json.load(open('$EXP/sample/PT/chips.json'))))")
for attempt in 1 2 3 4 5; do
    poetry run python $EXP/blocks_unet_pt.py >> $OUT/logs/explain.log 2>&1
    DONE=$(ls $OUT/explain/*.npz 2>/dev/null | grep -vc part)
    echo "[hub $(date +%m-%d\ %H:%M:%S)] PT_unet attempt $attempt: $DONE of $N chips"
    [ "$DONE" -ge "$N" ] && break
    sleep 120
done
[ "$DONE" -ge "$N" ] || { echo "PT_unet explain incomplete"; exit 1; }
echo "[hub $(date +%m-%d\ %H:%M:%S)] explain done"
