#!/usr/bin/env bash
# Both countries on the hub GPU: pilot asserts on each, every chip (a chip already written is skipped), then the outputs.
#
#     setsid nohup bash experiments/2026-12-03_xai_tessera_pt/run_hub.sh > results/.../run.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXP=experiments/2026-12-03_xai_tessera_pt
for R in PT EE; do
    OUT=results/2026-12-03_xai_tessera_pt/$R
    mkdir -p $OUT/logs
    N=$(python3 -c "import json; print(len(json.load(open('$EXP/sample/$R/chips.json'))))")
    for attempt in 1 2 3 4 5; do
        XAI_RUN=$R poetry run python $EXP/blocks_crop.py >> $OUT/logs/explain.log 2>&1
        DONE=$(ls $OUT/explain/*.npz 2>/dev/null | grep -vc part)
        echo "[hub $(date +%m-%d\ %H:%M:%S)] $R attempt $attempt: $DONE of $N chips"
        [ "$DONE" -ge "$N" ] && break
        sleep 120
    done
    [ "$DONE" -ge "$N" ] || { echo "$R explain incomplete"; exit 1; }
    for s in compare_crop species_pages_crop field_cases_crop; do
        echo "[hub $(date +%m-%d\ %H:%M:%S)] $R $s"
        XAI_RUN=$R CUDA_VISIBLE_DEVICES="" poetry run python $EXP/$s.py > $OUT/logs/$s.log 2>&1 || { echo "$R $s failed"; exit 1; }
    done
done
CUDA_VISIBLE_DEVICES="" poetry run python $EXP/zones.py > results/2026-12-03_xai_tessera_pt/zones.log 2>&1 || { echo "zones failed"; exit 1; }
echo "[hub $(date +%m-%d\ %H:%M:%S)] all done"
