#!/usr/bin/env bash
# The misclassified fields on the hub GPU: TESSERA's pilot check against the source run, then the baseline, then
# TESSERA (a chip already written is skipped, so a rerun resumes), then the report.
#
#     setsid nohup bash experiments/2026-12-10_xai_confidence/run_hub.sh > results/2026-12-10_xai_confidence/EE_2021_rev/logs/run.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXP=experiments/2026-12-10_xai_confidence
OUT=results/2026-12-10_xai_confidence/EE_2021_rev
LOGS=$OUT/logs
mkdir -p $LOGS
for M in T U; do
    [ -d $OUT/$([ $M = T ] && echo tessera || echo unet)/pilot ] && ls $OUT/$([ $M = T ] && echo tessera || echo unet)/pilot/*.npz >/dev/null 2>&1 && continue
    echo "[hub $(date +%m-%d\ %H:%M:%S)] pilot $M"
    poetry run python $EXP/explain_wrong.py --model $M --pilot >> $LOGS/pilot_$M.log 2>&1 || { echo "pilot $M failed (log $LOGS/pilot_$M.log)"; exit 1; }
done
for M in U T; do
    SUB=$([ $M = T ] && echo tessera || echo unet)
    N=$(python3 -c "import json; print(len(json.load(open('$EXP/sample/chips_$M.json'))))")
    for attempt in 1 2 3 4 5; do
        echo "[hub $(date +%m-%d\ %H:%M:%S)] explain $M, attempt $attempt"
        poetry run python $EXP/explain_wrong.py --model $M >> $LOGS/explain_$M.log 2>&1
        DONE=$(ls $OUT/$SUB/explain/*.npz 2>/dev/null | grep -vc part)
        echo "[hub $(date +%m-%d\ %H:%M:%S)] $M: $DONE of $N chips"
        [ "$DONE" -ge "$N" ] && break
        sleep 120
    done
    [ "$DONE" -ge "$N" ] || { echo "explain $M incomplete after 5 attempts (log $LOGS/explain_$M.log)"; exit 1; }
done
echo "[hub $(date +%m-%d\ %H:%M:%S)] report"
CUDA_VISIBLE_DEVICES="" poetry run python $EXP/report.py > $LOGS/report.log 2>&1 || { echo "report failed (log $LOGS/report.log)"; exit 1; }
echo "[hub $(date +%m-%d\ %H:%M:%S)] all done"
