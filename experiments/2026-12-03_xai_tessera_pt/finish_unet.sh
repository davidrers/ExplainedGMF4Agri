#!/usr/bin/env bash
# Portugal's U-Net baseline: the outputs, once both Portuguese explanation sets are complete (the baseline's from
# run_hub_unet.sh, TESSERA's from run_hub.sh): against the AUC map, per species, field cases, TESSERA against baseline.
set -u
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
EXP=experiments/2026-12-03_xai_tessera_pt
R=results/2026-12-03_xai_tessera_pt
N=$(python3 -c "import json; print(len(json.load(open('$EXP/sample/PT/chips.json'))))")
count() { ls $R/$1/explain/*.npz 2>/dev/null | grep -vc part; }
until [ "$(count PT)" -ge "$N" ] && [ "$(count PT_unet)" -ge "$N" ]; do sleep 300; done
echo "[hub $(date +%m-%d\ %H:%M:%S)] both Portuguese runs complete"
for s in compare_unet_pt species_pages_unet_pt field_cases_unet_pt models_pt; do
    echo "[hub $(date +%m-%d\ %H:%M:%S)] $s"
    CUDA_VISIBLE_DEVICES="" poetry run python $EXP/$s.py > $R/PT_unet/logs/$s.log 2>&1 || { echo "$s failed"; exit 1; }
done
echo "[hub $(date +%m-%d\ %H:%M:%S)] baseline outputs done"
