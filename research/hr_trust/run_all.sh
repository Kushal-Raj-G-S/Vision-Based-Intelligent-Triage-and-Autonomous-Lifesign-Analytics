#!/bin/bash
# After extract_clean.py: features for the three colour versions and the no-pulse walls, then both cross-validations.
cd "$(dirname "$0")/../.."; PY=./venv/Scripts/python.exe; C=dataset/cache
until grep -q "^finished\|Error" $C/extract_clean.log; do sleep 5; done; grep -q "^finished" $C/extract_clean.log || exit 1
for a in wall paint clean steady; do $PY research/hr_trust/build_feat.py $a 12 2>/dev/null; done
( tools/gpu_lab/venv/Scripts/python.exe -u research/hr_trust/cv_tracker.py feat_paint feat_clean feat_steady > $C/trust_trk.log 2>&1; tail -1 $C/trust_trk.log ) &
$PY -u research/hr_trust/cv_selector.py feat_paint feat_clean feat_steady 2>&1 | grep -v Warn; wait; echo ALL DONE
