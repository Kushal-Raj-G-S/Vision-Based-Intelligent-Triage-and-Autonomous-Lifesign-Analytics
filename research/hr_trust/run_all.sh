#!/bin/bash
# After extract_clean.py: features (processor) and tracker training (graphics card) overlap; selector training last.
cd "$(dirname "$0")/../.."; PY=./venv/Scripts/python.exe; GPU=tools/gpu_lab/venv/Scripts/python.exe; C=dataset/cache
$PY research/hr_trust/build_feat.py wall 13 2>/dev/null
prev=""
for a in paint clean steady; do
  $PY research/hr_trust/build_feat.py $a 13 2>/dev/null
  [ -n "$prev" ] && wait $prev
  $GPU -u research/hr_trust/cv_tracker.py feat_$a > $C/trust_trk_$a.log 2>&1 & prev=$!
done
$PY -u research/hr_trust/cv_selector.py feat_paint feat_clean feat_steady 2>&1 | grep -v -i warn
wait; tail -qn 1 $C/trust_trk_*.log; echo ALL DONE
