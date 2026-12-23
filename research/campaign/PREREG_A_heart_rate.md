# Pre-registration A - heart rate (2026-12-23, before any campaign result)
Data: 125 sessions / 75 people, cleaned labels (scripts/hr_data.py robust). Splits: research/campaign/splits.json.
Primary metric: session MAE. Secondary: RMSE, median, % within 5, count > 20 BPM, slope(estimate on truth), Phys speech / arithmetic MAE.
Baselines: shipped ensemble = mean(selector out-of-fold, tracker out-of-fold) from results_sessions.csv / results_deep4_sessions.csv
  (its models excluded the scored person); classical CHROM; best single signal on dev; mean and median of signals; constant = dev median truth.
Experiments (dev only, grouped 6-fold CV by subject):
 H1 outline-free colour (parts_clean) vs production colour, Haar boxes.
 H2 dense 10x10 face grid from raw video, per-cell CHROM/POS, SNR-weighted pooling.
 H3 candidate selector (HistGradientBoosting) over peaks from many signals, with agreement features; Viterbi; session aggregate.
 H4 mean/median of the H3 winner with the shipped out-of-fold ensemble.
Tunable: window 8-20 s, grid cells kept, tree depth 3-6 / iterations 100-400, Viterbi penalty, aggregation rule.
Decision: the ONE configuration with lowest dev CV MAE goes to the final test, once. Ship (flag default OFF) only if on the final test
  MAE is lower than the shipped ensemble AND paired subject bootstrap on ALL out-of-sample sessions (dev CV + test) has a 95% CI
  excluding zero, AND it beats the constant on MAE and slope. Must be runnable with the production (Haar) face box.

## Addition (dated 2026-12-23, after the reference audit, BEFORE any campaign HR estimate existed)
Secondary view "verified reference": UBFC-Phys sessions whose repo truth agrees within 5 BPM with an independent spectral reading of the
same wristband signal (research/hr_campaign/label_audit.py, reference only), plus all UBFC-rPPG sessions with a reliable oximeter.
The primary metric, the labels and the decision rule are unchanged.

## Result so far and H5/H6 (dated 2026-12-23 18:15, before running them)
H1-H4 did not beat the shipped ensemble on dev MAE (best 4.17 vs 3.90).
 H5 snap: shipped answer moved to the nearest strong peak (within R BPM, R in {4,6,8,10}) of the whole-face CHROM+POS spectrum per window, sub-bin
   (parabolic) resolution, median over windows; final = mean(shipped, snapped) or snapped.
 H6 gate: H5 plus the H3 selector joining the mean only where its own mean top probability exceeds a threshold c chosen by
   leave-one-subject-out (never on the scored subject).
Decision rule unchanged. One configuration goes to the final test.

## Frozen choice (dated 2026-12-23 18:25, before opening the HR final test)
H6 "gate on snap10s R6 mean": base = mean(shipped, snap(W=10 s, R=6)); where the face-grid selector (H3 argmed, Haar grid, trained on all 95
dev sessions, seeds 0-1) has mean top probability > c, answer = mean(base, selector). c = the dev-MAE minimiser. Dev LOSO: 3.73 vs 3.90,
95% CI [-0.48, +0.06] - NOT significant on dev; it ships only if dev+test together exclude zero.
