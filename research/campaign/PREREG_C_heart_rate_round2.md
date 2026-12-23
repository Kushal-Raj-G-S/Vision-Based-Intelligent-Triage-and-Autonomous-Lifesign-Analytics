# Pre-registration C - heart rate, round 2 (2026-12-23, written before any result below)
The final test of round 1 is spent, so there is no untouched HR data left. Evidence = grouped cross-validation by person on all 125 sessions;
every choice (weights, calibration) is made inside the training folds. This is weaker than a one-shot test and must be reported as such.
 C1 calibration: map shipped estimate -> truth (offset; linear; isotonic), fitted leave-one-person-out.
 C2 tracker: scripts/hr_deep4.SpecTracker, simulator-pretrained weights, fine-tuned on whole-face CHROM+POS spectra (Haar grid), 8 folds by person.
 C3 combination: equal mean of shipped + C2; + round-1 selector where available. No weights are tuned; equal means only.
Ship (flag OFF) if paired person-bootstrap 95% CI vs shipped excludes zero on MAE and RMSE, gross misses and slope are not worse.

## Addition (same day, after C1, before any C2 result)
C1 result: no calibration helps (offset +0.01, linear +0.02, isotonic +0.58 MAE vs shipped).
 C2b: as C2 but fine-tuned on three views of each training face (whole-face Haar grid, whole-face landmark grid, the app's 3-patch spectra);
   scored on the mean posterior of the two views the app can compute (Haar grid, 3-patch).
 C3 uses C2b if its MAE is lower than C2's, else C2. Seeds: 3, averaged. Runs on the GPU (user request).

## Result (2026-12-23, GPU run, 125 sessions, 8 folds by person, 3 seeds)
C2 4.58, C2b 4.54, C3 3.97 vs shipped 3.75 (C3 +0.22 [-0.29, +0.84]). Rule not met: NOT shipped. Subset numbers (eval_round2.py) are
secondary and were not the decision metric.
