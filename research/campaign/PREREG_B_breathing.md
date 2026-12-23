# Pre-registration B - breathing from camera motion (2026-12-23, before any campaign result)
Truth: expert panel count, children under 5. Dev = 255 cached videos; FINAL TEST = 77 videos never processed by anyone (they are
older on average, 33 vs 14 months, so this is also a shift test). One child per video, so video = subject.
Primary: MAE. Secondary: RMSE, median, % within 2, count > 5, slope, MAE in lowest / highest truth tertile.
Baselines: shipped children's setting (fuse_all, emph 2, 8 Hz grid, common-mode rejection), best single tile, mean and median of top
  tiles, constant = dev median.
Candidates: A1 vote, A2 quality judge, A3 signal merge (sign-aligned / PCA), A4 tracker over sliding windows, A5 learned selector
  (HistGradientBoosting over measured peaks only, 6-fold CV). The app's wall and left/right checks cannot be tested here (no shoulders, no wall).
Decision: lowest dev CV MAE goes to the test once. Ship (flag OFF, children's path) only if test MAE is lower than shipped with a paired
  bootstrap 95% CI excluding zero and it beats the constant on MAE and slope. Adults: no accuracy claim is possible; the paced adult
  recording is a do-no-harm check.

## Frozen choice (2026-12-23, before the 77 test videos were tracked)
Dev CV winner of 30+ configurations: A5 classifier, depth 2, 250 iterations, trained on full clip + 3 sub-clips, test-time weight 1.0 on
agreement across sub-clips (cv_clips.py "sub-clips c tta=1.0"): dev CV MAE 3.29 vs shipped 4.77. Because it was the best of many on
the same dev data, 3.29 is optimistic. Final model = same settings, 2 seeds averaged, trained on all 255 dev children.
