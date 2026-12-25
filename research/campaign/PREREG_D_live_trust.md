# Pre-registration D: can the live heart rate be trusted? (written 2026-12-25, before any result below)

## Why
With no pulse in the signal (12 synthetic noise runs) the shipped ensemble still answered 77-103 BPM. On all six distinct live webcam runs only
19-54% of its picks lie within 6 BPM of its own answer (strong synthetic pulse: 57-100%, noise: 1-34%). The 3.75 BPM figure (recorded videos,
unseen people) is not affected, but a live number near 80-90 is weak evidence of a real measurement.

## Already seen (so not independent evidence)
On the 125 sessions, out-of-fold certainty of the round-2 tracker ranks the shipped error (Spearman -0.46), and selector agreement does so on 95
dev sessions (-0.36). The HR one-shot test set was spent in round 1: everything here is cross-validation by person, which is weaker.

## D1 - colour without the painted boxes
`core/camera.py` draws the coloured box outlines on the frame BEFORE averaging the skin patches, so paint is inside the average.
Arms, identical code, folds (8, by person) and seeds, selector + tracker retrained per arm:
* old    : cached production colour (painted)
* clean  : same boxes, no paint
* steady : no paint; box centre EMA 0.05 with sub-pixel crop, size held until it changes by more than 8%, snap if centre is off by > 10% of width
Settings are fixed; no tuning. The better of clean/steady on the 95 dev sessions is the candidate; it is scored on all 125.
Primary: session MAE of candidate minus old, paired bootstrap over people. This is a bug fix, so the rule is non-inferiority:
SHIP if the upper 95% bound is <= +0.30 BPM AND the mean difference is <= 0 AND misses > 20 BPM are not more. Otherwise keep the old colour.

## D2 - a "not sure" state
Agreement = mean over the two models of the share of picks within 6 BPM of the final answer. Computed out-of-fold.
Negative controls with no pulse: the wall patches of the same videos (dataset/cache/grid, `bg`), run through the same models.
Threshold = 95th percentile of wall agreement among the training folds' people; applied to held-out people.
SHIP if, on held-out people: >= 90% of wall controls are flagged, AND shown sessions have lower MAE than hidden ones (95% CI excludes 0),
AND at least 60% of real sessions are still shown. If only coverage fails, report it and do not ship that threshold.

## D3 - breathing wall check
Now: any wall patch with a sharp rhythm within 1.5/min of the body's caps confidence at 10. Proposal: veto only if the wall ALSO moves, in the
breathing band, at least 25% as much as the body (a wall rhythm that is far smaller cannot be the cause of the body's).
Truth: expert counts of the 255 dev children (tracks cached) and the paced adult recording. Simulated camera shake: one common sine added to every
region of real tracks. SHIP if error of the shown readings does not get worse (upper 95% bound <= +0.20/min) AND >= 95% of the shake
cases vetoed today stay vetoed.

## Addendum 1 (2026-12-25, before any D1-D3 result)
* D1: the cached production boxes were empty for the Haar tracker, so the production camera code is re-run on every video (its painted colour matches
  the cache to 1e-5). Arms, folds and rule unchanged.
* D3: the children's tracks contain no wall patch, so they cannot test a wall check. Replacement data: adult MCD webcam tracks (cached, with wall
  patches; no breathing truth) and the paced adult recording (truth 10 then 20/min). Replacement measures: (a) paced recording: error of shown
  readings and how many are shown; (b) MCD: left/right shoulder agreement within 2/min among readings that ONLY the current rule vetoes, compared
  with readings never vetoed - if freed readings agree as often, they were good readings; (c) simulated camera shake added equally to every region
  (all of those runs): share vetoed today that stays vetoed.
  SHIP if (a) error is not worse by more than 0.2/min, (b) agreement of the freed readings is at least 80% of that of never-vetoed readings,
  (c) >= 95% stay vetoed. Ratio 25% is fixed.

## Result D3 (2026-12-25): size test FAILED, not shipped
(a) paced error 0.40 -> 0.38 pass; (b) freed readings' shoulder agreement 70% vs 68% pass; (c) shake still vetoed 92.4 / 94.2 / 93.1%, below 95%: FAIL.

## Addendum 2: D3b, a second attempt (registered before running it)
Looking at the one live run that prompted this: the wall "movement" was ~0.03 px of tracking noise on ONE side; left and right wall were uncorrelated
(about 0). Real camera shake or exposure change moves both walls together. Rule D3b: when two wall patches exist, veto only if their in-band motion
over the window correlates at >= 0.5; with one patch, today's rule stays. Same data, same three pass limits as D3 (a, b, c). That live run suggested the
rule, so it is not evidence; MCD (109 videos), the paced recording and the shake simulation are. No third attempt.

## Result D3b (2026-12-25): FAILED, not shipped. No third attempt.
(a) paced error 0.40 -> 0.38 pass; (b) 546 freed readings, shoulder agreement 82% vs 68% pass; (c) shake still vetoed 51 / 53 / 76%: FAIL (limit 95%).
The breathing engine is unchanged. Effect on the live run that raised the question would have been 17.1 -> 17.3/min.

## Addendum 3 (2026-12-25 18:27, before any D1/D2 score exists)
Tracker cross-validation: 1 seed per fold (as in the shipped model's own out-of-fold run) and a faster but equivalent numeric setup (TF32, fused AdamW,
bfloat16 forward pass; same loss on a fixed test). Applied identically to all three colour versions. Reason: 93 minutes per version otherwise.

## Results D1 and D2 (2026-12-25 19:19; full output in RESULT_D.txt)
* D1 PASS. Session MAE on unseen people: old painted colour 3.96, clean 3.93, steady **3.38**. Steady minus painted -0.59 [-1.15, -0.09]; misses >20 BPM 5 -> 5.
  Against the models shipped until today (3.75, older face detections) the change is -0.37 [-0.83, +0.07], i.e. NOT statistically certain.
  Steady was picked over clean on 95 of the same 125 sessions, so 3.38 is slightly optimistic. Cross-validation, not a fresh test set.
* D2 PASS (steady). Wall controls without any pulse: the models answer 84-102 BPM, 94% are flagged. Real sessions shown: 87%, error 2.84; hidden: 13%, error 7.05,
  difference [+1.09, +7.18]. First 90 s only: 94% flagged, 84% shown, 3.07 vs 7.67.
  Caution: sessions with 40-55% agreement pass the threshold but still err by about 6 BPM.
