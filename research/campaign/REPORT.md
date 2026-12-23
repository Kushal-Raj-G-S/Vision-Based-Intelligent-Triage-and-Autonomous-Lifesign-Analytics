# Campaign report - branch `opus56-eval`, 2026-12-23

## Headline
| | Before | After | Change (95% CI, by person) |
|---|---|---|---|
| **B. Breathing, chest video, 77 never-processed children (one-shot)** MAE | 3.22 [2.41, 4.25] | **2.31** [1.81, 2.87] | **-0.92 [-1.82, -0.26]** |
| RMSE / median / within 2 / misses >5 / slope | 5.24 / 2.13 / 48% / 10 / 1.14 | 3.32 / 1.58 / 57% / 8 / 1.09 | |
| MAE on lowest / highest third of true rates | 2.4 / 4.1 | 2.0 / 2.5 | |
| **A. Heart rate, 30 unseen sessions, 18 people (one-shot)** MAE | 3.27 | candidate 3.30, **NOT shipped** | +0.03 [-0.76, +0.57] |
| Heart rate, all 125 sessions (unchanged) | 3.75 [2.74, 4.94], RMSE 6.68, median 1.88, within 5: 80%, >20: 5, slope 0.83 | same | candidate -0.13 [-0.40, +0.11] |
| HR speech / arithmetic (unchanged) | 6.35 / 3.67 | same | |
| Contact breathing BIDMC / CapnoBase (stride 6) | 1.05 / 1.72 | not worked on | |

Constant predictor: breathing test 9.82, HR test 9.40; both beaten.
**Limits of B:** it is for bare-chest video of children under five (flag `VITAL_RR_JUDGE`, OFF). It does not change the app's adult
breathing. Adult camera truth is still one person, so no adult gain is claimed.

## A: what was tried, and why heart rate did not improve
40+ configurations: outline-free colour, a 100-cell face grid from raw video (POS, CHROM, green, motion-regressed; 10 and 20 s), a learned
selector, Viterbi, adding the old patches, down-weighting bad labels, a landmark tracker, snapping, confidence gating.
Whole-face CHROM with no learning beats the app's classical method (7.34 vs 11.23 dev MAE), but not the shipped ensemble (3.90).
**Error budget and ceiling.** Two standard readings of the UBFC-Phys wristband disagree by >10 BPM in 23 of 75 sessions; only 42% of speech
seconds have a consistent reference. Those plus the unreliable oximeter clips (39 of 125 sessions) hold 51% of all HR error. Where the
reference is consistent the shipped error is **2.69** (label noise there about 1.8). In 12 of 95 dev sessions none of 44 signals is within
10 BPM of the label. A perfect per-session choice between the shipped and the new method gives 3.22 on dev. To go lower: ECG-referenced video.
**B ceiling:** the right rate is among the candidates almost always (oracle 1.02 dev), so better choosing and more labelled video still help.

## What changed (commits on the branch; nothing pushed)
- Breathing judge: `core/rr_judge.py`, `models/rr_judge.npz` (numpy only, 38 kB).
- Never show stale or invented vitals: face gone 5 s, camera lost, server lost, still photo (it showed a made-up HR 72 / RR 16).
- No heart rate below 6 frames/s, and triage then forces manual review. Simulated error: 2.2 at 10 fps, 5.9 at 5, 16 at 3 (29 sessions, in-sample).
- Access: API listens on this computer only; foreign websites and other machines refused. Before: anyone on the Wi-Fi could wipe the database.
- RR <= 8 is no longer "normal" and needs review (ESI and priority unchanged). HRV hidden at its 100 ms ceiling.
- Broken uploads rejected; phone layout; "server offline" alarm; clearer delete warning. 22 new tests; the bug fixes were written against tests that failed first.

## Briefing statements refuted
3.75 is a post-hoc pick of ~22 combinations, not a clean result. Live adult breathing was never validated (one paced recording, 0.32 now).
Wall patches do move a little (correlation up to +0.52 with a shoulder). `validate_rr_bidmc.py` fails without `--root`.
(This session wrote that briefing, so this earns no credit.)

## Corrected during the work
I first blamed Windows throttling for the expo's 3 fps. The app loop in a minimised window ran at 58 fps with or without the fix. **Not shown.**

## Unverified
Any live-webcam accuracy; adult breathing; unplugging a real camera (tested with a fake one); full disk; killing a report build (tested in an
earlier session). Two tabs pulling the video stream still share one camera: known, not fixed.

## Top risks
1. Live HR and adult RR have no reference-checked accuracy. 2. The cause of 3 fps is unknown; the app now refuses instead of guessing.
3. RR 9-11 still shows "LOW" while triage says normal: a clinician must set that rule. 4. A second screen or kiosk on another device now needs
`API_KEY` or `VITAL_ALLOW_LAN=1` plus `VITAL_HOST=0.0.0.0`. 5. The HR test subjects were seen in earlier eras; only B's test was virgin.

## Next experiment
10 adults, webcam, chest-strap ECG or oximeter, paced breathing at 10/15/20/30: about 5 minutes each. It addresses risk 1 and
gives the judge adult training data.

## Confidence
Breathing judge beats the old method on chest videos of children like these: 95%. HR is limited mainly by reference quality on these datasets:
85%. The app no longer shows stale vitals in the tested cases: 90%.

## Self-assessment
Proud of: the breathing result surviving a one-shot test on untouched data, and finding that half the HR "error" sits on contradictory
references. Would not trust: any claim about adults or live use. With another day: collect the adult recordings; no further HR tuning.
Shallow, as planned: contact breathing, product review, reliability.
