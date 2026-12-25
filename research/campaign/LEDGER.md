# LEDGER

| # | Claim | Evidence | Result | Status |
|---|---|---|---|---|
| 1 | Shipped HR ensemble MAE 3.75 on 125 sessions (out-of-fold) | metrics from results_sessions.csv + results_deep4_sessions.csv | 3.75 [2.74, 4.94], slope 0.83 | verified (number) |
| 2 | Briefing: "3.75 is a clean headline result" | data/evolution/22 (one of ~22 combinations scored on the same data; shipped weights trained on all 125) | post-hoc pick; shipped weights have no unseen test | REFUTED |
| 3 | Briefing: "live breathing validated on adults at 0.2" | data/evolution/29 section 3; scripts/rr_startup_eval.py (0.32 with the 20 s window) | one adult, paced, a recording | REFUTED |
| 4 | Briefing: "wall patches never move" | live run: corr(l_shoulder, bg_right) = +0.52, earlier this session; breathing-band motion 0.02-0.03% of face height | small but not zero | REFUTED |
| 5 | Briefing: "validate_rr_bidmc.py works with defaults" | run with --baseline --limit 1 | "No bidmc_*_Signals.csv found"; needs --root | REFUTED |
| 6 | BIDMC / CapnoBase contact breathing | validators with --root, stride 6 | session MAE 1.05 / 1.72 (docs at stride 3: 0.96 / 1.84) | verified |
| 7 | UBFC-Phys truth is internally inconsistent in many sessions | research/hr_campaign/label_audit.py | 35/75 differ >5 BPM, 23/75 >10 BPM between two readings of the same wristband | verified |
| 8 | Shipped HR error concentrates where the reference is inconsistent | dev Phys: verified 2.59, unverified 6.82 | all 4 gross misses unverified | verified |
| 9 | Windows throttles background/minimised python ~11x in Silent mode | research/fullspeed.py bench: 1.38 s -> 0.12 s | process opt-out fixes it | verified (benchmark) |
| 10 | Throttling caused the 3 fps expo demo | backend was started minimised in Silent mode | plausible, not reproduced on that day's setup | UNVERIFIED |
| 11 | Anyone on the LAN could wipe the queue / read patients | tests/test_access.py: 6 of 10 failed before, 0 after | fixed | verified |
| 12 | Stale HR stayed on screen after the face left | tests/test_stale_vitals.py: 5 of 6 failed before, 0 after | fixed | verified |
| 13 | RR 6/min was triaged "normal", no review | tests/test_clinical_low_rr.py failed before, passes after | fixed (review + wording; ESI unchanged) | verified |
| 14 | Breathing judge 3.22 -> 2.31 on 77 unseen children | research/rr_ensemble/final_test.py, FINAL_B.json; model committed before tracking the test videos | -0.92 [-1.82, -0.26] | verified |
| 15 | HR candidate does not beat the shipped ensemble | research/hr_campaign/final_test.py, FINAL_A.json | +0.03 test; -0.13 [-0.40, +0.11] pooled | verified (no improvement) |
| 16 | A better face tracker does not help HR | hr_select.py with HR_KEY=mp | 5.16 vs 4.91 dev | verified |
| 17 | HR collapses below 6 fps | scripts/hr_fps_sim.py, 29 paired sessions | 2.17 / 3.04 / 4.27 / 5.86 / 16.34 at 10/8/6/5/3 fps | verified (simulation, in-sample models) |
| 18 | Minimised window throttles the app loop | profile loop, minimised, flag 0 vs 1, twice | 54-58 fps both | REFUTED (corrects #9's implication, see #10) |
| 19 | API not reachable from the network | real server: 192.168.0.100:5002 refused, bound to 127.0.0.1 | refused | verified |
| 20 | Backend killed mid-session: vitals leave the screen | browser: HR 89 -> blank + SERVER OFFLINE within 5 s | | verified |
| 21 | Engine outputs unchanged | git diff main -- core/rppg.py core/hr_ensemble.py core/rr_motion.py core/camera.py is empty; synthetic 0.29/0.53/4.44; ensemble parity PASS; motion PASS | | verified |
| 22 | Frame cost not regressed | profile_live_loop.py | 18.1 ms (was about 20) | verified |
| 23 | Calibration cannot lower HR error | research/hr_campaign/calib.py | offset +0.01, linear +0.02, isotonic +0.58 MAE | verified |
| 24 | GPU-retrained whole-face tracker does not beat the shipped HR overall | tracker2.py + eval_round2.py | 3.97 vs 3.75, +0.22 [-0.29, +0.84] | verified (no improvement) |
| 25 | Models answer a normal-looking heart rate when there is no pulse | research/hr_trust/score.py, RESULT_D.txt | 125 wall traces: 84-102 BPM | verified |
| 26 | Paint-free colour from a steadier face box lowers HR error on unseen people | score.py | 3.96 -> 3.38, -0.59 [-1.15, -0.09]; vs earlier shipped 3.75: -0.37 [-0.83, +0.07] | verified (cross-validation; variant picked on 95 of the 125) |
| 27 | "Not sure" rule separates good from bad readings | score.py | 94% of no-pulse flagged; shown 87% at 2.84, hidden 7.05 | verified (cross-validation) |
| 28 | Looser breathing wall check | research/rr_wall/test_wall.py | lets simulated camera shake through | rejected, twice |
| 29 | Live webcam heart rate is accurate | - | only live recordings so far: 19-54% agreement | NOT shown; needs a reference recording |
| 30 | Hair on the forehead raises heart-rate error | research/hr_trust/forehead.py | still videos: clear 1.84 (27 people), covered 1.79 (7 people); all 125: rank correlation 0.05, p=0.55 | not shown (few covered people) |
| 31 | Live adult breathing follows the true rate | tools/breath_studio.py, research/rr_adult/analyse.py | one adult, 24 parts, 8-30/min: mean 1.01, median 0.36, 89% within 2, slope 1.01 | verified for one person |
| 32 | "Live breathing is stuck at 10-12" | same | parts at 14 to 30 all followed | REFUTED |
| 33 | Live heart rate in ordinary evening light (9-20 pictures/s) | skin trace of the same sessions, 17 scans of 90 s | "sure" in 3 of 17, median agreement 38% (walls without a pulse: 29%) | live heart rate still NOT shown |
