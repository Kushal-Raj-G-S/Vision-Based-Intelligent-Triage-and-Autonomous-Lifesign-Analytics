# Era 28 — does ANY camera signal carry real respiration information? Four independent tests say no (so far)

2026-11-16/17. Continues the fork's work (Era 25's plan, `scripts/rr_silver_check.py`) after it found the
shipped RIV-fusion RR is worse than guessing the average, in every condition, on the full real-video set, and
was about to check whether that's a FUSION problem or whether no individual channel carries information. This
era answers that question, then tests two more structurally different signal sources — and finds the same
result every time.

## The "silver" reference, and why it's trustworthy

`scripts/rr_silver_check.py` (built by the fork) runs the project's own validated RIV-fusion RR estimator on
the CONTACT pulse-oximeter waveform the UBFC-rPPG/UBFC-Phys videos ship with, instead of the camera signal —
free, no download needed, and the same algorithm that scores ~1 br/min MAE on BIDMC/CapnoBase. Checked here
before trusting it against the camera (`scripts/rr_channel_diag.py`'s diagnostics): of 4373 silver windows
across 117 sessions, 56.3% clear the project's own 30% confidence gate, with a strongly BIMODAL confidence
distribution (10th/25th percentile ~1%, 50th/75th/90th percentile 81-99%) — when it's confident it's VERY
confident (near-perfect RIAV/RIIV agreement on the clean contact signal), not uniformly marginal. Only 5 of 117
sessions have zero usable windows. This rules out "the reference itself is too unreliable to judge anything
against" as an explanation for what follows.

## Method 1 & 2 — RIAV and RIIV, window-level, not just session-level

`scripts/rr_channel_diag.py` monkeypatches the ALREADY-RUNNING production RR estimator's own `_riv_candidate`
calls (no re-derivation) to capture the un-fused RIAV-only and RIIV-only candidate at every real RR recompute,
from the real per-frame camera replay, then pairs each against the nearest silver window (<=3s apart). Far more
statistical power than the fork's session-level check (one point per session): ~13500-14800 paired windows
across 111-ish of 117 sessions, both on the production Haar-cascade colour AND on the Era-21 clean
outline-free landmark colour (`--roi-dir roi_mp --variant clean`):

| colour | channel | n | MAE | corr | baseline MAE |
|---|---|---|---|---|---|
| Haar (production) | RIAV | 13509 | 5.57 | +0.05 | 4.28 |
| Haar | RIIV | 13509 | 6.11 | +0.00 | 4.28 |
| Haar | fused (ships) | 13509 | 5.86 | +0.03 | 4.28 |
| clean landmark | RIAV | 14843 | 5.43 | +0.07 | 4.23 |
| clean landmark | RIIV | 14843 | 6.38 | -0.04 | 4.23 |
| clean landmark | fused | 14843 | 6.05 | -0.01 | 4.23 |

**Answer to the fork's open question: it is NOT a fusion problem.** Neither individual channel carries real
information (correlation ~0 either way); fusing them doesn't help or hurt much because there is nothing good to
preserve or lose. **The Era-21 clean-colour fix that helped heart rate enormously (19.87 -> 8.15 MAE) does
NOTHING for respiration** — ruled out directly, not assumed. Holds in every breakdown tried: both datasets
(UBFC-rPPG is if anything worse: fused corr -0.05/-0.14 on Haar/clean), every UBFC-Phys condition (rest,
speech, arithmetic all ~0 or slightly negative), both colour sources.

## Method 3 — head-position wobble (not rPPG at all)

`scripts/rr_headmotion_diag.py`: the tracked face box's own Y-centre over time (already cached, zero extra
tracking cost), normalised by box height, detrended, band-passed at a FIXED 0.10-0.60 Hz (deliberately not the
HR-adaptive band the RIV channels use — this is a structurally different, motion-based signal with no reason to
share a cardiac-rate-linked search band), Welch peak in the same sliding 60s/3s windows.

`n=1747, MAE 6.63, corr +0.00`, loses to baseline (4.22) in every breakdown including the condition (Phys/rest)
that looked best in the fork's small-sample check. Same null result, from a completely different physical
signal and a completely different extraction method.

## Method 4 — chest/shoulder motion ENERGY (frame differencing)

`scripts/rr_chestmotion_diag.py`: mean absolute frame-to-frame pixel difference inside a box placed below the
tracked face (shoulders are genuinely visible in both datasets — checked by eye on real frames before building
this, see below). Needs re-decoding the real video (not just the cached colour means), which is **slow for
UBFC-Phys specifically**: 1024x1024 video, ~266s of raw OpenCV decode for ONE 3-minute session (confirmed
decode itself, not my processing, is the bottleneck) -> ~5-6 hours for all 75 Phys sessions. Ran on the 42 fast
UBFC-rPPG sessions only so far (deliberately did NOT run the slow Phys portion concurrently with the
clean-colour job above — two CPU-bound jobs fighting for cores was already directly observed once in this
project to make both crawl near-halt, see the "Style/process notes" section of `CLAUDE.md`).

`n=81, MAE 6.33, corr -0.04`, loses to baseline (5.46). Small n (most 52s UBFC-rPPG clips are too short to give
more than 1-3 sixty-second windows — a limitation of my ad-hoc windowing, not of the production engine, which
can produce readings on a shorter accumulated buffer) but the same direction as every other method.

## Verified the video framing actually supports a chest-motion signal

Before building method 4, pulled a real frame from each dataset rather than assuming: UBFC-rPPG (640x480) shows
head+shoulders with ~146px below the tracked face box; UBFC-Phys (1024x1024, tighter crop, person often in a
baggy hoodie) still has ~226px below the box. Chest IS visible in both — the null result is not because there
was nothing to measure.

## Honest summary so far

**Four independent signal-extraction methods (RIAV, RIIV, head motion, chest motion), across two colour
sources, both datasets, every condition, all converge on the same answer: no detectable correlation with true
breathing, all losing to the trivial "always guess the average" baseline.** This rules out: it being specifically
a fusion problem (methods 1/2); it being specifically the Haar-cascade ROI-colour noise Era 21 found for heart
rate (clean-colour rerun); it being specifically a face-only signal with no chest visible (methods 3/4 both use
regions outside the face). The silver reference used throughout has been checked and is not the weak link where
it clears its own confidence gate.

## Not yet tried / in progress when this file was written

- **Lucas-Kanade point tracking on the chest** (41x41 window, per a 2023 paper on this exact task) and **dense
  Farneback optical flow, vertical component only** (per CalibrationPhys's physically-motivated argument that
  webcam-distance respiration motion is almost entirely vertical) — genuinely different from method 4's crude
  frame-difference ENERGY, since both capture signed displacement/phase, not just "how much changed".
  `scripts/rr_opticalflow_diag.py`, running on the fast UBFC-rPPG set as this file is written.
- **MTTS-CAN** (Liu et al., NeurIPS 2020 oral; `github.com/xliucs/MTTS-CAN`) — a genuinely different approach:
  a pretrained end-to-end CNN (multi-task temporal-shift attention) that outputs respiration directly from
  36x36 face-motion input, no hand-built signal-processing pipeline at all. Weights (`mtts_can.hdf5`) cloned
  into `tools/mtts_can/repo/`. Two real findings before any test was run:
  1. the repo's only verified accuracy number is **1.47 BPM MAE for heart rate** (trained on PURE, tested on
     UBFC) — no respiration-specific number is given anywhere in the README, so its RR output must be tested
     against our own silver reference before trusting it, not assumed good because the HR number is good.
  2. its shipped `preprocess_raw_video()` does a naive centre-square-crop-then-rotate-90, which assumes
     portrait phone video — WRONG for our landscape (640x480) and square-but-not-portrait (1024x1024) lab
     footage. Using it as-is would silently feed the model background/badly-cropped frames and produce a
     meaningless result that could be misread as "the model doesn't work." Caught before running anything.
  - **Blocked**: the sandbox's own safety layer refused to let me execute the downloaded repo's code
    ("Unauthorized Access" — a reasonable caution around running third-party downloaded code). Not worked
    around; needs the user to either grant a Bash permission rule or decide this isn't worth pursuing. Every
    other method in this file is my own written code and was unaffected.
