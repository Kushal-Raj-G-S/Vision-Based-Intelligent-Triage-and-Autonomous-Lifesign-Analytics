# Era 29 — pre-registered respiration test (frozen BEFORE the held-out run)

Written 2026-11-21, before running the held-out evaluation below. Nothing in this configuration may be changed
after seeing held-out numbers; any later change must be reported as a new, separately-tuned result.

## Tuning set (already seen)
First 15 rows of the paediatric truth table (`Data Respiratory Rate Counting from Video Recording.dta`,
files 100-4616 … 100-4680). All settings below were chosen while looking at these 15 only.

Tuning-set result with the frozen config: MAE 2.77 br/min, median 1.93, within 5 = 87%, r = +0.94,
WHO fast-breathing sensitivity 75% (3/4) / specificity 91%. Optimistic by construction.

## Frozen configuration
- Engine: `core/rr_motion.py` grid mode, 4x4 tiles over the central 84% of the frame, frames downscaled to 480 px wide.
- Per tile: sub-pixel phase-correlation position (vertical AND horizontal) vs an 8 s keyframe, plus mean brightness.
- Common-mode rejection: per-frame median across tiles subtracted from every tile (per channel kind).
- Spectrum: whole clip, anti-aliased onto an 8 Hz grid, band 0.25-1.40 Hz (15-84 br/min), Hann periodogram,
  **velocity pre-emphasis (power x f^2)** — chosen on a physical argument (slow large sway out-powers fast shallow
  breathing in a position spectrum) before it was tried, then confirmed on the 15 tuning videos.
- Fusion: `fuse_all` (SQI^2-weighted sum of every tile's normalised spectrum, peak with parabolic refinement).
- Command: `python scripts/rr_peds_eval.py --skip 15 --grid-hz 8 --emph 2 --use yxi`

## Held-out set
Rows 16-332 (317 children), never looked at. Primary metric: MAE vs the expert panel; also median, within 2/3/5,
correlation, and WHO fast-breathing agreement. Baseline: always guessing the held-out median.

## What this does and does not show
Shows: whether camera MOTION carries recoverable breathing against real human-counted truth.
Does not show: accuracy on the product's real setting (a clothed adult, head and shoulders, at a webcam). These are
lap-held, bare-chested children under five filmed with a DSLR — a different and arguably harder scene. Adult
webcam accuracy still needs adult truth (the user's own recording, tools/rr_recorder.py).
