# Era 29 — motion respiration: the camera measures breathing after all (2026-11-21/22)

## 1. The Era 28 verdict was withdrawn: the yardstick was broken
Era 28 judged six camera methods against one "silver" reference (the production RIV-fusion estimator run on the
contact pulse sensor shipped with UBFC-rPPG / UBFC-Phys) and concluded "the camera carries no breathing information".
`scripts/rr_reference_audit.py` ran a SECOND, independent breathing estimate on the same contact signal (RSA: beat
interval rise/fall, immune to the sensor's own gain/clipping — the UBFC-rPPG pleth is visibly clipped flat). The two
contact estimates disagree with each other as much as the camera disagreed with them: corr +0.07, MAE 5.49 br/min.
**UBFC has no usable breathing truth; Era 28 measured nothing.** The "not a fusion problem / no channel carries
information" conclusions in `28-rr-camera-signal-investigation.md` stand only as "nothing agreed with a reference
that does not agree with itself".

## 2. New engine: `core/rr_motion.py`
Breathing moves shoulders, chest and head a few pixels at webcam distance. Each region is tracked as a SUB-PIXEL
vertical position by phase correlation against an 8 s keyframe (not frame-to-frame, which turns noise into drift).
- Regions from a stable face box: left/right shoulder strips (straddling the shoulder outline), chest, face, and two
  **wall** patches above/beside the head as a control: breathing cannot move a wall.
- Wall motion is subtracted from body channels (camera shake / exposure pseudo-motion), and a body rhythm that the
  wall also shows is vetoed.
- Confidence = fused peak sharpness, raised when left and right shoulders agree, cut when they disagree.
- `LiveMotionRR`: re-anchors when the person moves >25%, 30 s windows every 1 s, gate conf >= 30 (same as the app),
  `recent()` (last 8 readings, live gauge) and `summary()` (IQR median, triage / video end).
- Spectrum weighting by age, each from real truth: velocity (emph 2) under 5 years, emph 1 otherwise.
Pure numpy + OpenCV. Wired into `web/routes.py` (live AND upload, one feed point in `generate_frames`) and
`agents/tools.py::get_vitals_dict` (triage gets `rr_source: 'motion'`); the rPPG RIV path is the automatic fallback.
`VITAL_RR_MOTION=0` turns it off.

## 3. Evidence, in order of strength (do not overclaim beyond this)
| Test | Result |
|---|---|
| Positive control: known motion injected into real video | found at 0.25 px (10 and 27 br/min); whole-frame shake rejected (`scripts/test_rr_motion_live.py` PASS) |
| **Adult, real truth: the user's own webcam, paced 45 s at 10 then 45 s at 20 br/min** (`tools/rr_recorder.py --showcase`, `scripts/rr_lab_eval.py --live`) | fused motion MAE **0.20** br/min, 100% of windows within 2 (14 windows); per part 10.2 / 19.8. Shipped RIV: 9.97 on the slow part, **zero readings** on the fast part |
| Same recording through the real app upload path (Flask, `/video_feed`, `/status`) | gauge 10.1-10.6 during the 10/min part, 20.0-20.4 from ~20 s after the switch; video-end RR 19.2 (old method 10.2) |
| Adults, no truth: left vs right shoulder agree <=2 br/min | UBFC 79% (chance 22%), MCD-rPPG 75% (chance 19%) |
| Children <5, expert two-reviewer counts (Mendeley 10.17632/72dd3rkttf.2) | 15 tuning videos: MAE 2.77, r +0.94, WHO fast-breathing 3/4 (optimistic, settings chosen on them). Held-out run (pre-registered in `29-rr-preregistration.md`) stopped part-way at user's request — finish for the paper |

**ONE adult recording, one person, paced breathing.** It proves the engine follows real adult breathing on this
webcam and beats what shipped; it is not a population accuracy figure. Paced breathing is larger and more regular than
natural breathing. Treat any adult number as n=1 until more recordings exist (`tools/rr_recorder.py`).

## 4. What did NOT work / could not be used (keep)
- **MCD-rPPG (600 adults, front webcam, physician-counted RR)**: the label is a separate spot count (integers 15-24).
  Its own finger pulse recorded DURING the video does not reproduce it (RSA vs physician MAE 5.84, r +0.12), and no
  camera channel shows excess power at the counted rate (truth/random power ratio 0.72-1.09 — same as the wall).
  Unusable as RR truth. Cached motion is in `dataset/cache/mcd_motion/` (label-free analyses only).
- The learned peak selector (`scripts/rr_selector.py`) trained on MCD labels: worse than guessing (MAE 4.67 vs 1.38) —
  expected once the labels proved unusable. Re-train only on real truth (recorder sessions).
- Velocity spectrum (emph 2) on adults pushed estimates high on MCD; on the paced adult recording emph 0/1/2 were all
  within 0.15-0.51 — emph 1 chosen for coverage (39/40 readings shown).
- Common-mode rejection / shading channel on lap-held infants: small gains only; the parent's own breathing rocks the
  child. Velocity weighting was the fix there.
- Free adult video+breathing datasets: none found (HF, Zenodo, Figshare, Mendeley, Dataverse searched by API).
  COHFACE / MAHNOB / BP4D are gated. MPSC-RR (HF) ships videos only, no belt data.

## 5. Known limits
- Gauge lags ~20 s after a breathing change (30 s window) — steadiness vs speed trade-off.
- Needs shoulders in frame; a tight face crop leaves only the face channel.
- `tools/rr_recorder.py` webcams deliver ~20 fps, not 30: the recorder now rewrites the AVI header with the measured
  rate so an UPLOADED recording plays at real speed (live sessions use real timestamps and were never affected).
