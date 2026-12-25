#!/usr/bin/env python3
"""
Complete Video Analysis for Final Accurate Results
Processes entire video and returns final vital signs
"""
import sys
import os
import statistics
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
from core.rppg import AdvancedRPPG
from core.camera import Camera

# Correction-model feature order must match whatever FEATURE_COLUMNS the
# loaded model was actually trained on — the model has no idea what a
# column "means", it was trained on this exact positional order. This is
# the 10-feature schema the currently-deployed models/cv_folds/ and
# models/bpm_correction_gbr.joblib were trained on (Huber loss, verified
# 6.48 BPM session MAE — see data/evolution/12-huber-loss.md). A richer
# 16-feature schema (adding harmonic_ratio/motion_delta/pos_bpm/
# chrom_pos_disagreement/rolling stats) was prototyped and cheaply tested
# on a small subset (see data/evolution/ — the "big task" write-up) with
# no clear win yet; scripts/build_ml_dataset.py already supports building
# that richer dataset, but this live-correction path intentionally still
# matches what's actually deployed until a full retrain+validation proves
# the richer set is worth switching to.
_CORRECTION_FEATURE_ORDER = [
    "bpm", "sqi", "snr_db", "stability_score", "rr", "rr_confidence",
    "hrv", "stress_index", "filt_low", "filt_high",
]
_ROLLING_WINDOW = 30  # cycles — only used if/when the richer feature set above is adopted
_correction_model_cache = {}


def _load_correction_model(path):
    """Lazily load + cache a joblib-serialized correction model (see
    scripts/train_correction_model.py --save-final). Cached at module level
    so a batch validation run over many videos doesn't reload it per file."""
    if path not in _correction_model_cache:
        from core.ml_compat import load_joblib_compat
        _correction_model_cache[path] = load_joblib_compat(path)
    return _correction_model_cache[path]


def _median_iqr_filtered(values):
    """Same median + 1.5xIQR outlier-exclusion approach as
    AdvancedRPPG.get_final_summary(), applied here to the ML-corrected
    per-cycle readings instead — kept as a local, separate implementation
    rather than modifying core/rppg.py again, since this is an experimental
    correction layer bolted onto the validated core, not a change to it."""
    if not values:
        return None
    median_val = statistics.median(values)
    sorted_v = sorted(values)
    n = len(sorted_v)
    q1, q3 = sorted_v[n // 4], sorted_v[(3 * n) // 4]
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    filtered = [v for v in sorted_v if lo <= v <= hi] or sorted_v
    return statistics.median(filtered)


def analyze_video_complete(video_path, process_stride: int = 1, correction_model_path: str = None,
                           use_ensemble: bool = False):
    """
    Analyze complete video and return final results

    Args:
        video_path: path to the video file.
        correction_model_path: optional path to a joblib-serialized ML
            correction model (see scripts/train_correction_model.py
            --save-final). When given, each cycle's classical DSP output is
            corrected by the model before being folded into the session
            final_bpm, and the result dict gains 'final_bpm_classical' /
            'final_bpm_corrected' so both can be compared honestly rather
            than silently replacing one with the other.
        process_stride: run the full DSP pipeline (Welch PSD + cubic-spline
            HRV — the expensive parts of process_ppg_signal()) only every
            Nth frame instead of every single frame. `add_frame()` still
            runs every frame regardless, so the signal buffer stays
            complete — this only reduces how often we re-run the FFT/HRV
            fit on a window that hasn't meaningfully changed between
            adjacent frames. Default 1 preserves exact prior behavior (used
            by the live product path via agents/tools.py). Batch validation
            over long videos (e.g. 10-minute clips) should pass a higher
            stride — recomputing a full Welch+cubic-spline pass on every
            single one of 18,000 frames is what turned validating a handful
            of long real videos into an hours-long run in practice.

    Returns:
        dict with final BPM, confidence, and quality metrics
    """
    print(f"\n{'='*70}")
    print(f"ANALYZING: {video_path}")
    print(f"{'='*70}\n")

    # Initialize — camera FIRST, so we can read the video's ACTUAL frame
    # rate rather than assuming 30fps. Videos not encoded at ~30fps (several
    # real UBFC-rPPG subjects are ~23.2fps) were getting a deterministic,
    # confidently-wrong reading scaled by (30 / real_fps) — a completely
    # different bug from the harmonic lock-on issue, found by tracing why
    # subject25's reading was rock-stable and confident, yet still wrong.
    camera = Camera(source=video_path)

    # FAIL FAST on a bad/missing source. Camera.get_frame() in dummy_mode
    # returns an endless "waiting for camera" placeholder frame (correct
    # behaviour for the live MJPEG stream, which should keep displaying
    # something rather than end) — but it NEVER returns frame_bytes=None,
    # which is the only stop condition this loop checks. A bad video_path
    # here used to spin forever generating placeholder frames, burning CPU
    # indefinitely with no error and no result. Found the hard way: a test
    # script passed a nonexistent path and the process ran for 2+ hours
    # before anyone noticed it could never finish.
    if camera.dummy_mode:
        return {
            'success': False,
            'error': f'Could not open video source: {video_path}',
            'frames_analyzed': 0,
        }

    video_fps = camera.get_source_fps(default=30.0)
    rppg = AdvancedRPPG(fps=int(round(video_fps)), window_size=max(300, int(video_fps * 10)))

    # HR ensemble (core/hr_ensemble.py): reported alongside, never in place of, 'bpm'. Opt-in so every validation script
    # keeps its exact old behaviour; agents/tools.py turns it on for the product path. Needs every frame (stride 1).
    ensemble = None
    if use_ensemble and process_stride == 1:
        from core.hr_ensemble import HREnsembleSession, load_models
        hr_models = load_models()
        if hr_models is not None:
            rppg.capture_spectra = True
            ensemble = HREnsembleSession(hr_models, int(round(video_fps)), max(300, int(video_fps * 10)),
                                         threaded=True, drop_when_full=False)
    print(f"Detected source FPS: {video_fps:.2f}")

    frame_count = 0
    bpm_readings = []
    corrected_readings = []  # only populated when correction_model_path is given

    correction_bundle = _load_correction_model(correction_model_path) if correction_model_path else None

    # Second line of defence: an absolute frame cap. Even a genuinely long
    # video shouldn't need more than this (100,000 frames is ~55min @ 30fps,
    # well beyond every real clip validated in this project) — if some
    # future bug reintroduces runaway looping, this guarantees termination
    # instead of a silent multi-hour hang.
    MAX_FRAMES = 100_000

    print("Processing video frames...")

    # Process entire video
    while True:
        if frame_count >= MAX_FRAMES:
            print(f"[WARNING] Hit the {MAX_FRAMES}-frame safety cap — stopping early. "
                  f"This should not happen on a real, correctly-opened video file.")
            break

        frame_bytes, roi_data, is_moving, motion_delta = camera.get_frame()

        if frame_bytes is None:
            break

        if roi_data is not None:
            avg_r, avg_g, avg_b = roi_data

            # Add to rPPG — every frame, regardless of stride, so the
            # buffer/window content is unaffected by the stride.
            rppg.add_frame((avg_r, avg_g, avg_b), motion_delta=motion_delta)

            if frame_count % process_stride != 0:
                frame_count += 1
                continue

            # Process with the configured projection algorithm (CHROM/POS)
            result = rppg.process_ppg_signal()
            if ensemble is not None:
                ensemble.feed((avg_r, avg_g, avg_b), motion_delta, result)

            if result['ready'] and result['bpm'] > 0:
                # Capture the FULL vitals set, not just bpm/confidence — rr,
                # hrv and stress_index were previously discarded here, which
                # silently meant every file-based triage run reported
                # rr=hrv=stress_index=0 regardless of what the DSP pipeline
                # actually computed (making Compensated Shock detection
                # impossible for any uploaded video).
                bpm_readings.append({
                    'bpm': result['bpm'],
                    'confidence': result['confidence'],
                    'sqi': result.get('sqi', result['confidence']),
                    'rr': result.get('rr', 0.0),
                    'rr_confidence': result.get('rr_confidence', 0.0),
                    'hrv': result.get('hrv', 0.0),
                    'stress_index': result.get('stress_index', 0.0),
                    'frame': frame_count,
                })

                if correction_bundle is not None and result.get('sqi', 0) > 15:
                    filt_band = result.get('filter_band_hz', [0.0, 0.0])
                    feat_row = [
                        result['bpm'], result.get('sqi', 0.0), result.get('snr_db', 0.0),
                        result.get('stability_score', 0.0), result.get('rr', 0.0),
                        result.get('rr_confidence', 0.0), result.get('hrv', 0.0),
                        result.get('stress_index', 0.0), filt_band[0], filt_band[1],
                    ]
                    feat_arr = np.array([feat_row])
                    scaler = correction_bundle.get("scaler")
                    if scaler is not None:
                        feat_arr = scaler.transform(feat_arr)
                    corrected_bpm = float(correction_bundle["model"].predict(feat_arr)[0])
                    if 40.0 <= corrected_bpm <= 180.0:
                        corrected_readings.append(corrected_bpm)

        frame_count += 1
        if frame_count % 30 == 0:
            # Plain ASCII — Windows console (cp1252) can't encode U+2713 (checkmark),
            # which crashed batch validation runs before any results printed.
            print(f"  [ok] Processed {frame_count} frames...")

    print(f"\n[ok] Complete: {frame_count} frames analyzed\n")

    # Calculate final results
    if len(bpm_readings) > 0:
        # Use last 10 readings for confidence/SQI/stability display stats
        recent_readings = bpm_readings[-10:] if len(bpm_readings) >= 10 else bpm_readings

        # final_bpm specifically comes from rppg.get_final_summary() — its
        # IQR-filtered median over the engine's OWN admitted bpm_history,
        # not a plain mean of whichever 10 readings happen to fall at the
        # end of the clip. This used to be two different "final answer"
        # algorithms for the same concept: the live webcam path (web/routes.py)
        # already used get_final_summary(); this file-based/batch path used
        # its own "mean of last 10" instead. That mattered in practice — on a
        # video where the BPM tracker settles into a wrong lock right at the
        # very end (a real case found via subject41), "last 10 readings"
        # reports whatever the tail happens to be, while the full-history
        # median correctly reflects that the correct rate dominated most of
        # the clip. Two call sites silently disagreeing about something this
        # safety-relevant is its own bug, independent of any DSP accuracy fix.
        summary = rppg.get_final_summary()
        final_bpm = summary.get('final_bpm')
        if final_bpm is None:
            final_bpm = np.mean([r['bpm'] for r in recent_readings])

        final_confidence = np.mean([r['confidence'] for r in recent_readings])
        stability = np.std([r['bpm'] for r in recent_readings])
        final_sqi = np.mean([r['sqi'] for r in recent_readings])

        # Respiration/HRV/stress readings are noisier and take longer to
        # stabilise than HR — only average over readings where the engine
        # itself reported reasonable confidence, so a few noisy early frames
        # don't null out a perfectly good final reading.
        # Threshold matches core/clinical.py's RR_CONFIDENCE_LOW (30%) — see
        # web/routes.py's identical gate for why 10% was too permissive.
        # final_rr comes from get_final_summary() for exactly the same reason
        # final_bpm does (see the long comment above): a "mean of the last 10
        # readings" is a DIFFERENT algorithm from the engine's own
        # IQR-filtered median over its full admitted rr_history, and having
        # two disagreeing definitions of one safety-relevant number is its own
        # bug. This path used to use the mean-of-last-10 form for RR even
        # after HR had been fixed — so RR still had the flaw HR no longer did.
        #
        # It also matters much more now than it used to: RR is estimated over
        # a 60 s window and updated at _RR_UPDATE_HZ, so the last 10 readings
        # can easily span only the final couple of seconds of a clip, whereas
        # the session median reflects the whole recording. Measured on BIDMC,
        # session-level aggregation is worth more than 2x on MAE
        # (2.89 -> 1.37 br/min) — see scripts/validate_rr_bidmc.py.
        final_rr = summary.get('final_rr')
        if final_rr is None:
            # Engine had too few confident RR readings to form a median. Do
            # NOT silently substitute a noisier estimate — 0.0 is the
            # established "not measured" signal here, and
            # core.clinical.assess() handles rr=0 correctly by assessing on
            # heart rate alone.
            final_rr = 0.0

        # Confidence is aggregated over every confident reading in the
        # session (not just the tail), to match the fact that final_rr is now
        # a whole-session median rather than a tail average.
        rr_conf_valid = [r['rr_confidence'] for r in bpm_readings
                         if r['rr'] > 0 and r['rr_confidence'] >= 30]
        hrv_valid = [r['hrv'] for r in recent_readings if r['hrv'] > 0]
        stress_valid = [r['stress_index'] for r in recent_readings if r['stress_index'] > 0]

        # Aggregate rr_confidence over the SAME readings that fed final_rr,
        # so a downstream consumer (core.clinical.assess) can tell how
        # trustworthy final_rr really is instead of assuming it's reliable.
        final_rr_confidence = round(float(np.mean(rr_conf_valid)), 1) if rr_conf_valid else 0.0
        final_hrv = round(float(np.mean(hrv_valid)), 1) if hrv_valid else 0.0
        final_stress = round(float(np.mean(stress_valid)), 1) if stress_valid else 0.0

        result_dict = {
            'success': True,
            'bpm': round(final_bpm, 1),
            'confidence': round(final_confidence, 1),
            'sqi': round(float(final_sqi), 1),
            'stability': round(stability, 1),
            'rr': final_rr,
            'rr_confidence': final_rr_confidence,
            'hrv': final_hrv,
            'stress_index': final_stress,
            'quality': round(float(final_sqi), 1),
            'frames_analyzed': frame_count,
            'valid_readings': len(bpm_readings),
            'mode': 'FACE'
        }

        # Reported alongside, never in place of, the classical 'bpm' above —
        # this is an experimental correction layer being A/B compared against
        # the validated classical pipeline, not a silent replacement of it.
        if correction_bundle is not None:
            corrected_final = _median_iqr_filtered(corrected_readings)
            result_dict['final_bpm_classical'] = round(final_bpm, 1)
            result_dict['final_bpm_corrected'] = (
                round(corrected_final, 1) if corrected_final is not None else None
            )
            result_dict['corrected_readings_count'] = len(corrected_readings)

        if ensemble is not None:
            ensemble.finalize()
            est = ensemble.estimate()
            if est['bpm'] is not None and not est['error'] and est['n_selector'] >= 3:
                result_dict['final_bpm_ensemble'] = round(est['bpm'], 1)
                result_dict['bpm_selector'] = None if est['selector'] is None else round(est['selector'], 1)
                result_dict['bpm_tracker'] = None if est['tracker'] is None else round(est['tracker'], 1)
            if est['sure'] is not None or est['checking']:        # only when models/hr_trust.json is in use
                result_dict.update(hr_sure=est['sure'], hr_checking=est['checking'], hr_agreement=round(est['agreement'], 1))
        return result_dict
    else:
        if ensemble is not None:
            ensemble.close()
        return {
            'success': False,
            'error': 'No valid BPM readings detected',
            'frames_analyzed': frame_count
        }


if __name__ == '__main__':
    video_path = sys.argv[1] if len(sys.argv) > 1 else 'uploads/face.mp4'
    
    results = analyze_video_complete(video_path)
    
    print(f"{'='*70}")
    print("FINAL RESULTS")
    print(f"{'='*70}\n")
    
    if results['success']:
        print(f"HEART RATE: {results['bpm']} BPM")
        print(f"CONFIDENCE: {results['confidence']}%")
        print(f"STABILITY: +/-{results['stability']} BPM")
        print(f"SIGNAL QUALITY: {results['quality']}%")
        print(f"\nFrames Analyzed: {results['frames_analyzed']}")
        print(f"Valid Readings: {results['valid_readings']}")

        # Health assessment
        bpm = results['bpm']
        if 60 <= bpm <= 100:
            print(f"\nSTATUS: NORMAL (Resting heart rate)")
        elif bpm < 60:
            print(f"\nSTATUS: BRADYCARDIA (Low heart rate)")
        else:
            print(f"\nSTATUS: TACHYCARDIA (Elevated heart rate)")
    else:
        print(f"ERROR: {results['error']}")
        print(f"   Frames analyzed: {results['frames_analyzed']}")
    
    print(f"\n{'='*70}\n")
