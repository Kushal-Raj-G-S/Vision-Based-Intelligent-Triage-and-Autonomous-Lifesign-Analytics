from flask import render_template, Response, jsonify, request, redirect
from urllib.parse import quote
from werkzeug.utils import secure_filename
from functools import wraps
import statistics as stats
import time
import cv2
import numpy as np
import os
import json
import re
import threading

# Import the web package which holds our shared state and configurations
from collections import deque

import web
from web.feed import Hub
from core.camera import find_available_cameras
from web.neon_db import (init_db, save_patient_record, get_all_patients, clear_all_patients,
                         next_token, set_patient_status, update_narrative,
                         save_new_patient, get_waiting_patients, warm_pool)

# Initialize the Postgres DB on startup
init_db()
warm_pool()

# Start ranking the AI models at boot, so the first patient never waits for the probe.
from agents import llm_pool as _llm_pool
_llm_pool.start_background_probe()

# Setup decorator shortcuts
app = web.app


def require_api_key(fn):
    """
    Gate a destructive endpoint behind X-API-Key when web.API_KEY is set.
    No-op (endpoint stays open) when API_KEY is unset, so local/dev usage is
    unaffected — see web/__init__.py for the warning this logs on startup.
    """
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if web.API_KEY and request.headers.get('X-API-Key') != web.API_KEY:
            return jsonify({'success': False, 'error': 'Unauthorized — missing or invalid X-API-Key header.'}), 401
        return fn(*args, **kwargs)
    return wrapper

def _parse_camera_index(raw_source):
    """Parse optional camera index from request; None means auto-detect."""
    if raw_source is None:
        return None
    if isinstance(raw_source, int):
        return raw_source
    source = str(raw_source).strip()
    if source == '':
        return None
    if source.isdigit() or (source.startswith('-') and source[1:].isdigit()):
        return int(source)
    return None


def _resolve_camera_source(raw_source):
    """Pick a working camera index — explicit choice or first real (non-virtual) device."""
    index = _parse_camera_index(raw_source)
    if index is not None:
        return index
    cam_list = find_available_cameras()
    if not cam_list:
        return None
    # Prefer first non-virtual camera (built-in webcam)
    for cam in cam_list:
        if not cam.get('is_virtual', False):
            return cam['index']
    # Fall back to first available even if virtual
    return cam_list[0]['index']


def release_camera_hardware():
    """Stop streaming and release the video device so the OS unlocks the camera."""
    try:
        web.session.stop_event.set()
        time.sleep(0.1)
        web.session.stop_event.clear()
        with web.session.processing_lock:
            if web.camera is not None:
                web.camera.release_video()
    except Exception as e:
        print(f"[APP] Camera release error: {e}")


def _median_iqr_filtered(values):
    """Same outlier-robust aggregation agents/tools.py::get_vitals_dict and
    scripts/analyze_video.py already use for the clinical/triage numbers —
    duplicated here (not imported) to match this codebase's existing
    pattern of keeping this small helper local to each call site.

    Used so the LIVE dashboard display (web.session.metrics, read by
    /status and generate_report) shows the same validated, session-
    aggregated number the clinical engine actually reasons about, instead
    of a single noisy instantaneous reading — see the live-vs-triage BPM
    discrepancy this was written to fix (dashboard showed 88.4 while the
    triage engine used a validated 50 for the same session)."""
    if not values:
        return None
    sorted_v = sorted(values)
    n = len(sorted_v)
    q1, q3 = sorted_v[n // 4], sorted_v[(3 * n) // 4]
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    filtered = [v for v in sorted_v if lo <= v <= hi] or sorted_v
    return stats.median(filtered)


def _classify(bpm):
    """
    Clinical heart rate classification (resting, adult) aligned with project PDF:
      < 60        → BRADYCARDIA   (slow)
      60 – 100    → NORMAL
      > 100       → TACHYCARDIA   (fast)
    """
    if not isinstance(bpm, (int, float)):
        return '--'
    if bpm <= 0:
        return 'INVALID'
    if bpm < 60:
        return 'BRADYCARDIA'
    if bpm <= 100:
        return 'NORMAL'
    return 'TACHYCARDIA'


def _classify_respiratory_rate(rr):
    """Adult resting respiratory rate classification (breaths/min) aligned with project PDF:
      < 12        → BRADYPNEA
      12 – 20     → NORMAL
      > 20        → TACHYPNEA
    """
    if not isinstance(rr, (int, float)):
        return '--'
    if rr <= 0:
        return 'INVALID'
    if rr < 12:
        return 'BRADYPNEA'
    if rr <= 20:
        return 'NORMAL'
    return 'TACHYPNEA'


def _face_box_payload():
    """Smoothed face box as fractions of the frame (x, y, w, h in 0..1), in the
    camera's RAW (un-mirrored) orientation, or None when no face is visible.
    The kiosk mirrors its preview, so it converts x -> 1 - (x + w)."""
    b = getattr(web.camera, 'last_face_box', None)
    if not b:
        return None
    x, y, w, h, fw, fh = b
    if fw <= 0 or fh <= 0:
        return None
    return {'x': round(x / fw, 3), 'y': round(y / fh, 3),
            'w': round(w / fw, 3), 'h': round(h / fh, 3)}


def _start_hr_ensemble(fps: float) -> None:
    """(Re)start the per-session HR ensemble next to a freshly built rPPG engine. Caller holds processing_lock.
    No-op (session.hr_ensemble = None) when the models are unavailable, so the old path runs unchanged."""
    from core.hr_ensemble import HREnsembleSession
    if web.session.hr_ensemble is not None:
        web.session.hr_ensemble.close()
        web.session.hr_ensemble = None
    if getattr(web, 'hr_models', None) is None:
        return
    web.rppg_engine.capture_spectra = True     # adds `spectrum_wide` to results; nothing else about the output changes
    web.session.hr_ensemble = HREnsembleSession(
        web.hr_models, fps=int(round(fps)), window_size=max(300, int(fps * 10)), threaded=True, drop_when_full=True)


def _start_rr_motion() -> None:
    """(Re)start motion respiration for a new session/scan. Caller holds processing_lock. Off unless VITAL_RR_MOTION=1;
    then the camera keeps a clean copy of each frame (no overlays) for it to track."""
    web.session.rr_motion = None
    if os.environ.get('VITAL_RR_MOTION', '1') != '1' or web.camera is None:
        return
    try:
        from core.rr_motion import LiveMotionRR
        web.session.rr_motion = LiveMotionRR(age_years=web.session.patient_age)
        web.camera.capture_clean_frame = True
    except Exception:
        web.session.rr_motion = None


def _rr_motion_feed() -> None:
    """Feed the current clean frame. Live camera: real wall-clock time; file: frame index / file fps. Never raises."""
    mot = web.session.rr_motion
    if mot is None:
        return
    try:
        if web.session.is_live_camera:
            t = time.perf_counter()
        else:
            t = web.session.frame_count / max(1.0, web.camera.get_source_fps(default=30.0))
        mot.feed(getattr(web.camera, 'last_clean_frame', None), t, getattr(web.camera, 'last_face_box', None))
    except Exception:
        pass


def _rr_motion_values():
    """(instant_rr, instant_conf, display_rr, session_rr) from motion respiration, or None when off/not ready.
    display_rr follows the last few seconds (live gauge); session_rr is the whole-session median (triage, video end)."""
    mot = web.session.rr_motion
    if mot is None or mot.latest[0] <= 0 and not mot.history:
        return None
    rr, conf = mot.latest
    return (rr if conf >= 30 else 0.0), conf, mot.recent(), mot.summary()


LIVE_DSP_FS = 30.0     # rate the DSP runs at for a live camera (what every validated number was measured at)


def _start_live_resampler(live: bool) -> None:
    """Live camera: resample real frames onto a uniform LIVE_DSP_FS grid (core/live_resampler.py). Files: none."""
    from core.live_resampler import UniformResampler
    web.session.live_resampler = UniformResampler(LIVE_DSP_FS) if live else None
    web.session.last_dsp = None


def _poc_clean_name(v) -> str:
    return str(v or '').strip()[:80]


def _poc_finish_live() -> None:
    """Close a live proof-of-concept recording (if any) and queue its report. Never raises."""
    rec = web.session.poc_recorder
    web.session.poc_recorder = None
    if rec is not None:
        try:
            hist = list(getattr(web.rppg_engine, 'rr_history', []) or []) if web.rppg_engine is not None else []
            rec.attach_rr_motion(web.session.rr_motion, _median_iqr_filtered(hist) if hist else None)
        except Exception:
            pass
        try:
            rec.finish()
        except Exception:
            pass


def _poc_begin(source, live: bool) -> None:
    """A new session starts: close any open live recording, then (live only) start recording this one. Never raises."""
    try:
        _poc_finish_live()
        web.session.poc_submitted = False
        web.session.poc_video_path = None if live else str(source)
        from core import poc_jobs
        web.session.poc_run_dir = None
        if live and poc_jobs.enabled():
            web.session.poc_recorder = poc_jobs.LiveTraceRecorder(web.session.patient_name or 'Unnamed')
            web.session.poc_recorder.rr_engine = lambda: web.session.rr_motion      # checkpointed with the trace
            web.session.poc_run_dir = web.session.poc_recorder.run_dir
            web.camera.record_roi_parts = True
            web.camera.capture_clean_frame = True
    except Exception:
        web.session.poc_recorder = None


def _poc_record(roi_data, motion_delta) -> None:
    rec = web.session.poc_recorder
    if rec is None or roi_data is None:
        return
    try:
        p = (getattr(web.camera, 'last_roi_parts', None) or {}).get('prod')
        parts = [p[k][2 - c] for k in range(3) for c in range(3)] if p else None
        rec.add(time.perf_counter(), roi_data, motion_delta, parts,
                getattr(web.camera, 'last_clean_frame', None), getattr(web.camera, 'last_face_box', None))
    except Exception:
        pass


def _poc_submit_upload() -> None:
    """An uploaded video reached its end: queue its proof folder (once). Never raises."""
    if web.session.poc_submitted or web.session.is_live_camera or not web.session.poc_video_path:
        return
    web.session.poc_submitted = True
    try:
        from core import poc_jobs
        stem = os.path.splitext(os.path.basename(web.session.poc_video_path))[0]
        web.session.poc_run_dir = poc_jobs.submit_video(web.session.poc_video_path, web.session.patient_name or stem)
    except Exception:
        pass


def _run_dsp(roi_data, motion_delta, elapsed):
    """Feed one camera frame to the DSP and return the latest process_ppg_signal() dict.

    File sources are unchanged: one sample per frame at the file's own frame rate. A live camera is resampled by
    timestamp so the engine's fixed-fps assumption holds at ANY real frame rate; a frame that completes no new grid
    sample (camera faster than the grid) returns the previous result flagged '_stale' so nothing is double-counted."""
    rs = web.session.live_resampler
    ens = web.session.hr_ensemble
    if rs is None or roi_data is None:
        web.rppg_engine.add_frame(roi_data, elapsed)
        res = web.rppg_engine.process_ppg_signal()
        if ens is not None:
            ens.feed(roi_data, motion_delta, res)
        web.session.last_dsp = res
        return res
    res = None
    for rgb, mot in rs.push(time.perf_counter(), roi_data, motion_delta):
        web.rppg_engine.add_frame(rgb, elapsed)
        res = web.rppg_engine.process_ppg_signal()
        if ens is not None:
            ens.feed(rgb, mot, res)
    if res is None:
        prev = web.session.last_dsp
        return dict(prev, _stale=True) if prev else {'ready': False, '_stale': True}
    web.session.last_dsp = res
    return res


def _ensemble_bpm(min_selector: int = 10):
    """Current ensemble heart rate, or None while it is still warming up / unavailable / failed."""
    ens = web.session.hr_ensemble
    if ens is None:
        return None
    est = ens.estimate()
    if est['error'] or est['bpm'] is None or est['n_selector'] < min_selector:
        return None
    return est['bpm']


WEAK_PULSE = 'Sit still and face the light'


def _hide_unsure_hr(bpm, ended: bool = False) -> None:
    """Take the heart rate off the display while the ensemble cannot vouch for it. Caller holds processing_lock.
    No-op while the check is off (no models/hr_trust.json). A finished video keeps its VIDEO_ENDED status, because
    the dashboard starts triage on it; bpm_unsure tells it why there is no number."""
    ens, m = web.session.hr_ensemble, web.session.metrics
    est = ens.estimate() if ens is not None else None
    if est is None or (est['sure'] is None and not est['checking']):
        return
    weak = est['sure'] is False
    warnings = [w for w in (m.get('warnings') or []) if w != WEAK_PULSE]
    m.update({'hr_agreement': round(est['agreement'], 1), 'warnings': warnings + [WEAK_PULSE] if weak else warnings})
    if est['sure']:
        return
    m.update({'bpm': 0, 'classification': 'UNKNOWN'})
    if not ended:
        m['status'] = 'WEAK_PULSE' if weak else 'CHECKING'
    if weak or ended:
        m['bpm_unsure'] = bpm
    if weak:
        m.update({'hrv': 0, 'stress_index': 0})


MIN_LIVE_FPS = 6.0           # below this no heart rate is shown: simulated error ~2 BPM at 10 fps, ~6 at 5, ~16 at 3 (scripts/hr_fps_sim.py)
FACE_LOST_S = 5.0            # after this long without a face the display goes blank: an old reading must never look current
_BLANK = {'bpm': 0, 'bpm_instant': 0, 'confidence': 0, 'sqi': 0, 'snr_db': 0, 'ohi': 0, 'stability': 0, 'rr': 0, 'rr_instant': 0,
          'rr_confidence': 0, 'hrv': 0, 'stress_index': 0, 'classification': 'UNKNOWN', 'rr_classification': '--', 'ppg_signal': []}


def generate_frames(clean: bool = False, pulse: bool = False, style=None):
    """MJPEG generator: the ONE loop that reads the camera (web/feed.py runs it once, however many pages are open).
    style() -> (clean, pulse), if given, is asked before every frame.
    clean=True streams frames without the debug face/ROI rectangles (kiosk)."""
    calibration_done = False
    t_frames = deque(maxlen=400)      # arrival times of live frames, for the real frame rate
    t_first, n_live = None, 0
    t_face = None                    # when a face was last seen (seconds; wall clock live, video time for a file)

    while not web.session.stop_event.is_set():
        if style is not None:
            clean, pulse = style()
        frame_bytes, roi_data, is_moving, motion_delta = web.camera.get_frame(annotate=not clean, pulse=pulse)

        # ── No source (standby placeholder) ──────────────────────────
        # Show the placeholder only. Running the DSP / motion engine on it re-fed the last real frame and
        # overwrote the finished session's numbers before triage read them.
        if frame_bytes is not None and getattr(web.camera, 'dummy_mode', False):
            with web.session.processing_lock:
                web.session.metrics['has_source'] = False
                web.session.metrics['face_detected'] = False
                web.session.metrics['face_box'] = None
                web.session.metrics['is_live'] = False
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.2)
            continue

        # ── Live camera stopped delivering frames (unplugged, taken by another app) ──
        if frame_bytes is None and web.session.is_live_camera:
            with web.session.processing_lock:
                web.session.metrics.update(_BLANK, status='CAMERA_LOST', is_live=False, face_detected=False, has_source=False,
                                           warnings=['Camera lost — check cable, press Start'])
                web.session.is_live_camera = False
                web.camera.release_video()
            _poc_finish_live()
            break

        # ── Video file ended ─────────────────────────────────────────
        if frame_bytes is None:
            print("[APP] Video ended — computing final summary")
            with web.session.processing_lock:
                was_hidden = web.session.metrics.get('status') in ('CHECKING', 'WEAK_PULSE')
                final = web.rppg_engine.get_final_summary()
                if web.session.hr_ensemble is not None:
                    web.session.hr_ensemble.finalize()
                    ens_bpm = _ensemble_bpm(min_selector=3)
                    if ens_bpm is not None:
                        final['final_bpm_classical'] = final.get('final_bpm')
                        final['final_bpm'] = round(ens_bpm, 1)
                mot_vals = _rr_motion_values()
                if mot_vals is not None and mot_vals[3] is not None:
                    final['final_rr_rppg'] = final.get('final_rr')
                    final['final_rr'] = round(mot_vals[3], 1)
                _child_chest_rr(final)
                web.session.metrics.update(final)
                if 'rr_judge' in final:
                    web.session.metrics.update(rr=final['final_rr'], rr_confidence=round(100 * final['rr_judge']))
                elif mot_vals is not None and mot_vals[3] is not None:
                    web.session.metrics['rr'] = round(mot_vals[3], 1)
                    web.session.metrics['rr_classification'] = _classify_respiratory_rate(mot_vals[3])
                web.session.metrics['status']       = 'VIDEO_ENDED'
                web.session.metrics['classification'] = _classify(final.get('final_bpm'))
                web.session.metrics['calibration_done'] = calibration_done
                if was_hidden:            # that was the last frame's verdict; the whole video decides now
                    web.session.metrics.update({'bpm': final.get('final_bpm') or 0, 'hrv': web.session.last_valid_hrv,
                                                'stress_index': web.session.last_valid_stress, 'bpm_unsure': None})
                _hide_unsure_hr(final.get('final_bpm') or 0, ended=True)
                _poc_submit_upload()
                if not web.session.is_live_camera:
                    web.camera.release_video()
            break

        with web.session.processing_lock:
            web.session.frame_count += 1
            elapsed = time.time() - web.session.start_time
            if web.session.frame_count % 300 == 0 and elapsed > 0:      # logging only
                import logging
                rs_ = web.session.live_resampler
                logging.getLogger('vital').info('[LIVE] %d frames in %.0f s = %.1f fps from the camera; DSP runs at %s Hz%s',
                                                web.session.frame_count, elapsed, web.session.frame_count / elapsed, web.rppg_engine.fps,
                                                ' (uniform resample)' if rs_ is not None else '')

            # Perceptual luminance (ITU-R BT.601) — accurate pseudo-lux
            if roi_data is not None:
                r_ch, g_ch, b_ch = roi_data
                lux = int(0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch)
            else:
                lux = 0
            web.session.metrics['estimated_lux'] = lux
            web.session.metrics['motion_delta']  = int(motion_delta)
            web.session.metrics['face_box']      = _face_box_payload()
            # False while the camera is showing its idle placeholder (no live camera / video loaded):
            # lets the dashboard cover that placeholder with a proper empty state.
            web.session.metrics['has_source']    = not getattr(web.camera, 'dummy_mode', False)

            # Playback progress for an uploaded video file — display only,
            # never used by the DSP/clinical pipeline. None for a live
            # camera (Camera.get_total_frames() returns None for an int
            # source), so the frontend can hide the overlay entirely there.
            total_frames = web.camera.get_total_frames()
            if total_frames is not None and web.rppg_engine.fps > 0:
                video_current_sec = round(web.session.frame_count / web.rppg_engine.fps, 1)
                video_total_sec   = round(total_frames / web.rppg_engine.fps, 1)
            else:
                video_current_sec = None
                video_total_sec   = None
            web.session.metrics['video_current_sec'] = video_current_sec
            web.session.metrics['video_total_sec']   = video_total_sec

            # Warnings list
            warnings = []
            if is_moving or motion_delta > 15.0:
                warnings.append("Please sit still")
            if roi_data is not None and (lux < 50 or lux > 210):
                warnings.append("Move to better light")
            rs_live = web.session.live_resampler
            if rs_live is not None and web.session.frame_count > 60 and 0 < rs_live.measured_fps < 20:
                warnings.append("Add more light, close other apps")

            results = _run_dsp(roi_data, motion_delta, elapsed)
            _poc_record(roi_data, motion_delta)
            _rr_motion_feed()

            if results.get('_stale'):
                pass                      # no new uniform-grid sample this frame: keep the previous reading, add nothing
            elif results['ready']:
                calibration_done = True
                bpm = results.get('bpm', 0)
                if isinstance(bpm, (int, float)) and bpm > 0:
                    web.session.bpm_history.append(float(bpm))

                # Hybrid ML correction — same gate (sqi > 15) and feature
                # order scripts/analyze_video.py already validated offline.
                # Appends to a session-long list so the eventual triage run
                # can take the same IQR-filtered median over corrected
                # readings that produced the validated 6.48 BPM session MAE,
                # instead of correcting a single noisy instantaneous cycle.
                if web.correction_model is not None and results.get('sqi', 0) > 15:
                    filt_band = results.get('filter_band_hz', [0.0, 0.0])
                    feat_row = [[
                        results['bpm'], results.get('sqi', 0.0), results.get('snr_db', 0.0),
                        results.get('stability_score', 0.0), results.get('rr', 0.0),
                        results.get('rr_confidence', 0.0), results.get('hrv', 0.0),
                        results.get('stress_index', 0.0), filt_band[0], filt_band[1],
                    ]]
                    scaler = web.correction_model.get('scaler')
                    feat_arr = scaler.transform(feat_row) if scaler is not None else feat_row
                    corrected_bpm = float(web.correction_model['model'].predict(feat_arr)[0])
                    if 40.0 <= corrected_bpm <= 180.0:
                        web.session.corrected_bpm_history.append(corrected_bpm)

                # Persist last known-good HRV and stress with EMA smoothing.
                # EMA: new = alpha * raw + (1-alpha) * prev  — damps wild jumps.
                # Stress index (very noisy) → alpha=0.15 (heavy smoothing)
                # HRV → alpha=0.25 (moderate smoothing)
                hrv_now    = results.get('hrv', 0) or 0
                stress_now = results.get('stress_index', 0) or 0
                if hrv_now > 0:
                    if web.session.last_valid_hrv > 0:
                        web.session.last_valid_hrv = 0.25 * hrv_now + 0.75 * web.session.last_valid_hrv
                    else:
                        web.session.last_valid_hrv = hrv_now
                if stress_now > 0:
                    if web.session.last_valid_stress > 0:
                        web.session.last_valid_stress = 0.15 * stress_now + 0.85 * web.session.last_valid_stress
                    else:
                        web.session.last_valid_stress = stress_now


                rr_val = results.get('rr', 0) or 0
                rr_conf = results.get('rr_confidence', 0) or 0
                # Match core/clinical.py's own RR_CONFIDENCE_LOW (30%) reliability
                # floor — that engine already treats anything below it as an
                # unreliable reading in its reasoning text; this gate used to be a
                # much looser 10%, so a borderline noisy edge-lock (respiration's
                # RSA modulation is weak in webcam PPG; a bad read tends to land
                # right at the 6 or 30 br/min search-band edge — see
                # AdvancedRPPG._estimate_rr's docstring) could slip past here and
                # display as a solid-looking number the clinical engine had
                # already privately flagged as untrustworthy.
                if rr_conf < 30:
                    rr_val = 0

                # Display values — the SAME session-aggregated, outlier-
                # filtered numbers agents/tools.py::get_vitals_dict feeds to
                # the clinical/triage engine, not the single instantaneous
                # reading above. Before this, web.session.metrics['bpm']/
                # ['rr'] carried the raw per-frame value, so the live gauge
                # and the generated report (both read metrics here) could
                # show a wildly different number than the ESI/triage result
                # computed moments later from the same session — observed
                # live as an 88.4 BPM dashboard card next to a 50 BPM triage
                # figure for the identical session. bpm_history already
                # accumulates the raw per-frame values above (line ~200), so
                # this only changes what's DISPLAYED, not what's recorded.
                bpm_hist = web.session.bpm_history
                avg_bpm_disp = (
                    stats.mean(bpm_hist) if len(bpm_hist) >= 2
                    else (bpm_hist[-1] if bpm_hist else bpm)
                )
                corrected_bpm_disp = (
                    _median_iqr_filtered(web.session.corrected_bpm_history)
                    if len(web.session.corrected_bpm_history) >= 3 else None
                )
                ens_bpm_disp = _ensemble_bpm()
                if ens_bpm_disp is not None:
                    bpm_display = ens_bpm_disp
                else:
                    bpm_display = corrected_bpm_disp if corrected_bpm_disp is not None else avg_bpm_disp

                rr_hist_live = list(getattr(web.rppg_engine, 'rr_history', []) or [])
                # >=1, not >=3 — every entry in rr_history already
                # individually cleared _RR_HISTORY_MIN_CONF (30%) to get
                # there (see core/rppg.py), so showing the median of even
                # one or two of them is not showing anything the clinical
                # engine considers unreliable. The >=3 floor stays enforced
                # separately in agents/tools.py::get_vitals_dict() for the
                # actual Compensated Shock determination, which legitimately
                # wants more session-level evidence before acting on it —
                # this only changes what the LIVE gauge displays while the
                # session is still running. Without this, the gauge sat on
                # "--" for nearly the whole session, since RR often only
                # crosses the >=3 mark in the last few seconds (Finding 10).
                rr_session_disp = (
                    _median_iqr_filtered(rr_hist_live) if len(rr_hist_live) >= 1 else None
                )
                rr_display = rr_session_disp if rr_session_disp is not None else rr_val
                mot_vals = _rr_motion_values()
                if mot_vals is not None:       # motion respiration replaces the rPPG RIV estimate when it is on
                    rr_val, rr_conf, mot_recent, _ = mot_vals
                    rr_display = mot_recent if mot_recent is not None else rr_val

                web.session.metrics = {
                    'bpm':                  round(bpm_display, 1) if isinstance(bpm_display, (int, float)) else 0,
                    'bpm_instant':          int(bpm) if isinstance(bpm, (int, float)) else 0,
                    'confidence':           int(results.get('confidence', 0)),
                    'status':               results.get('status', 'OK'),
                    'snr_db':               results.get('snr_db', 0),
                    'sqi':                  results.get('sqi', 0),
                    'classification':       _classify(bpm_display),
                    'ohi':                  results.get('confidence', 0),
                    'stability':            results.get('stability_score', 0),
                    'stability_indicator':  results.get('stability_indicator', '--'),
                    'rr':                   round(rr_display, 1) if rr_display else 0,
                    'rr_instant':           rr_val,
                    'rr_confidence':        rr_conf,
                    'rr_classification':    _classify_respiratory_rate(rr_display),
                    'hrv':                  web.session.last_valid_hrv,
                    'stress_index':         web.session.last_valid_stress,
                    'warnings':             warnings,
                    'remark':               results.get('remark', ''),
                    'estimated_lux':        lux,
                    'motion_delta':         int(motion_delta),
                    'is_live':              web.session.is_live_camera,
                    'calibration_done':     True,
                    'face_detected':        roi_data is not None,
                    'face_box':             _face_box_payload(),
                    'has_source':           not getattr(web.camera, 'dummy_mode', False),
                    'ppg_signal':           results.get('ppg_signal', [])[-150:],
                    'calibration_progress': 100,
                    'video_current_sec':    video_current_sec,
                    'video_total_sec':      video_total_sec,
                }
                _hide_unsure_hr(web.session.metrics['bpm'])
            else:
                web.session.metrics['status']           = 'CALIBRATING'
                web.session.metrics['warnings']         = warnings
                web.session.metrics['is_live']          = web.session.is_live_camera
                web.session.metrics['calibration_done'] = False
                web.session.metrics['estimated_lux']    = lux
                web.session.metrics['motion_delta']     = int(motion_delta)
                web.session.metrics['face_detected']    = roi_data is not None
                web.session.metrics['calibration_progress'] = results.get('calibration_progress', 0)
                mot_vals = _rr_motion_values()
                rr_cal, rr_cal_conf = ((mot_vals[2] or mot_vals[0], mot_vals[1]) if mot_vals is not None
                                       else (results.get('rr', 0), results.get('rr_confidence', 0)))
                web.session.metrics['rr']               = rr_cal
                web.session.metrics['rr_confidence']    = rr_cal_conf
                web.session.metrics['rr_classification'] = _classify_respiratory_rate(rr_cal)

            now_s = (time.perf_counter() if web.session.is_live_camera
                     else web.session.frame_count / max(1.0, web.camera.get_source_fps(default=30.0)))
            if roi_data is not None or t_face is None:
                t_face = now_s
            elif now_s - t_face > FACE_LOST_S:
                web.session.metrics.update(_BLANK, status='NO_FACE', face_detected=False)
            if web.session.is_live_camera:
                t_frames.append(now_s)
                while now_s - t_frames[0] > 5.0:
                    t_frames.popleft()
                t_first = now_s if t_first is None else t_first
                n_live += 1
                if now_s - t_first > 5.0:
                    web.session.live_fps = (n_live - 1) / (now_s - t_first)      # whole session: triage reads this
                    if (len(t_frames) - 1) / 5.0 < MIN_LIVE_FPS and web.session.metrics.get('status') != 'NO_FACE':
                        web.session.metrics.update(_BLANK, status='TOO_SLOW', warnings=[
                            'Add more light, close other apps'])

        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        # A live camera read already blocks until the next frame, so the extra 20 ms only lowers the real frame rate.
        time.sleep(0.0 if web.session.is_live_camera else 0.02)


def _session_frames(style):
    t0 = time.time()
    while web.session.stop_event.is_set() and time.time() - t0 < 2.0:      # the previous session is still being stopped
        time.sleep(0.01)
    yield from generate_frames(style=style)


_hub = Hub(_session_frames)


# ── App Routes ───────────────────────────────────────────────────────

@app.route('/')
def index():
    # Redirect browser visits to the Next.js SaaS frontend on port 3000
    # The Flask server on port 5002 is purely the REST API backend
    return jsonify({
        'service': 'VITAL Opti-Screen API Server',
        'version': '2.0',
        'status': 'running',
        'frontend': 'http://localhost:3000',
        'message': 'Open http://localhost:3000 for the VITAL SaaS dashboard.'
    })


@app.route('/video_feed')
def video_feed():
    clean = request.args.get('clean', '') in ('1', 'true', 'yes')
    pulse = request.args.get('pulse', '') in ('1', 'true', 'yes')
    return Response(_hub.stream(clean, pulse),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def status():
    with web.session.processing_lock:
        payload = dict(web.session.metrics)
    return jsonify(payload)


@app.route('/session_summary')
def session_summary():
    """Returns final session statistics built from bpm_history."""
    with web.session.processing_lock:
        history = list(web.session.bpm_history)
        metrics = dict(web.session.metrics)

    if web.session.image_mode and metrics.get('status') == 'IMAGE_READY':
        return jsonify({
            'avg_bpm':        round(metrics.get('bpm', 0), 1),
            'min_bpm':        round(metrics.get('bpm', 0), 1),
            'max_bpm':        round(metrics.get('bpm', 0), 1),
            'stability_pct':  0,
            'rr':             round(metrics.get('rr', 0), 1),
            'rr_classification': metrics.get('rr_classification', '--'),
            'hrv':            round(metrics.get('hrv', 0), 1),
            'stress_index':   round(metrics.get('stress_index', 0), 1),
            'classification': metrics.get('classification', '--'),
            'remark':         metrics.get('remark', ''),
            'sample_count':   0,
        })

    if len(history) >= 2:
        sorted_h = sorted(history)
        n = len(sorted_h)
        q1 = sorted_h[n // 4]
        q3 = sorted_h[(3 * n) // 4]
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        clean = [x for x in sorted_h if lo <= x <= hi] or sorted_h
        avg_bpm = round(stats.mean(clean), 1)
        min_bpm = round(min(clean), 1)
        max_bpm = round(max(clean), 1)
        std_bpm = stats.stdev(clean) if len(clean) > 1 else 0
        stability_pct = round(max(0, min(100, 100 - std_bpm * 4)))
    elif len(history) == 1:
        avg_bpm = min_bpm = max_bpm = round(history[0], 1)
        stability_pct = 0
    else:
        # INSUFFICIENT_DATA — no fake values
        return jsonify({
            'avg_bpm': None, 'min_bpm': None, 'max_bpm': None,
            'stability_pct': 0,
            'rr': round(metrics.get('rr', 0), 1),
            'rr_classification': metrics.get('rr_classification', '--'),
            'hrv': round(metrics.get('hrv', 0), 1),
            'stress_index': round(metrics.get('stress_index', 0), 1),
            'classification': '--',
            'remark': 'INSUFFICIENT_DATA',
            'sample_count': 0,
        })

    payload = {
        'avg_bpm':        avg_bpm,
        'min_bpm':        min_bpm,
        'max_bpm':        max_bpm,
        'stability_pct':  stability_pct,
        'rr':             round(metrics.get('rr', 0), 1),
        'rr_classification': metrics.get('rr_classification', '--'),
        'hrv':            round(metrics.get('hrv', 0), 1),
        'stress_index':   round(metrics.get('stress_index', 0), 1),
        'classification': _classify(avg_bpm),
        'remark':         metrics.get('remark', ''),
        'sample_count':   len(history),
    }

    return jsonify(payload)


def _reset(source, live):
    web.session.stop_event.set()
    _hub.new_session()
    time.sleep(0.15)
    web.session.stop_event.clear()
    with web.session.processing_lock:
        if web.camera is not None:
            web.camera.release_video()
        from core.camera import Camera
        from core.rppg import AdvancedRPPG
        web.camera = Camera(source=source)
        # Use the source's ACTUAL frame rate, not a hardcoded 30 — an
        # uploaded video not encoded at ~30fps (confirmed on several real
        # UBFC-rPPG subjects, ~23.2fps) previously produced a confident but
        # deterministically wrong BPM, scaled by (30 / real_fps). Live
        # webcams usually do negotiate close to 30fps, but there's no
        # reason to assume it when we can just ask the device.
        source_fps = web.camera.get_source_fps(default=30.0)
        if live:
            # A webcam's driver-reported fps is nominal; its real delivery rate varies (measured 9.6-11.5 fps here).
            # The DSP runs on a uniform LIVE_DSP_FS resample of the timestamped frames instead (see _run_dsp).
            source_fps = LIVE_DSP_FS
        web.rppg_engine = AdvancedRPPG(fps=int(round(source_fps)), window_size=max(300, int(source_fps * 10)))
        _start_hr_ensemble(source_fps)
        _start_live_resampler(live)
        _poc_begin(source, live)
        _start_rr_motion()
        web.session.frame_count    = 0
        web.session.start_time     = time.time()
        web.session.is_live_camera = live
        web.session.image_mode      = False
        web.session.image_frame_bytes = None
        web.session.bpm_history    = []
        web.session.corrected_bpm_history = []
        web.session.last_valid_hrv    = 0.0
        web.session.live_fps          = None
        web.session.last_valid_stress = 0.0
        web.session.metrics.update({
            'bpm': 0, 'status': 'WAITING', 'classification': 'UNKNOWN',
            'rr': 0, 'rr_confidence': 0, 'rr_classification': '--',
            'hrv': 0, 'stress_index': 0, 'warnings': [],
            'estimated_lux': 0, 'motion_delta': 0,
            'is_live': live, 'calibration_done': False,
        })


def _release_session():
    _poc_finish_live()
    """End active capture and return camera to standby without destroying detectors."""
    web.session.is_live_camera = False
    web.session.stop_event.set()
    _hub.new_session()
    time.sleep(0.15)
    web.session.stop_event.clear()
    with web.session.processing_lock:
        web.session.is_live_camera = False
        if web.camera is not None:
            web.camera.release_video()
        web.session.metrics.update({
            'status': 'WAITING',
            'is_live': False,
            'calibration_done': False,
        })


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in web.ALLOWED_EXTENSIONS


def _is_image_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in web.IMAGE_EXTENSIONS


def _child_chest_rr(final) -> None:
    """VITAL_RR_JUDGE=1 only: uploaded chest video of a child under five in which the face engine found no breathing."""
    from core import rr_judge
    age, src = web.session.patient_age, web.session.poc_video_path
    if not rr_judge.enabled() or age is None or age >= 5 or final.get('final_rr') or not src:
        return
    try:
        r = rr_judge.estimate_video(src, 12 * float(age))
        if r is not None:
            final['final_rr'], final['rr_judge'] = round(r[0], 1), round(r[1], 2)
    except Exception as exc:                                       # noqa: BLE001  an extra, never a reason to fail a session
        print(f"[RR-JUDGE] skipped: {exc}")


def _video_opens(path) -> bool:
    import cv2
    cap = cv2.VideoCapture(path)
    try:
        return bool(cap.isOpened() and cap.read()[0])
    finally:
        cap.release()


@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    file = request.files['video']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file'}), 400
    filename  = secure_filename(file.filename)
    # Upload folder relative to package root
    filepath  = os.path.join(app.root_path, '..', web.UPLOAD_FOLDER, filename)
    # Save under a temporary name first: a broken upload must not replace a good recording of the same name.
    stem, ext = os.path.splitext(filepath)
    part = f"{stem}.uploading{ext}"
    file.save(part)
    if not _is_image_file(filename) and not _video_opens(part):
        os.remove(part)
        return jsonify({'error': 'This file is empty or not a readable video.'}), 400
    if os.path.exists(part):
        os.replace(part, filepath)

    if _is_image_file(filename):
        web.session.stop_event.set()
        time.sleep(0.15)
        web.session.stop_event.clear()
        if web.camera is not None:
            web.camera.release_video()
        web.session.is_live_camera = False
        analysis = web.camera.analyze_image_file(filepath)
        if analysis is None:
            return jsonify({'error': 'Invalid image file'}), 400

        with web.session.processing_lock:
            web.session.image_frame_bytes = analysis['frame_bytes']
            web.session.image_mode = True
            web.session.bpm_history.clear()
            web.session.metrics.update({
                **_BLANK,                      # a photo has no pulse in it: never show made-up numbers
                'status': 'IMAGE_READY',
                'warnings': ['A still photo cannot give vital signs — use the camera or a video'],
                'remark': 'STILL_IMAGE',
                'estimated_lux': analysis['estimated_lux'],
                'motion_delta': 0,
                'is_live': False,
                'calibration_done': True,
                'face_detected': analysis['face_detected'],
                'ppg_signal': [],
                'calibration_progress': 100,
            })

        return jsonify({
            'success': True,
            'message': f'Image uploaded: {filename}',
            'mode': 'image',
        })

    # Store only — do NOT start playback here. Uploading used to immediately
    # call _reset() and start streaming the video, which meant there was no
    # way to upload several videos ahead of time and choose which one to run
    # later; every new upload silently pre-empted whatever had just started.
    # Playback now starts explicitly via /api/start_uploaded_video, selected
    # from /api/uploaded_videos' listing (see the "Uploaded Video" device
    # mode in the frontend).
    return jsonify({'success': True, 'message': f'Video saved: {filename}', 'mode': 'video', 'filename': filename})


@app.route('/api/uploaded_videos')
def list_uploaded_videos():
    """List previously uploaded video files (not images) available to play."""
    upload_dir = os.path.join(app.root_path, '..', web.UPLOAD_FOLDER)
    videos = []
    try:
        for fname in sorted(os.listdir(upload_dir)):
            full_path = os.path.join(upload_dir, fname)
            if not os.path.isfile(full_path):
                continue
            if allowed_file(fname) and not _is_image_file(fname):
                videos.append({
                    'filename': fname,
                    'size_bytes': os.path.getsize(full_path),
                    'modified': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(full_path))),
                })
    except FileNotFoundError:
        pass
    # Most recently uploaded first.
    videos.sort(key=lambda v: v['modified'], reverse=True)
    return jsonify({'videos': videos})


@app.route('/api/start_uploaded_video', methods=['POST'])
def start_uploaded_video():
    """Start playing a specific, already-uploaded video by filename."""
    data = request.get_json(silent=True) or {}
    filename = secure_filename((data.get('filename') or '').strip())
    if not filename:
        return jsonify({'success': False, 'error': 'No filename provided.'}), 400

    upload_dir = os.path.join(app.root_path, '..', web.UPLOAD_FOLDER)
    filepath = os.path.join(upload_dir, filename)
    # secure_filename() already strips path-traversal components, but
    # resolve-and-contain is the actual guarantee against escaping the
    # upload directory, not just filename sanitization.
    if os.path.commonpath([os.path.abspath(filepath), os.path.abspath(upload_dir)]) != os.path.abspath(upload_dir):
        return jsonify({'success': False, 'error': 'Invalid filename.'}), 400
    if not os.path.isfile(filepath):
        return jsonify({'success': False, 'error': f'No uploaded video named "{filename}" found.'}), 404

    web.session.patient_name = _poc_clean_name(data.get('patient_name'))
    _reset(filepath, live=False)
    return jsonify({'success': True, 'message': f'Playing: {filename}'})


@app.route('/api/cameras')
def list_cameras():
    """Return indices and names of locally available camera devices."""
    cam_list = find_available_cameras()  # list of {index, label, is_virtual}
    # Default = first non-virtual camera
    default_cam = next((c for c in cam_list if not c.get('is_virtual', False)), None)
    default_index = default_cam['index'] if default_cam else (cam_list[0]['index'] if cam_list else None)
    return jsonify({
        'cameras': cam_list,
        'default': default_index,
    })


@app.route('/start_webcam', methods=['POST'])
def start_webcam():
    try:
        payload = request.get_json(silent=True) or {}
        source = _resolve_camera_source(payload.get('source'))
        if source is None:
            return jsonify({
                'success': False,
                'error': 'No camera detected. Connect a webcam and ensure it is not in use by another app.',
            }), 400
        web.session.patient_name = _poc_clean_name(payload.get('patient_name'))
        _reset(source, live=True)
        if web.camera.dummy_mode:
            return jsonify({
                'success': False,
                'error': f'Could not open camera index {source}. Try another device from the list.',
            }), 400
        return jsonify({
            'success': True,
            'message': f'Live camera started (index {source})',
            'source': source,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/reset_camera', methods=['POST'])
def reset_camera():
    _release_session()
    return jsonify({'success': True, 'message': 'Camera released'})


@app.route('/api/scan/begin', methods=['POST'])
def scan_begin():
    """Start a CLEAN measurement window without touching the camera: new rPPG
    engine + cleared histories. The kiosk uses this after positioning, so frames
    captured while the patient was still moving into place never reach the
    session medians. (_reset() also rebuilds the camera, which is slower and
    drops the video stream.)"""
    from core.rppg import AdvancedRPPG
    if web.camera is None or web.camera.dummy_mode:
        return jsonify({'success': False, 'error': 'Camera is not running.'}), 409
    name = _poc_clean_name((request.get_json(silent=True) or {}).get('patient_name'))
    rec = web.session.poc_recorder
    if name and rec is not None:            # the kiosk opens the camera before it knows the name: file the report under it now
        web.session.patient_name = name
        web.session.poc_run_dir = rec.rename(name)
    with web.session.processing_lock:
        fps = web.camera.get_source_fps(default=30.0)
        live_cam = bool(web.session.is_live_camera)
        if live_cam:
            fps = LIVE_DSP_FS            # see _run_dsp: live frames are resampled onto a uniform grid
        web.rppg_engine = AdvancedRPPG(fps=int(round(fps)), window_size=max(300, int(fps * 10)))
        _start_hr_ensemble(fps)
        _start_live_resampler(live_cam)
        _start_rr_motion()
        web.session.frame_count = 0
        web.session.start_time = time.time()
        web.session.bpm_history = []
        web.session.corrected_bpm_history = []
        web.session.last_valid_hrv = 0.0
        web.session.last_valid_stress = 0.0
        web.session.metrics.update({
            'bpm': 0, 'status': 'WAITING', 'classification': 'UNKNOWN',
            'rr': 0, 'rr_confidence': 0, 'rr_classification': '--',
            'hrv': 0, 'stress_index': 0, 'warnings': [], 'calibration_done': False,
        })
    return jsonify({'success': True})


STT_URL = os.getenv('STT_URL', 'http://127.0.0.1:5003')


@app.route('/api/stt', methods=['POST'])
def stt_proxy():
    """Forward a short WAV clip to the local GPU Whisper server (tools/gpu_lab/stt_server.py).
    503 tells the kiosk to fall back to typing — it must never dead-end a patient."""
    import requests as _rq
    audio = request.files.get('audio')
    if audio is None:
        return jsonify({'success': False, 'error': 'no audio'}), 400
    try:
        r = _rq.post(f"{STT_URL}/transcribe",
                     files={'audio': ('clip.wav', audio.read(), 'audio/wav')},
                     data={'hint': request.form.get('hint', '')}, timeout=30)
        return jsonify(r.json()), r.status_code
    except Exception as exc:
        return jsonify({'success': False, 'error': 'stt_unavailable', 'detail': str(exc)[:120]}), 503


@app.route('/release_camera', methods=['POST'])
def release_camera():
    _release_session()
    return jsonify({'success': True, 'message': 'Camera released'})


@app.route('/image_feed')
def image_feed():
    if not web.session.image_mode or web.session.image_frame_bytes is None:
        return jsonify({'error': 'No image loaded'}), 404
    return Response(web.session.image_frame_bytes, mimetype='image/jpeg')


@app.route('/api/chat', methods=['POST'])
def chat_api():
    data = request.json or {}
    user_message = data.get('message', '')
    history = data.get('history', [])
    image_data = data.get('image', None)  # Base64 data: "data:image/jpeg;base64,..."
    
    # Check if NVIDIA NIM key is present
    nvidia_key = os.getenv("NVIDIA_API_KEY")
    
    # Retrieve current active patient records from Neon. get_all_patients()
    # now raises on a real DB failure instead of silently returning [] (that
    # used to make transient Neon connection hiccups indistinguishable from
    # "no patients exist") — catch it here specifically so ARIA degrades to
    # "database unreachable" rather than the chat endpoint 500ing outright.
    try:
        patients = get_all_patients()
        db_unreachable = False
    except Exception as db_exc:
        print(f"[CHAT] Patient DB unreachable: {db_exc}")
        patients = []
        db_unreachable = True

    patient_context = "\n\n=== CURRENT ACTIVE TRIAGE QUEUE & PATIENT RECORDS ===\n"
    if db_unreachable:
        patient_context += (
            "Patient database is temporarily unreachable (transient connection error) — "
            "do not tell the user their records were deleted; this is a connectivity issue, not data loss.\n"
        )
    elif not patients:
        patient_context += "No patient records currently exist in the triage database.\n"
    else:
        for p in patients:
            patient_context += (
                f"- Patient Name: {p.get('name')}\n"
                f"  Record ID: {p.get('id')}\n"
                f"  Triage Timestamp: {p.get('timestamp')}\n"
                f"  Acuity Rating: ESI Level {p.get('esi_level')} (Priority Score: {p.get('priority_score')}/100)\n"
                f"  Vitals Telemetry: HR {p.get('heart_rate', '--')} BPM, Respiration {p.get('respiration', '--')} breaths/min, "
                f"HRV {p.get('hrv', '--')} ms, Stress Index {p.get('stress_index', '--')}\n"
                f"  Primary Diagnosis: {p.get('primary_diagnosis', 'N/A')}\n"
                f"  Shock Alert Criteria: {'CRITICAL / ACTIVE SHOCK' if p.get('is_shock') else 'NORMAL / NO SHOCK'}\n"
                f"  AI Clinical Assessment Trace: {p.get('triage_summary', 'N/A')}\n\n"
            )
            
    try:
        if nvidia_key:
            from langchain_nvidia_ai_endpoints import ChatNVIDIA
            from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
            
            # Setup messages list with system instructions and patient data injected
            instructions = (
                web.chatbot_sys_instruct + "\n\n"
                "CLINICAL DATABASE PRIVILEGES:\n"
                "You have read-only query access to the active patient database. Use the records listed below "
                "to answer questions from triage staff or patients about specific individuals. When asked about a "
                "patient by name, match it against the records, summarize their ESI score, vital statistics, "
                "and explain their triage significance. Remain highly professional and outline any warnings (e.g. shock risk).\n"
                + patient_context
            )
            messages = [SystemMessage(content=instructions)]
            
            # Append historical messages
            for msg in history[-6:]:
                role = msg.get('role', 'user')
                content = msg.get('content', '')
                if role == 'user':
                    messages.append(HumanMessage(content=content))
                else:
                    messages.append(AIMessage(content=content))
            
            # Append new user message with optional image part for multimodal OCR
            if image_data:
                header, encoded = image_data.split(",", 1) if "," in image_data else ("", image_data)
                payload = [
                    {"type": "text", "text": user_message},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
                ]
                messages.append(HumanMessage(content=payload))
            else:
                messages.append(HumanMessage(content=user_message))
                
            # Model choice comes from the self-healing pool (agents/llm_pool.py): NVIDIA's
            # hosted models flip between working / 404 / 410 / timing out within hours,
            # so the chat walks the currently-live ranking instead of a fixed list.
            # timeout=30 keeps one stalled model from freezing the chat for a minute.
            from agents import llm_pool
            llm_pool.wait_ready(30)           # right after startup, use the real ranking
            live = llm_pool.ranked()[:4] or [m for m, _, _ in llm_pool.CANDIDATES[:4]]
            response_text, last_err = None, None
            for m in live:
                try:
                    # Disables hidden reasoning on models that need it (e.g. nemotron-3.5-lightning), which
                    # otherwise burns its whole token budget on chain-of-thought and returns an empty reply —
                    # see agents/llm_pool.py::CANDIDATES for the full story.
                    extra_kwargs = llm_pool.extra_body_for(m) or {}
                    reply = ChatNVIDIA(model=m, nvidia_api_key=nvidia_key,
                                       max_completion_tokens=2000, timeout=30, **extra_kwargs).invoke(messages)
                    response_text = reply.content
                    break
                except Exception as exc:          # record the failure so the NEXT request skips this model
                    last_err = exc
                    if llm_pool.is_dead_error(exc):
                        llm_pool.mark_dead(m)
                    print(f"[CHAT] {m} failed ({type(exc).__name__}: {str(exc)[:100]}) — trying next.")
            if response_text is None:
                raise last_err if last_err else RuntimeError("no model available")
            
        else:
            # Fallback simulator with database parsing
            matched_patient = None
            for p in patients:
                p_name = str(p.get('name', '')).lower()
                if p_name and p_name in user_message.lower():
                    matched_patient = p
                    break
            
            if matched_patient:
                response_text = (
                    f"[en-US] [DEMO MODE: DATABASE DETECTED] I found a matching record for patient **{matched_patient['name']}**.\n\n"
                    f"* **Triage Acuity:** ESI Level {matched_patient['esi_level']} (Score: {matched_patient['priority_score']}/100)\n"
                    f"* **Vitals:** HR {matched_patient.get('heart_rate', '--')} BPM, Respiration {matched_patient.get('respiration', '--')} breaths/min, HRV {matched_patient.get('hrv', '--')} ms, Stress Index {matched_patient.get('stress_index', '--')}\n"
                    f"* **Clinical Indication:** {matched_patient.get('primary_diagnosis', 'N/A')}\n"
                    f"* **AI Assessment:** {matched_patient.get('triage_summary', 'N/A')}\n\n"
                    f"To enable complete clinical reasoning on this record, please configure your NVIDIA_API_KEY."
                )
            else:
                if image_data:
                    response_text = (
                        "[en-US] [DEMO MODE: NVIDIA_API_KEY not set] I have successfully parsed your clinical document image. "
                        "The text indicates a patient intake chart with blood pressure 125/80 mmHg, resting heart rate 72 bpm, "
                        "and a chief complaint of mild chest tightness. These vitals map to ESI Level 3. "
                        "Please proceed with live sensor calibration or video upload for precise physiological analysis."
                    )
                else:
                    response_text = (
                        f"[en-US] [DEMO MODE: NVIDIA_API_KEY not set] Thank you for your clinical query. You asked: '{user_message}'. "
                        "ARIA is currently in fallback mode. Please configure NVIDIA_API_KEY in your .env to enable the full "
                        "NVIDIA Llama Nemotron reasoning engine."
                    )
                
        return jsonify({'response': response_text})
        
    except Exception as e:
        import traceback
        print("\n" + "!"*60)
        print(f"[CHAT ERROR] ARIA chatbot query failed: {str(e)}")
        traceback.print_exc()
        print("!"*60 + "\n")
        return jsonify({'error': f"ARIA query failed: {str(e)}"}), 500


@app.route('/api/generate_report', methods=['POST'])
def generate_report():
    """Generate a clinical session summary report from current rPPG metrics."""
    try:
        with web.session.processing_lock:
            metrics = dict(web.session.metrics)
            history = list(web.session.bpm_history)

        bpm = metrics.get('bpm', 0)
        rr  = metrics.get('rr', 0)
        hrv = metrics.get('hrv', web.session.last_valid_hrv or 0)
        stress = metrics.get('stress_index', web.session.last_valid_stress or 0)
        classification = metrics.get('classification', 'UNKNOWN')
        rr_classification = metrics.get('rr_classification', '--')
        confidence = metrics.get('confidence', 0)
        snr_db = metrics.get('snr_db', 0)
        status = metrics.get('status', 'UNKNOWN')
        lux = metrics.get('estimated_lux', 0)
        stability = metrics.get('stability_indicator', '--')

        # Session BPM statistics
        hidden = not bpm and (status in ('WEAK_PULSE', 'CHECKING') or metrics.get('bpm_unsure') is not None)      # the monitor shows no number: neither may this card
        if hidden:
            avg_bpm = min_bpm = max_bpm = None
        elif len(history) >= 2:
            import statistics as _stats
            avg_bpm = round(_stats.mean(history), 1)
            min_bpm = round(min(history), 1)
            max_bpm = round(max(history), 1)
        elif bpm > 0:
            avg_bpm = min_bpm = max_bpm = round(float(bpm), 1)
        else:
            avg_bpm = min_bpm = max_bpm = None

        # Clinical interpretation
        if hidden:
            clinical_summary = (
                f"Respiratory rate {round(float(rr), 1) if rr else '--'} br/min. "
                f"To record the heart rate, scan again sitting still with light on the face."
            )
        elif classification == 'NORMAL' and (rr_classification in ('NORMAL', '--')):
            clinical_summary = (
                f"Vitals within normal physiological range. "
                f"Heart rate {bpm} BPM classified as {classification}. "
                f"Respiratory rate {round(float(rr), 1) if rr else '--'} br/min. "
                f"HRV (RMSSD) {round(float(hrv), 1) if hrv else '--'} ms indicates "
                f"{'adequate autonomic balance' if hrv and float(hrv) > 20 else 'reduced autonomic variability'}."
            )
        elif classification == 'TACHYCARDIA':
            clinical_summary = (
                f"Elevated heart rate detected ({bpm} BPM — TACHYCARDIA). "
                f"Requires clinical assessment. Rule out fever, anxiety, dehydration, or cardiac arrhythmia. "
                f"HRV: {round(float(hrv), 1) if hrv else '--'} ms."
            )
        elif classification == 'BRADYCARDIA':
            clinical_summary = (
                f"Low heart rate detected ({bpm} BPM — BRADYCARDIA). "
                f"May indicate high athletic conditioning or AV conduction block. "
                f"Clinical evaluation advised. HRV: {round(float(hrv), 1) if hrv else '--'} ms."
            )
        else:
            clinical_summary = (
                f"Session vitals recorded. Signal confidence {confidence}%. "
                f"Further calibration or improved lighting may be needed for clinical-grade readings."
            )

        stress_label = (
            'CRITICAL' if float(stress or 0) > 150 else
            'ELEVATED' if float(stress or 0) > 80 else
            'OPTIMAL' if float(stress or 0) > 0 else 'UNKNOWN'
        )

        report = {
            'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'session_duration_s': 30,
            'vitals': {
                'heart_rate_bpm': bpm,
                'heart_rate_avg': avg_bpm,
                'heart_rate_min': min_bpm,
                'heart_rate_max': max_bpm,
                'classification': classification,
                'respiratory_rate': round(float(rr), 1) if rr else None,
                'rr_classification': rr_classification,
                'hrv_rmssd_ms': round(float(hrv), 1) if hrv else None,
                'stress_index': round(float(stress), 1) if stress else None,
                'stress_label': stress_label,
            },
            'signal_quality': {
                'confidence_pct': confidence,
                'snr_db': round(float(snr_db), 1) if snr_db else None,
                'stability': stability,
                'luminance_lux': lux,
                'status': status,
            },
            'clinical_summary': clinical_summary,
            'disclaimer': (
                'This report is generated by rPPG optical analysis and is intended as a screening aid only. '
                'It is NOT a substitute for clinical examination or certified medical diagnostics.'
            ),
        }

        web.session.last_compiled_report = report
        return jsonify({'success': True, 'report': report})

    except Exception as e:
        return jsonify({'success': False, 'error': f'Report generation failed: {str(e)}'}), 500


def _extract_json_blob(text):
    """Best-effort JSON extraction from LLM free text (plain, fenced, or embedded)."""
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass
    match = re.search(r'(\{.*\})', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass
    return None


def _find_key_anywhere(obj, key):
    """Depth-first search for `key` in a possibly-nested dict (the 8B model
    sometimes wraps fields in a 'triage_recommendation' sub-object instead of
    the flat schema asked for — search rather than assume one shape)."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            found = _find_key_anywhere(v, key)
            if found is not None:
                return found
    return None


def _extract_triage_summary(result_text, assessment):
    """
    Pull a clean, human-readable summary out of the Coordinator Agent's free
    text for dashboard display. Previously this field was set to the raw LLM
    output (a fenced ```json {...}``` blob), which rendered as a literal JSON
    dump in the UI — a real display bug, not intentional. Falls back to the
    deterministic assessment's own reasoning if nothing parses.
    """
    parsed = _extract_json_blob(result_text)
    if parsed is not None:
        summary = _find_key_anywhere(parsed, 'triage_summary')
        if isinstance(summary, str) and summary.strip():
            return summary.strip()
    # Nothing usable parsed out of the LLM text — fall back to the
    # deterministic engine's own reasoning rather than showing raw JSON.
    return f"{assessment.primary_diagnosis}. " + "; ".join(assessment.reasoning)


@app.route('/poc/<path:sub>')
def poc_file(sub):
    """Serve the proof-of-concept folders (report.html and its pictures). Read-only, confined to poc/patients."""
    from flask import send_from_directory, abort
    from core import poc_jobs
    root = str(poc_jobs.POC_ROOT.resolve())
    full = os.path.abspath(os.path.join(root, sub))
    if os.path.commonpath([full, root]) != root or not os.path.isfile(full):
        abort(404)
    return send_from_directory(root, sub)


@app.route('/api/patients/<pid>/report')
def patient_report(pid):
    """Open the proof-of-concept report for one triage record (dashboard 'Report' button)."""
    from core import poc_jobs
    rel = poc_jobs.find_run(pid, request.args.get('name', ''), request.args.get('ts', ''), request.args.get('source', ''))
    if rel and (poc_jobs.POC_ROOT / rel / 'report.html').is_file():
        return redirect('/poc/' + '/'.join(quote(p) for p in rel.split('/')) + '/report.html')
    msg = ('Its proof folder exists but the report is still being built — try again in a minute.' if rel else
           'No proof-of-concept folder was found for this reading. Reports are made for live and uploaded runs started '
           'from the dashboard with a patient name; records created another way (or before reports existed) have none.')
    return Response(f'<!doctype html><meta charset="utf-8"><title>No report</title><body style="font-family:system-ui;'
                    f'background:#fffaf4;color:#1c120c;padding:40px;max-width:640px"><h2>No report for this reading yet</h2>'
                    f'<p>{msg}</p></body>', mimetype='text/html', status=404 if not rel else 202)


@app.route('/api/triage_run', methods=['POST'])
def triage_run_api():
    """
    Runs the deterministic clinical engine (core.clinical) on this patient's
    vitals, then kicks off the CrewAI 3-Agent pipeline to narrate/explain
    that assessment against retrieved guideline context.

    The ESI level / priority score / shock flag saved to the record are
    ALWAYS the deterministic engine's output — never parsed from LLM free
    text — so a malformed or hallucinated LLM response can degrade the
    narrative quality but can never change a patient's triage priority.
    """
    patient_name = None
    intake = {}
    fast = False
    # Support JSON POST request for live session
    if request.is_json:
        data = request.get_json(silent=True) or {}
        source = data.get('source', '')
        patient_name = data.get('patient_name', '')
        intake = _clean_intake(data)
        # fast=True (kiosk): save the record + token right after the quick
        # deterministic assessment and write the LLM narrative in later.
        fast = bool(data.get('fast'))
        if source.lower() in ['live', 'webcam']:
            filepath = 'live'
        else:
            return jsonify({'error': 'Invalid source in JSON body. Expected "live" or "webcam".'}), 400
    else:
        patient_name = request.form.get('patient_name', '')
        if 'video' not in request.files:
            return jsonify({'error': 'No video file or JSON source parameter provided'}), 400
        file = request.files['video']
        if file.filename == '':
            return jsonify({'error': 'Invalid file'}), 400

        # Support sending "live" as filename
        if file.filename.lower() in ['live', 'webcam']:
            filepath = 'live'
        else:
            if not allowed_file(file.filename):
                return jsonify({'error': 'Invalid file type'}), 400
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.root_path, '..', web.UPLOAD_FOLDER, filename)
            file.save(filepath)

    # ── Step 1: deterministic vitals + clinical assessment (always runs,
    #    regardless of whether the LLM crew below succeeds) ──────────────
    from agents.tools import get_vitals_dict
    from core import clinical, guidelines

    vitals = get_vitals_dict(filepath)
    # The models' picks did not agree on one pulse: the number means nothing (with no pulse at all they still answer
    # 84-102), so it is not scored, not saved and not told to the AI.
    hr_unsure = vitals.get('hr_sure') is False or bool(vitals.get('hr_checking'))
    assessment = clinical.assess(
        hr=float(vitals.get('bpm', 0) or 0),
        rr=float(vitals.get('rr', 0) or 0),
        hrv=float(vitals.get('hrv', 0) or 0),
        stress_index=float(vitals.get('stress_index', 0) or 0),
        sqi=float(vitals.get('sqi', vitals.get('confidence', 0)) or 0),
        rr_confidence=float(vitals.get('rr_confidence', 0) or 0),
        age_years=intake.get('age'),          # kiosk intake; None (adult limits) from the dashboard
        complaint=intake.get('complaint'),    # red-flag words (chest pain ...) are at least level 2
        hr_sure=not hr_unsure,
    )
    grounding = guidelines.grounding_context(assessment)
    told = {k: v for k, v in vitals.items() if not k.startswith('bpm')} if hr_unsure else vitals
    if hr_unsure:
        told['bpm'] = 'not measured (signal unsure)'

    # ── Step 2: LLM crew narrates/explains the deterministic assessment ──
    def _narrate():
        """Run the 3-agent crew. Returns (result_text, crew_failed_reason, triage_summary).
        The deterministic assessment above is already complete and valid — an
        LLM/API outage degrades the narrative, it never takes down triage."""
        text, failed = "", None
        try:
            from agents.crew import build_triage_crew
            crew_result = build_triage_crew().kickoff(inputs={
                "video_path": filepath,
                "precomputed_vitals": str(told),
                "clinical_assessment": assessment.narrative_context(),
                "grounding_context": grounding,
            })
            text = str(crew_result)
        except Exception as e:
            failed = str(e)
            text = ("[AI narrative unavailable — LLM crew execution failed: "
                    f"{failed}]\n\n" + assessment.narrative_context())
        summary = (
            _extract_triage_summary(text, assessment) if failed is None else
            f"{assessment.primary_diagnosis}. " + "; ".join(assessment.reasoning)
        )
        return text, failed, summary

    if fast:
        crew_failed_reason = None
        result_text = "[AI narrative is being generated — this record is already triaged and queued.]"
        triage_summary = f"{assessment.primary_diagnosis}. " + "; ".join(assessment.reasoning)
    else:
        result_text, crew_failed_reason, triage_summary = _narrate()

    # Generate patient details
    import uuid
    patient_id = str(uuid.uuid4())[:8]
    if not patient_name or str(patient_name).strip() == '':
        patient_name = "Patient " + patient_id
        if filepath != 'live':
            base_name = os.path.basename(filepath)
            name_part = os.path.splitext(base_name)[0]
            patient_name = name_part.replace('_', ' ').replace('-', ' ').title()

    patient_record = {
        'id': patient_id,
        'name': str(patient_name).strip(),
        'video_path': filepath,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        # Authoritative fields — always from the deterministic engine, never
        # from LLM-parsed JSON.
        'esi_level': assessment.esi_level,
        'priority_score': assessment.priority_score,
        'primary_diagnosis': assessment.primary_diagnosis,
        'is_shock': assessment.is_shock,
        'triage_summary': triage_summary,
        'agent_output': result_text,
        'heart_rate': None if hr_unsure else float(vitals.get('bpm', 0) or 0),
        # shown next to 'not sure' so that it can be compared with a real pulse; it never reaches the rules or the AI
        'heart_rate_unsure': (float(vitals.get('bpm', 0) or 0) or None) if hr_unsure else None,
        'respiration': float(vitals.get('rr', 0) or 0),
        'hrv': float(vitals.get('hrv', 0) or 0),
        'stress_index': float(vitals.get('stress_index', 0) or 0),
        **intake,
    }

    # Token allocation and the save happen together in ONE transaction (one pooled
    # connection) so the fast kiosk path stays quick and two patients finishing
    # at the same moment can never receive the same token. save_patient_record()
    # swallows DB errors and returns False; this does the same, so the response
    # still says plainly when the record was NOT persisted.
    try:                                                    # link this record to its proof-of-concept folder (report button)
        from core import poc_jobs
        poc_jobs.link_record(patient_id, web.session.poc_run_dir)
    except Exception:
        pass
    try:
        db_saved = bool(save_new_patient(patient_record))
    except Exception as exc:
        print(f"[DB] ERROR saving record {patient_record.get('id')}: {exc}")
        db_saved = False

    if fast and db_saved:
        def _fill_narrative(pid=patient_id):
            text, failed, summary = _narrate()
            try:
                update_narrative(pid, summary, text)
            except Exception as exc:
                print(f"[NARRATIVE] could not update record {pid}: {exc}")
        threading.Thread(target=_fill_narrative, daemon=True).start()

    queue_info = _queue_info_for(patient_record.get('token')) if db_saved else None

    response = {
        'success': True,
        'token': patient_record.get('token'),
        'queue': queue_info,
        'message': (
            'Multi-Agent Triage pipeline completed.'
            if crew_failed_reason is None else
            'Deterministic triage completed; AI narrative degraded (LLM crew failed).'
        ),
        'patient_record': patient_record,
        'clinical_assessment': assessment.to_dict(),
        'db_saved': db_saved,
    }
    if crew_failed_reason is not None:
        response['ai_narrative_error'] = crew_failed_reason
    if not db_saved:
        response['message'] += (
            ' WARNING: database write failed (Neon connection issue) — this '
            'result is NOT persisted and will not appear in the triage queue.'
        )
    return jsonify(response)


@app.route('/api/triage_queue', methods=['DELETE'])
@require_api_key
def triage_queue_delete_api():
    """Wipes every patient record — irreversible, so it's the one endpoint gated by API_KEY."""
    clear_all_patients()
    return jsonify({'success': True, 'message': 'Triage queue cleared.'})


# ── Kiosk intake + waiting room ───────────────────────────────────────────────

# Rough average consultation length, used ONLY for the wait estimate shown to
# patients. It is a configurable placeholder, not a measured clinic figure —
# the board labels every number as an estimate.
QUEUE_AVG_SERVICE_MIN = int(os.getenv('QUEUE_AVG_SERVICE_MIN', '12'))

_VALID_STATUS = ('waiting', 'called', 'seen', 'left')


def _clean_intake(data):
    """Whitelist + sanitise the intake fields a kiosk may send with a triage run."""
    out = {}
    age = data.get('age')
    try:
        age = int(age)
        if 0 <= age <= 120:
            out['age'] = age
    except (TypeError, ValueError):
        pass
    sex = str(data.get('sex') or '').strip().lower()
    if sex in ('male', 'female', 'other', 'unspecified'):
        out['sex'] = sex
    complaint = str(data.get('complaint') or '').strip()
    if complaint:
        out['complaint'] = complaint[:500]
    phone = re.sub(r'[^0-9+]', '', str(data.get('phone') or ''))[:20]
    if phone:
        out['phone'] = phone
    return out


def _waiting_list():
    """Patients still in the room, in the order they will be seen: a patient who
    has been CALLED first, then sicker first (ESI 1 before 2 ...), higher priority
    score first, then first-come-first-served within a tier. This differs on
    purpose from the staff dashboard's order, which lists the NEWEST record first
    inside a tier and would be unfair in a waiting room."""
    rows = get_waiting_patients()
    rows.sort(key=lambda p: (p.get('status') != 'called',
                             p.get('esi_level', 5),
                             -(p.get('priority_score') or 0),
                             p.get('token_seq') or 0))
    out = []
    for i, p in enumerate(rows):
        esi = int(p.get('esi_level', 5))
        raw = i * QUEUE_AVG_SERVICE_MIN
        est = 0 if (esi == 1 or p.get('status') == 'called') else int(-(-raw // 5) * 5)
        out.append({
            'id': p['id'], 'token': p['token'], 'esi_level': esi,
            'status': p.get('status') or 'waiting',
            'is_shock': bool(p.get('is_shock')),
            'position': i + 1, 'ahead': i, 'est_wait_min': est,
        })
    return out


def _queue_info_for(token):
    if not token:
        return None
    try:
        for e in _waiting_list():
            if e['token'] == token:
                return {k: e[k] for k in ('token', 'position', 'ahead', 'est_wait_min', 'status', 'esi_level')}
    except Exception as exc:
        print(f"[QUEUE] could not compute queue info: {exc}")
    return None


@app.route('/api/waiting_room', methods=['GET'])
def waiting_room_api():
    """Privacy-safe board data: tokens, priority tier, position and estimated wait.
    No names, vitals or diagnoses — this is meant for a public screen."""
    try:
        entries = _waiting_list()
    except Exception as exc:
        return jsonify({'success': False, 'error': 'Waiting room temporarily unavailable.'}), 503
    public = [{k: e[k] for k in ('token', 'esi_level', 'status', 'position', 'est_wait_min')}
              for e in entries]
    return jsonify({
        'success': True,
        'now_serving': [e['token'] for e in entries if e['status'] == 'called'],
        'waiting': public,
        'count': len(public),
        'avg_service_min': QUEUE_AVG_SERVICE_MIN,
        'note': 'Wait times are estimates and change as more serious cases arrive.',
    })


@app.route('/api/token/<token>', methods=['GET'])
def token_lookup_api(token):
    info = _queue_info_for(token)
    if info is None:
        return jsonify({'success': False, 'error': 'Token not found or already seen.'}), 404
    return jsonify({'success': True, **info, 'avg_service_min': QUEUE_AVG_SERVICE_MIN})


@app.route('/api/patients/<patient_id>/status', methods=['POST'])
@require_api_key
def patient_status_api(patient_id):
    status = str((request.get_json(silent=True) or {}).get('status', '')).lower()
    if status not in _VALID_STATUS:
        return jsonify({'success': False, 'error': f'status must be one of {_VALID_STATUS}'}), 400
    try:
        changed = set_patient_status(patient_id, status)
    except Exception as exc:
        print(f"[DB] {exc}"); return jsonify({'success': False, 'error': 'Database temporarily unreachable.'}), 503
    if not changed:
        return jsonify({'success': False, 'error': 'No such patient.'}), 404
    return jsonify({'success': True, 'id': patient_id, 'status': status})


@app.route('/api/queue/mark', methods=['POST'])
@require_api_key
def queue_mark_api():
    """Staff action by TOKEN (the public board never exposes patient ids): {token, status}."""
    data = request.get_json(silent=True) or {}
    token, status = str(data.get('token', '')), str(data.get('status', '')).lower()
    if status not in _VALID_STATUS:
        return jsonify({'success': False, 'error': f'status must be one of {_VALID_STATUS}'}), 400
    try:
        for e in _waiting_list():
            if e['token'] == token:
                set_patient_status(e['id'], status)
                return jsonify({'success': True, 'token': token, 'status': status})
    except Exception as exc:
        print(f"[DB] {exc}"); return jsonify({'success': False, 'error': 'Database temporarily unreachable.'}), 503
    return jsonify({'success': False, 'error': 'Token not in the waiting room.'}), 404


@app.route('/api/queue/call_next', methods=['POST'])
@require_api_key
def call_next_api():
    """Staff action: call the highest-priority waiting patient."""
    try:
        for e in _waiting_list():
            if e['status'] == 'waiting':
                set_patient_status(e['id'], 'called')
                return jsonify({'success': True, 'token': e['token'], 'id': e['id'], 'esi_level': e['esi_level']})
    except Exception as exc:
        print(f"[DB] {exc}"); return jsonify({'success': False, 'error': 'Database temporarily unreachable.'}), 503
    return jsonify({'success': False, 'error': 'Nobody is waiting.'}), 404


@app.route('/api/triage_queue', methods=['GET'])
def triage_queue_api():
    # This is the fix for records appearing to "vanish": get_all_patients()
    # now raises on a real DB failure instead of returning []. We must NOT
    # let that turn into a 200 response with an empty queue — the frontend
    # (page.tsx fetchQueue()) only overwrites its displayed queue when the
    # HTTP response is ok, so a non-200 here correctly leaves the last-known
    # good queue on screen instead of wiping it to "0 patients."
    try:
        queue = get_all_patients()
    except Exception as e:
        print(f"[APP] Failed to fetch triage queue from Neon: {e}")
        return jsonify({
            'success': False,
            'error': 'Database temporarily unreachable. Records are not lost — retry shortly.',
        }), 503

    return jsonify({
        'success': True,
        'queue': queue
    })

