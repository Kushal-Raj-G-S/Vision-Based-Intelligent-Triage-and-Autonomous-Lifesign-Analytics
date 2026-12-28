"""
Background proof-of-concept jobs for the app (light module: no matplotlib / scipy imported here).

Every finished upload and every live session gets its own folder
    poc/patients/<patient name>/<YYYYMMDD_HHMMSS>_<upload|live>/
filled by core/poc_report.py, which runs as a SEPARATE low-priority process. So:
  * the app is never slowed by it (own process, BELOW_NORMAL priority, no console window);
  * a crash / slow job / missing library cannot break a measurement: every entry point here swallows its own errors;
  * several can run in parallel (MAX_PARALLEL), the rest wait in a queue.
VITAL_POC=0 turns the whole thing off.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()                         # don't rely on some other module having loaded .env first (found 2026-11-04:
                                       # llm_polish_enabled() silently always skipped when nothing else had yet)

log = logging.getLogger("vital.poc")

ROOT = Path(__file__).resolve().parent.parent
POC_ROOT = ROOT / "poc" / "patients"
MAX_PARALLEL = 2
CHECKPOINT_S = 10.0                 # live sessions are saved to disk this often while they run
MAX_TRACE_ROWS = 200_000            # ~55 min at 60 rows/s; a longer live session is simply not recorded past this
_SEM = threading.Semaphore(MAX_PARALLEL)

# OFF by default since 2026-12-23: the report page no longer shows it (core/poc_explain.py explains each picture instead).
# AI-polished wording for the conclusions (core/poc_llm_polish.py) — a SEPARATE, isolated venv (nemoguardrails +
# langchain live only here, never in the app's own venv) and its own semaphore, so it never competes with, slows,
# or is slowed by the report-builder jobs above or the main triage crew's own LLM pool/API usage.
LLM_VENV_PY = ROOT / "tools" / "poc_llm" / "venv" / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
_LLM_SEM = threading.Semaphore(2)


def enabled() -> bool:
    return os.environ.get("VITAL_POC", "1").strip().lower() not in ("0", "false", "off", "no")


def llm_polish_enabled() -> bool:
    return (os.environ.get("VITAL_POC_LLM", "0").strip().lower() not in ("0", "false", "off", "no")
            and LLM_VENV_PY.exists() and bool(os.environ.get("NVIDIA_API_KEY_POC") or os.environ.get("NVIDIA_API_KEY")))


def _safe(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._ -]+", "_", (name or "").strip()).strip(" ._")[:60]
    return s or "Unnamed"


RECORDS = POC_ROOT / "_records.json"          # triage record id -> proof folder (relative to POC_ROOT)


def link_record(record_id: str, run_dir) -> None:
    """Remember which proof folder belongs to a triage record, so the dashboard can open its report. Never raises."""
    if not record_id or not run_dir:
        return
    try:
        import json
        rel = Path(run_dir).resolve().relative_to(POC_ROOT.resolve()).as_posix()
        data = json.loads(RECORDS.read_text(encoding="utf-8")) if RECORDS.exists() else {}
        data[str(record_id)] = rel
        RECORDS.write_text(json.dumps(data, indent=1), encoding="utf-8")
    except Exception as exc:                                       # noqa: BLE001
        log.debug("POC link_record failed: %s", exc)


def find_run(record_id: str, name: str = "", ts: str = "", source: str = "") -> Optional[str]:
    """Proof folder (relative to POC_ROOT) for a triage record: the saved link if there is one; otherwise, for records
    made before links existed, the same patient's run that STARTED closest before the record's time (within 3 h),
    preferring the same source (live / upload)."""
    import json
    from datetime import datetime
    try:
        data = json.loads(RECORDS.read_text(encoding="utf-8")) if RECORDS.exists() else {}
        rel = data.get(str(record_id))
        if rel and (POC_ROOT / rel).is_dir():
            return rel
    except Exception:                                              # noqa: BLE001
        pass
    if not name:
        return None
    pdir = POC_ROOT / _safe(name)
    if not pdir.is_dir():
        return None
    try:
        t_rec = datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S") if ts else None
    except ValueError:
        t_rec = None
    best = None
    for r in pdir.iterdir():
        if not r.is_dir() or len(r.name) < 15:
            continue
        try:
            t_run = datetime.strptime(r.name[:15], "%Y%m%d_%H%M%S")
        except ValueError:
            continue
        src = "live" if "_live" in r.name else "upload"
        if t_rec is not None:
            gap = (t_rec - t_run).total_seconds()
            if gap < -120 or gap > 3 * 3600:
                continue
        else:
            gap = -t_run.timestamp()                           # no time given: newest run wins
        key = (0 if (not source or (source == "live") == (src == "live")) else 1, gap)
        if best is None or key < best[0]:
            best = (key, r)
    return best[1].relative_to(POC_ROOT).as_posix() if best else None


def new_run_dir(patient: str, source: str) -> Path:
    d = POC_ROOT / _safe(patient) / f"{time.strftime('%Y%m%d_%H%M%S')}_{source}"
    n = 1
    base = d
    while d.exists():
        n += 1
        d = Path(f"{base}_{n}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _status(run_dir: Path, **kw) -> None:
    p = run_dir / "status.json"
    cur = {}
    try:
        cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        pass
    cur.update(kw)
    cur["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    p.write_text(json.dumps(cur, indent=1), encoding="utf-8")


def _run(run_dir: Path, args: list) -> None:
    with _SEM:
        try:
            _status(run_dir, state="running", started=time.strftime("%Y-%m-%d %H:%M:%S"), heartbeat=time.time())
            refresh(run_dir)
            flags = 0
            if os.name == "nt":
                flags = 0x00004000 | 0x08000000                       # BELOW_NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW
            with open(run_dir / "build.log", "wb") as lg:
                rc = subprocess.Popen([sys.executable, "-m", "core.poc_report", *args], cwd=str(ROOT), stdout=lg, stderr=subprocess.STDOUT,
                                      creationflags=flags).wait()
            _status(run_dir, state="done" if rc == 0 else "failed", returncode=rc)
        except Exception as exc:                                       # noqa: BLE001
            try:
                _status(run_dir, state="failed", error=f"{type(exc).__name__}: {exc}")
            except Exception:
                pass
            log.warning("POC job failed for %s: %s", run_dir, exc)
            rc = 1
        finally:
            refresh(run_dir)
    if rc == 0 and llm_polish_enabled():
        threading.Thread(target=_run_llm_polish, args=(run_dir,), name="poc-llm-polish", daemon=True).start()


def _run_llm_polish(run_dir: Path) -> None:
    """Best-effort only: the plain report built above is already complete and correct. If this adds nothing
    (disabled, no model reachable, nothing passed the guardrail), the page the viewer sees does not change."""
    with _LLM_SEM:
        try:
            flags = 0
            if os.name == "nt":
                flags = 0x00004000 | 0x08000000                       # BELOW_NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW
            with open(run_dir / "llm_polish.log", "wb") as lg:
                subprocess.Popen([str(LLM_VENV_PY), "-m", "core.poc_llm_polish", "--run", str(run_dir)], cwd=str(ROOT),
                                 stdout=lg, stderr=subprocess.STDOUT, creationflags=flags).wait()
        except Exception as exc:                                       # noqa: BLE001
            log.info("POC LLM polish skipped for %s: %s", run_dir, exc)


def _submit(run_dir: Path, args: list, meta: dict) -> Optional[Path]:
    try:
        _status(run_dir, state="queued", **meta)
        refresh(run_dir)
        threading.Thread(target=_run, args=(run_dir, args), name="poc-job", daemon=True).start()
        log.info("POC queued: %s", run_dir)
        return run_dir
    except Exception as exc:                                           # noqa: BLE001
        log.warning("POC submit failed: %s", exc)
        return None


def submit_video(video_path: str, patient: str) -> Optional[Path]:
    """An uploaded video finished playing: build its proof folder from the file."""
    if not enabled():
        return None
    try:
        d = new_run_dir(patient or Path(video_path).stem, "upload")
        return _submit(d, ["--video", str(video_path), "--out", str(d), "--name", patient or "Unnamed", "--source", "upload"],
                       {"patient": patient, "source": "upload", "video": str(video_path)})
    except Exception as exc:                                           # noqa: BLE001
        log.warning("POC video submit failed: %s", exc)
        return None


class LiveTraceRecorder:
    """Records one live session cheaply (numbers every frame, one clean JPEG per second) so the proof can be built after Stop."""

    def __init__(self, patient: str):
        self.patient = patient
        self.run_dir = new_run_dir(patient, "live")
        self.frames_dir = self.run_dir / "_live_frames"
        self.frames_dir.mkdir(exist_ok=True)
        self.t, self.rgb, self.motion, self.parts = [], [], [], []
        self.frame_t, self.frame_files, self.frame_boxes = [], [], []
        self._last_save = -1e9
        self._t0 = None
        self._closed = False
        self._last_ckpt = None
        self.rr_engine = None               # set by the app: the live breathing engine, checkpointed with the trace
        self._lock = threading.Lock()       # add() runs in the camera thread, rename() in a request
        _status(self.run_dir, state="recording", patient=patient, source="live")

    def rename(self, patient: str) -> Path:
        """The patient's name became known after recording began: move the run into their folder. If the move is refused
        (a synced folder can be locked for a moment) only the name on the report changes. Returns the run's folder."""
        with self._lock:
            if self._closed or not patient or patient == self.patient:
                return self.run_dir
            self.patient = patient
            try:
                new = POC_ROOT / _safe(patient) / self.run_dir.name
                new.parent.mkdir(parents=True, exist_ok=True)
                if new.exists():
                    raise FileExistsError(new)
                os.rename(self.run_dir, new)
                self.run_dir, self.frames_dir = new, new / self.frames_dir.name
            except OSError as exc:
                log.warning("POC folder kept its old name: %s", exc)
            _status(self.run_dir, state="recording", patient=patient, source="live")
            return self.run_dir

    def add(self, now: float, rgb, motion: float, parts, clean_frame, face_box) -> None:
        with self._lock:
            self._add(now, rgb, motion, parts, clean_frame, face_box)

    def _add(self, now: float, rgb, motion: float, parts, clean_frame, face_box) -> None:
        """now = time.perf_counter(); parts = the 9 per-patch colour means or None; clean_frame = BGR ndarray or None."""
        if self._closed or len(self.t) >= MAX_TRACE_ROWS:
            return
        try:
            if self._t0 is None:
                self._t0 = now
            self.t.append(now); self.rgb.append(tuple(rgb)); self.motion.append(float(motion))
            self.parts.append(list(parts) if parts is not None else [float("nan")] * 9)
            if clean_frame is not None and face_box is not None and now - self._last_save >= 1.0:
                import cv2
                name = f"frame_{len(self.frame_files):05d}.jpg"
                if cv2.imwrite(str(self.frames_dir / name), clean_frame):
                    self.frame_t.append(now - self._t0); self.frame_files.append(name); self.frame_boxes.append(list(face_box[:4]))
                    self._last_save = now
            if self._last_ckpt is None:
                self._last_ckpt = now
            elif now - self._last_ckpt >= CHECKPOINT_S:                # a crash / closed window mid-session still leaves a report
                self._last_ckpt = now
                self._save_trace()
                eng = self.rr_engine() if callable(self.rr_engine) else self.rr_engine
                if eng is not None:
                    self.attach_rr_motion(eng)
        except Exception as exc:                                       # noqa: BLE001
            log.debug("POC recorder add failed: %s", exc)

    def _save_trace(self) -> None:
        import numpy as np
        tmp = self.run_dir / "live_trace.tmp.npz"
        np.savez_compressed(tmp, t=np.array(self.t), rgb=np.array(self.rgb), motion=np.array(self.motion),
                            parts=np.array(self.parts), frame_t=np.array(self.frame_t), frame_files=np.array(self.frame_files),
                            frame_boxes=np.array(self.frame_boxes).reshape(-1, 4))
        os.replace(tmp, self.run_dir / "live_trace.npz")                # never leave a half-written file behind

    def attach_rr_motion(self, engine, rr_rppg=None) -> None:
        """Save the live session's own motion-respiration state (core/rr_motion.LiveMotionRR) next to the trace, so the
        report's respiration stage shows exactly what the app computed live — not a re-computation. Never raises."""
        if self._closed or engine is None:
            return
        try:
            import numpy as np
            ex = engine.export()
            if ex:
                ex["t"] = ex["t"] - (self._t0 or 0.0)                 # same clock origin as the trace
                ex["log"] = ex["log"].copy()
                if len(ex["log"]):
                    ex["log"][:, 0] -= (self._t0 or 0.0)
                ex["t_anchor"] = ex["t_anchor"] - (self._t0 or 0.0)
                if "anchors" in ex and len(ex["anchors"]):
                    ex["anchors"] = ex["anchors"].copy()
                    ex["anchors"][:, 0] -= (self._t0 or 0.0)
                ex["rr_rppg"] = float("nan") if rr_rppg is None else float(rr_rppg)
                np.savez_compressed(self.run_dir / "rr_motion.npz", **ex)
        except Exception as exc:                                       # noqa: BLE001
            log.warning("POC rr_motion attach failed: %s", exc)

    def finish(self) -> Optional[Path]:
        """Stop recording and queue the report. Safe to call twice."""
        if self._closed:
            return None
        self._closed = True
        try:
            span = (self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0
            if len(self.t) < 10 or span < 3.0:                          # judged by TIME, not frame count: a slow camera still counts
                _status(self.run_dir, state="skipped", reason=f"only {span:.0f} s / {len(self.t)} frames with a face")
                return None
            self._save_trace()
            return _submit(self.run_dir, ["--trace", str(self.run_dir / "live_trace.npz"), "--out", str(self.run_dir), "--name", self.patient or "Unnamed",
                                          "--source", "live"], {"patient": self.patient, "source": "live", "frames": len(self.t)})
        except Exception as exc:                                       # noqa: BLE001
            log.warning("POC live finish failed: %s", exc)
            return None


STALE_S = 180                       # a build whose report process wrote nothing for this long is no longer running


def recover_unfinished() -> int:
    """On app start: rebuild every run that a closed / crashed / restarted app left unfinished (recording, queued,
    running, or a build that stopped half-way), from whatever was saved. Returns how many were re-queued. Never raises."""
    if not enabled():
        return 0
    n = 0
    try:
        for st_path in POC_ROOT.glob("*/*/status.json"):
            run = st_path.parent
            try:
                st = json.loads(st_path.read_text(encoding="utf-8"))
                rs = json.loads((run / "result.json").read_text(encoding="utf-8")) if (run / "result.json").exists() else {}
            except Exception:                                          # noqa: BLE001
                continue
            unfinished = st.get("state") in ("recording", "queued", "running") or rs.get("status") == "building"
            if not unfinished:
                continue
            if time.time() - float(st.get("heartbeat") or 0) < STALE_S:
                continue                                               # its report process is still writing
            trace, video = run / "live_trace.npz", st.get("video")
            if trace.exists():
                args = ["--trace", str(trace), "--out", str(run), "--name", st.get("patient") or run.parent.name, "--source", "live"]
            elif video and Path(video).exists():
                args = ["--video", str(video), "--out", str(run), "--name", st.get("patient") or run.parent.name, "--source", "upload"]
            else:
                _status(run, state="failed", error="the app stopped before any data of this run was saved")
                refresh(run)
                continue
            _status(run, recovered=time.strftime("%Y-%m-%d %H:%M:%S"))
            if _submit(run, args, {}) is not None:
                n += 1
        if n:
            log.info("POC: re-queued %d unfinished report(s) left by an earlier run of the app", n)
    except Exception as exc:                                           # noqa: BLE001
        log.warning("POC recovery failed: %s", exc)
    return n


def rebuild(run_dir) -> Optional[Path]:
    """Rebuild one run's report from what it saved (used by scripts/poc_rebuild.py). Runs in the calling thread."""
    run = Path(run_dir)
    st = json.loads((run / "status.json").read_text(encoding="utf-8")) if (run / "status.json").exists() else {}
    name = st.get("patient") or run.parent.name
    if (run / "live_trace.npz").exists():
        args = ["--trace", str(run / "live_trace.npz"), "--out", str(run), "--name", name, "--source", "live"]
    elif st.get("video") and Path(st["video"]).exists():
        args = ["--video", str(st["video"]), "--out", str(run), "--name", name, "--source", "upload"]
    else:
        raise FileNotFoundError(f"{run}: no live_trace.npz and no source video to rebuild from")
    _status(run, state="queued")
    _run(run, args)
    return run


def write_index() -> None:
    """poc/patients/index.html (patient cards, status, numbers) - built by core/poc_site.py."""
    from core import poc_site
    poc_site.build_index()


def refresh(run_dir: Path) -> None:
    """Rebuild this run's report page and the index. Never raises."""
    try:
        from core import poc_site
        poc_site.build_run_page(run_dir)
        poc_site.build_index()
    except Exception as exc:                                           # noqa: BLE001
        log.debug("POC page refresh failed: %s", exc)
