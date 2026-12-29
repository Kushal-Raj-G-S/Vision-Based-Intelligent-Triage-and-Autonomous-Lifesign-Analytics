"""
Motion-based respiration channels for a head-and-shoulders webcam view (Era 29).

Breathing physically moves the shoulders, chest and head a few pixels up and down at webcam distance. Each region
here is tracked as a SUB-PIXEL vertical position via phase correlation against a reference patch (a keyframe), not
frame-to-frame — summing per-frame shifts turns tracking noise into a random-walk drift, while measuring against a
keyframe keeps the error bounded. Keyframes refresh every KEYFRAME_S seconds with the position carried over, so a
slow posture change does not break correlation.

Pure numpy + OpenCV (no new dependencies, nothing that can fail to load like the joblib/sklearn models did twice).

Public pieces:
  regions(box, W, H)                    -> {name: (x1, y1, x2, y2)} for face / l_shoulder / r_shoulder / chest
  MotionTracker(box, W, H).update(gray, t)  -> per-region vertical position samples
  rr_from_position(t, y, ...)           -> (rr_bpm, sqi) for one window
  fuse(candidates)                      -> (rr_bpm, conf) from several channels' spectra
Nothing here is wired into the live app yet; it is evaluated first (scripts/rr_lab_eval.py) against real truth.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import signal as sp

KEYFRAME_S = 8.0          # refresh the reference patch this often (posture drift vs. accumulated offset error)
MAX_PATCH = 192           # downscale any region larger than this (speed; breathing shifts survive x2 downscale fine)
GRID_HZ = 4.0
RR_LO_HZ, RR_HI_HZ = 0.08, 0.75   # 4.8 - 45 breaths/min: motion has no cardiac-harmonic leakage to guard against below 0.75


def regions(box, W, H):
    """Fixed measurement regions from one (median) face box. Shoulder strips straddle the shoulder outline, where
    a vertical edge (shoulder vs. background) gives phase correlation something sharp to lock on to, even on a
    plain dark shirt with no texture."""
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = x2 - x1, y2 - y1
    raw = {
        "face":       (x1 + 0.15 * w, y1 + 0.05 * h, x2 - 0.15 * w, y2),
        "l_shoulder": (x1 - 1.00 * w, y2 - 0.05 * h, x1 - 0.05 * w, y2 + 0.85 * h),
        "r_shoulder": (x2 + 0.05 * w, y2 - 0.05 * h, x2 + 1.00 * w, y2 + 0.85 * h),
        "chest":      (x1 - 0.10 * w, y2 + 0.20 * h, x2 + 0.10 * w, y2 + 1.20 * h),
    }
    out = {}
    for k, (a, b, c, d) in raw.items():
        a, b, c, d = max(0, int(a)), max(0, int(b)), min(W, int(c)), min(H, int(d))
        if c - a >= 24 and d - b >= 24:
            out[k] = (a, b, c, d)
    return out


class _Region:
    def __init__(self, rect):
        self.rect = rect
        x1, y1, x2, y2 = rect
        self.scale = min(1.0, MAX_PATCH / max(x2 - x1, y2 - y1))
        sz = (max(8, int((x2 - x1) * self.scale)), max(8, int((y2 - y1) * self.scale)))
        self.size = sz
        self.win = cv2.createHanningWindow(sz, cv2.CV_32F)
        self.ref = None
        self.ref_t = -1e9
        self.offset = 0.0       # position carried across keyframe refreshes
        self.last = 0.0
        self.offset_x = 0.0
        self.last_x = 0.0

    def patch(self, gray):
        x1, y1, x2, y2 = self.rect
        p = gray[y1:y2, x1:x2]
        if self.scale < 1.0:
            p = cv2.resize(p, self.size, interpolation=cv2.INTER_AREA)
        p = p.astype(np.float32)
        self.last_mean = float(p.mean())          # shading: out-of-plane breathing (belly toward camera) shows here
        return p - self.last_mean

    def update(self, gray, t):
        p = self.patch(gray)
        if self.ref is None or t - self.ref_t >= KEYFRAME_S:
            if self.ref is not None:
                self.offset = self.last             # continuity: new reference starts where the old one ended
                self.offset_x = self.last_x
            self.ref, self.ref_t = p, t
            self.last_dx = self.offset_x
            return self.offset, 1.0
        (dx, dy), resp = cv2.phaseCorrelate(self.ref, p, self.win)
        y = self.offset + dy / self.scale            # back to full-resolution pixels
        self.last = y
        self.last_x = self.offset_x + dx / self.scale
        self.last_dx = self.last_x
        return y, float(resp)


def grid_regions(rect, nx=4, ny=4, prefix="g"):
    """Tile a rectangle into nx*ny regions — framing-independent: track everything, let spectral quality pick the
    tiles that actually breathe (chest-only infant video has no face to anchor on at all)."""
    x1, y1, x2, y2 = [int(v) for v in rect]
    xs = np.linspace(x1, x2, nx + 1).astype(int)
    ys = np.linspace(y1, y2, ny + 1).astype(int)
    return {f"{prefix}{j}{i}": (xs[i], ys[j], xs[i + 1], ys[j + 1])
            for j in range(ny) for i in range(nx) if xs[i + 1] - xs[i] >= 24 and ys[j + 1] - ys[j] >= 24}


def background_regions(box, W, H):
    """Control patches of wall above/beside the head. Breathing cannot move a wall: a rhythm found here is a camera
    artifact (exposure/focus/compression), and any body channel locked to the same rhythm is suspect."""
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = x2 - x1, y2 - y1
    out = {}
    for k, (a, b, c, d) in {"bg_left": (0, 0, x1 - 0.6 * w, max(y1 - 0.1 * h, 0.3 * H)),
                            "bg_right": (x2 + 0.6 * w, 0, W, max(y1 - 0.1 * h, 0.3 * H))}.items():
        a, b, c, d = max(0, int(a)), max(0, int(b)), min(W, int(c)), min(H, int(d))
        if c - a >= 24 and d - b >= 24:
            out[k] = (a, b, c, d)
    return out


class MotionTracker:
    """Feed grayscale frames + timestamps; collects (t, y, response) per region.
    `rects` overrides the face-anchored regions (e.g. grid_regions for chest-only video)."""

    def __init__(self, box, W, H, rects=None, scale_px=None):
        rects = rects if rects is not None else {**regions(box, W, H), **background_regions(box, W, H)}
        self.reg = {k: _Region(r) for k, r in rects.items()}
        self.t, self.y, self.resp = [], {k: [] for k in self.reg}, {k: [] for k in self.reg}
        self.x = {k: [] for k in self.reg}
        self.i = {k: [] for k in self.reg}
        self.face_h = float(scale_px if scale_px is not None else (box[3] - box[1]))

    def update(self, gray, t):
        self.t.append(t)
        for k, r in self.reg.items():
            y, q = r.update(gray, t)
            self.y[k].append(y); self.resp[k].append(q); self.x[k].append(r.last_dx); self.i[k].append(r.last_mean)

    def series(self, axis="y"):
        """{region: (t, value, response)}: axis "y"/"x" = position / face height, "i" = mean brightness."""
        t = np.asarray(self.t)
        if axis == "i":
            return {k: (t, np.asarray(v), np.asarray(self.resp[k])) for k, v in self.i.items()}
        src = self.y if axis == "y" else self.x
        # normalise by face height so amplitudes compare across distances/resolutions
        return {k: (t, np.asarray(v) / max(1.0, self.face_h), np.asarray(self.resp[k])) for k, v in src.items()}


def window_spectrum(t, y, t_end, win_s=60.0, lo=RR_LO_HZ, hi=RR_HI_HZ, emph=0.0, grid_hz=None):
    """(f, p) normalised in-band periodogram of a position signal inside one window, or (None, None).
    emph=k multiplies the power by f^k before normalising: k=2 is the spectrum of VELOCITY instead of position, which
    stops a slow, large body sway from out-powering fast, shallow breathing (a 2.4x faster rhythm gains 5.8x)."""
    g_hz = grid_hz or GRID_HZ
    m = (t > t_end - win_s) & (t <= t_end)
    if m.sum() < 32:
        return None, None
    tw, yw = t[m], y[m]
    if tw[-1] - tw[0] < 0.6 * win_s:
        return None, None
    grid = np.arange(tw[0], tw[-1], 1.0 / g_hz)
    if len(grid) < 32:
        return None, None
    fs_raw = (len(tw) - 1) / (tw[-1] - tw[0])
    if fs_raw > 2.5 * g_hz and len(yw) > 30:      # anti-alias before sampling onto the coarser grid
        yw = sp.sosfiltfilt(sp.butter(4, 0.4 * g_hz, btype="low", fs=fs_raw, output="sos"), yw - yw.mean())
    g = np.interp(grid, tw, yw)
    g = sp.detrend(g, type="linear")
    g = sp.sosfiltfilt(sp.butter(2, (lo, hi), btype="band", fs=g_hz, output="sos"), g)
    f, p = sp.periodogram(g * np.hanning(len(g)), fs=g_hz, nfft=int(512 * g_hz))   # same 0.002 Hz bins at any grid
    band = (f >= lo) & (f <= hi)
    f, p = f[band], p[band]
    if emph:
        p = p * np.power(np.maximum(f, 1e-3), emph)
    s = p.sum()
    if not np.isfinite(s) or s <= 0:
        return None, None
    return f, p / s


def spectral_sqi(p):
    """Peak sharpness 0..1: share of in-band power within +-0.03 Hz of the peak. A clean breathing rhythm puts
    most of its power in one narrow peak; noise/movement spreads it."""
    k = int(np.argmax(p))
    lo, hi = max(0, k - 30), min(len(p), k + 31)            # nfft 2048 at 4 Hz -> ~0.002 Hz/bin, 30 bins ~ 0.06 Hz
    return float(p[lo:hi].sum())


def rr_from_spectrum(f, p):
    k = int(np.argmax(p))
    # parabolic refinement on the bin
    if 0 < k < len(p) - 1:
        a, b, c = p[k - 1], p[k], p[k + 1]
        d = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
        fk = f[k] + float(np.clip(d, -0.5, 0.5)) * (f[1] - f[0])
    else:
        fk = f[k]
    return float(fk * 60.0)


def age_band(age_years):
    """Search band (Hz) by age: physiology, not tuning — infants breathe 30-60+, adults 12-20 at rest."""
    if age_years is not None and age_years < 5:
        return 0.25, 1.40          # 15-84 br/min
    if age_years is not None and age_years < 12:
        return 0.15, 1.00          # 9-60
    return 0.10, 0.75              # 6-45 (adult; no cardiac leakage below 0.75 Hz for motion)


class LiveMotionRR:
    """Session-level motion respiration for the live webcam and uploaded videos.

    feed() every frame with the clean BGR frame, a timestamp in seconds, and Camera.last_face_box (x, y, w, h, W, H).
    Regions are anchored on a stable face box and re-anchored (fresh tracker) when the person moves or resizes by
    >25%; an estimate needs MIN_S seconds since the anchor. Every UPDATE_S it scores the last WIN_S seconds:
      rr   = SQI-weighted fusion of the body channels (shoulders, chest), velocity spectrum, wall-referenced
      conf = 0-100 from peak sharpness, raised when left and right shoulders agree, cut when they disagree,
             and vetoed when the WALL shows the same rhythm (camera artifact, not breathing).
    history holds one entry per fresh estimate with conf >= 30 (same gate the app already uses)."""

    # 20 s window, first reading after 10 s (was 30 / 20; Era 30): on the paced adult recording the dashboard gauge's
    # error vs the breathing rate AT THAT MOMENT fell 3.04 -> 2.41 and it caught a 10->20 change 5 s sooner; on 109 adult
    # MCD webcam videos left/right shoulder agreement was unchanged (69.6% vs 69.3%, chance 14%) - shorter windows add
    # reading-to-reading jitter (median 0.33 -> 0.77/min), which recent()'s 8-reading median absorbs.
    WIN_S, UPDATE_S, MIN_S = 20.0, 1.0, 10.0
    WORK_W = 480
    BODY = ("l_shoulder", "r_shoulder", "chest")

    def __init__(self, age_years=None, emph=None, grid_hz=8.0):
        self.band = age_band(age_years)
        # Spectrum weighting by age, each from real truth: emph=2 (velocity) under 5 years — expert-counted children's
        # videos, slow carer/lap sway otherwise out-powers fast shallow breathing; emph=1 for everyone else — adult
        # webcam paced at 10 and 20 br/min (Era 29), where it showed the most readings at ~0.2-0.4 br/min error.
        if emph is None:
            emph = 2.0 if (age_years is not None and age_years < 5) else 1.0
        self.emph, self.grid_hz = emph, grid_hz
        self.tr = None
        self.longest = None    # (tracker, t_anchor, scale) of the longest stretch before the current one
        self.anchor = None
        self.recent_boxes = []
        self.last_update = -1e9
        self.t_anchor = None
        self.latest = (0.0, 0.0)
        self.history = []
        self.details = {}
        self.log = []          # (t, rr, conf, lr_diff, wall_veto) for EVERY estimate, shown or not (proof report)
        self.scale = 1.0       # frame -> working-resolution factor of the current tracker (region boxes are in work px)
        self.anchors = []      # (t, x, y, w, h) of every (re-)anchor: each one restarts tracking (proof report, stage 8)

    def _moved(self, box):
        if self.anchor is None:
            return True
        ax, ay, aw, ah = self.anchor
        x, y, w, h = box
        return (abs((x + w / 2) - (ax + aw / 2)) > 0.25 * aw or abs((y + h / 2) - (ay + ah / 2)) > 0.25 * ah
                or abs(w - aw) > 0.25 * aw)

    def feed(self, frame_bgr, t, face_box):
        if frame_bgr is None:
            return None
        Hf, Wf = frame_bgr.shape[:2]
        s = min(1.0, self.WORK_W / Wf)
        if face_box:
            x, y, w, h = [v * s for v in face_box[:4]]
            self.recent_boxes = (self.recent_boxes + [(x, y, w, h)])[-15:]
            med = tuple(np.median(np.array(self.recent_boxes), axis=0))
            if self.tr is None or self._moved(med):
                if len(self.recent_boxes) >= 5:
                    self.anchor = med
                    W, H = int(round(Wf * s)), int(round(Hf * s))
                    bx = (med[0], med[1], med[0] + med[2], med[1] + med[3])
                    if self.tr is not None and (self.longest is None or len(self.tr.t) > len(self.longest[0].t)):
                        self.longest = (self.tr, self.t_anchor, self.scale)      # for the report only: standing up at the end restarts tracking
                    self.tr = MotionTracker(bx, W, H)
                    self.t_anchor = t
                    self.scale = s
                    self.anchors.append((float(t),) + tuple(float(v) for v in med))
        if self.tr is None:
            return None
        small = frame_bgr if s >= 1.0 else cv2.resize(frame_bgr, (int(round(Wf * s)), int(round(Hf * s))),
                                                       interpolation=cv2.INTER_AREA)
        self.tr.update(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), t)
        if t - self.last_update >= self.UPDATE_S and t - self.t_anchor >= self.MIN_S:
            self.last_update = t
            self.latest = self._estimate(t)
            if self.latest[0] > 0 and self.latest[1] >= 30:
                self.history.append(self.latest[0])
            d = self.details or {}
            self.log.append((float(t), float(self.latest[0]), float(self.latest[1]),
                             float("nan") if d.get("lr_diff") is None else float(d["lr_diff"]), bool(d.get("wall_veto"))))
            return self.latest
        return None

    def _estimate(self, t_end):
        ser = self.tr.series("y")
        bg = [ser[k][1] for k in ("bg_left", "bg_right") if k in ser]
        ref = np.mean(bg, axis=0) if bg else None          # wall motion = camera shake / exposure pseudo-motion
        lo, hi = self.band
        cands, walls = {}, {}
        for k, (t, y, _) in ser.items():
            yy = y - ref if (ref is not None and k in self.BODY) else y
            f, p = window_spectrum(t, yy, t_end, min(self.WIN_S, t_end - self.t_anchor), lo, hi,
                                   emph=self.emph, grid_hz=self.grid_hz)
            if p is None:
                continue
            (cands if k in self.BODY else walls if k.startswith("bg") else {})[k] = (f, p, spectral_sqi(p))
        if not cands:
            return 0.0, 0.0
        rr, sharp, used = fuse(cands)
        conf = 100.0 * sharp
        lr = None
        if "l_shoulder" in cands and "r_shoulder" in cands:
            L = rr_from_spectrum(*cands["l_shoulder"][:2]); R = rr_from_spectrum(*cands["r_shoulder"][:2])
            lr = abs(L - R)
            conf = min(100.0, conf * 1.3) if lr <= 2.0 else conf * 0.6
        wall_hit = False
        for f, p, q in walls.values():
            if q >= 0.5 and abs(rr_from_spectrum(f, p) - rr) <= 1.5:
                wall_hit = True
        if wall_hit:
            conf = min(conf, 10.0)
        self.details = dict(rr=rr, conf=conf, lr_diff=lr, wall_veto=wall_hit, channels=used)
        return float(rr), float(conf)

    def export(self) -> dict:
        """Everything the proof-of-concept report needs, as plain numpy arrays (np.savez-able). {} if never anchored."""
        if self.tr is None or not self.tr.t:
            return {}
        tr, t_anchor, scale = self.tr, self.t_anchor, self.scale
        if self.longest is not None and len(self.longest[0].t) > len(tr.t):
            tr, t_anchor, scale = self.longest
        names = sorted(tr.reg)
        sy = tr.series("y")
        lg = np.array(self.log, float).reshape(-1, 5)
        Y = [np.asarray(sy[k][1], float) for k in names]
        t = np.asarray(tr.t, float)
        n = min([len(t)] + [len(y) for y in Y])      # the live thread may append a frame mid-export: trim to a common length
        return dict(t=t[:n], names=np.array(names), Y=np.stack([y[:n] for y in Y]),
                    rects=np.array([tr.reg[k].rect for k in names], float), scale=float(scale),
                    face_h=float(tr.face_h),
                    t_anchor=float(t_anchor), band=np.array(self.band, float), emph=float(self.emph),
                    log=lg, history=np.asarray(self.history, float),
                    anchors=np.asarray(self.anchors, float).reshape(-1, 5),
                    session=float("nan") if self.summary() is None else self.summary(),
                    recent=float("nan") if self.recent() is None else self.recent())

    def recent(self, n=8):
        """Live-display value: median of the last n confident readings (~the last 8-15 s), so the gauge follows a
        change in breathing; summary() is the whole-session value used for triage."""
        if not self.history:
            return None
        return float(np.median(self.history[-n:]))

    def summary(self):
        """Session value: IQR-filtered median of confident estimates (same aggregation the app uses for HR)."""
        h = np.asarray(self.history, float)
        if len(h) == 0:
            return None
        q1, q3 = np.percentile(h, [25, 75])
        keep = h[(h >= q1 - 1.5 * (q3 - q1)) & (h <= q3 + 1.5 * (q3 - q1))]
        return float(np.median(keep if len(keep) else h))


def fuse(cands, min_sqi=0.0):
    """cands: {name: (f, p, sqi)} on a COMMON frequency grid. SQI-weighted sum of normalised spectra, then peak.
    Channels agreeing on a rate reinforce each other; a channel with a flat (noisy) spectrum contributes little.
    Returns (rr, conf, used) where conf = fused peak sharpness (0..1)."""
    use = {k: v for k, v in cands.items() if v[0] is not None and v[2] >= min_sqi}
    if not use:
        return None, 0.0, []
    f = next(iter(use.values()))[0]
    acc = np.zeros_like(f)
    for _, p, q in use.values():
        acc += (q ** 2) * p
    acc /= acc.sum() + 1e-12
    return rr_from_spectrum(f, acc), spectral_sqi(acc), sorted(use)
