#!/usr/bin/env python3
"""
Guided breathing recordings of one adult on the live webcam: many speeds, depths, changes and sitting positions, each with a
known answer. The window shows the orange circle, the time left in this part, the total time left and what comes next.

    ./venv/Scripts/python.exe tools/breath_studio.py --name manoj                      everything below in one go, about 24 min
    ./venv/Scripts/python.exe tools/breath_studio.py --name manoj --session speeds     6 speeds, normal depth
    ./venv/Scripts/python.exe tools/breath_studio.py --name manoj --session depth      small, normal and deep breaths
    ./venv/Scripts/python.exe tools/breath_studio.py --name manoj --session changes    speeding up, slowing down, a pause, natural breathing
    ./venv/Scripts/python.exe tools/breath_studio.py --name manoj --session life       sitting back, leaning, talking, looking around
    ./venv/Scripts/python.exe tools/breath_studio.py --report                          everything recorded so far

The parts of `speeds` and `depth` come in a random order, so a steady drift cannot look like a result. The app's reading is NOT
shown while recording: people unconsciously breathe towards a number they can see. Truth is the circle; it is saved per frame.
One person only shows that the engine follows THIS body in many situations, not how accurate it is for adults in general.

Keys: SPACE = tap at every breath in (natural part only)   P = pause (between parts)   Q = stop and keep what is there
Output (git-ignored, it holds face video): dataset/adult_live/<name>/breath_<session>_<time>/
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adult_session import OUT, open_camera, when                                                   # noqa: E402

WIN_S = 20.0                                        # the engine looks at the last 20 s
STEADY_S, REST_S, LONG_REST_S, BREAK_S = 45.0, 8.0, 20.0, 15.0     # BREAK_S = between two sessions; 45 s leaves 25 readings whose window lies inside the part
DEPTH = {"small": 0.40, "normal": 0.68, "deep": 1.0}
WINDOW = "VITAL breathing studio"
INK, SOFT, ORANGE, PAPER, LINE = (40, 32, 28), (120, 112, 104), (30, 110, 240), (244, 250, 255), (210, 220, 232)      # BGR


def part(rate, depth="normal", seconds=STEADY_S, end=None, note="", kind="paced"):
    return dict(kind=kind, rate=rate, end=end if end is not None else rate, depth=depth, seconds=seconds, note=note)


SESSIONS = {
    "speeds": [part(r) for r in (8, 12, 16, 20, 25, 30)],
    # no deep breathing above 14/min: fast AND deep makes people dizzy
    "depth": [part(10, "deep"), part(14, "deep"), part(12, "small"), part(18, "small"), part(24, "small"), part(18, "normal")],
    "changes": [part(10, seconds=80, end=24, note="slowly getting faster"), part(24, seconds=80, end=10, note="slowly getting slower"),
                part(12, seconds=40), part(24, seconds=40, note="sudden change"), part(12, seconds=40, note="sudden change"),
                part(0, seconds=15, kind="hold", note="breathe out, then hold still"), part(None, seconds=60, kind="natural", note="your own breathing")],
    "life": [part(14, note="sit back, away from the laptop"), part(22, note="stay back, away from the laptop"), part(14, note="lean on one elbow"),
             part(16, note="look slowly left and right"), part(14, note="count softly while breathing out"), part(20, note="sit close again, still")],
}
SHUFFLED = ("speeds", "depth")


# ---- the window ---------------------------------------------------------------------------------------------------------
def text(img, s, xy, size=0.6, color=INK, thick=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


def clock(s):
    s = max(0, int(math.ceil(s)))
    return f"{s // 60}:{s % 60:02d}"


def say(p):
    if p["kind"] == "hold":
        return "Hold your breath"
    if p["kind"] == "natural":
        return "Breathe normally"
    speed = f"{p['rate']} to {p['end']}" if p["end"] != p["rate"] else f"{p['rate']}"
    return f"{speed} per minute, {p['depth']} breaths"


def draw(frame, plan, i, left, resting, phase, rate, total_left, taps, paused, fps=30.0, title=""):
    """Camera on the left; circle, clocks and the list of parts on the right."""
    img = np.full((640, 1120, 3), PAPER, np.uint8)
    if frame is not None:
        k = min(640 / frame.shape[1], 480 / frame.shape[0])
        small = cv2.flip(cv2.resize(frame, (int(frame.shape[1] * k), int(frame.shape[0] * k))), 1)      # like a mirror; the recording is not flipped
        img[20:20 + small.shape[0], 20:20 + small.shape[1]] = small
    p, x = plan[i], 690
    text(img, title + f"Part {i + 1} of {len(plan)}", (x, 44), 0.65, SOFT)
    text(img, say(p), (x, 78), 0.72, INK, 2)
    if p["note"]:
        text(img, p["note"], (x, 106), 0.6, ORANGE, 1)
    cx, cy, big = 890, 262, 128
    if p["kind"] == "paced":
        cv2.circle(img, (cx, cy), int(26 + (big - 26) * DEPTH[p["depth"]]), LINE, 2, cv2.LINE_AA)      # how far to fill the lungs
    if paused or resting:
        text(img, "Paused, press P" if paused else ("Relax, breathe normally" if left > 6 else "Get ready"), (cx - (92 if paused else 132 if left > 6 else 55), cy + 8), 0.7, SOFT, 2)
    elif p["kind"] == "paced":
        size = (0.5 - 0.5 * math.cos(2 * math.pi * phase)) * DEPTH[p["depth"]]
        cv2.circle(img, (cx, cy), int(26 + (big - 26) * size), ORANGE, -1, cv2.LINE_AA)
        word = "IN" if phase < 0.5 else "OUT"
        text(img, word, (cx - (16 if word == "IN" else 28), cy + 10), 0.9, (255, 255, 255), 2)
    elif p["kind"] == "hold":
        cv2.circle(img, (cx, cy), 26, ORANGE, -1, cv2.LINE_AA); text(img, "HOLD", (cx - 34, cy + 66), 0.8, ORANGE, 2)
    else:
        text(img, f"SPACE at each breath in: {taps}", (cx - 150, cy + 8), 0.6, ORANGE, 2)
    text(img, "starts in" if resting else "this part", (x, 440), 0.6, SOFT); text(img, clock(left), (x, 484), 1.3, ORANGE if not resting else INK, 3)
    text(img, "total left", (x + 200, 440), 0.6, SOFT); text(img, clock(total_left), (x + 200, 484), 1.3, INK, 3)
    if not resting and p["kind"] == "paced" and p["end"] != p["rate"]:
        text(img, f"now {rate:.0f}/min", (cx - 45, cy + big + 30), 0.6, SOFT)
    if i + 1 < len(plan):
        text(img, "next: " + say(plan[i + 1]), (x, 530), 0.52, SOFT)
    total, at = sum(q["seconds"] for q in plan), 20                               # one bar per part, filled as it is done
    for j, q in enumerate(plan):
        w = int(1080 * q["seconds"] / total) - 6
        cv2.rectangle(img, (at, 566), (at + w, 584), LINE, -1)
        done = 1.0 if j < i else (0.0 if j > i or resting else 1 - left / q["seconds"])
        if done > 0:
            cv2.rectangle(img, (at, 566), (at + int(w * done), 584), ORANGE, -1)
        text(img, {"hold": "hold", "natural": "own"}.get(q["kind"], f"{q['rate']}" + (f"-{q['end']}" if q["end"] != q["rate"] else "")), (at, 606), 0.5, INK if j == i else SOFT)
        at += w + 6
    text(img, "P pause    Q stop and save", (20, 530), 0.52, SOFT)
    text(img, f"camera {fps:.0f} pictures/s" + (": turn on more light" if fps < 20 else ""), (330, 530), 0.52, ORANGE if fps < 20 else SOFT, 2 if fps < 20 else 1)
    cv2.imshow(WINDOW, img)
    return cv2.waitKey(1) & 0xFF


# ---- recording ------------------------------------------------------------------------------------------------------------
def rate_at(p, u):
    return p["rate"] + (p["end"] - p["rate"]) * min(1.0, max(0.0, u / p["seconds"]))


def cycles(p, u):
    """Breaths completed u seconds into a part; the speed may change along the way."""
    return (p["rate"] * u + (p["end"] - p["rate"]) * u * u / (2 * p["seconds"])) / 60


def rest_before(plan, i, first=REST_S):
    if i == 0:
        return first
    return LONG_REST_S if plan[i - 1]["kind"] == "paced" and max(plan[i - 1]["rate"], plan[i - 1]["end"]) >= 24 and plan[i]["note"] != "sudden change" \
        else (0.0 if plan[i]["note"] == "sudden change" else REST_S)


def record(cam, plan, folder, first=REST_S, title="", after=0.0):
    """One session on an already open camera. `after` = seconds of the sessions still to come (for the total clock)."""
    from core.rr_motion import LiveMotionRR
    eng, writer, taps, spans, trace, idx = LiveMotionRR(age_years=30), None, [], [], [], 0
    t0, quit_, arrived = time.perf_counter(), False, deque(maxlen=45)
    with open(folder / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["frame", "t", "part", "true_rate", "phase"])
        for i, p in enumerate(plan):
            rest, begin, tapped, held = rest_before(plan, i, first), time.perf_counter() - t0, 0, None
            start = begin + rest
            while not quit_:
                f, roi, _, mo = cam.get_frame(annotate=False)
                now = when(cam) - t0
                if f is None:
                    quit_ = True
                    break
                img, u = cam.last_clean_frame, now - start
                arrived.append(now)
                if u >= p["seconds"]:
                    break
                on = u >= 0 and held is None
                rate = rate_at(p, u) if on and p["kind"] == "paced" else 0.0
                phase = cycles(p, u) % 1 if on and p["kind"] == "paced" else 0.0
                if img is not None:
                    if writer is None:
                        writer = cv2.VideoWriter(str(folder / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, img.shape[1::-1])
                    writer.write(img); w.writerow([idx, f"{now:.4f}", i if on else -1, f"{rate:.3f}", f"{phase:.4f}"]); idx += 1
                    eng.feed(img, now, cam.last_face_box)
                if roi is not None:
                    trace.append((now, *roi, mo))
                later = after + sum(plan[j]["seconds"] + rest_before(plan, j) for j in range(i + 1, len(plan)))
                key = draw(img, plan, i, p["seconds"] - u if on else max(0.0, -u), not on, phase, rate, later + p["seconds"] - max(u, -rest), tapped, held is not None,
                           (len(arrived) - 1) / max(0.03, arrived[-1] - arrived[0]) if len(arrived) > 10 else 30.0, title)
                if key in (ord("q"), ord("Q")):
                    quit_ = True
                elif key in (ord("p"), ord("P")) and u < 0 and held is None:
                    held = start - now                                             # what was left of the countdown
                elif key in (ord("p"), ord("P")) and held is not None:
                    start, held = now + max(3.0, held), None
                elif key == ord(" ") and on and p["kind"] == "natural":
                    taps.append(round(now, 3)); tapped += 1
                if held is not None:
                    start = now + held
            if quit_:
                break
            spans.append(dict(p, start=round(start, 3), stop=round(start + p["seconds"], 3)))
    if writer is not None:
        writer.release()
    if eng.tr is not None:
        np.savez_compressed(folder / "rr_motion.npz", **eng.export())
    np.savez_compressed(folder / "skin_trace.npz", trace=np.array(trace, float))
    return np.asarray(eng.log, float).reshape(-1, 5), spans, taps, idx / max(1e-6, time.perf_counter() - t0), quit_


# ---- scoring --------------------------------------------------------------------------------------------------------------
def truth(spans, taps, t):
    """Average true rate over the 20 s before t, or NaN if any of it was a rest, a pause or natural breathing without taps."""
    if any(s["kind"] == "natural" and s["start"] <= t - WIN_S and t <= s["stop"] + 0.5 for s in spans):
        x = np.array([k for k in taps if t - WIN_S <= k <= t])
        return 60 * (len(x) - 1) / (x[-1] - x[0]) if len(x) >= 3 else np.nan
    g = np.arange(t - WIN_S, t, 0.25) + 0.125
    r = np.full(len(g), np.nan)
    for slack in (0.0, 1.0):                               # a second of slack at the edges, but never over a neighbouring part
        for s in spans:
            if s["kind"] == "paced":
                m = np.isnan(r) & (g >= s["start"] - slack) & (g <= s["stop"] + slack / 2)
                r[m] = [rate_at(s, u) for u in g[m] - s["start"]]
    return float(np.mean(r)) if np.isfinite(r).all() else np.nan


def score(log, spans, taps):
    out = []
    for s in spans:
        m = (log[:, 0] >= s["start"]) & (log[:, 0] <= s["stop"] + 0.5)
        t, rr, shown = log[m, 0], log[m, 1], log[m, 2] >= 30
        if s["kind"] == "hold":
            out.append(dict(part=say(s), note=s["note"], made=int(m.sum()), shown=int(shown.sum()), true=None, app=None, mae=None)); continue
        tr = np.array([truth(spans, taps, k) for k in t]) if len(t) else np.array([])
        ok = np.isfinite(tr) if len(t) else np.array([], bool)
        k = ok & shown if len(t) else ok
        out.append(dict(part=say(s), note=s["note"], made=int(ok.sum()), shown=int(k.sum()), true=round(float(np.median(tr[k])), 1) if k.any() else (s["rate"] or None),
                        app=round(float(np.median(rr[k])), 1) if k.any() else None, mae=round(float(np.mean(np.abs(rr[k] - tr[k]))), 2) if k.any() else None,
                        within2=round(100 * float(np.mean(np.abs(rr[k] - tr[k]) <= 2))) if k.any() else None))
    return out


def picture(log, spans, taps, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 4.6), layout="constrained")
    for s in spans:
        if s["kind"] == "paced":
            u = np.linspace(0, s["seconds"], 40); ax.plot(s["start"] + u, [rate_at(s, v) for v in u], color="#191919", lw=2.5, label="true (the circle)" if s is spans[0] else None)
        else:
            ax.axvspan(s["start"], s["stop"], color="#eeeeee"); ax.text(s["start"] + 1, 2, s["kind"], fontsize=9, color="#666666")
    ok = log[:, 2] >= 30
    ax.plot(log[ok, 0], log[ok, 1], ".", color="#f26b1d", ms=6, label="app, shown"); ax.plot(log[~ok, 0], log[~ok, 1], ".", color="#c9c9c9", ms=4, label="app, hidden (not confident)")
    ax.set_ylim(0, 40); ax.set_xlabel("seconds"); ax.set_ylabel("breaths per minute"); ax.set_title(title + "  (the app looks back 20 s, so it follows a change with a delay)", fontsize=10)
    ax.legend(loc="upper right", fontsize=9, ncol=3); ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=110); plt.close(fig)


def print_result(s):
    print(f"\n{s['name']}, session '{s['session']}', {s['recorded']}, {s['fps']} frames per second")
    f = lambda v: "--" if v is None else v
    for p in s["parts"]:
        if p["true"] is None and p["app"] is None and "Hold" in p["part"]:
            print(f"  {p['part']:36s} {p['shown']} of {p['made']} readings shown  {p['note']}"); continue
        print(f"  {p['part']:36s} true {f(p['true']):>5} | app {f(p['app']):>5} | error {f(p['mae']):>5} | {p['shown']:2d} of {p['made']:2d} shown  {p['note']}")


def report():
    S = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*/breath_*/session.json"))]
    if not S:
        print("Nothing recorded yet."); return
    for s in S:
        print_result(s)
    P = [p for s in S for p in s["parts"] if p["mae"] is not None]
    made, shown = sum(p["made"] for s in S for p in s["parts"]), sum(p["shown"] for p in P)
    if P:
        print(f"\nALL: {len({s['name'] for s in S})} person(s), {len(S)} sessions, {len(P)} parts | average error {np.mean([p['mae'] for p in P]):.2f} breaths/min"
              f" (worst part {max(p['mae'] for p in P):.2f}) | {100 * shown / max(1, made):.0f}% of readings shown")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name"); ap.add_argument("--session", choices=list(SESSIONS)); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--fake", help="a video file instead of the webcam (test only)"); ap.add_argument("--short", type=float, default=1.0, help="scale the durations (test only)")
    a = ap.parse_args()
    if a.report:
        report(); return 0
    if not a.name:
        ap.error("--name is needed")
    from core.full_speed import keep_full_speed
    keep_full_speed()
    todo = [a.session] if a.session else list(SESSIONS)
    plans = {k: [dict(p, seconds=p["seconds"] * a.short) for p in SESSIONS[k]] for k in todo}
    for k in plans:
        if k in SHUFFLED:
            random.shuffle(plans[k])
    first = {k: BREAK_S if n else REST_S for n, k in enumerate(todo)}
    length = {k: sum(p["seconds"] + rest_before(plans[k], i, first[k]) for i, p in enumerate(plans[k])) for k in todo}
    safe = "".join(c for c in a.name if c.isalnum() or c in "-_") or "anon"
    print(f"{len(todo)} session(s), about {sum(length.values()) / 60:.0f} minutes. Head and shoulders in the picture, light in front of you."
          " P = pause between parts, Q = stop and save. If you feel dizzy, stop.")
    cam, done = open_camera(a.fake or a.camera), []
    cv2.namedWindow(WINDOW); cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)      # in front of the terminal
    try:
        for n, k in enumerate(todo):
            folder = OUT / safe / f"breath_{k}_{datetime.now():%Y%m%d_%H%M%S}"; folder.mkdir(parents=True, exist_ok=True)
            log, spans, taps, fps, quit_ = record(cam, plans[k], folder, first[k], f"Session {n + 1} of {len(todo)}.  " if len(todo) > 1 else "", sum(length[q] for q in todo[n + 1:]))
            s = dict(name=safe, session=k, recorded=datetime.now().isoformat(timespec="minutes"), fps=round(fps, 1), spans=spans, taps=taps, parts=score(log, spans, taps))
            (folder / "session.json").write_text(json.dumps(s, indent=1), encoding="utf-8")          # saved at once: a later problem cannot lose it
            done.append((folder, log, s))
            if quit_:
                break
    finally:
        cam.release_video(); cv2.destroyAllWindows()
    for folder, log, s in done:
        if len(log) and s["spans"]:
            picture(log, s["spans"], s["taps"], folder / "true_vs_app.png", f"{safe}: {s['session']}")
        print_result(s)
    P = [p for _, _, s in done for p in s["parts"] if p["mae"] is not None]
    if P:
        print(f"\nALL {len(P)} PARTS: average error {np.mean([p['mae'] for p in P]):.2f} breaths/min")
    print(f"Saved in: {OUT / safe}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
