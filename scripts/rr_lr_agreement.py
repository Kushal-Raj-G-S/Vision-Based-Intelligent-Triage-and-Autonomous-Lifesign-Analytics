#!/usr/bin/env python3
"""
Truth-free evidence for a real breathing signal on UBFC video: do the LEFT and RIGHT shoulder channels of
core/rr_motion.py agree with each other? They are independent measurements (different pixels, different background
behind each shoulder), so agreement far above chance means a real common rhythm is being measured. Also reports how
the shoulder answer compares with the two contact-sensor references (which Era 29 found disagree with each other).

    ./venv/Scripts/python.exe scripts/rr_lr_agreement.py [--phys-people 0]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import hr_data as H                                         # noqa: E402
from core import rr_motion as M                             # noqa: E402
from rr_lab_eval import pass_app, pass_motion               # noqa: E402
from rr_channel_diag import contact_ppg, silver_windows     # noqa: E402
from rr_reference_audit import beats, rifv_rr               # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WIN = 30.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys-people", type=int, default=0)
    a = ap.parse_args()
    allx = H.discover()
    sess = [s for s in allx if s["gt_kind"] == "d2"]
    phys = [s for s in allx if s["gt_kind"] == "phys"]
    people = sorted({s["subject"] for s in phys}, key=H._num)[:a.phys_people]
    sess += [s for s in phys if s["subject"] in people]
    rows = []
    rng = np.random.default_rng(0)
    for s in sess:
        try:
            import cv2
            cap = cv2.VideoCapture(str(s["video"])); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
            times = np.arange(n) / fps
            sx = dict(id=s["id"], video=s["video"], times=times, inject=None,
                      segments=[dict(name="all", kind="none", t0=0.0, t1=float(times[-1]), truth=lambda a, b: 0.0)])
            boxes, _, _, _ = pass_app(sx)
            ser = pass_motion(sx, boxes).get("all")
            if not ser or "l_shoulder" not in ser or "r_shoulder" not in ser:
                print(s["id"], "no shoulder regions", flush=True); continue
            ppg, fs = contact_ppg(s)
            sil = silver_windows(ppg, fs, win_s=WIN); bt = beats(ppg, fs)
        except Exception as exc:
            print(s["id"], "FAILED", type(exc).__name__, exc, flush=True); continue
        e = WIN + 2.0
        while e <= times[-1]:
            out = {}
            for k in ("l_shoulder", "r_shoulder", "chest", "face", "bg_left", "bg_right"):
                if k in ser:
                    f, p = M.window_spectrum(ser[k][0], ser[k][1], e, WIN)
                    out[k] = (f, p, M.spectral_sqi(p) if p is not None else 0.0)
            if out.get("l_shoulder", (0, None))[1] is None or out.get("r_shoulder", (0, None))[1] is None:
                e += 2.0; continue
            L = M.rr_from_spectrum(*out["l_shoulder"][:2]); R = M.rr_from_spectrum(*out["r_shoulder"][:2])
            fused, conf, _ = M.fuse({k: out[k] for k in ("l_shoulder", "r_shoulder")})
            j = int(np.argmin([abs(w[0] - e) for w in sil]))
            sv = sil[j][1] if abs(sil[j][0] - e) <= 2 and sil[j][2] >= 30 else None
            rf, _ = rifv_rr(bt, e, WIN)
            bg = {}
            for k in ("bg_left", "bg_right"):
                if k in out and out[k][1] is not None:
                    bg[k] = M.rr_from_spectrum(*out[k][:2])
            rows.append(dict(id=s["id"], ds=s["dataset"], cond=s["condition"], t=e, L=L, R=R, fused=fused, conf=conf,
                             sqiL=out["l_shoulder"][2], sqiR=out["r_shoulder"][2], silver=sv, rifv=rf,
                             bgL=bg.get("bg_left"), bgR=bg.get("bg_right")))
            e += 2.0
        print(f"{s['id']}: windows so far {len(rows)}", flush=True)

    L = np.array([r["L"] for r in rows]); R = np.array([r["R"] for r in rows])
    d = np.abs(L - R)
    # chance level: pair each window's L with a random OTHER session's R
    ids = np.array([r["id"] for r in rows])
    perm = rng.permutation(len(rows))
    keep = ids[perm] != ids
    dch = np.abs(L[keep] - R[perm][keep])
    print(f"\n{len(rows)} windows, {len(set(ids))} sessions")
    print(f"left vs right shoulder agree <=2 br/min: {100*np.mean(d<=2):.0f}%   (chance, shuffled across people: {100*np.mean(dch<=2):.0f}%)")
    print(f"left vs right median |diff|: {np.median(d):.2f}   (chance {np.median(dch):.2f})")
    agree = d <= 2
    for ref in ("silver", "rifv"):
        v = [(r["fused"], r[ref]) for r, ag in zip(rows, agree) if ag and r[ref]]
        if len(v) > 10:
            x, y = np.array(v).T
            print(f"where L/R agree: shoulder-fused vs contact {ref:6s}: n={len(v)} MAE {np.mean(np.abs(x-y)):.2f} "
                  f"<=2 {100*np.mean(np.abs(x-y)<=2):.0f}% corr {np.corrcoef(x, y)[0,1]:+.2f}")
    fused_agree = np.array([r["fused"] for r, ag in zip(rows, agree) if ag])
    if len(fused_agree):
        print(f"shoulder-fused rate where L/R agree: percentiles 10/50/90 = {np.percentile(fused_agree, [10, 50, 90]).round(1)}")
    # camera-artifact control: does the WALL show the same rhythm the shoulders agree on?
    bgv = [(r["fused"], r[k]) for r, ag in zip(rows, agree) if ag for k in ("bgL", "bgR") if r.get(k)]
    if bgv:
        x, y = np.array(bgv).T
        print(f"wall control: background patch matches the shoulder rhythm (<=2) in {100*np.mean(np.abs(x-y)<=2):.0f}% "
              f"of shoulder-agreeing windows (n={len(bgv)}) - high = camera artifact, low = body motion")
    # harmonic check against the contact reference: is the shoulder rate ~2x or ~0.5x of it?
    v = [(r["fused"], r["silver"]) for r, ag in zip(rows, agree) if ag and r["silver"]]
    if v:
        x, y = np.array(v).T
        for lab, k in (("1x", 1.0), ("2x", 2.0), ("0.5x", 0.5)):
            print(f"  shoulder vs {lab} contact-silver within 2: {100*np.mean(np.abs(x - k*y) <= 2):.0f}%")
    import csv
    out = ROOT / "dataset" / "cache" / f"rr_lr_agreement_{'phys' if a.phys_people else 'd2'}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("written", out)


if __name__ == "__main__":
    main()
