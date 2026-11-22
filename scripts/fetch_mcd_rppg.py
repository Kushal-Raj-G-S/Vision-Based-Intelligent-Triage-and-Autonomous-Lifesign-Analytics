#!/usr/bin/env python3
"""
Download a random subset of the MCD-rPPG FRONT-WEBCAM videos (adults, head-and-shoulders, plain wall, 640x480,
~3 min each, before and after exercise) with physician-counted respiratory rate per recording.
Source: Egorov et al., "Gaze into the Heart", ACM MM 2025 / arXiv 2508.17924; CC BY 4.0; ungated HF mirror
nayana1r/mcd_rppg (same 13,204 files as the official kyegorov/mcd_rppg). Into dataset/rr_video/mcd/ (git-ignored).

    ./venv/Scripts/python.exe scripts/fetch_mcd_rppg.py [--subjects 100] [--seed 0]

Subjects are drawn with a fixed seed (nobody hand-picked). Every file is checked against the SHA-256 Hugging Face
stores for it (LFS oid); a mismatch is deleted, never kept. Resumable.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dataset" / "rr_video" / "mcd"
REPO = "nayana1r/mcd_rppg"
UA = {"User-Agent": "research-download"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paths_info(paths):
    body = json.dumps({"paths": paths, "expand": True}).encode()
    req = urllib.request.Request(f"https://huggingface.co/api/datasets/{REPO}/paths-info/main", data=body,
                                 headers={**UA, "Content-Type": "application/json"})
    return {x["path"]: x for x in json.loads(urllib.request.urlopen(req, timeout=120).read())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    db = pd.read_csv(OUT / "db.csv")
    front = db[db.camera == "FullHDwebcam"]
    ids = np.random.default_rng(a.seed).permutation(sorted(front.patient_id.unique()))[:a.subjects]
    sel = front[front.patient_id.isin(ids)]
    want = sorted(set(sel.video) | set(sel.meta))
    (OUT / "subset.json").write_text(json.dumps({"seed": a.seed, "subjects": [int(i) for i in ids]}), encoding="utf-8")
    info = {}
    for i in range(0, len(want), 50):
        info.update(paths_info(want[i:i + 50]))
    ok = bad = 0
    t0 = time.time()
    for n, p in enumerate(want, 1):
        meta = info.get(p, {})
        oid = (meta.get("lfs") or {}).get("oid")
        dst = OUT / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and (oid is None or sha256(dst) == oid):
            ok += 1; continue
        tmp = dst.with_suffix(dst.suffix + ".part")
        for attempt in range(3):
            try:
                req = urllib.request.Request(f"https://huggingface.co/datasets/{REPO}/resolve/main/{p}", headers=UA)
                with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as fh:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        fh.write(b)
                break
            except Exception as exc:
                print(f"  retry {attempt + 1} {p}: {type(exc).__name__}", flush=True); time.sleep(5)
        if tmp.exists() and (oid is None or sha256(tmp) == oid):
            tmp.replace(dst); ok += 1
        else:
            bad += 1
            if tmp.exists():
                tmp.unlink()
            print("  FAILED", p, flush=True)
        if n % 20 == 0:
            print(f"[{n}/{len(want)}] ok={ok} failed={bad} ({time.time() - t0:.0f}s)", flush=True)
    print(f"finished: {ok} ok, {bad} failed")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
