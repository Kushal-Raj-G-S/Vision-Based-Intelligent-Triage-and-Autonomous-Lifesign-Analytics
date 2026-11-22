#!/usr/bin/env python3
"""
Download the open "Video Dataset for Respiratory Rate Counting in Children" (Mendeley Data, DOI 10.17632/72dd3rkttf.2,
CC BY-NC-ND; data note: BMC Res Notes 2026, PMC12918059) into dataset/rr_video/peds_bd/ (git-ignored).

332 x ~60 s videos of children under 5 (chest and abdomen exposed, Canon EOS M50), each with a respiratory rate set by
a two-reviewer video expert panel (re-reviewed when they differed by >2 br/min, dropped without consensus) — real,
per-video breathing truth, which no video dataset in this repo had before (Era 29).

    ./venv/Scripts/python.exe scripts/fetch_peds_rr_videos.py --listing <file list JSON from the public API>

Resumable: files already present with the right SHA-256 are skipped. Every file is checked against the SHA-256 the
repository publishes; a mismatch is deleted and reported, never kept.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dataset" / "rr_video" / "peds_bd"
API = "https://data.mendeley.com/public-api/datasets/72dd3rkttf"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listing", help="saved JSON from the public API (fetched fresh if omitted)")
    a = ap.parse_args()
    if a.listing:
        meta = json.loads(Path(a.listing).read_text(encoding="utf-8"))
    else:
        req = urllib.request.Request(API, headers={"Accept": "application/json", "User-Agent": "research-download"})
        meta = json.loads(urllib.request.urlopen(req, timeout=120).read())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "listing.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    files = meta["files"]
    names = [f["filename"] for f in files]
    assert len(set(names)) == len(names), "duplicate filenames - would overwrite"
    done = bad = 0
    t0 = time.time()
    for i, f in enumerate(files, 1):
        name = f["filename"]
        if "/" in name or "\\" in name or name.startswith("."):
            print("skipping unsafe name", name); continue
        dst = OUT / name
        want = f["content_details"]["sha256_hash"]
        if dst.exists() and sha256(dst) == want:
            done += 1; continue
        url = f"https://data.mendeley.com/public-files/datasets/72dd3rkttf/files/{f['id']}/file_downloaded"
        tmp = dst.with_suffix(dst.suffix + ".part")
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "research-download"})
                with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as fh:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        fh.write(b)
                break
            except Exception as exc:
                print(f"  retry {attempt + 1} {name}: {type(exc).__name__}", flush=True)
                time.sleep(5)
        if tmp.exists() and sha256(tmp) == want:
            tmp.replace(dst); done += 1
        else:
            bad += 1
            if tmp.exists():
                tmp.unlink()
            print(f"  CHECKSUM/DOWNLOAD FAILED {name}", flush=True)
        if i % 10 == 0:
            print(f"[{i}/{len(files)}] ok={done} failed={bad} ({time.time() - t0:.0f}s)", flush=True)
    print(f"finished: {done} ok, {bad} failed, folder {OUT}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
