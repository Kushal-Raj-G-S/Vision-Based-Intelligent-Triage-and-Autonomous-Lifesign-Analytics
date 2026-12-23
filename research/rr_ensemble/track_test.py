"""Tile motion for the 77 never-processed videos, with the shipped tracker. Reads no labels. -> dataset/cache/peds_motion_test"""
import sys, json, os
from multiprocessing import Pool
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R/"scripts"), str(R), str(R/"research")]
import fullspeed; fullspeed.on()
import rr_peds_eval as E; E.CACHE = R/"dataset/cache/peds_motion_test"
def one(n):
    import cv2; cv2.setNumThreads(1); E.cached_motion(R/f"dataset/rr_video/peds_bd/{n}.mp4", 4); return n
if __name__ == "__main__":
    E.CACHE.mkdir(exist_ok=True)
    with Pool(int(sys.argv[1])) as p:
        for i, n in enumerate(p.imap_unordered(one, json.load(open(R/"research/campaign/splits.json"))["peds_test"]), 1): print(i, n, flush=True)
