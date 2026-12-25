"""scripts/hr_lab_build.py with every worker at full speed.  venv/Scripts/python.exe research/hr_trust/build_feat.py <arm> [workers]"""
import os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from multiprocessing import Pool
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R/"scripts"), str(R/"research")]
import fullspeed; fullspeed.on()
import logging; logging.disable(logging.INFO)
import hr_lab_build as B
from core.rppg import AdvancedRPPG
# HRV and the old breathing estimate are not used here; skipping them leaves every heart-rate feature bit-identical (checked) and saves ~15%
AdvancedRPPG._compute_hrv_stress = lambda self, *k, **w: (0.0, 0.0); AdvancedRPPG._estimate_rr = lambda self, *k, **w: (0.0, 0.0)
if __name__ == "__main__":
    a = sys.argv[1]; src, out = R/f"dataset/cache/roi_{a}", R/f"dataset/cache/feat_{a}"; out.mkdir(exist_ok=True); t0 = time.time()
    J = sorted(((p, out/p.name, "prod") for p in src.glob("*.npz") if ".tmp" not in p.name and not (out/p.name).exists()), key=lambda j: -j[0].stat().st_size)
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 12) as p: r = list(p.imap_unordered(B.build_one, J))
    bad = [x for x in r if not x[1]]; print(a, len(r)-len(bad), "built", len(bad), "failed", f"{time.time()-t0:.0f}s", [(x[0], x[2]) for x in bad][:5], flush=True)
