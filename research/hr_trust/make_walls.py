"""No-pulse controls: the wall beside the head in the same 125 videos, stored like a face trace -> dataset/cache/roi_wall."""
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; O = R/"dataset/cache/roi_wall"; O.mkdir(exist_ok=True); n = 0
for p in sorted((R/"dataset/cache/grid").glob("*.npz")):
    z = np.load(R/f"dataset/cache/roi/{p.stem}.npz"); d = {k: z[k] for k in z.files}; bg = np.load(p)["bg"]; m = min(len(bg), len(d["valid"])); s = bg[:m, n % 2, ::-1]     # alternate left / right, BGR -> RGB
    d["rgb"] = np.full((len(d["valid"]), 3), np.nan, np.float32); d["rgb"][:m] = s; ok = np.isfinite(d["rgb"]).all(1) & (d["rgb"].min(1) > 5) & (d["rgb"].max(1) < 250); d["valid"] = ok
    if ok.sum() > 600: np.savez_compressed(O/p.name, **d); n += 1
print(n, "wall controls")
