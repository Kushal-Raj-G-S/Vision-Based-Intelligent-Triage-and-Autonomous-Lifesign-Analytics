"""Final heart-rate models for one colour version (paint / clean / steady), trained on ALL 125 sessions with the shipped recipes.
  venv/Scripts/python.exe research/hr_trust/export_models.py selector <arm> <outdir>                 -> hr_selector.npz
  tools/gpu_lab/venv/Scripts/python.exe research/hr_trust/export_models.py tracker <arm> <outdir>    -> hr_tracker.npz, tracker_parity.npz
Both read dataset/cache/feat_<arm> and write hr_skin.txt, the colour core/camera.py must use with these models. To ship, copy the
three model files into models/ together, tracker_parity.npz into dataset/cache/ (scripts/test_hr_ensemble.py), and restart the app."""
import argparse, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R/"scripts"), str(R/"research")]
import fullspeed
C = R/"dataset/cache"; ARMS = ("paint", "clean", "steady"); SESSIONS = 125; SEEDS, EPOCHS = 3, 8
def selector(feat, out):
    import export_hr_selector as X
    load = X.hr_lab.load_all; X.hr_lab.load_all = lambda: load(feat); X.OUT = out/"hr_selector.npz"; X.main()
def tracker(feat, out):
    import numpy as np, export_hr_tracker as X
    from core.hr_ensemble import TrackerNet, _softmax
    load, cache = X.H4.load_real, X.CACHE
    def real(_, truth):                                                       # load_real skips a session it cannot read; never train on fewer without noticing
        S = load(argparse.Namespace(feat=str(feat), roi=str(cache/"roi")), truth); assert len(S) == SESSIONS, f"only {len(S)} of {SESSIONS} sessions loaded"; return S
    X.H4.load_real = real; X.CACHE = out                                      # X.CACHE: where the parity file goes
    sys.argv = ["export_hr_tracker", "--seeds", str(SEEDS), "--ft-epochs", str(EPOCHS), "--out", str(out/"hr_tracker.npz")]; X.main()
    w, z = np.load(out/"hr_tracker.npz"), np.load(out/"tracker_parity.npz"); d = max(float(np.abs(_softmax(TrackerNet(w, f"net{j}").logits(z["x"]))-_softmax(l)).max()) for j, l in enumerate(z["logits"]))
    print(f"numpy tracker vs torch: max |softmax diff| = {d:.2e}", flush=True)
    if not d < 2e-3: (out/"hr_tracker.npz").unlink(); raise SystemExit("MISMATCH - tracker file removed")
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("model", choices=("selector", "tracker")); ap.add_argument("arm", choices=ARMS); ap.add_argument("outdir", type=Path); a = ap.parse_args()
    feat, out, skin = C/f"feat_{a.arm}", a.outdir.resolve(), a.outdir.resolve()/"hr_skin.txt"; n = sum(".tmp" not in p.name for p in feat.glob("*.npz"))
    if out.is_relative_to(R/"models"): ap.error("write to a separate folder, not into models/")
    if n != SESSIONS: ap.error(f"{feat} holds {n} of {SESSIONS} sessions")
    if skin.exists() and skin.read_text().strip() != a.arm: ap.error(f"{out} already holds models for '{skin.read_text().strip()}'")
    fullspeed.on(); out.mkdir(parents=True, exist_ok=True); {"selector": selector, "tracker": tracker}[a.model](feat, out); skin.write_text(a.arm+"\n"); print("written", skin, a.arm, flush=True)
