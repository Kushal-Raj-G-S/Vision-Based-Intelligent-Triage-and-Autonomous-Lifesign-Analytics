"""How often does the kiosk understand an answer? Computer voices with an Indian accent (man, woman), clean and with room noise.
  tools/tts_lab/venv/Scripts/python.exe tools/gpu_lab/stt_field_test.py <work folder>        (the speech server must be running)
Computer voices are clearer than people: this finds systematic mistakes, it is not an accuracy figure for real patients."""
import asyncio, io, json, sys, urllib.request
from pathlib import Path
import edge_tts, numpy as np, soundfile as sf
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None        # e.g. name,confirm
W = Path(sys.argv[1]); W.mkdir(parents=True, exist_ok=True); V = {"man": "en-IN-PrabhatNeural", "woman": "en-IN-NeerjaNeural"}
Y, N = {"answer": "yes", "name": None}, {"answer": "no", "name": None}; age = lambda y, m=None: {"age": y, "age_months": m}
T = [("name", "My name is Kushal Raj G S.", "Kushal Raj G S"), ("name", "Manoj Kumar.", "Manoj Kumar"), ("name", "I am Lakshmi Narayanan.", "Lakshmi Narayanan"), ("name", "This is Priya Sharma.", "Priya Sharma"), ("name", "Mohammed Irfan.", "Mohammed Irfan"),
     ("name", "Ramesh K V.", "Ramesh K V"), ("name", "My name is Ananya.", "Ananya"), ("name", "Deepika Shetty.", "Deepika Shetty"), ("name", "Suresh Gowda.", "Suresh Gowda"), ("name", "Fatima Begum.", "Fatima Begum"), ("name", "M Manoj.", "M Manoj"), ("name", "Vishwanath Hegde.", "Vishwanath Hegde"),
     ("age", "I am twenty one.", age(21)), ("age", "Sixty five.", age(65)), ("age", "Thirteen.", age(13)), ("age", "Thirty.", age(30)), ("age", "I'm eight years old.", age(8)), ("age", "Six months old.", age(0, 6)), ("age", "Forty two years.", age(42)), ("age", "Seventeen.", age(17)), ("age", "Seventy.", age(70)),
     ("sex", "Male.", "male"), ("sex", "Female.", "female"), ("sex", "I'm a woman.", "female"), ("sex", "I would rather not say.", "unspecified"), ("sex", "I am a man.", "male"),
     ("confirm", "Yes.", Y), ("confirm", "Yes, that's right.", Y), ("confirm", "Yeah, correct.", Y), ("confirm", "No.", N), ("confirm", "No, that's wrong.", N), ("confirm", "It is not correct.", N), ("confirm", "No, it's Kushal.", {"answer": "no", "name": "Kushal"}),
     ("confirm", "Kushal. K, U, S, H, A, L.", {"answer": None, "name": "Kushal"}), ("confirm", "My name is Manoj.", {"answer": None, "name": "Manoj"}),
     ("complaint", "I have chest pain since this morning.", "chest pain"), ("complaint", "Fever and cold for three days.", "fever"), ("complaint", "My stomach is paining.", "stomach"), ("complaint", "I fell down and hurt my knee.", "knee"), ("complaint", "Difficulty in breathing.", "breathing")]
# Names that are NOT in the hints the server gives the model: the honest number for a stranger's name.
OLD = len(T)
T += [("name", t, w) for t, w in (("Naveen Reddy.", "Naveen Reddy"), ("My name is Kavya Rao.", "Kavya Rao"), ("Sanjay Patil.", "Sanjay Patil"), ("Harish Bhat.", "Harish Bhat"), ("I am Divya Nayak.", "Divya Nayak"),
      ("Rohit Kulkarni.", "Rohit Kulkarni"), ("Shreya Iyer.", "Shreya Iyer"), ("Abdul Rahman.", "Abdul Rahman"), ("Joseph Thomas.", "Joseph Thomas"), ("Chaitra Murthy.", "Chaitra Murthy"))]
T += [("confirm", "No, it's Naveen.", {"answer": "no", "name": "Naveen"}), ("confirm", "Kavya. K, A, V, Y, A.", {"answer": None, "name": "Kavya"})]
NEW = len(T)
# Third set, written after the second one had been looked at.
T += [("name", t + ".", t) for t in ("Arjun Reddy", "Meghana Rao", "Pooja Kulkarni", "Rakshith Shetty", "Sneha Iyer", "Imran Khan", "Bhavana Murthy", "Girish Bhat")]
T += [("name", t + ".", t) for t in ("Tejas Chavan", "Nandini Angadi", "Yusuf Ansari", "Roopa Biradar", "Vikram Malhotra", "Shilpa Hiremath")]
SPELL = len(T)
T += [("confirm", ", ".join(w.upper()) + ".", {"answer": None, "name": w}) for w in ("Kavya", "Rao", "Chaitra", "Iyer", "Bhat", "Rakshith", "Naveen", "Gowda")]
T += [("confirm", f"No, it's {w}. " + ", ".join(w.upper()) + ".", {"answer": "no", "name": w}) for w in ("Kushal", "Karan", "Kavitha", "Kartik", "Manoj", "Priyanka")]
async def make():
    lane = asyncio.Semaphore(4)
    async def one(i, t, v, n):
        async with lane:
            f = W/f"{i:02d}_{v}.mp3"
            for k in range(0 if f.exists() else 2):        # an empty file = the voice service refused this line before
                if f.exists() and f.stat().st_size > 1000: break
                try: await edge_tts.Communicate(t, n).save(str(f))
                except Exception: await asyncio.sleep(1 + k)
    await asyncio.gather(*(one(i, t, v, n) for i, (hint, t, _) in enumerate(T) if not ONLY or hint in ONLY for v, n in V.items()))
def ask(x, fs, hint):
    b = io.BytesIO(); sf.write(b, x, fs, format="WAV", subtype="PCM_16"); q = "X1X"; body = (f'--{q}\r\nContent-Disposition: form-data; name="hint"\r\n\r\n{hint}\r\n--{q}\r\nContent-Disposition: form-data; name="audio"; filename="a.wav"\r\n\r\n').encode() + b.getvalue() + f"\r\n--{q}--\r\n".encode()
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:5003/transcribe", body, {"Content-Type": f"multipart/form-data; boundary={q}"}), timeout=40))
asyncio.run(make())
if "--make" in sys.argv: sys.exit(print("recordings ready"))
g = np.random.default_rng(1); score = {}
for i, (hint, t, want) in enumerate(T):
    if ONLY and hint not in ONLY: continue
    label = hint + ("" if i < OLD else " (second set)" if i < NEW else " (third set)" if i < SPELL else " (spelled only)")
    for v in V:
        f = W/f"{i:02d}_{v}.mp3"
        if not f.exists() or f.stat().st_size < 1000: print("no recording:", t, v); continue
        x, fs = sf.read(f); x = x if x.ndim == 1 else x.mean(1)
        for cond in ("clean", "noisy"):
            y = x if cond == "clean" else x + np.convolve(g.normal(size=len(x)), np.ones(20)/20, "same")*4.5*np.sqrt(np.mean(x**2))/10**(8/20)      # fan-like noise, 8 dB below the voice
            r = ask(np.clip(y*.8, -1, 1), fs, hint); got = r["field"]; ok = want in r["text"].lower() if hint == "complaint" else (got == want if hint != "name" else (got or "").lower() == want.lower())
            s = score.setdefault((label, cond), [0, 0]); s[0] += ok; s[1] += 1
            if not ok: print(f"  {hint:9s} {v:5s} {cond}: said {t!r} -> heard {r['text']!r} -> {got!r}", flush=True)
for (h, c), (a, b) in sorted(score.items()): print(f"{h:24s} {c}: {a} of {b}")
if not ONLY or "noise" in ONLY:                     # nobody speaks: anything other than an empty answer is an invention
    made = total = 0
    for h, times in (("name", 12), ("confirm", 12), ("age", 4), ("sex", 4), ("complaint", 4)):
        for k in range(times):                      # from hiss to a low rumble, short bursts and steady, quiet and loud
            w = 4 * (k + 1); n = np.convolve(g.normal(size=32000), np.ones(w)/w, "same"); n *= (np.arange(32000) % 16000 < 5000) if k % 2 else 1
            r = ask(n/np.abs(n).max()*(.08 if k % 3 == 0 else .3), 16000, h); total += 1
            if r["text"]: made += 1; print(f"  noise as {h}: {r['text'][:80]!r} conf {r['confidence']} -> {r['field']!r}", flush=True)
    print(f"noise: {total - made} of {total} ignored")
