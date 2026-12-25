"""What each picture in the proof report means, in four fixed lines so it can be presented aloud:
   This graph is -> Made from -> It gave us -> Used next for.
Text is fixed; every number comes from this run's result.json, never from a language model. A missing number drops its
sentence. `path` says whether the picture is a step on the way to the final number, or only a check / something to show."""
from __future__ import annotations

STEP, CHECK, SHOW = "Step to the result", "Cross-check only", "For showing only"


def _j(*parts) -> str:
    return " ".join(p for p in parts if p)


def _n(v, d=1):
    return f"{v:.{d}f}"


def explain(r: dict) -> dict:
    """{picture path: (title, path, what, made, gave, used)} for one run's result.json."""
    g = r.get
    out = {}

    def add(rel, title, path, what, made, gave, used):
        out[rel] = (title, path, what, made, gave, used)

    media = "camera recording" if g("source") == "live" else "uploaded video"
    ens, sel, trk, chrom, pos = g("ensemble"), g("selector"), g("tracker"), g("classical_chrom"), g("classical_pos")
    nf, ff, fps, dur = g("frames_total"), g("frames_with_face"), g("fps_measured"), g("duration_s")
    stats = g("stats") or {}
    # ------------------------------------------------------------------ 1 frames and colours
    a = "01_frames_and_rgb/"
    add(a + "contact_sheet_with_patches.png", "Video split into frames", STEP,
        "Sample frames from the recording. The green box is the detected face. The three small boxes are the skin areas we measure: forehead, left cheek and right cheek.",
        f"The {media}, split into single frames. A face detector finds the face in each one, and the three boxes are placed from the face position.",
        _j(f"{nf} frames in {_n(dur, 0)} seconds ({_n(fps, 0)} per second)." if nf and dur and fps else "",
           f"A face was found in {ff} of them." if ff is not None else "", "So we know where to read the skin colour."),
        "The colour inside the three boxes is averaged in every frame. That gives the red, green and blue values below.")
    add(a + "channel_frames_sheet.png", "The same frames in red, green and blue", SHOW,
        "The same frames shown in only their red, only their green and only their blue light.",
        "Each frame is already stored as three layers (red, green, blue). Here the layers are shown one at a time.",
        "It shows that the pulse cannot be seen by eye. The colour change from a heartbeat is far too small, so it has to be calculated.",
        "Nothing is calculated from this picture. The app reads the same three colours as numbers, which is the next graph.")
    ac = [stats[c]["acdc"] for c in "RGB" if c in stats]
    add(a + "rgb_trace.png", "Average red, green and blue over time", STEP,
        "Top: the average skin colour in every frame. Bottom: the same three lines with the slow changes removed and enlarged, so the small regular wobble is visible.",
        "The average colour of the forehead (counts half) and the two cheeks (a quarter each). The bottom part keeps only changes at heartbeat speed, 42 to 180 per minute (a band-pass filter).",
        _j("Three colour signals.", f"The wobble is only about {_n(min(ac), 2)} to {_n(max(ac), 2)}% of the colour level, and it contains the pulse plus some noise." if ac else ""),
        "The three colour signals go into the CHROM and POS formulas in stage 2.")
    best = max(stats, key=lambda c: stats[c]["snr"]) if stats else None
    cn = {"R": "Red", "G": "Green", "B": "Blue"}
    cw = g("chrom_weights")
    add(a + "channel_contribution.png", "Which colour carries the pulse best", CHECK,
        "Four bar charts comparing the colours: (a) size of the wobble, (b) how clearly it stands out from noise, (c) the same for each skin area, (d) how much CHROM and POS use each colour.",
        "The red, green and blue signals from the graph above.",
        _j(f"{cn[best]} was clearest in this run ({_n(stats[best]['snr'])} dB)." if best else "",
           "Green is normally expected to be clearest, because blood absorbs green light strongly." if best and best != "G" else
           "That is the expected result, because blood absorbs green light strongly." if best else "",
           f"In CHROM the weights were red {cw[0]:+.1f}, green {cw[1]:+.1f}, blue {cw[2]:+.1f}: colours are subtracted from each other to cancel lighting changes." if cw else ""),
        "It explains why we combine all three colours instead of using one. CHROM and POS work out their own weights, so the bars themselves are not passed on.")
    # ------------------------------------------------------------------ 2 pulse
    a = "02_pulse_signals_chrom_pos/"
    pw = g("pulse_windows") or []

    def beats(c):
        v = [f"{_n(w[c]['beats_bpm'], 0)}" for w in pw if (w.get(c) or {}).get("beats_bpm")]
        return f"Counting the red triangles gave {', '.join(v)} beats per minute in the {len(v)} windows shown." if v else ""
    for c, f, how in (("CHROM", "pulse_chrom.png", "The three colour signals from stage 1, combined by the CHROM formula. It subtracts the colours so that lighting changes, which affect all of them, cancel out."),
                      ("POS", "pulse_pos.png", "The same three colour signals, combined by a different formula called POS. It is a second opinion on the same pulse.")):
        add(a + f, f"The pulse wave from {c}", STEP,
            "The pulse as a wave, in 10-second pieces. Grey is the direct output of the formula, green is after filtering, and each red triangle is one detected heartbeat.",
            how, _j("One pulse wave instead of three colours.", beats(c)),
            "The green wave goes to stage 3, which finds how often it repeats. The triangle count is only a check.")
    lw = pw[-1] if pw else {}
    cb, pb = (lw.get("CHROM") or {}).get("beats_bpm"), (lw.get("POS") or {}).get("beats_bpm")
    add(a + "chrom_vs_pos.png", "CHROM and POS compared", CHECK,
        "Both pulse waves drawn on top of each other for the last 10 seconds.",
        "The two green waves from the graphs above.",
        _j(f"CHROM counted {_n(cb, 0)} and POS counted {_n(pb, 0)} beats per minute here, so they {'agree' if abs(cb - pb) <= 10 else 'do not agree'} (within 10)." if cb and pb else "",
           "Peaks lining up means both formulas see the same rhythm."),
        "It is a trust check. Both waves still go to stage 3 separately.")
    # ------------------------------------------------------------------ 3 spectrum
    sw = g("spectrum_windows") or []
    ls = sw[-1] if sw else {}
    tc, tp = (ls.get("CHROM") or [[None]])[0][0], (ls.get("POS") or [[None]])[0][0]
    off = [x for x in (tc, tp) if x and ens and abs(x - ens) > 10]
    add("03_welch_spectrum/welch_spectrum.png", "Which heart rates are present in the wave", STEP,
        "A frequency spectrum. The bottom axis is beats per minute, and a taller peak means that rhythm is stronger in the pulse wave.",
        "The CHROM and POS waves from stage 2, converted from time to frequency with Welch's method.",
        _j("A short list of possible heart rates (the peaks).",
           f"In the last window the tallest peak was {_n(tc, 0)} for CHROM and {_n(tp, 0)} for POS." if tc and tp else "",
           f"The final answer was {_n(ens, 0)}, so the tallest peak alone would have been misleading here." if off else ""),
        "The peaks and the full curves go to the two AI models in stage 4, which decide which peak is the real heart rate.")
    # ------------------------------------------------------------------ 4 ensemble
    a = "04_ensemble/"
    ns, nt = g("n_selector_decisions"), g("n_tracker_decisions")
    agr = g("hr_agreement")
    add(a + "selector_candidates.png", "AI model 1: the peak selector", STEP,
        "Three example decisions. Each bar is one possible heart rate, its height is the score the model gave it, and green is the one it chose.",
        "The peaks from stage 3. A model of 200 small decision trees scores each peak on 29 features.",
        _j(f"It made {ns} choices in this run." if ns else "", f"Their middle value (median) is {_n(sel)} BPM." if sel else ""),
        "This median is the first half of the final heart rate.")
    add(a + "tracker_posterior.png", "AI model 2: the tracker", STEP,
        "A map of heart rate over time. Brighter means the model is more confident the heart rate is there, and the blue-green dots are its picks.",
        "The stage 3 curves over about 10 seconds (11 of them, one second apart), read together by a small neural network. It looks for a rate that continues over time.",
        _j(f"It made {nt} picks in this run." if nt else "", f"Their median is {_n(trk)} BPM." if trk else ""),
        "This median is the second half of the final heart rate.")
    add(a + "decisions_timeline.png", "The final heart rate", STEP,
        "Every pick from both models over the whole run. Blue is the selector, orange is the tracker, and the green line is the final answer.",
        "All the picks from the two graphs above.",
        _j(f"Selector {_n(sel)} and tracker {_n(trk)} average to {_n(ens)} BPM." if sel and trk and ens else "",
           "Single dots can jump because each one sees only a few seconds. Using the median stops a few wrong jumps from deciding the answer.",
           f"On average {_n(agr, 0)}% of each model's picks lie within {_n(g('hr_agreement_tol') or 6, 0)} BPM of the answer." if agr is not None else "",
           "That is low, so repeat this scan sitting still, with light on the face." if agr is not None and g("hr_sure") is False else "",
           f"Without the AI models, CHROM alone said {_n(chrom, 0)} and POS alone said {_n(pos, 0)}." if chrom and pos else ""),
        "This is the heart-rate result. It goes to the fixed-rule triage step, which sets the priority.")
    # ------------------------------------------------------------------ 5 breathing: where
    a = "05_breathing_regions/"
    add(a + "regions_tracked.png", "Where breathing is measured", STEP,
        "One frame with the tracked areas: both shoulders, chest and head in colour, and two areas of wall in grey.",
        f"The same {media}. The boxes are placed from the face position. Breathing uses body movement, not skin colour.",
        "The areas to follow. The wall cannot breathe, so any wall movement must be camera shake or a lighting change.",
        "The up-and-down position of every box is measured in every frame and passed to stage 6.")
    add(a + "regions_over_time.png", "The boxes during the whole run", CHECK,
        "The same boxes at different moments of the recording.",
        "Frames taken from start to end.",
        "It lets you check that the boxes stayed on the same body parts. If the person moved away from them, breathing would be unreliable.",
        "Nothing is calculated from this picture.")
    ti, to = g("rr_inhale_frame_t"), g("rr_exhale_frame_t")
    add(a + "inhale_vs_exhale.png", "One breath, seen in the pictures", SHOW,
        "Left: breathed out. Middle: breathed in. Right: the difference between them, where bright means that part moved.",
        _j("Two frames from one breath", f"(at {_n(to, 0)} and {_n(ti, 0)} seconds)," if ti is not None and to is not None else "", "subtracted from each other after cancelling brightness changes."),
        "It shows which parts of the picture moved between the two moments. Small body movements show up here too, not only breathing.",
        "It is there to show the idea. The app measures the box positions, not this picture.")
    rt = g("rr_body_wall_ratio")
    add(a + "movement_per_region.png", "Body movement against wall movement", CHECK,
        "One bar per area, showing how much it moved at breathing speed.",
        "The box positions from the whole run, keeping only movement at breathing speed.",
        _j(f"The body moved {_n(rt, 0)} times more than the wall, so {'the movement came from the person, not the camera.' if rt >= 2 else 'it is not clear that the movement came from the person.'}" if rt else "",
           "This includes any shifting in the seat."),
        "It is a check that the signal comes from the person.")
    # ------------------------------------------------------------------ 6 breathing wave
    a = "06_breathing_waveform/"
    nm = {"l_shoulder": "left shoulder", "r_shoulder": "right shoulder"}.get(g("rr_best_region"), g("rr_best_region"))
    add(a + "raw_to_clean.png", "Cleaning the movement into a breathing wave", STEP,
        _j("The same movement in three steps, top to bottom: raw position, wall movement removed, and only breathing speeds kept.", f"The area shown is the {nm}, the clearest one in this run." if nm else ""),
        "The box positions from stage 5.",
        "A clean wave where up means breathing in and down means breathing out. A very tall wave is usually a body movement, not a breath.",
        "The app cleans every body area this way, then finds the breathing rate from the waves in stage 7.")
    add(a + "all_regions_same_scale.png", "All areas side by side", CHECK,
        "The clean wave of every area, drawn at the same scale.",
        "The same cleaning, applied to each body area and to the wall.",
        "Body areas should rise and fall together while the wall stays flat. That is what real breathing looks like.",
        "It is a check. The app also compares the left and right shoulder in stage 8.")
    nb, rc, rp = g("rr_breaths_counted"), g("rr_from_count"), g("rr_motion_peak")
    add(a + "breaths_counted.png", "Counting breaths one by one", CHECK,
        "Top: the combined breathing wave, with a green dot on each detected breath. Bottom: the rate worked out from the gap between one breath and the next.",
        "The waves of the shoulders and chest, combined into one.",
        _j(f"{nb} breaths were detected, with a middle rate of {_n(rc)} per minute." if nb is not None and rc else "",
           f"The frequency method in stage 7 gives {_n(rp)}, so the two {'agree' if abs(rc - rp) <= 3 else 'do not agree'}." if rc and rp else "",
           "One big body movement can make normal breaths look small, and then some are missed." if rc and rp and abs(rc - rp) > 3 else ""),
        "It is a second opinion only. This count is not used in the final breathing number.")
    # ------------------------------------------------------------------ 7 breathing spectrum
    a = "07_breathing_spectrum/"
    sh = g("rr_peak_sharpness")
    add(a + "breathing_spectrum.png", "Which breathing rates are present", CHECK,
        "A frequency spectrum of the movement. The bottom axis is breaths per minute, and a taller peak means a stronger rhythm.",
        "The clean waves from stage 6 for the whole run, converted from time to frequency. This is the same idea as stage 3 for the heart.",
        _j(f"The body areas together peak at {_n(rp)} breaths per minute." if rp else "",
           f"Sharpness is {_n(sh, 2)}, where 0.30 or more means one clear rhythm." if sh else ""),
        "It is the whole-run view. For the real reading the app does the same calculation every second on the last 20 seconds.")
    ntot, nsh = g("rr_readings_total"), g("rr_readings_shown")
    add(a + "rate_over_time.png", "Breathing rate during the run", STEP,
        "A map of breathing rate over time. Brighter means a stronger rhythm at that rate, and the green dots are readings the app accepted.",
        "The same calculation, repeated every second on the last 20 seconds of movement.",
        _j(f"{ntot} readings, about one per second." if ntot else "", "If the person breathes faster or slower, the bright band should follow after a delay."),
        "All the readings go to stage 8, which decides which ones can be trusted.")
    # ------------------------------------------------------------------ 8 breathing decision
    rr, wv = g("rr_motion"), g("rr_wall_vetoes")
    add("08_breathing_decision/decision_timeline.png", "The final breathing rate", STEP,
        "Top: confidence in each reading. Middle: how far the left and right shoulder differ. Bottom: every reading, where orange was accepted, grey was hidden and x was rejected by the wall check.",
        "The readings from stage 7. Confidence rises when the two shoulders agree, drops when they differ, and is cut when the wall shows the same rhythm.",
        _j(f"{nsh} of {ntot} readings were accepted." if ntot and nsh is not None else "",
           f"The wall check rejected {wv}." if wv else "",
           f"The median of the accepted ones is {_n(rr)} breaths per minute." if rr else "There were not enough accepted readings for a result."),
        "This is the breathing result. It goes to the triage step together with the heart rate." if rr else "Without a trusted breathing rate, triage uses the heart rate and marks breathing as missing.")
    return out


# One line per stage, shown above its pictures: takes in -> decides -> hands over.
def stage_lines(r: dict) -> list:
    g = r.get
    f = lambda k, u: f"{g(k):.1f} {u}" if g(k) is not None else None
    fin = f("ensemble", "BPM") or "no result"
    rr = f("rr_motion", "breaths per minute") or "no trusted result"
    return [("The video", "Which part of each frame is skin", "Red, green and blue values over time"),
            ("Red, green and blue values", "Which part of the colour change is pulse and which is lighting", "Two pulse waves (CHROM and POS)"),
            ("Two pulse waves", "Which heart rates are possible", "The peaks and curves of the spectrum"),
            ("The possible heart rates", "Which one is the real heart rate", f"Final heart rate: {fin}"),
            ("The same video", "Which body areas to follow for breathing", "The position of each area over time"),
            ("Positions of each area", "Which movement is breathing and which is camera shake", "Clean breathing waves"),
            ("Clean breathing waves", "Which breathing rate is strongest at each second", "About one reading per second"),
            ("One reading per second", "Which readings can be trusted", f"Final breathing rate: {rr}")]
