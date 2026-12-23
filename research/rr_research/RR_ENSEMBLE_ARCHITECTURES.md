# Breathing-rate ensemble: 5 proposed architectures

Status: **proposal only.** Nothing here is implemented or tested yet. No accuracy is claimed for any of them.

## What all five start from

The app already measures, every second, over a 20-30 s window:

- vertical movement of 4 body regions: left shoulder, right shoulder, chest, head
- movement of 2 wall patches (a negative control: breathing cannot move a wall)
- the pulse-based breathing signals (amplitude and baseline of the pulse)

Today these are combined with one fixed rule (`core/rr_motion.py`: fuse the body spectra, take the peak). The five
designs below differ only in **how they combine them**, so they can be compared fairly on the same recordings.

---

## A1. Agreement Vote — "let them vote"

```
L shoulder  -> 11.2 --+
R shoulder  -> 10.8   |
Chest       -> 11.0   +--> find the largest group within 2/min --> median of that group
Head        -> 21.9   |         (21.9 is outvoted)                        |
Pulse       ->  6.4 --+                                    fewer than 3 agree? -> "uncertain"
```

- **How:** every source gives its own rate. Keep the biggest cluster that agrees, take its median.
- **Based on:** Smart Fusion (Karlen 2013).
- **Training:** none. **Effort:** low (about 80 lines).
- **Strong at:** one region going wrong (head turn, arm movement).
- **Fails when:** most regions are wrong together, e.g. all lock on half the true rate.

## A2. Quality Judge — "trust the cleanest breather"

```
each source -> rate + breathing wave --> JUDGE scores the wave:
                                           1. do the breaths look alike? (template match)
                                           2. are the gaps between breaths regular?
                                           3. do left and right shoulder agree?
                                           4. does breath count match the frequency peak?
                                           5. does the wall show the same rhythm? (veto)
                                                   |
                                        score-weighted pick; all scores low -> "uncertain"
```

- **How:** scores how much each signal looks like real breathing, then trusts the best ones.
- **Based on:** Birrenkott 2018 (IEEE TBME), [quality-guided selection for video RR](https://ieeexplore.ieee.org/document/10555429/) (IEEE).
- **Training:** none. **Effort:** medium.
- **Strong at:** refusing to answer on garbage.
- **Fails when:** an artifact is itself smooth and regular (rocking in a chair). Quality scores
  computed from the spectrum may not help, which is why these scores are computed on individual breaths.

## A3. Signal Merge — "combine first, measure once"

```
L shoulder wave --+
R shoulder wave   |    align direction      one clean            one rate
Chest wave        +--> drop bad waves  -->  breathing wave  -->  estimate
Head wave         |    weighted sum / PCA
12-20 mini patches+
```

- **How:** unlike A1 and A2, no rates are fused. The raw movements are merged into one stronger wave first, and the rate is
  measured once from that. Adds small patches along the shoulder line for more detail.
- **Based on:** [motion + intensity fusion for camera RR](https://ieeexplore.ieee.org/document/10172087/) (IEEE), [patch-based video RR](https://ieeexplore.ieee.org/document/10555429/) (IEEE).
- **Training:** none. **Effort:** medium-high (needs new patch tracking).
- **Strong at:** very small movement. Noise in different patches cancels, the shared breathing adds up.
- **Fails when:** a large shared artifact (body sway) is in every patch, because it adds up too.

## A4. Time Tracker — "remember what it was a second ago"

```
time   t1      t2      t3      t4      t5
       11.0    11.3    22.4    11.1    10.9    <- candidate A
       22.1    22.5    11.2    22.0    21.8    <- candidate B (double)
        6.3     6.1     6.4     6.2     6.0    <- candidate C (drift)

Viterbi: pick ONE path through time that is both high quality and smooth
       11.0 -> 11.3 -> 11.2 -> 11.1 -> 10.9
```

- **How:** keep the top 3 candidate rates from every window, then choose the best *sequence*. Jumping costs points.
- **Based on:** [Kalman smoother for breathing rate](https://ieeexplore.ieee.org/document/8737945/) (IEEE). Same role as the tracker in our heart-rate ensemble.
- **Training:** none. **Effort:** medium.
- **Strong at:** half-rate and double-rate errors, jumpy readings.
- **Fails when:** it locks onto a wrong path early, or it is slow to follow a real sudden change. Must be tested on the
  10 -> 20 recording specifically.

## A5. Learned Judge — "the heart-rate ensemble, for breathing"

```
all candidates from all sources
        |
features per candidate: peak sharpness, breath shape score, L/R agreement,
                        wall power, region, how many others agree, movement size
        |
gradient-boosted trees: "probability that THIS candidate is the true rate"
        |
best candidate  -->  (+ A4 tracker on top)  -->  final rate
```

- **How:** a small model learns which candidate to believe. It picks among measured peaks and never invents a number.
- **Based on:** our own HR peak selector (11.35 -> 4.24 BPM), [motion + rPPG breathing rate with a learned selector](https://ieeexplore.ieee.org/document/10446086/) (IEEE).
- **Training:** **yes, needs breathing ground truth**, tested leave-one-person-out. **Effort:** high.
- **Strong at:** combining weak clues no hand-written rule would combine.
- **Fails when:** there is too little data. We have 1 paced adult recording today, which is not enough. A learned breathing
  re-ranker already failed across datasets once in this project (Era 19).

---

## Side by side

| | A1 Vote | A2 Judge | A3 Merge | A4 Tracker | A5 Learned |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Combines | rates | rates, by quality | raw signals | rates, over time | rates, learned |
| Needs training data | no | no | no | no | **yes** |
| Effort | low | medium | medium-high | medium | high |
| Runs live | yes, very cheap | yes | yes, costs more per frame | yes, cheap | yes, cheap |
| Tiny movement | weak | weak | **strong** | medium | medium |
| Half/double-rate errors | weak | medium | weak | **strong** | strong |
| Says "uncertain" | yes | **yes, best** | no, on its own | partly | yes |
| Overfitting risk | none | low | low | low | **high** |

## How we would pick the best (next phase)

1. Run all five on the same recordings, with settings fixed **before** looking at the scores.
2. Report for each: MAE, % of readings within 2/min, % of time it gives an answer, and the slope of estimate vs truth
   (1.0 = follows real changes; near 0 = just drifting to an average).
3. Every table also carries four baselines: **current engine**, best single region, plain average, and **"always say 12"**.
   An architecture that does not beat "always say 12" is rejected.
4. Keep the winner only if it beats the current engine. Likely final form is a combination, e.g. A3 signal + A2 scores + A4 tracker.

Ground truth available for this today: the paced adult webcam recording (10 and 20/min, 1 person) and the expert-counted
children's videos in `dataset/rr_video/`. More paced adult recordings would make the comparison much more trustworthy.
