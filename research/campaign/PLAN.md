# PLAN (written 2026-12-23, ~15 min in, before any experiment)

Budget 4 h from 16:51. Honest split:

| Block | Time | Depth |
|---|---|---|
| A. Heart rate | 100 min | DEEP. Outline contamination, dense face grid from raw video, multi-signal candidates, tracking |
| B. Breathing, camera (children's videos = only camera data with real truth) | 50 min | DEEP. A1-A5 style combinations |
| B2. Breathing, contact PPG fallback path | 15 min | SHALLOW: reproduce the current numbers, try only ideas that transfer |
| Integration behind OFF flags + validation | 30 min | must be done properly or not shipped |
| 3. Security | 20 min | medium: real PoCs + tests for top findings only |
| 5. Reliability | 10 min | SHALLOW: a few cases by script, rest by reading |
| 4. Product | 10 min | SHALLOW: likely fewer than five defects verified |
| Memo + ledger | 15 min | |

Deliberately skipped or shallow, and why
- Adult camera breathing cannot be improved with evidence: truth is ONE paced recording. It is a sanity check only.
- Deep nets are not retrained: main venv has no torch and earlier eras show architecture was not the bottleneck.
- No new data downloads.
- Full LOSO for every variant is too slow; grouped CV by subject is used.

Contamination I must disclose
- Every HR subject was used in earlier eras to design the shipped method, and I have read per-session results. The HR
  "final test" is untouched by THIS campaign's tuning, not virgin data.
- Earlier in this same session I scored the current engine on 60 of the 255 cached children (aggregate only).
- The camera-breathing final test (77 children never processed by any run) IS clean.
- This session wrote the briefing and knows which statements in it are false, so refuting them earns no credit.
