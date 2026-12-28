// When has the patient started and finished speaking? Pure logic, no browser, so it can be unit-tested (speech.test.ts).
// People answer the moment a question ends, so there is no "measure the room first" pause: the room's noise floor is the
// quietest level heard so far, which drops between two words even while someone is talking.

export interface GateOptions { startTimeoutMs?: number; silenceMs?: number; maxMs?: number }
export type GateState = "waiting" | "speaking" | "done" | "nothing";

export class SpeechGate {
  private t0: number; private smooth = -1; private floor = Infinity; private lastVoice = 0; private spoke = false;
  private o: Required<GateOptions>;
  constructor(now: number, o: GateOptions = {}) { this.t0 = now; this.o = { startTimeoutMs: 7000, silenceMs: 800, maxMs: 12000, ...o }; }

  update(level: number, now: number): GateState {
    const t = now - this.t0;
    if (t < 100) return "waiting";                                              // the tail of our own voice
    this.smooth = this.smooth < 0 ? level : 0.5 * this.smooth + 0.5 * level;
    this.floor = Math.min(this.floor, this.smooth);
    // Early on the "floor" may be the patient's own voice: cap it, or an instant answer would raise the bar above itself.
    const bar = Math.max(0.018, t < 1500 ? Math.min(0.06, this.floor * 3) : this.floor * 3);
    if (level > bar) { this.spoke = true; this.lastVoice = now; }
    if (!this.spoke) return t > this.o.startTimeoutMs ? "nothing" : "waiting";
    if (now - this.lastVoice > this.o.silenceMs || t > this.o.maxMs) return "done";
    return "speaking";
  }
}

/** How long a silence means "finished". Short answers come back quickly; a complaint has thinking pauses. */
export const SILENCE_MS: Record<string, number> = { yesno: 550, confirm: 1100, sex: 600, age: 700, name: 900, complaint: 1400 };
