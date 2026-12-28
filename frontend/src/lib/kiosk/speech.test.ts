// node --test src/lib/kiosk/speech.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { SpeechGate } from "./speech.ts";

/** level(t) every 50 ms -> [state, time it ended] */
function run(level: (t: number) => number, o = {}): [string, number] {
  const g = new SpeechGate(0, o);
  for (let t = 0; t <= 15000; t += 50) { const s = g.update(level(t), t); if (s === "done" || s === "nothing") return [s, t]; }
  return ["never", 15000];
}
const talk = (from: number, to: number, room = 0.004, voice = 0.12) => (t: number) => (t >= from && t < to ? (Math.floor(t / 50) % 7 === 0 ? voice / 5 : voice) : room);

test("an answer that starts at once is heard, and ends soon after the person stops", () => {
  const [s, at] = run(talk(0, 1200)); assert.equal(s, "done"); assert.ok(at > 1200 && at < 2300, String(at));
});
test("a late answer", () => { const [s, at] = run(talk(4000, 5000)); assert.equal(s, "done"); assert.ok(at > 5000 && at < 6000, String(at)); });
test("a short 'no'", () => { const [s, at] = run(talk(600, 850), { silenceMs: 550 }); assert.equal(s, "done"); assert.ok(at < 1600, String(at)); });
test("a pause between first and last name does not cut the answer", () => {
  const [, at] = run((t) => Math.max(talk(300, 800)(t), talk(1500, 2100)(t)), { silenceMs: 900 }); assert.ok(at > 2100, String(at));
});
test("silence", () => assert.deepEqual(run(() => 0.004), ["nothing", 7050]));
test("steady fan noise is not an answer", () => assert.equal(run(() => 0.017)[0], "nothing"));
test("speech over a fan is heard and ends", () => { const [s, at] = run(talk(2000, 3500, 0.02, 0.2)); assert.equal(s, "done"); assert.ok(at > 3500 && at < 4600, String(at)); });
test("never longer than the limit", () => { const [s, at] = run(() => 0.15 + 0.1 * Math.random(), { maxMs: 5000 }); assert.equal(s, "done"); assert.ok(at <= 5100); });
