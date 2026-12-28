// Combining a name already on the screen with what the patient says next. Pure, unit-tested (names.test.ts).

/** 0 (nothing alike) .. 1 (the same), by edit distance. */
function alike(a: string, b: string): number {
  const x = a.toLowerCase(), y = b.toLowerCase();
  let row = Array.from({ length: y.length + 1 }, (_, i) => i);
  for (let i = 1; i <= x.length; i++) {
    const next = [i];
    for (let j = 1; j <= y.length; j++) next[j] = Math.min(next[j - 1] + 1, row[j] + 1, row[j - 1] + (x[i - 1] === y[j - 1] ? 0 : 1));
    row = next;
  }
  return 1 - row[y.length] / Math.max(1, x.length, y.length);
}

/** People correct only the part that is wrong: "Kushal" fixes that word, "Raj G S" replaces from there on, anything else is the whole name. */
export function correctName(shown: string, said: string): string {
  const old = shown.split(/\s+/).filter(Boolean), now = said.split(/\s+/).filter(Boolean);
  if (!now.length) return shown;
  if (!old.length) return said;
  // A later word that is the same in both ("Raj G S" heard as "Rog G S") shows exactly which part was said again.
  for (let k = 1; k < now.length; k++) {
    const i = old.findIndex((w, n) => n >= k && w.toLowerCase() === now[k].toLowerCase());
    if (i > 0) return [...old.slice(0, i - k), ...now].join(" ");
  }
  let at = 0;
  old.forEach((w, i) => { if (alike(w, now[0]) > alike(old[at], now[0])) at = i; });
  if (alike(old[at], now[0]) < 0.4) return now.join(" ");
  return (now.length === 1 ? [...old.slice(0, at), now[0], ...old.slice(at + 1)] : [...old.slice(0, at), ...now]).join(" ");
}
