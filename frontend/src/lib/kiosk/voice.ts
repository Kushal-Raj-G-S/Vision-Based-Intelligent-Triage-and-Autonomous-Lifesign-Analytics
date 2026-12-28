// Browser-side voice for the kiosk: plays the pre-rendered Sonia clips, records the patient's
// answer with silence detection, and encodes it as 16 kHz mono WAV for the local Whisper server.
// Nothing here synthesises speech at run time, so the voice never changes mid-sentence.

import { VOICE_BACKUP, VOICE_PRIMARY } from "./config";
import { SpeechGate } from "./speech";

// ── captions (what is being said, for subtitles / accessibility) ────────────────
let captions: Record<string, { text: string; when: string }> = {};
export async function loadCaptions(): Promise<void> {
  try {
    const r = await fetch("/voice/manifest.json");
    if (r.ok) captions = await r.json();
    void preload(Object.keys(captions).filter((id) => !/^(tok_|wait_\d|ahead_)/.test(id)));
  } catch { /* captions are a nicety; speech still works without them */ }
}
export const captionFor = (id: string): string => captions[id]?.text ?? "";

// Clips are fetched once when the page opens: loading each one as it is needed adds a pause before every sentence.
const ready = new Map<string, string>();
async function preload(ids: string[]): Promise<void> {
  await Promise.all(ids.map(async (id) => {
    const url = `${VOICE_PRIMARY}/${id}.mp3`;
    if (ready.has(url)) return;
    try { const r = await fetch(url); if (r.ok) ready.set(url, URL.createObjectURL(await r.blob())); } catch { /* played from the server instead */ }
  }));
}

// ── speaking ─────────────────────────────────────────────────────────────────────
type SpeakListener = (speaking: boolean, id: string | null) => void;
const speakListeners = new Set<SpeakListener>();
export function onSpeaking(cb: SpeakListener): () => void {
  speakListeners.add(cb);
  return () => { speakListeners.delete(cb); };
}
const emit = (speaking: boolean, id: string | null) => speakListeners.forEach((cb) => cb(speaking, id));

let current: HTMLAudioElement | null = null;
let generation = 0;

export function stopSpeaking(): void {
  generation++;
  if (current) { current.pause(); current = null; }
  emit(false, null);
}

function playUrl(url: string, gen: number): Promise<boolean> {
  return new Promise((resolve) => {
    const a = new Audio(ready.get(url) ?? url);
    current = a;
    a.onended = () => resolve(true);
    a.onerror = () => resolve(false);
    a.play().catch(() => resolve(false));
    // if stopSpeaking() was called meanwhile, don't hang the caller
    const iv = setInterval(() => { if (gen !== generation) { clearInterval(iv); a.pause(); resolve(true); } }, 100);
    a.addEventListener("ended", () => clearInterval(iv));
    a.addEventListener("error", () => clearInterval(iv));
  });
}

/** Speak one pre-rendered line. Resolves when it has finished (or immediately if it cannot be
 *  played — the caption is still shown for a reading-time delay, so the flow never stalls). */
export async function say(id: string): Promise<void> {
  const gen = ++generation;
  emit(true, id);
  let ok = await playUrl(`${VOICE_PRIMARY}/${id}.mp3`, gen);
  if (!ok && gen === generation) ok = await playUrl(`${VOICE_BACKUP}/${id}.mp3`, gen);
  if (!ok && gen === generation) {
    const words = captionFor(id).split(/\s+/).filter(Boolean).length;
    await new Promise((r) => setTimeout(r, Math.min(6000, 600 + words * 330)));
  }
  if (gen === generation) { current = null; emit(false, null); }
}

export async function sayAll(ids: string[], gapMs = 60): Promise<void> {
  for (const id of ids) {
    await say(id);
    await new Promise((r) => setTimeout(r, gapMs));
  }
}

/** Browsers refuse to play audio until the page has had a user gesture. Call this inside the
 *  first tap/click handler. */
export async function unlockAudio(): Promise<void> {
  try {
    const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AC();
    await ctx.resume();
    await ctx.close();
  } catch { /* harmless */ }
}

// ── microphone ───────────────────────────────────────────────────────────────────
let micStream: MediaStream | null = null;

/** Why there is no microphone, so the screen can say what to do about it. */
export type MicProblem = "blocked" | "missing" | "busy" | "mic";
let problem: MicProblem = "mic";
export const micProblem = (): MicProblem => problem;

/** true = this browser has been told not to give this page the microphone (it will not even ask). */
export async function micBlocked(): Promise<boolean> {
  try { return (await navigator.permissions.query({ name: "microphone" as PermissionName })).state === "denied"; } catch { return false; }
}

/** Ask for the microphone (needs a user gesture the first time). null = denied/unavailable —
 *  the kiosk then runs fully on touch/typing. */
export async function ensureMic(): Promise<MediaStream | null> {
  if (micStream && micStream.active) return micStream;
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    return micStream;
  } catch (e) {
    const n = (e as { name?: string } | null)?.name;
    problem = n === "NotAllowedError" ? "blocked" : n === "NotFoundError" ? "missing" : n === "NotReadableError" ? "busy" : "mic";
    console.warn("[kiosk] no microphone:", n, (e as { message?: string } | null)?.message);
    micStream = null;
    return null;
  }
}
export function releaseMic(): void {
  micStream?.getTracks().forEach((t) => t.stop());
  micStream = null;
}

function makeAnalyser(stream: MediaStream) {
  const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AC();
  const src = ctx.createMediaStreamSource(stream);
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;
  src.connect(analyser);
  const buf = new Float32Array(analyser.fftSize);
  const rms = () => {
    analyser.getFloatTimeDomainData(buf);
    let s = 0;
    for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
    return Math.sqrt(s / buf.length);
  };
  return { rms, close: () => { void ctx.close(); } };
}

export interface RecordOptions {
  /** give up if nobody starts speaking within this long */
  startTimeoutMs?: number;
  /** stop this long after speech ends */
  silenceMs?: number;
  /** hard cap on one answer */
  maxMs?: number;
  onLevel?: (level01: number) => void;
  signal?: AbortSignal;
}

/** Record ONE spoken answer. Resolves with a 16 kHz mono WAV, or null if nothing was said
 *  (or it was aborted). Start and end of speech: speech.ts. */
export async function recordUtterance(stream: MediaStream, opts: RecordOptions = {}): Promise<Blob | null> {
  const { startTimeoutMs = 7000, silenceMs = 800, maxMs = 12000, onLevel, signal } = opts;
  const an = makeAnalyser(stream);
  const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : "";
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  const chunks: Blob[] = [];
  rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  rec.start(100);

  const gate = new SpeechGate(performance.now(), { startTimeoutMs, silenceMs, maxMs });
  const result = await new Promise<boolean>((resolve) => {
    const tick = setInterval(() => {
      const level = an.rms();
      onLevel?.(Math.min(1, level * 12));
      const state = signal?.aborted ? "nothing" : gate.update(level, performance.now());
      if (state === "done" || state === "nothing") { clearInterval(tick); resolve(state === "done"); }
    }, 40);
  });

  await new Promise<void>((r) => { rec.onstop = () => r(); rec.stop(); });
  an.close();
  onLevel?.(0);
  if (!result || !chunks.length) return null;
  try { return await toWav16k(new Blob(chunks, { type: rec.mimeType || "audio/webm" })); } catch { return null; }
}

/** A second of faint noise. Sent while the welcome line plays: after a pause the graphics card sleeps, and the first answer took ~5 s. */
export function wakeUpClip(): Blob {
  const pcm = new Float32Array(16000);
  for (let i = 0; i < pcm.length; i++) pcm[i] = (Math.random() * 2 - 1) * 0.02;
  return wav16k(pcm);
}

// ── WAV encoding ────────────────────────────────────────────────────────────────
async function toWav16k(blob: Blob): Promise<Blob> {
  const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AC();
  const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
  void ctx.close();
  const frames = Math.max(1, Math.ceil(decoded.duration * 16000));
  const off = new OfflineAudioContext(1, frames, 16000);          // resamples + mixes down to mono
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start();
  return wav16k((await off.startRendering()).getChannelData(0));
}

function wav16k(mono: Float32Array): Blob {
  const pcm = new DataView(new ArrayBuffer(44 + mono.length * 2));
  const w = (o: number, s: string) => { for (let i = 0; i < s.length; i++) pcm.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); pcm.setUint32(4, 36 + mono.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  pcm.setUint32(16, 16, true); pcm.setUint16(20, 1, true); pcm.setUint16(22, 1, true);
  pcm.setUint32(24, 16000, true); pcm.setUint32(28, 32000, true); pcm.setUint16(32, 2, true); pcm.setUint16(34, 16, true);
  w(36, "data"); pcm.setUint32(40, mono.length * 2, true);
  for (let i = 0; i < mono.length; i++) {
    const s = Math.max(-1, Math.min(1, mono[i]));
    pcm.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([pcm.buffer], { type: "audio/wav" });
}

/** During the scan: report when the patient has been talking for a sustained stretch (speech is this
 *  project's worst HR condition — see CLAUDE.md — so we ask them to stay quiet). */
export function startTalkMonitor(stream: MediaStream, onTalking: () => void, sustainMs = 1500): () => void {
  const an = makeAnalyser(stream);
  let floor = 0, n = 0, since = 0;
  const t0 = performance.now();
  const iv = setInterval(() => {
    const now = performance.now();
    const level = an.rms();
    if (now - t0 < 800) { floor += level; n++; return; }
    const thr = Math.max(0.03, (floor / Math.max(1, n)) * 4);
    if (level > thr) {
      if (!since) since = now;
      if (now - since >= sustainMs) { since = 0; onTalking(); }
    } else since = 0;
  }, 80);
  return () => { clearInterval(iv); an.close(); };
}
