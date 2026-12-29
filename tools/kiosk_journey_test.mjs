// Everything after the questions, on the real /kiosk page: positioning, scan, retry, token, failures. Typed answers, scripted camera and backend,
// nothing measured or saved. The 90 s scan and the voice run 12x faster (time inside the page is sped up).      node tools/kiosk_journey_test.mjs [scenario]
import { spawn } from "node:child_process"; import { mkdtempSync, rmSync } from "node:fs"; import { tmpdir } from "node:os"; import { join } from "node:path";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms)), good = { face_detected: true, face_box: { x: .35, y: .25, w: .3, h: .4 }, estimated_lux: 120, motion_delta: 1, calibration_done: true, bpm: 78, rr: 15, status: "OK" };
const T = (o = {}) => ({ success: true, token: "A-017", db_saved: true, queue: { token: "A-017", position: 4, ahead: 3, est_wait_min: 40, status: "waiting", esi_level: 3 }, clinical_assessment: { esi_level: 3, is_shock: false }, ...o });
// status(t, scans) = what the camera reports t (page) seconds after positioning began; triage = the saved result; want = texts that must / must not appear
const CASES = {
  normal: { status: () => good, triage: T({ patient_record: { heart_rate: 78.4, respiration: 15.2 } }), want: ["A-017", "3 ahead", "78 beats per minute", "15 breaths per minute"], not: ["our staff will check"], scans: 1, saves: 1 },
  moves_into_place: { status: (t) => t < 6 ? { ...good, face_detected: false } : t < 14 ? { ...good, face_box: { x: .42, y: .4, w: .1, h: .14 } } : t < 22 ? { ...good, face_box: { x: .02, y: .25, w: .3, h: .4 } } : good, triage: T(), want: ["I can't see you yet", "A little closer", "Move a little to your left", "A-017"], scans: 1, saves: 1 },
  pulse_unsure_breathing_ok: { status: () => ({ ...good, bpm: 0, status: "WEAK_PULSE" }), triage: T({ patient_record: { heart_rate: null, heart_rate_unsure: 91.8, respiration: 16.3 } }), want: ["A-017", "about 92 beats per minute", "16 breaths per minute"], not: ["clear reading"], scans: 1, saves: 1 },
  nothing_measured_then_ok: { status: (t, n) => n < 2 ? { ...good, bpm: 0, rr: 0 } : good, triage: T(), want: ["couldn't get a clear reading", "A-017"], scans: 2, saves: 1 },
  nothing_measured_twice: { status: () => ({ ...good, bpm: 0, rr: 0 }), triage: T(), want: ["couldn't get a clear reading", "A-017"], scans: 2, saves: 1 },
  urgent: { status: () => good, triage: T({ queue: { ...T().queue, esi_level: 2, ahead: 0 }, clinical_assessment: { esi_level: 2, is_shock: true } }), want: ["Please stay where you are"], not: ["ahead of you", "Please take a seat"], scans: 1, saves: 1 },
  next_in_line: { status: () => good, triage: T({ token: "A-151", queue: { ...T().queue, token: "A-151", ahead: 0, est_wait_min: 0 } }), want: ["A-151", "You're next"], scans: 1, saves: 1 },
  database_down: { status: () => good, triage: null, want: ["see the reception desk"], scans: 1 },
  saved_without_token: { status: () => good, triage: T({ token: null, queue: null }), want: ["Registered"], scans: 1, saves: 1 },
  nobody_there: { status: () => ({ ...good, face_detected: false }), triage: T(), want: ["couldn't see anyone", "Touch to begin"], scans: 0, saves: 0 },
  leaves_during_scan: { status: (t, n) => n && t > 60 ? { ...good, face_detected: false, bpm: 0, rr: 0 } : good, triage: T(), want: ["keep your face in the oval"] },
  // answers = how many questions are answered before the patient goes quiet; slow = keeps typing one letter every 40 s instead
  walks_off_at_name: { answers: 0, status: () => good, triage: T(), want: ["Are you still there", "cleared the screen", "Touch to begin"], scans: 0, saves: 0 },
  walks_off_at_age: { answers: 1, status: () => good, triage: T(), want: ["Are you still there", "cleared the screen", "Touch to begin"], scans: 0, saves: 0 },
  walks_off_at_complaint: { answers: 3, status: () => good, triage: T(), want: ["Are you still there", "cleared the screen", "Touch to begin"], scans: 0, saves: 0 },
  slow_typist: { answers: 0, slow: true, status: () => good, triage: T(), want: ["A-017"], not: ["cleared the screen"], scans: 1, saves: 1 },
  mic_blocked: { mic: "blocked", status: () => good, triage: T(), want: ["set Microphone to Allow", "Turn on the mic", "A-017"], not: ["Listening"], scans: 1, saves: 1, name: "Test Person" },
  mic_turned_on_later: { mic: "later", status: () => good, triage: T(), want: ["set Microphone to Allow", "Voice on", "Listening", "A-017"], scans: 1, saves: 1 },
  page_closed: { answers: 1, close: true, status: () => good, triage: T(), want: ["Touch to begin"], scans: 0, saves: 0, beacons: 1 },
  camera_dead: { status: () => null, triage: T(), want: ["couldn't see anyone"], scans: 0, saves: 0 },
};
async function run(name) {
  const c = CASES[name], prof = mkdtempSync(join(tmpdir(), "kioskj-")), port = 9900 + Math.floor(Math.random() * 90000 % 9000);
  const edge = spawn("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${prof}`, "--mute-audio", "--autoplay-policy=no-user-gesture-required", "--window-size=1366,768", "about:blank"], { stdio: "ignore" });
  let tab; for (let i = 0; i < 60 && !tab; i++) { await sleep(300); try { tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((x) => x.type === "page"); } catch { /* starting */ } }
  const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => { ws.onopen = r; }); let id = 0; const wait = new Map(); ws.onmessage = (m) => { const d = JSON.parse(m.data); wait.get(d.id)?.(d.result); wait.delete(d.id); };
  const cmd = (method, params = {}) => new Promise((r) => { wait.set(++id, r); ws.send(JSON.stringify({ id, method, params })); }), js = async (expression) => (await cmd("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true, userGesture: true })).result?.value;
  await cmd("Page.enable"); await cmd("Runtime.enable");
  await cmd("Page.addScriptToEvaluateOnNewDocument", { source: `
    window.SEEN=new Set(); const X=12, rt=performance.now.bind(performance), t00=rt(), D0=Date.now(), rst=window.setTimeout.bind(window), rsi=window.setInterval.bind(window);
    addEventListener("error",e=>SEEN.add("PAGE ERROR "+e.message)); performance.now=()=>t00+(rt()-t00)*X; Date.now=()=>D0+(rt()-t00)*X; window.setTimeout=(f,ms,...a)=>rst(f,(ms||0)/X,...a); window.setInterval=(f,ms,...a)=>rsi(f,Math.max(4,(ms||0)/X),...a);
    window.Audio=function(){ const a=document.createElement('div'); a.pause=()=>{}; a.play=async()=>{ rst(()=>{a.dispatchEvent(new Event('ended')); a.onended&&a.onended()}, 1500/X) }; return a };
    let asked=0; navigator.mediaDevices.getUserMedia=async()=>{ if('${c.mic ?? ""}'==='later'&&asked++){ return new AudioContext().createMediaStreamDestination().stream } throw ${c.mic ? "new DOMException('denied','NotAllowedError')" : "new Error('no mic')"} };
    navigator.sendBeacon=(u)=>{ if(String(u).endsWith('/release_camera')) N.beacon++; return true };
    window.N={beacon:0,name:null,scan:0,save:0,release:0,start:0}; let p0=null; const status=${c.status.toString()}, good=${JSON.stringify(good)}, R=(o,ok=true)=>Promise.resolve(new Response(JSON.stringify(o),{status:ok?200:500,headers:{'Content-Type':'application/json'}})), real=window.fetch;
    window.fetch=(u,o)=>{ const p=String(u); if(p.includes('/status')){ if(!document.querySelector('.kiosk-frame')) return R({face_detected:false}); if(p0===null)p0=performance.now(); const s=status((performance.now()-p0)/1000,N.scan); return s?R(s):R({},false) }
      if(p.includes('scan/begin')){N.scan++;N.name=JSON.parse(o.body).patient_name;return R({success:true})} if(p.includes('triage_run')){N.save++;return ${c.triage ? `R(${JSON.stringify(c.triage)})` : "R({},false)"}} if(p.includes('release_camera')){N.release++;return R({success:true})} if(p.includes('start_webcam')){N.start++;return R({success:true})} if(p.includes('5002'))return R({success:true}); return real(u,o) };
    rsi(()=>{ document.body&&document.body.innerText.split('\\n').forEach(l=>l.trim()&&SEEN.add(l.trim())) },15);` });
  await cmd("Page.navigate", { url: "http://localhost:3000/kiosk" }); for (let i = 0; i < 60; i++) { await sleep(500); await js("!document.querySelector('h2')&&document.querySelector('main')?.click();1"); await sleep(150); if (await js("!!document.querySelector('h2')")) break; }
  const typeIn = (sel, v) => js(`(()=>{const e=document.querySelector('${sel}');if(!e)return 0;const d=Object.getOwnPropertyDescriptor(e.tagName==='TEXTAREA'?HTMLTextAreaElement.prototype:HTMLInputElement.prototype,'value').set;e.focus();d.call(e,'${v}');e.dispatchEvent(new Event('input',{bubbles:true}));return 1})()`), click = (t) => js(`(()=>{const b=[...document.querySelectorAll('button')].find(b=>b.innerText.trim()==='${t}');b?.click();return !!b})()`);
  const until = async (re, ms) => { for (const e = Date.now() + ms; Date.now() < e;) { if (re.test(await js("document.querySelector('h2')?.innerText||document.body.innerText") || "")) return true; await sleep(60); } return false; };
  await until(/your name/, 4000); await sleep(300);
  if (c.slow) for (const part of ["T", "Te", "Tes", "Test"]) { await typeIn("input", part); await sleep(40000 / 12); }        // over 2.5 minutes for one name
  if (c.mic === "later") { await click("Turn on the mic"); await until(/never/, 900); }
  const steps = [
    async () => { await typeIn("input", "Test Person"); await sleep(60); await click("Continue"); await until(/old are you/, 4000); },
    async () => { await typeIn("input", "34"); await sleep(60); await click("Continue"); await until(/applies/, 4000); },
    async () => { await click("Male"); await until(/brings you/, 4000); },
    async () => { await click("Skip"); await until(/correct/, 4000); await sleep(200); await click("Yes, continue"); }];
  for (const f of steps.slice(0, c.answers && !c.slow ? c.answers : c.answers === 0 && !c.slow ? 0 : 4)) { await sleep(150); await f(); }
  if (c.close) await js("window.dispatchEvent(new PageTransitionEvent('pagehide'))");
  const end = Date.now() + 38000; let last = ""; while (Date.now() < end) { await sleep(150); last = await js("document.body.innerText") || ""; if (/Registered|see the desk|Touch to begin/i.test(last)) { await sleep(900); break; } }
  const seen = await js("[...SEEN].join('\\n')") || "", n = await js("N") || {}, bad = [];
  const flat = seen.replace(/[’]/g, "'").toLowerCase(); for (const w of c.want) if (!flat.includes(w.toLowerCase())) bad.push(`never showed "${w}"`); for (const w of c.not ?? []) if (flat.includes(w.toLowerCase())) bad.push(`showed "${w}"`);
  if (/touch to begin/i.test(last) && /test person/i.test(last)) bad.push("the name is still on the screen"); if (c.scans !== undefined && n.scan !== c.scans) bad.push(`${n.scan} scans, expected ${c.scans}`); if (c.saves !== undefined && n.save !== c.saves) bad.push(`${n.save} saves, expected ${c.saves}`);
  if (c.beacons !== undefined && n.beacon !== c.beacons) bad.push(`${n.beacon} camera-off signals, expected ${c.beacons}`); if (c.name && n.name !== c.name) bad.push(`scan started for "${n.name}"`);
  const screen = last.split("\n").filter(Boolean).slice(-9).join(" / ").slice(0, 170); console.log(`${bad.length ? "FAIL" : "PASS"}  ${name.padEnd(27)} scans ${n.scan} saves ${n.save} camera released ${n.release}x${bad.length ? "  -> " + bad.join("; ") + "\n        last screen: " + screen : ""}`);
  ws.close(); edge.kill(); await sleep(300); try { rmSync(prof, { recursive: true, force: true }); } catch { /* still closing */ } return !bad.length;
}
const names = process.argv[2] ? process.argv[2].split(",") : Object.keys(CASES); let ok = 0;
for (let i = 0; i < names.length; i += 4) ok += (await Promise.all(names.slice(i, i + 4).map((n) => run(n).catch((e) => { console.log("FAIL ", n, String(e).slice(0, 160)); return false; })))).filter(Boolean).length;
console.log(`${ok} of ${names.length} journeys passed`); process.exit(ok === names.length ? 0 : 1);
