import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { FPS, I, K, LABEL, LINKS, NAMES, gauss, type Track } from "./keypoints";
import { detect, loadHands, loadModel, openVideo, seek, trackVideo } from "./tracker";
import { resample, syncByAudio, syncByMotion, warp } from "./align";
import { liveMotion, smoothMotion, toMotion, type Motion } from "./motion";
import { Character, SLOTS, type Baked, type Mapping, type Pin, type PinJoint, type Slot } from "./rig";
import { exportGLB } from "./glb";
import { Viewport } from "./viewport";
import { MODES, Neutral, applyMode, modeById, needsNeutral, trackedPoints } from "./modes";
import { Phone } from "./phone";
import { Fuser } from "./fuse";
import { HAND_POSES, LiveHands, SIDES, findHands, fuseHands, withKnuckles, type HandPose, type HandSeen, type HandTrack, type Hold, type Side } from "./hands";
import type { SolveDone } from "./solve.worker";

interface Edit { k: number; f: number; du: number; dv: number }
interface View { id: number; name: string; blob: Blob; url: string; video: HTMLVideoElement; track?: Track; hands?: HandTrack; role: "same" | "repeat"; nudge: number; sync?: { frames: number; how: "sound" | "movement" | "clock" }; map?: Float32Array; edits: Edit[]; obs?: Track; session?: string; startedAt?: number }
type Step = "character" | "capture" | "clean" | "export";
const $ = <T extends HTMLElement>(s: string) => document.querySelector(s) as T;
type Kid = Node | string | null | false | undefined;
function el<T extends keyof HTMLElementTagNameMap>(tag: T, props: Record<string, unknown> = {}, ...kids: Kid[]) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) if (k.startsWith("on")) e.addEventListener(k.slice(2), v as EventListener); else if (k === "class") e.className = v as string; else if (k in e && !k.startsWith("aria")) (e as Record<string, unknown>)[k] = v; else if (v !== undefined) e.setAttribute(k, String(v));
  e.append(...kids.filter((x): x is Node | string => !!x)); return e;
}
const vp = new Viewport($("#stage")), side = $("#side");
let step: Step = "character", char: Character | null = null, pick: Slot | null = null, views: View[] = [], uid = 1;
let motion: Motion | null = null, joints: Float32Array | null = null, cams: Float64Array | null = null, quality = new Float32Array(0), baked: Baked | null = null, short = new Map<number, number>();
let t = 0, playing = false, range = { from: 0, to: 0 }, busy: { label: string; f: number; stop?: AbortController } | null = null;
let holds: Hold[] = [], pins: Pin[] = [], onPin: number | null = null, propOn: THREE.Object3D | null = null, showSolved = true;
const opt = { mode: "full", fingers: {} as Record<string, boolean>, neutral: 0, height: 170, leg: 0, smooth: 1, pitch: 0, roll: 0, head: 0, lockFeet: true, inPlace: false, clip: "Take 1", keepMesh: true, keepClips: true, origin: false, wait: 5, length: 10 };
try { Object.assign(opt, JSON.parse(localStorage.getItem("mocap:body") ?? "{}")); } catch { /* storage unavailable */ }
/** Fingers follow the mode's own setting until the user chooses for that mode. */
const fingersOn = () => (opt.fingers[opt.mode] ?? modeById(opt.mode).track.includes("fingersL")) && !!char?.hasFingers();
const legM = () => (opt.leg || opt.height * .491) / 100;

// ---------- messages ----------
let msgTimer = 0;
function say(text: string, err = false) { const s = $("#status"); s.textContent = text; s.className = err ? "err" : ""; s.hidden = false; clearTimeout(msgTimer); msgTimer = window.setTimeout(() => { s.hidden = true; }, err ? 9000 : 4000); }
const fail = (e: unknown) => { if ((e as Error).name === "AbortError") return say("Stopped."); console.error(e); say((e as Error).message || "Something went wrong.", true); };
const hint = (s: string | null) => { $("#hint").hidden = !s; $("#hint").textContent = s ?? ""; };

// ---------- character ----------
const mapKey = (c: Character) => `mocap:map:${c.bones.map(b => b.name).join("|").length}:${c.bones.length}:${c.name}`;
async function setCharacter(buf: ArrayBuffer, name: string) {
  const c = await Character.load(buf, name); c.headTilt = opt.head * Math.PI / 180; char = c; vp.setCharacter(c);
  try { const saved = JSON.parse(localStorage.getItem(mapKey(c)) ?? "null") as Record<string, string> | null; if (saved) c.setMap(Object.fromEntries(Object.entries(saved).map(([s, n]) => [s, c.bones.find(b => b.name === n)]).filter(x => x[1])) as Mapping); } catch { /* ignore a damaged saved mapping */ }
  pick = c.missing()[0]?.id ?? null; baked = null; rebake(); go(step);
}
function assign(slot: Slot, b: THREE.Object3D | undefined) {
  const c = char!, m = { ...c.map }; for (const k of Object.keys(m) as Slot[]) if (m[k] === b) delete m[k]; if (b) m[slot] = b; else delete m[slot];
  c.setMap(m); try { localStorage.setItem(mapKey(c), JSON.stringify(Object.fromEntries(Object.entries(m).map(([k, v]) => [k, v!.name])))); } catch { /* storage unavailable */ }
  pick = c.missing()[0]?.id ?? null; rebake(); draw();
}
function characterStep() {
  const c = char; if (!c) return [el("p", {}, "Loading…")];
  const miss = c.missing(), nice = (b: THREE.Object3D) => (b.userData.name ?? b.name) as string;
  return [
    el("div", { class: "stack" }, el("h2", {}, c.name), el("p", { class: miss.length ? "bad" : "soft" }, miss.length && c.loose ? "This skeleton's bones aren't linked in a chain (for example, the forearm isn't attached to the upper arm), so it can't be animated as it is. Re-parent the bones in Blender, or re-rig it with Mixamo." : miss.length ? `${miss.length} joints still need a match. Pick one below, then click its dot on the model.` : `All needed joints are matched. Check that blue dots are on the character's own left side.`)),
    el("div", { class: "row" }, fileButton("Open character (.glb)", ".glb", f => f[0].arrayBuffer().then(b => setCharacter(b, f[0].name)).catch(fail)), miss.length ? null : el("button", { class: "main", onclick: () => go("capture") }, "Next: capture")),
    ...["Body", "Left side", "Right side"].map(g => el("section", { class: "block" }, el("h3", {}, g), el("div", { class: "slots" }, ...SLOTS.filter(s => s.group === g).flatMap(s => {
      const cur = c.map[s.id]; return [el("button", { "aria-pressed": pick === s.id, class: s.need && !cur ? "miss" : "", onclick: () => { pick = pick === s.id ? null : s.id; draw(); } }, el("span", { class: `dot ${g[0] === "B" ? "" : g[0]}` }), s.label),
        el("select", { "aria-label": `${g} ${s.label} joint`, onchange: (e: Event) => assign(s.id, c.bones.find(b => b.uuid === (e.target as HTMLSelectElement).value)) }, el("option", { value: "" }, s.need ? "Not matched" : "Not used"), ...c.bones.map(b => el("option", { value: b.uuid, selected: b === cur }, nice(b))))]; })))),
    miss.length ? null : el("button", { class: "link", onclick: () => { c.setMap(c.autoMap()); rebake(); draw(); } }, "Match automatically again")];
}
vp.color = b => { if (!char) return null; const s = (Object.keys(char.map) as Slot[]).find(k => char!.map[k] === b); if (!s) return null; if (s === pick) return "#ffffff"; return /[a-z]L$/.test(s) ? "#1f6fd6" : /[a-z]R$/.test(s) ? "#d2571f" : "#1b2327"; };
const fileButton = (label: string, accept: string, fn: (f: File[]) => void, main = false, multiple = false) => el("label", { class: main ? "file main" : "file" }, label, el("input", { type: "file", accept, multiple, onchange: (e: Event) => { const i = e.target as HTMLInputElement, f = [...i.files ?? []]; i.value = ""; if (f.length) fn(f); } }));

// ---------- webcam ----------
let stream: MediaStream | null = null, camVideo: HTMLVideoElement | null = null, camCanvas: HTMLCanvasElement | null = null, rec: MediaRecorder | null = null, recT = 0, counting = 0, cameras: MediaDeviceInfo[] = [], camId = "", liveState: { x: Float32Array; dx: Float32Array; at: number } | null = null;
async function startCamera(id = camId) {
  stopCamera(); if (!navigator.mediaDevices) throw new Error("The camera only works on localhost or a secure (https) address.");
  const video = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 }, ...(id ? { deviceId: { exact: id } } : {}) };
  const explain = (e: Error) => { throw new Error(e.name === "NotAllowedError" ? "Camera access is blocked. Allow it from the address bar, then try again." : e.name === "NotFoundError" ? "No camera found." : e.name === "NotReadableError" ? "The camera is in use by another app." : e.message); };
  const quiet = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
  stream = await navigator.mediaDevices.getUserMedia({ video, audio: quiet }).catch(() => navigator.mediaDevices.getUserMedia({ video })).catch(explain) as MediaStream;
  camId = stream.getVideoTracks()[0].getSettings().deviceId ?? ""; cameras = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput");
  camVideo = el("video", { muted: true, playsInline: true }); camVideo.srcObject = stream; await camVideo.play(); camCanvas = el("canvas"); draw();
  void live();
}
// ---------- live preview, one or two cameras ----------
type Seen = NonNullable<ReturnType<typeof detect>> & { at: number };
const seen: { web: Seen | null; phone: Seen | null } = { web: null, phone: null }; let fuser = new Fuser, liveOn = false, phoneCanvas = el("canvas"), turn: "web" | "phone" = "web";
async function live() {
  if (liveOn) return; liveOn = true; const last = { web: -1, phone: -1 }, models: Partial<Record<"web" | "phone", Awaited<ReturnType<typeof loadModel>>>> = {}, loading = new Set<string>(), held: Record<"web" | "phone", Partial<Record<Side, HandSeen & { at: number }>>> = { web: {}, phone: {} }; let odd = 0;
  const loop = () => {
    const web = camVideo, ph = phone.state === "live" ? phone.video : null; if (!web && !ph) { liveOn = false; seen.web = seen.phone = null; liveState = null; if (step === "capture") char?.reset(); return; }
    requestAnimationFrame(loop); if (busy || step !== "capture" || (rec && odd++ % 2)) return;
    // cameras take turns, so the page stays responsive on small GPUs
    turn = turn === "web" && ph ? "phone" : web ? "web" : "phone"; const id = turn, v = id === "web" ? web! : ph!; if (v.readyState < 2 || !v.videoWidth || v.currentTime === last[id]) return;
    const m = models[id]; if (!m) { if (!loading.has(id)) { loading.add(id); loadModel("full", id).then(x => { models[id] = x; }, fail); } return; }
    if (fingersOn() && !handModel && !loading.has("hands")) { loading.add("hands"); loadHands().then(x => { handModel = x; }, fail); }
    last[id] = v.currentTime; const now = performance.now(), r = detect(m, v), found = r && handModel && fingersOn() && (handSkip = !handSkip) ? findHands(handModel, v, r, false, handTurn = handTurn === "L" ? "R" : "L") : {};
    for (const s of SIDES) { const h = found[s]; if (h) { liveHands.see(s, h, now); held[id][s] = { ...h, at: now }; } } // fingers are looked for every other frame; the last knuckles stand in between
    for (const s of SIDES) { const h = held[id][s]; if (!r || !fingersOn() || !h || now - h.at > 250) continue; for (const [k, d] of [[I[`ix${s}`], h.index], [I[`pk${s}`], h.little]] as const) for (let c = 0; c < 3; c++) r.m3d[k * 3 + c] = r.m3d[I[`wr${s}`] * 3 + c] + d[c]; }
    paint(id === "web" ? camCanvas! : phoneCanvas, v, r?.uv ?? null, r?.conf ?? null, null, fingersOn() ? SIDES.flatMap(s => { const h = held[id][s]; return h && now - h.at < 250 ? [{ side: s, uv: h.uv }] : []; }) : []); seen[id] = r ? { ...r, at: now } : null;
    if (!char || char.missing().length) return; const a = seen.web && now - seen.web.at < 400 ? seen.web : null, b = seen.phone && now - seen.phone.at < 400 ? seen.phone : null; if (!a && !b) return;
    const p = a && b ? fuser.add(a.m3d, a.conf, b.m3d, b.conf) : (a ?? b)!.m3d; const mode = modeById(opt.mode), m1 = liveMotion(steady(p, now), legM());
    if (needsNeutral(mode) && !neutral.ready) neutral.add(m1.p); char.poseLive({ ...applyMode(m1, mode, neutral), fingers: fingersOn() ? liveHands.get(now) : undefined });
    const g = $("#angle"); if (g) g.textContent = !a || !b ? "Waiting for both cameras to see you." : fuser.seen < 30 ? "Learning the camera angle…" : angleText(fuser.angle);
  }; loop();
}
const angleText = (d: number) => `Cameras are about ${Math.round(d / 5) * 5}° apart. ${d < 40 ? "Move them further apart for better depth." : d > 125 ? "Bring them closer, to 60 to 90°." : "Good."}`;
const phone = new Phone(() => { if (phone.state === "live") void live(); else { fuser = new Fuser; seen.phone = null; } if (step === "capture" && !busy) draw(); }, (f, session, startedAt) => { void addViews([f], { session, startedAt }); }, () => say("The phone's video didn't arrive. Check the phone's screen.", true));
let neutral = new Neutral, liveHands = new LiveHands, handTurn: Side = "L", handSkip = false, handModel: Awaited<ReturnType<typeof loadHands>> | null = null;
function setFingers(on: boolean) { opt.fingers[opt.mode] = on; saveBody(); liveHands = new LiveHands; if (!recording() && !counting) char?.reset(); if (joints) (on && views.some(v => !v.hands) ? build() : resolve()).catch(fail); draw(); }
function setMode(id: string) { opt.mode = id; neutral = new Neutral; saveBody(); if (!recording() && !counting) char?.reset(); if (joints) (fingersOn() && views.some(v => !v.hands) ? build() : resolve()).catch(fail); draw(); }
/** Buttons come straight from the MODES table. */
function modePicker() {
  const m = modeById(opt.mode); return el("div", { class: "stack" }, el("div", { class: "row", role: "group", "aria-label": "What to capture" }, ...MODES.map(x => el("button", { "aria-pressed": x === m, disabled: !!busy, onclick: () => { if (x !== m) setMode(x.id); } }, x.label)),
    needsNeutral(m) && step === "capture" && (stream || phone.state === "live") ? el("button", { class: "link", onclick: () => { neutral = new Neutral; say("Sit up straight and face forward."); } }, "Recentre") : null, needsNeutral(m) && step === "clean" ? el("button", { class: "link", onclick: () => { opt.neutral = Math.round(t); remotion(); } }, "I'm sitting straight in this frame") : null), m.tip && step === "capture" ? el("p", { class: "soft" }, m.tip) : null,
    char?.hasFingers() ? check("Track fingers", fingersOn(), setFingers, !!busy || recording()) : step === "capture" && char && !char.missing().length ? el("p", { class: "soft" }, "Finger tracking is off: this character has no matched finger bones.") : null, fingersOn() && step === "capture" && m.track.includes("legL") ? el("p", { class: "soft" }, "Fingers are small from far away. Expect less detail beyond about 3 m.") : null);
}
let slowTimer = 0, slow = false;
async function connectPhone(ip?: string) { slow = false; await phone.open(ip); clearTimeout(slowTimer); slowTimer = window.setTimeout(() => { if (phone.state === "waiting") { slow = true; if (step === "capture" && !busy) draw(); } }, 12000); }
function phoneCard() {
  if (!phone.info) return null; const i = phone.info, net = i.ip.split(".").slice(0, 3).join(".") + ".0/24";
  if (phone.state === "waiting") return el("div", { class: "view" }, el("div", { class: "bar" }, el("h3", {}, "Connect your phone"), el("button", { class: "link push", onclick: () => phone.close() }, "Cancel")), el("div", { class: "scan" }, phone.code(), el("ol", {}, el("li", {}, "Put the phone on the same Wi-Fi as this computer."), el("li", {}, "Scan this with the phone's camera app."), el("li", {}, "The phone will warn that the page isn't private. That's expected for a local page: choose Advanced (or Show Details), then continue."), el("li", {}, "Tap Start camera."))),
    i.ips.length > 1 ? el("div", { class: "bar" }, el("label", { class: "field" }, "This computer's address", el("select", { onchange: (e: Event) => connectPhone((e.target as HTMLSelectElement).value).catch(fail) }, ...i.ips.map(x => el("option", { value: x, selected: x === i.ip }, x))))) : null,
    slow ? el("div", { class: "bar" }, el("p", {}, "Page not opening? A firewall on this computer may be blocking it. On Linux with ufw, run this once:"), el("code", {}, `sudo ufw allow from ${net} to any port ${i.port} proto tcp`)) : null);
  return el("div", { class: "view" }, phone.state === "live" ? el("div", { class: "screen" }, phone.video, phoneCanvas) : null, el("div", { class: "bar" }, el("b", {}, "Phone"), el("small", {}, phone.receiving ? "Sending its video…" : phone.state === "live" ? "Live" : "Connecting the live view…"), el("button", { class: "link push", disabled: !!rec || phone.receiving, onclick: () => phone.close() }, "Disconnect")));
}
/** One-euro filter: steady when still, quick when moving. */
function steady(x: Float32Array, now: number) {
  const s = liveState; if (!s || now - s.at > 500) { liveState = { x: x.slice(), dx: new Float32Array(x.length), at: now }; return x; }
  const dt = Math.max(.005, (now - s.at) / 1000), al = (fc: number) => 1 / (1 + 1 / (2 * Math.PI * fc * dt)); s.at = now;
  for (let i = 0; i < x.length; i++) { s.dx[i] += al(1) * ((x[i] - s.x[i]) / dt - s.dx[i]); s.x[i] += al(1.4 + 2.2 * Math.abs(s.dx[i])) * (x[i] - s.x[i]); } return s.x;
}
function stopCamera() { counting = 0; $("#count").hidden = true; if (rec?.state === "recording") rec.stop(); stream?.getTracks().forEach(x => x.stop()); stream = null; camVideo = null; liveState = null; neutral = new Neutral; seen.web = null; fuser = new Fuser; char?.reset(); }
let actx: AudioContext | null = null;
function beep(f: number, d: number) { actx ??= new AudioContext; const o = actx.createOscillator(), g = actx.createGain(); o.frequency.value = f; g.gain.setValueAtTime(.35, actx.currentTime); g.gain.exponentialRampToValueAtTime(.001, actx.currentTime + d); o.connect(g).connect(actx.destination); o.start(); o.stop(actx.currentTime + d); }
let session = "", phoneOnly = false;
const recording = () => !!rec || phoneOnly;
async function record() {
  const me = counting = Date.now(), s = stream, withPhone = phone.state === "live"; draw();
  for (let i = opt.wait; i > 0; i--) { $("#count").hidden = false; $("#count").textContent = String(i); if (withPhone) void phone.say({ type: "count", n: i }); beep(660, .12); await new Promise(r => setTimeout(r, 1000)); if (counting !== me) { if (withPhone) void phone.say({ type: "count", n: 0 }); return; } }
  $("#count").hidden = true; counting = 0; const id = session = String(Date.now()); if (withPhone) void phone.say({ type: "start", session: id }); recT = performance.now(); setTimeout(() => beep(1200, .15), 600);
  if (s?.active) {
    const type = ["video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm", "video/mp4"].find(x => MediaRecorder.isTypeSupported(x)), parts: Blob[] = []; let at = 0;
    const r = rec = new MediaRecorder(s, { mimeType: type, videoBitsPerSecond: 10e6 }); r.onstart = () => { at = Date.now(); }; r.ondataavailable = e => { if (e.data.size) parts.push(e.data); };
    r.onstop = () => { rec = null; stopPhone(withPhone); const b = new Blob(parts, { type: r.mimeType }); if (b.size) void addViews([new File([b], "Webcam", { type: r.mimeType })], { session: id, startedAt: at }); draw(); }; r.start(250);
  } else phoneOnly = true;
  if (opt.length) setTimeout(() => { if (session === id) stopRecording(); }, opt.length * 1000); draw();
}
function stopPhone(on: boolean) { beep(440, .25); if (on && phone.state !== "waiting" && phone.state !== "off") { phone.receiving = true; void phone.say({ type: "stop" }); } }
function stopRecording() { if (rec?.state === "recording") rec.stop(); else if (phoneOnly) { phoneOnly = false; stopPhone(true); draw(); } }
// ---------- videos ----------
async function addViews(files: File[], from?: { session: string; startedAt: number }) {
  for (const f of files) { try {
    const url = URL.createObjectURL(f), video = await openVideo(url); if (video.duration > 120) say(`${f.name} is over two minutes long. Trim it first to save a lot of waiting.`);
    const take = from ? [...new Set([...views.map(v => v.session), from.session].filter(Boolean))].indexOf(from.session) + 1 : 0;
    const v: View = { id: uid++, name: from ? `${f.name}, take ${take}` : f.name, blob: f, url, video, role: "same", nudge: 0, edits: [], ...from };
    // both cameras of one recording belong together, webcam first; a later recording is another take
    const mate = from ? views.findIndex(x => x.session === from.session && x.name.startsWith("Phone") && f.name === "Webcam") : -1; if (mate >= 0) views.splice(mate, 0, v); else views.push(v); if (from) for (const x of views.slice(1)) if (x.session && views[0].session) x.role = x.session === views[0].session ? "same" : "repeat"; for (const x of views) x.sync = undefined;
  } catch (e) { fail(new Error(`${f.name}: ${(e as Error).message}`)); } } clearMotion(); draw();
}
function clearMotion() { motion = baked = joints = null; playing = false; $("#timeline").hidden = true; }
function removeView(v: View) { views = views.filter(x => x !== v); URL.revokeObjectURL(v.url); for (const x of views) x.sync = undefined; clearMotion(); char?.reset(); draw(); }
function captureStep() {
  const n = views.length, waiting = !!busy;
  const anyCam = !!stream || phone.state === "live", controls = anyCam ? el("div", { class: "row" },
    recording() ? el("button", { class: "rec", onclick: stopRecording }, "Stop recording") : counting ? el("button", { onclick: () => { counting = 0; $("#count").hidden = true; draw(); } }, "Cancel") : el("button", { class: "rec", disabled: waiting || phone.receiving, onclick: () => record().catch(fail) }, stream && phone.state === "live" ? "Record both" : "Record"),
    recording() ? el("span", { id: "rectime" }) : select("Countdown", opt.wait, [[3, "3 s countdown"], [5, "5 s countdown"], [10, "10 s countdown"]], v => { opt.wait = v; }), recording() ? null : select("Recording length", opt.length, [[5, "5 s long"], [10, "10 s long"], [20, "20 s long"], [0, "Until I stop"]], v => { opt.length = v; })) : null;
  const camBlock = el("section", { class: "stack" }, stream && camVideo && camCanvas
    ? el("div", { class: "view" }, el("div", { class: "screen" }, camVideo, camCanvas), el("div", { class: "bar" }, el("b", {}, "Webcam"),
      cameras.length > 1 && !recording() ? el("select", { "aria-label": "Camera", onchange: (e: Event) => startCamera((e.target as HTMLSelectElement).value).catch(fail) }, ...cameras.map((c, i) => el("option", { value: c.deviceId, selected: c.deviceId === camId }, c.label || `Camera ${i + 1}`))) : null,
      el("button", { class: "link push", disabled: recording(), onclick: () => { stopCamera(); draw(); } }, "Turn off")))
    : null, phoneCard(), stream && phone.state === "live" ? el("p", { id: "angle", class: "soft" }, "Waiting for both cameras to see you.") : null, controls,
    el("div", { class: "row" }, stream ? null : el("button", { class: n || anyCam ? "" : "main", disabled: waiting || recording(), onclick: () => startCamera().catch(fail) }, "Use webcam"), phone.info ? null : el("button", { disabled: waiting || recording(), onclick: () => connectPhone().catch(fail) }, "Connect phone"), fileButton("Add videos", "video/*", f => void addViews(f), false, true)),
    n || anyCam || needsNeutral(modeById(opt.mode)) ? null : el("p", { class: "soft" }, "Your character copies you live. For the best result use the webcam and your phone together, 60 to 90 degrees apart, with your whole body in both views."));
  const cards = views.map((v, i) => el("div", { class: "view" }, el("div", { class: "bar" }, el("b", { title: v.name }, v.name), el("small", {}, `${v.video.duration.toFixed(1)} s`),
    i === 0 ? el("small", {}, n > 1 ? "Main view" : "") : el("select", { "aria-label": `How ${v.name} was filmed`, disabled: waiting, onchange: (e: Event) => { v.role = (e.target as HTMLSelectElement).value as View["role"]; v.sync = undefined; clearMotion(); draw(); } }, el("option", { value: "same", selected: v.role === "same" }, "Same moment, other angle"), el("option", { value: "repeat", selected: v.role === "repeat" }, "Repeated performance")),
    el("button", { class: "link push", disabled: waiting, onclick: () => removeView(v) }, "Remove"))));
  return [el("h2", {}, "Capture the motion"), modePicker(), camBlock, n ? el("div", { class: "stack" }, ...cards) : null,
    n ? el("section", { class: "block" }, el("div", { class: "row" }, num("Your height (cm)", opt.height, 100, 230, v => { opt.height = v; saveBody(); }), num("Hip to ankle (cm, optional)", opt.leg || "", 40, 130, v => { opt.leg = v; saveBody(); })),
      busy ? el("div", { class: "stack" }, el("p", { id: "busytext" }, busy.label), el("progress", { id: "busybar", max: 1, value: busy.f }), busy.stop ? el("button", { onclick: () => busy?.stop?.abort() }, "Stop") : null)
        : el("div", { class: "row" }, el("button", { class: "main", disabled: !char || !!char.missing().length || recording() || phone.receiving, onclick: () => build().catch(fail) }, phone.receiving ? "Receiving phone video…" : motion ? "Build again" : "Build motion"), motion ? el("button", { onclick: () => go("clean") }, "Go to clean up") : null)) : null];
}
const saveBody = () => { try { localStorage.setItem("mocap:body", JSON.stringify({ height: opt.height, leg: opt.leg, mode: opt.mode, fingers: opt.fingers })); } catch { /* storage unavailable */ } };
const select = (label: string, val: number, opts: [number, string][], fn: (v: number) => void) => el("select", { "aria-label": label, onchange: (e: Event) => fn(+(e.target as HTMLSelectElement).value) }, ...opts.map(([v, s]) => el("option", { value: v, selected: v === val }, s)));
const num = (label: string, val: number | string, min: number, max: number, fn: (v: number) => void) => el("label", { class: "field" }, label, el("input", { type: "number", min, max, value: String(val), onchange: (e: Event) => { const i = e.target as HTMLInputElement, x = parseFloat(i.value); fn(Number.isFinite(x) ? Math.min(max, Math.max(min, x)) : 0); } }));
function setBusy(label: string | null, f = 0, stop?: AbortController) { const was = busy; busy = label ? { label, f, stop } : null; const b = $<HTMLProgressElement>("#busybar"); if (was && busy && b) { b.value = f; $("#busytext").textContent = label; } else draw(); }

// ---------- solving ----------
const worker = new Worker(new URL("./solve.worker.ts", import.meta.url), { type: "module" }); let jobId = 0;
function solve(vs: Track[], px: number[], leg: number, on: (f: number) => void) {
  const id = ++jobId; return new Promise<SolveDone>((ok, no) => { const h = (e: MessageEvent) => { const d = e.data; if (d.id !== id) return; if (d.progress) return on(d.progress); worker.removeEventListener("message", h); d.done ? ok(d.done) : no(new Error(d.error)); }; worker.addEventListener("message", h); worker.postMessage({ id, views: vs, px, f0: vs.map(() => 1420), leg }); });
}
/** Hand corrections shift a point, fading over nearby frames and bridging between corrections. */
function applyEdits(o: Track, edits: Edit[]): Track {
  if (!edits.length) return o; const uv = o.uv.slice(), conf = o.conf.slice();
  for (const k of new Set(edits.map(e => e.k))) { const E = edits.filter(e => e.k === k).sort((a, b) => a.f - b.f);
    for (let f = 0; f < o.n; f++) { const j = E.findIndex(e => e.f >= f), b = j < 0 ? null : E[j], a = j < 0 ? E[E.length - 1] : E[j - 1] ?? null; let du = 0, dv = 0, w = 0;
      if (b?.f === f) { du = b.du; dv = b.dv; w = 1; } else if (a && b && b.f - a.f <= 30) { const x = (f - a.f) / (b.f - a.f); du = a.du * (1 - x) + b.du * x; dv = a.dv * (1 - x) + b.dv * x; w = .8; } else for (const e of [a, b]) if (e) { const x = 1 - Math.abs(f - e.f) / 7; if (x > w) { w = x; du = e.du * x; dv = e.dv * x; } }
      if (w > 0) { const i = f * K + k; uv[i * 2] += du; uv[i * 2 + 1] += dv; conf[i] = Math.max(conf[i], w === 1 ? 3 : w); } } }
  return { ...o, uv, conf };
}
const seenIn = (v: View) => withKnuckles(v.track!, fingersOn() ? v.hands : undefined);
async function build() {
  const stop = new AbortController; if (stream) stopCamera();
  try {
    for (const [i, v] of views.entries()) if (!v.track || (fingersOn() && !v.hands)) { const l = `Tracking video ${i + 1} of ${views.length}: `; setBusy(`${l}loading`, 0, stop); const r = await trackVideo(v.video, f => setBusy(`${l}${Math.round(f * 100)}%`, f, stop), stop.signal, fingersOn(), v.track); v.track = r.track; v.hands = r.hands ?? v.hands; }
    const ref = views[0];
    for (const v of views.slice(1)) if (v.role === "same" && !v.sync) { setBusy(`Lining up ${v.name}`, .5); const near = ref.session && ref.session === v.session ? (ref.startedAt! - v.startedAt!) / 1000 * FPS : undefined; let s = await syncByAudio(ref.blob, v.blob); if (s !== null && near !== undefined && Math.abs(s - near) > 12) s = null;
      if (s === null && near !== undefined) { v.sync = { frames: syncByMotion(ref.track!, v.track!, near, ref.hands, v.hands), how: "clock" }; continue; } v.sync = s !== null ? { frames: s, how: "sound" } : { frames: syncByMotion(ref.track!, v.track!, undefined, ref.hands, v.hands), how: "movement" }; }
    opt.neutral = 0; await resolve(true); range = { from: 0, to: motion!.n - 1 }; t = 0; $("#timeline").hidden = false; setBusy(null); go("clean");
  } finally { setBusy(null); }
}
async function resolve(first = false) {
  const ref = views[0].track!, n = ref.n; setBusy("Building the 3D motion", .05);
  try {
    for (const [i, v] of views.entries()) { if (i === 0) v.map = Float32Array.from({ length: n }, (_, f) => f); else if (v.role === "same") v.map = Float32Array.from({ length: n }, (_, f) => f + v.sync!.frames + v.nudge); else if (first || !v.map) v.map = warp(ref, v.track!); v.obs = applyEdits(resample(seenIn(v), v.map), v.edits); }
    // parts this mode ignores shouldn't pull on the solution; the hips stay, because the torso is measured from them
    const use = trackedPoints(modeById(opt.mode)), mute = () => { for (const v of views) for (let i = 0; i < v.obs!.conf.length; i++) { const k = i % K; if (!use.has(k) && k !== I.hipL && k !== I.hipR) v.obs!.conf[i] = Math.min(v.obs!.conf[i], .05); } };
    const run = async () => { mute(); const d = await solve(views.map(v => v.obs!), views.map((v, i) => i && v.role === "repeat" ? 25 : 10), legM(), f => setBusy("Building the 3D motion", f)); joints = d.joints; cams = d.cams; };
    await run();
    if (first && views.some((v, i) => i && v.role === "repeat")) for (let pass = 0; pass < 2; pass++) { views.forEach((v, i) => { if (i && v.role === "repeat") { v.map = refine(v, i); v.obs = applyEdits(resample(seenIn(v), v.map), v.edits); } }); await run(); }
    measure(); remotion();
  } finally { setBusy(null); }
}
function project(i: number, f: number, k: number): [number, number] {
  const c = cams!.subarray(i * 8, i * 8 + 8), o = (f * K + k) * 3, p = new THREE.Vector3().fromArray(joints!, o), w = new THREE.Vector3(c[0], c[1], c[2]), a = w.length(); if (a > 1e-9) p.applyAxisAngle(w.divideScalar(a), a); const z = Math.max(.2, p.z + c[5]), F = Math.exp(c[6]); return [F * (p.x + c[3]) / z, F * (p.y + c[4]) / z];
}
/** Second look at a repeated take's timing: match its video against the solved motion as seen from its own camera. */
function refine(v: View, i: number) {
  const n = v.map!.length, R = 12, S = 2 * R + 1, cost = new Float32Array(n * S), ks = NAMES.map((s, k) => /^(el|wr|kn|an|sh)/.test(s) ? k : -1).filter(k => k >= 0), tr = v.track!;
  for (let f = 0; f < n; f++) { const P = ks.map(k => project(i, f, k)); for (let s = 0; s < S; s++) { const u = Math.min(tr.n - 1, Math.max(0, Math.round(v.map![f] + (s - R) / 2))); let c = 0; ks.forEach((k, j) => { const o = (u * K + k) * 2; c += Math.min(120, Math.hypot(P[j][0] - tr.uv[o], P[j][1] - tr.uv[o + 1])) * tr.conf[u * K + k]; }); cost[f * S + s] = c / ks.length + Math.abs(s - R) * .15; } }
  // smoothest cheap path through the shifts (Viterbi)
  const D = cost.slice(), back = new Int8Array(n * S); for (let f = 1; f < n; f++) for (let s = 0; s < S; s++) { let b = Infinity, a = 0; for (let q = Math.max(0, s - 2); q <= Math.min(S - 1, s + 2); q++) { const c = D[(f - 1) * S + q] + Math.abs(q - s) * 3; if (c < b) { b = c; a = q; } } D[f * S + s] += b; back[f * S + s] = a; }
  let s = 0; for (let q = 1; q < S; q++) if (D[(n - 1) * S + q] < D[(n - 1) * S + s]) s = q; const m = new Float32Array(n); for (let f = n - 1; f >= 0; f--) { m[f] = v.map![f] + (s - R) / 2; s = back[f * S + s]; }
  const g = gauss(m, 1, 3); for (let f = 1; f < n; f++) g[f] = Math.max(g[f], g[f - 1]); return g;
}
/** Share of body joints per frame that no camera saw well, or where the cameras disagree. */
function measure() {
  const n = views[0].track!.n, ks = NAMES.map((s, k) => /^(sh|el|wr|hip|kn|an)/.test(s) ? k : -1).filter(k => k >= 0 && trackedPoints(modeById(opt.mode)).has(k)); quality = new Float32Array(n);
  for (let f = 0; f < n; f++) { let bad = 0; for (const k of ks) { let seen = 0, err = 0; views.forEach((v, i) => { const c = Math.min(1, v.obs!.conf[f * K + k]); seen = Math.max(seen, c); if (c > .6 && !(i && v.role === "repeat")) { const [x, y] = project(i, f, k); err = Math.max(err, Math.hypot(x - v.obs!.uv[(f * K + k) * 2], y - v.obs!.uv[(f * K + k) * 2 + 1])); } }); if (seen < .5 || err > 40) bad++; } quality[f] = bad / ks.length; }
}
function remotion() { if (!joints) return; motion = toMotion(joints, { pitch: opt.pitch * Math.PI / 180, roll: opt.roll * Math.PI / 180 }); { const mode = modeById(opt.mode); motion = applyMode(motion, mode, needsNeutral(mode) ? Neutral.around(motion, opt.neutral) : null); } motion = smoothMotion(motion, opt.smooth); if (fingersOn()) { const vs = views.filter(v => v.hands && v.map).map(v => ({ hands: v.hands!, map: v.map!, weight: v.role === "repeat" ? .5 : 1 })); if (vs.length) motion.fingers = fuseHands(vs, motion.n, opt.smooth); } rebake(); }
function rebake() { if (!motion || !char || char.missing().length) return; const r = char.bake(motion, { pins, holds, lockFeet: opt.lockFeet, inPlace: opt.inPlace, from: 0, to: motion.n - 1 }); baked = r.baked; short = r.short; char.show(baked, t); strip(); }

// ---------- clean up ----------
const canvases = new Map<number, HTMLCanvasElement>(); let drag: { v: View; k: number; u: number; w: number } | null = null, resolveTimer = 0;
const later = () => { clearTimeout(resolveTimer); resolveTimer = window.setTimeout(() => resolve().catch(fail), 250); };
function viewCard(v: View, i: number) {
  const c = el("canvas", { class: "edit" }); canvases.set(v.id, c);
  const at = (e: PointerEvent) => { const r = c.getBoundingClientRect(), W = v.video.videoWidth, H = v.video.videoHeight, s = Math.min(r.width / W, r.height / H), q = 1920 / Math.max(W, H); return { u: ((e.clientX - r.left - r.width / 2) / s) * q, w: ((e.clientY - r.top - r.height / 2) / s) * q, near: 20 / s * q }; };
  c.addEventListener("pointerdown", e => { if (busy) return; pause(); const p = at(e), f = Math.round(t); let best = -1, bd = p.near; for (let k = 0; k < K; k++) { const d = Math.hypot(v.obs!.uv[(f * K + k) * 2] - p.u, v.obs!.uv[(f * K + k) * 2 + 1] - p.w); if (d < bd) { bd = d; best = k; } } if (best >= 0) { drag = { v, k: best, u: p.u, w: p.w }; c.setPointerCapture(e.pointerId); hint(LABEL(best)); } });
  c.addEventListener("pointermove", e => { if (drag?.v !== v) return; const p = at(e); drag.u = p.u; drag.w = p.w; paintViews(); });
  c.addEventListener("pointerup", () => { if (drag?.v !== v) return; const { k, u, w } = drag, f = Math.round(t), old = v.edits.find(x => x.k === k && x.f === f), o = (f * K + k) * 2, du = u - v.obs!.uv[o], dv = w - v.obs!.uv[o + 1]; drag = null; hint(null); if (Math.hypot(du, dv) < 2) return; if (old) { old.du += du; old.dv += dv; } else { const raw = resample(seenIn(v), v.map!).uv; v.edits.push({ k, f, du: u - raw[o], dv: w - raw[o + 1] }); } later(); });
  return el("div", { class: "view" }, el("div", { class: "screen" }, v.video, c), el("div", { class: "bar" }, el("b", { title: v.name }, v.name),
    i && v.role === "same" ? el("small", {}, v.sync!.how === "clock" ? "Lined up by clock and movement" : `Lined up by ${v.sync!.how}`) : i ? el("small", {}, "Repeated take") : null, i && v.role === "same" ? el("span", { class: "row" }, el("button", { "aria-label": "Shift one frame earlier", onclick: () => { v.nudge--; later(); draw(); } }, "−"), el("small", {}, `${v.nudge > 0 ? "+" : ""}${v.nudge} frames`), el("button", { "aria-label": "Shift one frame later", onclick: () => { v.nudge++; later(); draw(); } }, "+")) : null,
    v.edits.length ? el("button", { class: "link push", onclick: () => { v.edits = []; later(); draw(); } }, `Undo ${v.edits.length} ${v.edits.length === 1 ? "fix" : "fixes"}`) : null));
}
const slider = (label: string, val: number, min: number, max: number, st: number, unit: string, fn: (v: number) => void) => { const o = el("output", {}, `${val}${unit}`); return el("label", { class: "field" }, el("span", {}, label, " ", o), el("input", { type: "range", min, max, step: st, value: String(val), oninput: (e: Event) => { const x = +(e.target as HTMLInputElement).value; o.textContent = `${x}${unit}`; }, onchange: (e: Event) => fn(+(e.target as HTMLInputElement).value) })); };
const check = (label: string, val: boolean, fn: (v: boolean) => void, disabled = false) => el("label", { class: "check" }, el("input", { type: "checkbox", checked: val, disabled, onchange: (e: Event) => fn((e.target as HTMLInputElement).checked) }), label);
const PIN_NAMES: Record<PinJoint, string> = { handR: "Right hand", handL: "Left hand", hips: "Hips", footR: "Right foot", footL: "Left foot" };
const needMotion = () => [el("div", { class: "empty" }, el("p", {}, "No motion yet. Record or add a video first."), el("button", { class: "main", onclick: () => go("capture") }, "Go to capture"))];
const time = (f: number) => `${(f / FPS).toFixed(2)} s`;
let newPose: HandPose = "grip";
const poseSelect = (label: string, val: HandPose, fn: (p: HandPose) => void) => el("select", { "aria-label": label, onchange: (e: Event) => fn((e.target as HTMLSelectElement).value as HandPose) }, ...Object.entries(HAND_POSES).map(([k, v]) => el("option", { value: k, selected: k === val }, v.label)));
/** A new hand pose lasts as long as that hand's pin, if it is pinned now. */
function addHold(side: Side) { const f = Math.round(t), p = pins.find(x => x.joint === `hand${side}` && f >= x.from && f <= x.to); holds.push({ id: uid++, side, pose: newPose, from: p?.from ?? f, to: p?.to ?? Math.min(motion!.n - 1, f + 15), ease: 8 }); rebake(); draw(); }
function addPin(j: PinJoint) { const f = Math.round(t), at = char!.map[j]!.getWorldPosition(new THREE.Vector3); pins.push({ id: uid, joint: j, from: f, to: Math.min(motion!.n - 1, f + 15), at, ease: 8 }); onPin = uid++; propOn = null; rebake(); draw(); }
function cleanStep() {
  if (!motion) return needMotion(); const rough = quality.reduce((s, q) => s + (q > .15 ? 1 : 0), 0);
  return [el("div", { class: "stack" }, el("h2", {}, "Clean up"), el("p", { class: "soft" }, rough ? `${time(rough)} of this motion was hard to see. It's marked in amber and red on the timeline.` : "The cameras saw every main joint clearly."),
    el("div", { class: "row" }, rough ? el("button", { onclick: nextRough }, "Next rough spot") : null, el("button", { class: "main", onclick: () => go("export") }, "Next: export"))),
    busy ? el("div", { class: "stack" }, el("p", { id: "busytext" }, busy.label), el("progress", { id: "busybar", max: 1, value: busy.f })) : null,
    el("div", { class: "stack" }, el("p", { class: "soft" }, "If a dot is off your body, pause and drag it into place. Nearby frames follow."), ...views.map(viewCard), check("Show the solved skeleton in white", showSolved, v => { showSolved = v; paintViews(); })),
    el("section", { class: "block" }, el("h3", {}, "Contact pins"), el("p", { class: "soft" }, "Hold a hand, foot or the hips on an exact spot, such as a door handle or a seat."),
      el("div", { class: "row" }, el("select", { id: "pinjoint", "aria-label": "Body part to pin" }, ...Object.entries(PIN_NAMES).map(([k, v]) => el("option", { value: k }, v))), el("button", { onclick: () => addPin($<HTMLSelectElement>("#pinjoint").value as PinJoint) }, "Pin from this moment")),
      ...pins.map(p => el("div", { class: `pin${p.id === onPin ? " on" : ""}` }, el("div", { class: "row" }, el("b", {}, PIN_NAMES[p.joint]), el("small", {}, `${time(p.from)} to ${time(p.to)}`), (short.get(p.id) ?? 0) > .02 ? el("small", { class: "bad" }, `${Math.round(short.get(p.id)! * 100)} cm out of reach`) : null, el("button", { class: "link push", onclick: () => { pins = pins.filter(x => x !== p); if (onPin === p.id) onPin = null; rebake(); draw(); } }, "Remove")),
        el("div", { class: "row" }, el("button", { "aria-pressed": p.id === onPin, onclick: () => { onPin = onPin === p.id ? null : p.id; propOn = null; draw(); } }, "Move target"), el("button", { onclick: () => { p.from = Math.min(Math.round(t), p.to); rebake(); draw(); } }, "Start here"), el("button", { onclick: () => { p.to = Math.max(Math.round(t), p.from); rebake(); draw(); } }, "End here"), vp.props.children.length ? el("button", { onclick: () => { hint("Click the spot on the prop."); vp.onSurface = q => { p.at.copy(q); vp.onSurface = null; hint(null); rebake(); draw(); }; } }, "Pick on prop") : null))),
      ...char?.hasFingers() ? [el("h3", {}, "Hand poses"), el("p", { class: "soft" }, "Set the fingers for part of the clip, such as a grip while a hand is pinned to a handle."),
        el("div", { class: "row" }, el("select", { id: "holdside", "aria-label": "Which hand" }, el("option", { value: "R" }, "Right hand"), el("option", { value: "L" }, "Left hand")), poseSelect("New hand pose", newPose, p => { newPose = p; }), el("button", { onclick: () => addHold($<HTMLSelectElement>("#holdside").value as Side) }, "Add hand pose")),
        ...holds.map(h => el("div", { class: "pin" }, el("div", { class: "row" }, el("b", {}, h.side === "L" ? "Left hand" : "Right hand"), el("small", {}, `${time(h.from)} to ${time(h.to)}`), el("button", { class: "link push", onclick: () => { holds = holds.filter(x => x !== h); rebake(); draw(); } }, "Remove")),
          el("div", { class: "row" }, poseSelect("Hand pose", h.pose, p => { h.pose = p; rebake(); }), el("button", { onclick: () => { h.from = Math.min(Math.round(t), h.to); rebake(); draw(); } }, "Start here"), el("button", { onclick: () => { h.to = Math.max(Math.round(t), h.from); rebake(); draw(); } }, "End here"))))] : [],
      el("h3", {}, "Props"), el("div", { class: "row" }, fileButton("Add a prop (.glb)", ".glb", f => addProp(f[0]).catch(fail)), el("small", {}, "For placing pins. Not exported.")),
      ...vp.props.children.map(o => el("div", { class: `pin${o === propOn ? " on" : ""}` }, el("div", { class: "row" }, el("b", {}, o.name), el("button", { class: "link push", onclick: () => { if (propOn === o) propOn = null; vp.props.remove(o); draw(); } }, "Remove")), el("div", { class: "row" }, ...(["translate", "rotate"] as const).map(m => el("button", { "aria-pressed": propOn === o && vp.gizmo.mode === m, onclick: () => { propOn = o; onPin = null; vp.gizmo.setMode(m); draw(); } }, m === "translate" ? "Move" : "Turn")), num("Size (%)", Math.round(o.scale.x * 100), 1, 10000, v => { o.scale.setScalar((v || 100) / 100); }))))),
    el("section", { class: "block" }, el("h3", {}, "Motion"), modePicker(), slider("Smoothing", opt.smooth, 0, 4, .5, "", v => { opt.smooth = v; remotion(); }), check("Keep planted feet still", opt.lockFeet, v => { opt.lockFeet = v; rebake(); }), check("Stay in one place", opt.inPlace, v => { opt.inPlace = v; rebake(); }),
      slider("Head up or down", opt.head, -30, 30, 1, "°", v => { opt.head = v; char!.headTilt = v * Math.PI / 180; rebake(); }), slider("Lean forward or back", opt.pitch, -20, 20, .5, "°", v => { opt.pitch = v; remotion(); }), slider("Lean left or right", opt.roll, -20, 20, .5, "°", v => { opt.roll = v; remotion(); }))];
}
async function addProp(f: File) { const g = await new GLTFLoader().parseAsync(await f.arrayBuffer(), ""), o = new THREE.Group; o.add(g.scene); o.name = f.name; const b = new THREE.Box3().setFromObject(o), s = b.getSize(new THREE.Vector3), m = Math.max(s.x, s.y, s.z); g.scene.position.y -= b.min.y; if (m > 30) o.scale.setScalar(m > 1000 ? .001 : .01); o.position.set(1.2, 0, 0); vp.props.add(o); propOn = o; onPin = null; vp.gizmo.setMode("translate"); draw(); }
vp.onMoved = () => { const p = vp.pinPosition(), x = p && pins.find(q => q.id === p.id); if (x) { x.at.copy(p.at); rebake(); draw(); } };
function nextRough() { const n = quality.length, s = Math.round(t); let i = s; while (i < n && quality[i] > .15) i++; for (let c = 0; c < n; c++) { const f = (i + c) % n; if (quality[f] > .15) { pause(); return setTime(f); } } }

// ---------- export ----------
function exportStep() {
  if (!motion || !baked) return needMotion();
  return [el("h2", {}, "Export for your game"), el("section", { class: "stack" }, el("label", { class: "field" }, "Animation name", el("input", { type: "text", value: opt.clip, onchange: (e: Event) => { opt.clip = (e.target as HTMLInputElement).value.trim() || "Take 1"; } })),
    el("div", { class: "row" }, el("span", {}, `${time(range.from)} to ${time(range.to)}`), el("button", { onclick: () => { range.from = Math.min(Math.round(t), range.to - 1); strip(); draw(); } }, "Start here"), el("button", { onclick: () => { range.to = Math.max(Math.round(t), range.from + 1); strip(); draw(); } }, "End here"), el("button", { class: "link", onclick: () => { range = { from: 0, to: motion!.n - 1 }; strip(); draw(); } }, "Use all"))),
    el("section", { class: "block" }, check("Include the character", opt.keepMesh, v => { opt.keepMesh = v; draw(); }), opt.keepMesh ? check("Keep the file's existing animations", opt.keepClips, v => { opt.keepClips = v; }) : null, check("Move the start to the origin", opt.origin, v => { opt.origin = v; })),
    el("div", { class: "row" }, el("button", { class: "main", onclick: () => { try { const { blob, keys, full } = makeFile(); const a = el("a", { href: URL.createObjectURL(blob), download: `${opt.clip.replace(/[^\w-]+/g, "_")}.glb` }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); say(`Saved ${(blob.size / 1048576).toFixed(1)} MB. Kept ${Math.round(keys / full * 100)}% of keyframes.`); } catch (e) { fail(e); } } }, "Save GLB")), el("p", { class: "soft" }, "Works in Godot, Unity (with a glTF importer), Unreal and Blender.")];
}
function makeFile() {
  const c = char!, { baked: b } = c.bake(motion!, { pins, holds, lockFeet: opt.lockFeet, inPlace: opt.inPlace, from: range.from, to: range.to });
  if (opt.origin) { const P = c.map.hips!.parent!, w = P.localToWorld(new THREE.Vector3().fromArray(b.hips)), a = P.worldToLocal(new THREE.Vector3), s = P.worldToLocal(new THREE.Vector3(w.x, 0, w.z)).sub(a); for (let i = 0; i < b.hips.length; i++) b.hips[i] -= s.getComponent(i % 3); }
  const r = exportGLB(c, b, { name: opt.clip, keepMesh: opt.keepMesh, keepClips: opt.keepClips }); c.show(baked!, t); return r;
}

// ---------- drawing ----------
function paint(c: HTMLCanvasElement, v: HTMLVideoElement, uv: Float32Array | null, conf: Float32Array | null, solved: ((k: number) => [number, number]) | null, hands: { side: Side; uv: ArrayLike<number> }[] = []) {
  const r = c.getBoundingClientRect(), d = Math.min(2, devicePixelRatio), W = Math.round(r.width * d), H = Math.round(r.height * d); if (!W) return; if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const g = c.getContext("2d")!; g.clearRect(0, 0, W, H); if (!uv || !conf) return; const s = Math.min(W / v.videoWidth, H / v.videoHeight) * Math.max(v.videoWidth, v.videoHeight) / 1920, X = (x: number) => W / 2 + x * s, Y = (y: number) => H / 2 + y * s, col = (k: number) => k > 0 && NAMES[k].endsWith("L") ? "#4f9bff" : NAMES[k].endsWith("R") ? "#ff8a4c" : "#fff";
  const line = (p: (k: number) => [number, number], w: number, style: (a: number) => string) => { g.lineWidth = w * d; for (const [a, b] of LINKS) { const A = p(a), B = p(b); g.strokeStyle = style(a); g.beginPath(); g.moveTo(X(A[0]), Y(A[1])); g.lineTo(X(B[0]), Y(B[1])); g.stroke(); } };
  if (solved) line(solved, 1.5, () => "#ffffffd0"); else line(k => [uv[k * 2], uv[k * 2 + 1]], 2, col);
  for (const h of hands) { g.lineWidth = 1.5 * d; g.strokeStyle = h.side === "L" ? "#9cc6ff" : "#ffc09c"; g.beginPath(); for (let f = 0; f < 5; f++) { g.moveTo(X(h.uv[0]), Y(h.uv[1])); for (let j = 1 + f * 4; j < 5 + f * 4; j++) g.lineTo(X(h.uv[j * 2]), Y(h.uv[j * 2 + 1])); } g.stroke(); }
  for (let k = 0; k < K; k++) { g.globalAlpha = conf[k] < .5 ? .45 : 1; g.fillStyle = col(k); g.beginPath(); g.arc(X(uv[k * 2]), Y(uv[k * 2 + 1]), (conf[k] > 1 ? 6 : 4) * d, 0, 7); g.fill(); g.lineWidth = d; g.strokeStyle = "#11171a"; g.stroke(); } g.globalAlpha = 1;
}
function paintViews() {
  if (step !== "clean" || !motion) return; const f = Math.min(motion.n - 1, Math.round(t));
  views.forEach((v, i) => { const c = canvases.get(v.id); if (!c || !v.obs) return; const uv = v.obs.uv.slice(f * K * 2, (f + 1) * K * 2), cf = v.obs.conf.slice(f * K, (f + 1) * K); if (drag?.v === v) { uv[drag.k * 2] = drag.u; uv[drag.k * 2 + 1] = drag.w; cf[drag.k] = 3; } paint(c, v.video, uv, cf, showSolved && cams ? k => project(i, f, k) : null, handsIn(v, f)); });
}
function handsIn(v: View, f: number) { const h = v.hands, u = v.map ? Math.round(v.map[f]) : -1; if (!h || !fingersOn() || u < 0 || u >= h.n) return []; return SIDES.flatMap((side, i) => h.w[u * 2 + i] ? [{ side, uv: h.uv.subarray((u * 2 + i) * 42, (u * 2 + i + 1) * 42) }] : []); }
function strip() {
  const c = $<HTMLCanvasElement>("#strip"), w = c.clientWidth, h = 30, d = Math.min(2, devicePixelRatio), n = motion?.n ?? 0; if (!w || n < 2) return; c.width = w * d; c.height = h * d; const g = c.getContext("2d")!, x = (f: number) => f / (n - 1) * w; g.scale(d, d);
  for (let f = 0; f < n; f++) { g.fillStyle = quality[f] > .35 ? "#b3261e" : quality[f] > .15 ? "#d99a16" : "#a9b6bc"; g.fillRect(x(f), 0, w / n + .7, 8); }
  for (const q of motion!.feet) { g.fillStyle = q.side === "L" ? "#1f6fd6" : "#d2571f"; g.fillRect(x(q.from), q.side === "L" ? 11 : 16, Math.max(2, x(q.to) - x(q.from)), 3); }
  g.fillStyle = "#1b2327"; for (const p of pins) g.fillRect(x(p.from), 21, Math.max(3, x(p.to) - x(p.from)), 4); g.fillStyle = "#2e7d4f"; for (const q of holds) g.fillRect(x(q.from), 26, Math.max(3, x(q.to) - x(q.from)), 4); g.fillStyle = "#ffffffb8"; g.fillRect(0, 0, x(range.from), h); g.fillRect(x(range.to), 0, w - x(range.to), h);
}
function draw() {
  const y = side.scrollTop; canvases.clear(); side.replaceChildren(...({ character: characterStep, capture: captureStep, clean: cleanStep, export: exportStep }[step]() as Kid[]).filter((x): x is Node => !!x)); side.scrollTop = y;
  document.querySelectorAll<HTMLElement>("#steps button").forEach(b => b.dataset.step === step ? b.setAttribute("aria-current", "step") : b.removeAttribute("aria-current"));
  vp.onBone = step === "character" ? b => pick ? assign(pick, b) : say(`${b.userData.name ?? b.name}. Pick a body part in the list first to match it.`) : null; if (step !== "clean") { vp.onSurface = null; }
  vp.setPins(step === "clean" ? pins.map(p => ({ id: p.id, at: p.at, on: p.id === onPin })) : []); if (step === "clean" && propOn) vp.gizmo.attach(propOn); vp.props.visible = step === "clean" || step === "export";
  if (step === "clean" && !playing) syncVideos(); requestAnimationFrame(() => { paintViews(); strip(); });
}
function go(s: Step) { if (recording() || counting) return say("Stop recording first."); if (s !== step && step === "capture" && stream) stopCamera(); step = s; if (s === "capture" && phone.state === "live") void live(); hint(null); vp.showDots(s === "character"); $("#timeline").hidden = !motion || s === "character" || s === "capture"; if (s === "character" || s === "capture" || !baked) { pause(); if (char) { char.missing().length ? char.reset() : (char.prepare(), char.reset()); } } else char?.show(baked, t); draw(); side.scrollTop = 0; }

// ---------- playback ----------
function setTime(x: number) { t = Math.min((motion?.n ?? 1) - 1, Math.max(0, x)); $<HTMLInputElement>("#scrub").value = String(t); $("#clock").textContent = `${time(t)}`; if (baked && char && (step === "clean" || step === "export")) char.show(baked, t); if (!playing) syncVideos(); paintViews(); }
let seeking = false, again = false;
/** Show the exact video frame for the current time; scrubbing only ever queues one more seek. */
async function syncVideos() { if (step !== "clean" || !motion) return; if (seeking) { again = true; return; } seeking = true; do { again = false; const f = Math.min(motion.n - 1, Math.round(t)); await Promise.all(views.map(v => { v.video.pause(); return v.map ? seek(v.video, Math.min(v.video.duration - .001, Math.max(0, (v.map[f] + .5) / FPS))).catch(() => { /* next scrub retries */ }) : null; })); } while (again); seeking = false; paintViews(); }
function pause() { playing = false; $("#play").textContent = "Play"; views.forEach(v => v.video.pause()); }
function play() { if (!motion) return; if (t >= range.to - .5 || t < range.from) t = range.from; playing = true; $("#play").textContent = "Pause"; }
let prev = performance.now();
function frame(now: number) {
  requestAnimationFrame(frame); const dt = Math.min(.1, (now - prev) / 1000); prev = now;
  if (playing) { let x = t + dt * FPS; if (x > range.to) x = range.from; setTime(x); if (step === "clean") void syncVideos(); }
  if (recording()) { const r = $("#rectime"); if (r) r.textContent = `${((now - recT) / 1000).toFixed(1)} s`; } vp.render();
}
$("#play").onclick = () => { if (playing) { pause(); void syncVideos(); } else play(); };
$("#scrub").addEventListener("input", e => { pause(); setTime(+(e.target as HTMLInputElement).value); });
document.querySelectorAll<HTMLElement>("#steps button").forEach(b => { b.onclick = () => { if (busy) say(`${busy.label}. One moment.`); else go(b.dataset.step as Step); }; });
addEventListener("keydown", e => { if (!motion || (step !== "clean" && step !== "export") || (e.target as HTMLElement).matches("input:not([type=range]),select,button")) return; if (e.key === " ") { e.preventDefault(); $("#play").click(); } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); pause(); setTime(Math.round(t) + (e.key === "ArrowLeft" ? -1 : 1)); } });
addEventListener("resize", () => { strip(); paintViews(); });
addEventListener("beforeunload", e => { if (views.length) e.preventDefault(); });
addEventListener("dragover", e => { e.preventDefault(); document.body.classList.add("drop"); }); addEventListener("dragleave", e => { if (!e.relatedTarget) document.body.classList.remove("drop"); });
addEventListener("drop", e => { e.preventDefault(); document.body.classList.remove("drop"); if (busy) return; const f = [...e.dataTransfer?.files ?? []], g = f.find(x => /\.glb$/i.test(x.name)), vids = f.filter(x => x.type.startsWith("video/")); if (g) (step === "clean" ? addProp(g) : g.arrayBuffer().then(b => setCharacter(b, g.name))).catch(fail); if (vids.length) { go("capture"); void addViews(vids); } if (!g && !vids.length) say("Drop a .glb character or a video.", true); });
const setScrub = new MutationObserver(() => { $<HTMLInputElement>("#scrub").max = String((motion?.n ?? 1) - 1); setTime(t); }); setScrub.observe($("#timeline"), { attributes: true });
requestAnimationFrame(frame); go("character");
fetch(new URL("characters/mannequin.glb", document.baseURI)).then(r => r.arrayBuffer()).then(b => setCharacter(b, "Mannequin (sample)")).catch(fail);
// lets the automated tests read results; nothing leaves the page
Object.assign(window, { __mocap: { get motion() { return motion; }, get joints() { return joints; }, get baked() { return baked; }, get char() { return char; }, get views() { return views; }, get pins() { return pins; }, get holds() { return holds; }, get liveHands() { return liveHands; }, fingersOn, get short() { return short; }, get step() { return step; }, get busy() { return !!busy; }, get t() { return t; }, phone, get fuser() { return fuser; }, seen, setTime, makeFile, vp, opt, I, legM } });
