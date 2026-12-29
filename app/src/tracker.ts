import { FilesetResolver, PoseLandmarker, type PoseLandmarkerResult } from "@mediapipe/tasks-vision";
import { FPS, FROM_MP, K, type Track } from "./keypoints";

const base = new URL("./", document.baseURI).href;
// MediaPipe reports usage to Google by default. Answer those calls here so they never leave the page (the page's
// Content-Security-Policy also blocks every outside address, should a future version use another route).
const realFetch = window.fetch.bind(window);
window.fetch = (input, init) => new URL(input instanceof Request ? input.url : input, document.baseURI).origin === location.origin || /^(blob|data):/.test(String(input instanceof Request ? input.url : input)) ? realFetch(input, init) : Promise.resolve(new Response("{}", { status: 200 }));
const cache = new Map<string, Promise<PoseLandmarker>>();
let stamp = 0;
/** Loads a pose model from this site (never from the network at large). `full` is for live preview, `heavy` for recordings. */
/** Trackers remember the previous frame, so every live camera needs its own (`slot`). */
export function loadModel(kind: "full" | "heavy", slot = "") {
  let p = cache.get(kind + slot);
  if (!p) {
    p = (async () => {
      const files = await FilesetResolver.forVisionTasks(base + "wasm");
      const make = (delegate: "GPU" | "CPU") => PoseLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: `${base}models/pose_landmarker_${kind}.task`, delegate }, runningMode: "VIDEO", numPoses: 1 });
      try { return await make("GPU"); } catch (e) { console.warn("GPU tracking unavailable, using CPU", e); return make("CPU"); }
    })();
    p.catch(() => cache.delete(kind + slot)); cache.set(kind + slot, p);
  }
  return p;
}
export function readResult(r: PoseLandmarkerResult, w: number, h: number) {
  const P = r.landmarks[0], Q = r.worldLandmarks[0];
  if (!P) return null;
  const s = 1920 / Math.max(w, h), uv = new Float32Array(K * 2), conf = new Float32Array(K), m3d = new Float32Array(K * 3);
  FROM_MP.forEach((m, k) => {
    uv[k * 2] = (P[m].x - .5) * w * s; uv[k * 2 + 1] = (P[m].y - .5) * h * s;
    const inside = P[m].x > -.02 && P[m].x < 1.02 && P[m].y > -.02 && P[m].y < 1.02;
    conf[k] = Math.min(1, Math.max(.05, P[m].visibility ?? .5)) * (inside ? 1 : .2);
    m3d.set([Q[m].x, Q[m].y, Q[m].z], k * 3);
  });
  return { uv, conf, m3d };
}
export function detect(m: PoseLandmarker, v: HTMLVideoElement) {
  stamp = Math.max(stamp + 1, performance.now());
  return readResult(m.detectForVideo(v, stamp), v.videoWidth, v.videoHeight);
}
export function seek(v: HTMLVideoElement, t: number) {
  return new Promise<void>((ok, fail) => {
    if (Math.abs(v.currentTime - t) < 1e-4 && v.readyState >= 2 && !v.seeking) return ok();
    const done = () => { clearTimeout(to); v.removeEventListener("seeked", done); ok(); };
    const to = setTimeout(() => { v.removeEventListener("seeked", done); fail(new Error("The browser stopped reading this video. Reload the page and try again. If it keeps happening, turn off hardware acceleration in the browser's settings.")); }, 15000);
    v.addEventListener("seeked", done); v.currentTime = t;
  });
}
export async function openVideo(url: string) {
  const v = document.createElement("video"); v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = url;
  await new Promise<void>((ok, fail) => { v.onloadeddata = () => ok(); v.onerror = () => fail(new Error("This browser can't read that video. Try an MP4 (H.264) file.")); });
  if (!Number.isFinite(v.duration)) { // browser recordings have no length until read to the end
    await new Promise<void>(ok => { const f = () => { if (Number.isFinite(v.duration)) { v.removeEventListener("durationchange", f); ok(); } }; v.addEventListener("durationchange", f); v.currentTime = 1e7; });
    await new Promise(r => setTimeout(r, 50)); await seek(v, 0);
  }
  return v;
}
export async function trackVideo(v: HTMLVideoElement, onProgress: (f: number) => void, stop: AbortSignal): Promise<Track> {
  const m = await loadModel("heavy"), n = Math.max(1, Math.round(v.duration * FPS));
  const out: Track = { n, uv: new Float32Array(n * K * 2), conf: new Float32Array(n * K), m3d: new Float32Array(n * K * 3) };
  let last: ReturnType<typeof readResult> = null, found = 0;
  v.pause();
  for (let i = 0; i < n; i++) {
    if (stop.aborted) throw new DOMException("Cancelled", "AbortError");
    await seek(v, Math.min((i + .5) / FPS, v.duration - .001));
    const r = detect(m, v);
    if (r) { found++; last = r; out.conf.set(r.conf, i * K); }
    if (last) { out.uv.set(last.uv, i * K * 2); out.m3d.set(last.m3d, i * K * 3); }
    onProgress((i + 1) / n);
  }
  if (found < n * .3) throw new Error("Couldn't find a person in most of this video. Check that your whole body is visible.");
  return out;
}
