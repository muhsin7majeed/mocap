import type { HandLandmarker } from "@mediapipe/tasks-vision";
import { Vector3 } from "three";
import { FPS, I, K, gauss, median, type Track } from "./keypoints";
/**
 * Fingers. Each hand is 20 angles: five fingers (thumb first) by [spread, knuckle, middle joint, end joint], in radians.
 * Angles, not positions, so they carry over to hands of any size. For the thumb the first two say where its base points.
 */
export type Side = "L" | "R";
export const SIDES = ["L", "R"] as const, FINGERS = ["thumb", "index", "middle", "ring", "little"] as const, HA = 20, HP = 21;
const RAD = Math.PI / 180, clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const RANGE = [[[-10, 75], [-25, 70], [0, 65], [0, 85]], [[-22, 22], [-25, 95], [0, 115], [0, 85]]];
export const HAND_POSES = {
  relaxed: { label: "Relaxed", deg: [[30, 22, 14, 14], [4, 18, 24, 12], [1, 22, 28, 14], [-3, 26, 30, 15], [-7, 28, 30, 15]] },
  open: { label: "Open", deg: [[45, 10, 4, 4], [8, 0, 4, 2], [1, 0, 4, 2], [-6, 0, 4, 2], [-14, 0, 4, 2]] },
  fist: { label: "Fist", deg: [[12, 32, 42, 60], [1, 80, 98, 55], [0, 82, 100, 55], [-1, 84, 98, 55], [-2, 84, 95, 55]] },
  grip: { label: "Grip", deg: [[14, 44, 26, 32], [3, 52, 62, 34], [1, 54, 64, 36], [-1, 56, 64, 36], [-4, 58, 60, 36]] },
  point: { label: "Point", deg: [[12, 32, 42, 58], [2, 4, 6, 4], [0, 78, 95, 52], [-1, 82, 96, 52], [-2, 82, 92, 52]] },
  pinch: { label: "Pinch", deg: [[20, 44, 14, 22], [2, 46, 48, 24], [0, 34, 40, 20], [-3, 30, 34, 18], [-8, 26, 30, 16]] },
} satisfies Record<string, { label: string; deg: number[][] }>;
export type HandPose = keyof typeof HAND_POSES;
const POSE_RAD = Object.fromEntries(Object.entries(HAND_POSES).map(([k, v]) => [k, Float32Array.from(v.deg.flat(), x => x * RAD)])) as Record<HandPose, Float32Array>;
export interface Hold { id: number; side: Side; pose: HandPose; from: number; to: number; ease: number }
/** Finger angles of a whole clip, per hand; null when that hand was never seen. */
export type Fingers = Record<Side, Float32Array | null>;

/** Forward (wrist to knuckles), sideways (towards the index finger) and out of the palm. */
export function handAxes(wrist: Vector3, index: Vector3, little: Vector3, side: Side) {
  const f = index.clone().add(little).multiplyScalar(.5).sub(wrist).normalize(), s = index.clone().sub(little); s.addScaledVector(f, -s.dot(f)).normalize();
  return { f, s, m: new Vector3().crossVectors(s, f).multiplyScalar(side === "R" ? 1 : -1) };
}
/** Angles of one finger from its three bone directions. */
export function fingerAngles(finger: number, a: Vector3, b: Vector3, c: Vector3, ax: ReturnType<typeof handAxes>): number[] {
  const asin = (x: number) => Math.asin(clamp(x, -1, 1)); return [asin(a.dot(ax.s)), finger ? Math.atan2(a.dot(ax.m), a.dot(ax.f)) : asin(a.dot(ax.m)), a.angleTo(b), b.angleTo(c)];
}
export function anglesFrom(p: ArrayLike<number>, side: Side): Float32Array {
  const at = (i: number) => new Vector3(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]), ax = handAxes(at(0), at(5), at(17), side), out = new Float32Array(HA), d = (i: number) => at(i + 1).sub(at(i)).normalize();
  for (let g = 0; g < 5; g++) { const b = 1 + g * 4; fingerAngles(g, d(b), d(b + 1), d(b + 2), ax).forEach((x, j) => { const [lo, hi] = RANGE[g ? 1 : 0][j]; out[g * 4 + j] = clamp(x, lo * RAD, hi * RAD); }); }
  return out;
}

// ---------- finding hands ----------
/** One hand in one image: 21 image points (same units as Track), finger angles, and knuckle offsets from the wrist in metres. */
export interface HandSeen { uv: Float32Array; a: Float32Array; index: number[]; little: number[]; w: number }
export interface Body { uv: Float32Array; conf: Float32Array; m3d: Float32Array }
const crop = document.createElement("canvas"); crop.width = crop.height = 320; const cg = crop.getContext("2d", { willReadFrequently: false })!;
/**
 * The body tracker says where each wrist is, which settles whose hand is whose. Close hands are found in the whole
 * picture; small ones only in an enlarged cut-out. A result must match the expected side and sit on that wrist:
 * a hand read as the wrong side comes out with its fingers bent backwards.
 */
export function findHands(det: HandLandmarker, v: HTMLVideoElement, b: Body, thorough: boolean, only?: Side): Partial<Record<Side, HandSeen>> {
  const w = v.videoWidth, h = v.videoHeight, q = Math.max(w, h) / 1920, px = (k: number) => [b.uv[k * 2] * q + w / 2, b.uv[k * 2 + 1] * q + h / 2], per = (i: number, j: number) => { const A = px(i), B = px(j); return Math.hypot(A[0] - B[0], A[1] - B[1]) / Math.max(.05, Math.hypot(b.m3d[i * 3] - b.m3d[j * 3], b.m3d[i * 3 + 1] - b.m3d[j * 3 + 1])); };
  const scale = Math.max(per(I.shL, I.shR), per(I.shL, I.hipL)), unit = .1 * scale, near = unit * 1.8 / Math.max(w, h) * 192 > 14, out: Partial<Record<Side, HandSeen>> = {}; // the detector looks at a 192-pixel picture
  type Found = { uv: number[]; p: number[]; s: number; lab: string };
  const look = (src: TexImageSource, x0: number, y0: number, sx: number, sy: number): Found[] => { const r = det.detect(src as HTMLCanvasElement); return r.landmarks.map((l, i) => ({ uv: l.flatMap(o => [x0 + o.x * sx, y0 + o.y * sy]), p: r.worldLandmarks[i].flatMap(o => [o.x, o.y, o.z]), s: r.handedness[i][0].score, lab: r.handedness[i][0].categoryName[0] })); };
  const all = near ? look(v, 0, 0, w, h) : [];
  for (const side of SIDES) {
    if (only && only !== side && !near) continue; const wr = px(I[`wr${side}`]), ot = px(I[side === "L" ? "wrR" : "wrL"]), ix = px(I[`ix${side}`]), pk = px(I[`pk${side}`]); if (wr[0] < 0 || wr[1] < 0 || wr[0] > w || wr[1] > h) continue;
    const list = all.slice(); if (thorough || !near) for (const k of thorough ? [3, 4.5] : [4]) { const sz = Math.max(unit * k, 40), x0 = (ix[0] + pk[0]) / 2 - sz / 2, y0 = (ix[1] + pk[1]) / 2 - sz / 2; cg.fillStyle = "#777"; cg.fillRect(0, 0, 320, 320); cg.drawImage(v, x0, y0, sz, sz, 0, 0, 320, 320); list.push(...look(crop, x0, y0, sz, sz)); }
    let best: Found | null = null, bs = -Infinity; for (const f of list) { const d = Math.hypot(f.uv[0] - wr[0], f.uv[1] - wr[1]), e = Math.hypot(f.uv[0] - ot[0], f.uv[1] - ot[1]); if (f.lab !== side || d > e || d > 1.6 * unit) continue; const s = f.s - .15 * d / unit; if (s > bs) { bs = s; best = f; } }
    if (best) { const p = best.p, rel = (i: number) => [0, 1, 2].map(c => p[i * 3 + c] - p[c]); out[side] = { uv: Float32Array.from(best.uv, (x, i) => (x - (i % 2 ? h : w) / 2) / q), a: anglesFrom(p, side), index: rel(5), little: rel(17), w: best.s }; }
  }
  return out;
}

// ---------- recordings ----------
/** Hands of one video: angles and image points per frame and side; w is 0 where a hand wasn't found. */
export interface HandTrack { n: number; a: Float32Array; uv: Float32Array; w: Float32Array }
export const emptyHands = (n: number): HandTrack => ({ n, a: new Float32Array(n * 2 * HA), uv: new Float32Array(n * 2 * HP * 2), w: new Float32Array(n * 2) });
export function putHands(t: HandTrack, f: number, s: Partial<Record<Side, HandSeen>>) { SIDES.forEach((d, i) => { const h = s[d], o = f * 2 + i; if (h) { t.a.set(h.a, o * HA); t.uv.set(h.uv, o * HP * 2); t.w[o] = h.w; } }); }
/** The hand model places the knuckles better than the body model does, which fixes how the wrist turns. */
export function withKnuckles(t: Track, h: HandTrack | undefined): Track {
  if (!h) return t; const uv = t.uv.slice(), conf = t.conf.slice();
  for (let f = 0; f < t.n; f++) SIDES.forEach((d, i) => { const o = f * 2 + i; if (!h.w[o]) return; for (const [k, j] of [[I[`ix${d}`], 5], [I[`pk${d}`], 17]]) { const a = (f * K + k) * 2, b = (o * HP + j) * 2; uv[a] = h.uv[b]; uv[a + 1] = h.uv[b + 1]; conf[f * K + k] = Math.max(conf[f * K + k], .9 * h.w[o]); } });
  return { ...t, uv, conf };
}
/** Merge every video's view of the fingers, drop glitches, bridge short gaps, and relax the hand through long ones. */
export function fuseHands(views: { hands: HandTrack; map: Float32Array; weight: number }[], n: number, smooth: number): Fingers {
  const one = (i: number) => {
    const raw = new Float32Array(n * HA), seen = new Float32Array(n);
    for (let f = 0; f < n; f++) for (const v of views) { const u = Math.round(v.map[f]); if (u < 0 || u >= v.hands.n) continue; const o = u * 2 + i, w = v.hands.w[o] ** 2 * v.weight; if (!w) continue; seen[f] += w; for (let j = 0; j < HA; j++) raw[f * HA + j] += w * v.hands.a[o * HA + j]; }
    for (let f = 0; f < n; f++) if (seen[f]) for (let j = 0; j < HA; j++) raw[f * HA + j] /= seen[f];
    const ok: number[] = [], mid = new Float32Array(n * HA);
    for (let f = 0; f < n; f++) { const near = []; for (let u = Math.max(0, f - 3); u <= Math.min(n - 1, f + 3); u++) if (seen[u]) near.push(u); if (!seen[f] || near.length < 3) continue; ok.push(f); for (let j = 0; j < HA; j++) mid[f * HA + j] = median(near.map(u => raw[u * HA + j])); }
    if (ok.length < Math.max(4, n * .04)) return null;
    const rest = POSE_RAD.relaxed, out = new Float32Array(n * HA), FADE = FPS / 2; let q = 0;
    for (let f = 0; f < n; f++) {
      while (q < ok.length && ok[q] < f) q++; const b = ok[q] as number | undefined, a = ok[q - 1] as number | undefined; if (b === f) { out.set(mid.subarray(f * HA, (f + 1) * HA), f * HA); continue; }
      const gap = a !== undefined && b !== undefined && b - a <= FPS, wa = a === undefined ? 0 : gap ? (b! - f) / (b! - a) : Math.max(0, 1 - (f - a) / FADE), wb = b === undefined ? 0 : gap ? 1 - wa : Math.max(0, 1 - (b - f) / FADE), t = Math.max(1, wa + wb);
      for (let j = 0; j < HA; j++) out[f * HA + j] = ((a === undefined ? 0 : wa * mid[a * HA + j]) + (b === undefined ? 0 : wb * mid[b * HA + j])) / t + Math.max(0, 1 - wa - wb) * rest[j];
    }
    return gauss(out, HA, 1 + smooth * .6);
  };
  return { L: one(0), R: one(1) };
}
/** Finger angles at one frame with the placed hand poses blended in. Null leaves the character's fingers as modelled. */
export function handAt(f: Fingers | undefined, holds: Hold[], side: Side, t: number, weight: (h: Hold, t: number) => number): Float32Array | null {
  const track = f?.[side], mine = holds.filter(h => h.side === side); if (!track && !mine.length) return null;
  const out = track ? track.slice(t * HA, (t + 1) * HA) : POSE_RAD.relaxed.slice(); for (const h of mine) { const w = weight(h, t); if (w > 0) for (let j = 0; j < HA; j++) out[j] += (POSE_RAD[h.pose][j] - out[j]) * w; } return out;
}

// ---------- live ----------
/** Live fingers: smoothed, and easing to a relaxed hand when it can't be seen. */
export class LiveHands {
  private s: Record<Side, { x: Float32Array; at: number; seen: number } | null> = { L: null, R: null };
  see(side: Side, h: HandSeen, now: number) { const c = this.s[side]; if (!c) { this.s[side] = { x: h.a.slice(), at: now, seen: now }; return; } const dt = clamp((now - c.seen) / 1000, .01, .5); for (let j = 0; j < HA; j++) { const d = h.a[j] - c.x[j], k = 1 - Math.exp(-dt * (7 + 14 * Math.abs(d))); c.x[j] += d * k; } c.seen = c.at = now; }
  get(now: number): Fingers { const one = (d: Side) => { const c = this.s[d]; if (!c) return POSE_RAD.relaxed.slice(); if (now - c.seen > 500) { const k = 1 - Math.exp(-(now - c.at) / 300); for (let j = 0; j < HA; j++) c.x[j] += (POSE_RAD.relaxed[j] - c.x[j]) * k; } c.at = now; return c.x.slice(); }; return { L: one("L"), R: one("R") }; }
}
