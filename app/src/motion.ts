import { Matrix4, Quaternion, Vector3 } from "three";
import { FPS, I, K, gauss, median } from "./keypoints";
import type { Fingers } from "./hands";
export interface Contact { side: "L" | "R"; from: number; to: number }
/** Captured motion in a y-up world, metres, floor at 0, starting at the origin and facing +z. */
export interface Motion { n: number; p: Float32Array; ankle: number; leg: number; feet: Contact[]; /** legs come from a base pose, so feet stay planted whatever the settings */ held?: boolean; /** finger angles, when fingers are tracked */ fingers?: Fingers }
const v = (a: Float32Array, t: number, k: number, o = new Vector3()) => o.fromArray(a, (t * K + k) * 3);
const mid = (a: Float32Array, t: number, i: number, j: number) => v(a, t, i).add(v(a, t, j)).multiplyScalar(.5);

function footStill(p: Float32Array, n: number, side: "L" | "R", limit: number) {
  const an = I[`an${side}`], heel = I[`heel${side}`], toe = I[`toe${side}`], out: boolean[] = [];
  for (let t = 0; t < n; t++) { const a = Math.max(0, t - 2), b = Math.min(n - 1, t + 2), dt = Math.max(1, b - a) / FPS; out.push(Math.min(v(p, a, an).distanceTo(v(p, b, an)), v(p, a, heel).distanceTo(v(p, b, heel)) * .6 + v(p, a, toe).distanceTo(v(p, b, toe)) * .6) / dt < limit); }
  return out;
}
/** Which way is up: standing posture gives a first guess, resting feet refine it. */
function findUp(p: Float32Array, n: number) {
  const up = new Vector3(), d = new Vector3(); let w = 0;
  for (let t = 0; t < n; t++) {
    const an = mid(p, t, I.anL, I.anR), hip = mid(p, t, I.hipL, I.hipR), sh = mid(p, t, I.shL, I.shR);
    const legs = hip.clone().sub(an).normalize(), torso = sh.clone().sub(hip).normalize(), straight = legs.dot(torso);
    const knee = Math.min(...(["L", "R"] as const).map(s => v(p, t, I[`kn${s}`]).sub(v(p, t, I[`hip${s}`])).normalize().dot(v(p, t, I[`an${s}`]).sub(v(p, t, I[`kn${s}`])).normalize())));
    if (straight > .96 && knee > .93) { up.add(d.copy(sh).sub(an).normalize()); w++; }
  }
  if (w < 5) up.set(0, 1, 0); up.normalize();
  const pts: Vector3[] = [];
  for (const s of ["L", "R"] as const) footStill(p, n, s, .2).forEach((q, t) => q && pts.push(v(p, t, I[`heel${s}`]), v(p, t, I[`toe${s}`])));
  if (pts.length < 20) return up;
  // least-squares plane through resting feet, solved as a small tilt of `up`, pulled towards `up`
  const x = new Vector3(1, 0, 0).addScaledVector(up, -up.x).normalize(), z = new Vector3().crossVectors(x, up);
  for (let it = 0, keep = pts; it < 4; it++) {
    const c = keep.reduce((s, q) => s.add(q), new Vector3()).divideScalar(keep.length); let a = 0, b = 0, e = 0, f = 0, g = 0;
    for (const q of keep) { const r = d.copy(q).sub(c), X = r.dot(x), Z = r.dot(z), Y = r.dot(up); a += X * X; b += X * Z; e += Z * Z; f += X * Y; g += Z * Y; }
    const k = keep.length * .015; a += k; e += k; const det = a * e - b * b, sx = (f * e - g * b) / det, sz = (g * a - f * b) / det, nrm = up.clone().addScaledVector(x, -sx).addScaledVector(z, -sz).normalize();
    if (it === 3) return nrm.angleTo(up) < .35 ? nrm : up;
    const h = keep.map(q => Math.abs(q.clone().sub(c).dot(nrm))), lim = Math.max(.02, median(h) * 2.5); const next = keep.filter((_, i) => h[i] < lim); if (next.length > 12) keep = next;
  }
  return up;
}
export function intervals(on: boolean[], min: number): [number, number][] {
  const out: [number, number][] = []; let s = -1;
  for (let i = 0; i <= on.length; i++) if (on[i] && s < 0) s = i; else if (!on[i] && s >= 0) { if (out.length && s - out[out.length - 1][1] <= 3) out[out.length - 1][1] = i - 1; else out.push([s, i - 1]); s = -1; }
  return out.filter(([a, b]) => b - a + 1 >= min);
}
/** Solver output (first camera's axes: x right, y down, z away) to a stage-ready motion. */
export function toMotion(X: Float32Array, tilt: { pitch: number; roll: number }): Motion {
  const n = X.length / K / 3, p = X.slice(); for (let i = 0; i < p.length; i += 3) { p[i + 1] *= -1; p[i + 2] *= -1; }
  const up = findUp(p, n), left = new Vector3(), q = new Quaternion().setFromUnitVectors(up, new Vector3(0, 1, 0)), tmp = new Vector3();
  q.premultiply(new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), tilt.pitch)).premultiply(new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), tilt.roll));
  for (let t = 0; t < Math.min(n, 10); t++) left.add(v(p, t, I.hipL).sub(v(p, t, I.hipR))).add(v(p, t, I.shL).sub(v(p, t, I.shR)));
  left.applyQuaternion(q); q.premultiply(new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), Math.atan2(left.z, left.x)));
  const o = mid(p, 0, I.hipL, I.hipR).applyQuaternion(q);
  for (let i = 0; i < n * K; i++) tmp.fromArray(p, i * 3).applyQuaternion(q).sub(o).toArray(p, i * 3);
  const still = { L: footStill(p, n, "L", .25), R: footStill(p, n, "R", .25) }, hs: number[] = [], as: number[] = [];
  for (const s of ["L", "R"] as const) still[s].forEach((on, t) => { if (on) { hs.push(Math.min(p[(t * K + I[`heel${s}`]) * 3 + 1], p[(t * K + I[`toe${s}`]) * 3 + 1])); as.push(p[(t * K + I[`an${s}`]) * 3 + 1]); } });
  if (hs.length < 5) for (let t = 0; t < n; t++) for (const s of ["L", "R"] as const) { hs.push(p[(t * K + I[`heel${s}`]) * 3 + 1]); as.push(p[(t * K + I[`an${s}`]) * 3 + 1]); }
  const floor = median(hs), ankle = median(as) - floor; for (let i = 1; i < p.length; i += 3) p[i] -= floor;
  const feet = (["L", "R"] as const).flatMap(side => intervals(still[side].map((s, t) => s && Math.abs(p[(t * K + I[`an${side}`]) * 3 + 1] - ankle) < .09), 5).map(([from, to]) => ({ side, from, to })));
  const leg = median(Array.from({ length: n }, (_, t) => (["L", "R"] as const).reduce((s, d) => s + v(p, t, I[`hip${d}`]).distanceTo(v(p, t, I[`kn${d}`])) + v(p, t, I[`kn${d}`]).distanceTo(v(p, t, I[`an${d}`])), 0) / 2));
  return { n, p, ankle, leg, feet };
}
export const smoothMotion = (m: Motion, s: number): Motion => ({ ...m, p: gauss(m.p, K * 3, s) });
/** One live frame: tracker's own 3D guess, upright, hips at a fixed height. */
export function liveMotion(m3d: Float32Array, legTarget: number): Motion {
  const p = m3d.slice(); for (let i = 0; i < p.length; i += 3) { p[i + 1] *= -1; p[i + 2] *= -1; }
  const leg = (["L", "R"] as const).reduce((s, d) => s + v(p, 0, I[`hip${d}`]).distanceTo(v(p, 0, I[`kn${d}`])) + v(p, 0, I[`kn${d}`]).distanceTo(v(p, 0, I[`an${d}`])), 0) / 2, k = legTarget / Math.max(leg, .2);
  for (let i = 0; i < p.length; i++) p[i] *= k;
  const low = Math.min(...["heelL", "toeL", "heelR", "toeR"].map(n => p[I[n as keyof typeof I] * 3 + 1])); for (let i = 1; i < p.length; i += 3) p[i] -= low;
  return { n: 1, p, ankle: .08, leg: legTarget, feet: [] };
}
export const basis = (x: Vector3, hint: Vector3) => { const X = x.clone().normalize(), Z = hint.clone().addScaledVector(X, -hint.dot(X)).normalize(); return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(X, new Vector3().crossVectors(Z, X), Z)); };
