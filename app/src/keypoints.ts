/** The 23 tracked body points, in solver order, and where each lives in MediaPipe's 33 landmarks. */
export const K = 23, FPS = 30;
export const NAMES = ["nose", "earL", "earR", "shL", "elL", "wrL", "ixL", "pkL", "hipL", "knL", "anL", "toeL", "heelL",
  "shR", "elR", "wrR", "ixR", "pkR", "hipR", "knR", "anR", "toeR", "heelR"] as const;
export type KP = (typeof NAMES)[number];
export const I = Object.fromEntries(NAMES.map((n, i) => [n, i])) as Record<KP, number>;
export const FROM_MP = [0, 7, 8, 11, 13, 15, 19, 17, 23, 25, 27, 31, 29, 12, 14, 16, 20, 18, 24, 26, 28, 32, 30];
export const LINKS: [number, number][] = [[3, 4], [4, 5], [5, 6], [5, 7], [6, 7], [8, 9], [9, 10], [10, 12], [12, 11], [10, 11],
  [13, 14], [14, 15], [15, 16], [15, 17], [16, 17], [18, 19], [19, 20], [20, 22], [22, 21], [20, 21], [3, 13], [8, 18], [3, 8], [13, 18], [0, 1], [0, 2]];
export const LABEL = (k: number) => {
  const n = NAMES[k], side = n.endsWith("L") ? "Left " : n.endsWith("R") ? "Right " : "";
  const base: Record<string, string> = { sh: "shoulder", el: "elbow", wr: "wrist", ix: "index knuckle", pk: "little knuckle", hip: "hip", kn: "knee", an: "ankle", toe: "toe", heel: "heel", ear: "ear", nose: "Nose" };
  return side + base[side ? n.slice(0, -1) : n];
};
/** One tracked video. Image points are centred and scaled so the long side spans 1920 units. */
export interface Track { n: number; uv: Float32Array; conf: Float32Array; m3d: Float32Array }
export const median = (a: ArrayLike<number>) => { const s = Float64Array.from(a).sort(); return s.length ? s[s.length >> 1] : 0; };
/** Gaussian smoothing over frames for interleaved data with `d` values per frame. */
export function gauss(a: Float32Array, d: number, sigma: number): Float32Array {
  if (sigma <= 0) return a.slice();
  const n = a.length / d, r = Math.ceil(sigma * 3), w = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma * sigma))), out = new Float32Array(a.length);
  const s = w.reduce((x, y) => x + y);
  for (let t = 0; t < n; t++) for (let i = -r; i <= r; i++) { const u = Math.min(n - 1, Math.max(0, t + i)), k = w[i + r] / s; for (let c = 0; c < d; c++) out[t * d + c] += k * a[u * d + c]; }
  return out;
}
