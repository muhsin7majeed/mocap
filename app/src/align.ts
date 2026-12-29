import { FPS, I, K, gauss, type Track } from "./keypoints";
/** Joint-to-joint distances look the same from every angle, so they can line videos up in time. */
const PAIRS = [["wrL", "shL"], ["wrR", "shR"], ["wrL", "hipL"], ["wrR", "hipR"], ["anL", "hipL"], ["anR", "hipR"], ["knL", "shL"], ["knR", "shR"],
  ["anL", "anR"], ["knL", "knR"], ["wrL", "wrR"], ["wrL", "knL"], ["wrR", "knR"], ["nose", "knL"], ["nose", "knR"]].map(p => p.map(n => I[n as keyof typeof I]));
const D = PAIRS.length;
function features(t: Track) {
  const f = new Float32Array(t.n * D);
  for (let i = 0; i < t.n; i++) PAIRS.forEach(([a, b], j) => { const A = (i * K + a) * 3, B = (i * K + b) * 3; f[i * D + j] = Math.hypot(t.m3d[A] - t.m3d[B], t.m3d[A + 1] - t.m3d[B + 1], t.m3d[A + 2] - t.m3d[B + 2]); });
  return gauss(f, D, 2);
}
/** Frame offset o so that b[t+o] matches a[t], from body motion. `near` limits the search around a known estimate. */
export function syncByMotion(a: Track, b: Track, near?: number): number {
  const A = features(a), B = features(b);
  const score = (o: number) => {
    let s = 0, n = 0;
    for (let t = 1; t < a.n; t++) { const u = t + o; if (u < 1 || u >= b.n) continue; n++; for (let j = 0; j < D; j++) s += Math.abs(A[t * D + j] - B[u * D + j]) + 4 * Math.abs(A[t * D + j] - A[(t - 1) * D + j] - B[u * D + j] + B[(u - 1) * D + j]); }
    return n < Math.min(a.n, b.n) * .4 ? Infinity : s / n;
  };
  let best = 0, bs = Infinity;
  const lo = near === undefined ? -a.n : Math.round(near) - 8, hi = near === undefined ? b.n : Math.round(near) + 8; best = Math.round(near ?? 0);
  for (let o = lo; o <= hi; o++) { const s = score(o); if (s < bs) { bs = s; best = o; } }
  const l = score(best - 1), r = score(best + 1), q = l + r - 2 * bs;
  return best + (Number.isFinite(q) && q > 1e-9 ? Math.max(-.5, Math.min(.5, (l - r) / (2 * q))) : 0);
}
/** Same offset from sound (a clap, or the recorder's beep). Null when there is no clear match. */
export async function syncByAudio(a: Blob, b: Blob): Promise<number | null> {
  const R = 200, ctx = new OfflineAudioContext(1, 1, 16000);
  const env = async (f: Blob) => {
    const buf = await ctx.decodeAudioData(await f.arrayBuffer()), x = buf.getChannelData(0), h = Math.floor(buf.sampleRate / R), e = new Float32Array(Math.floor(x.length / h));
    for (let i = 0; i < e.length; i++) { let s = 0; for (let j = 0; j < h; j++) s += x[i * h + j] ** 2; e[i] = Math.log(1e-5 + Math.sqrt(s / h)); }
    const d = new Float32Array(e.length); for (let i = 2; i < e.length; i++) d[i] = Math.max(0, e[i] - e[i - 2] - .25); return d;
  };
  try {
    const [A, B] = [await env(a), await env(b)]; let best = 0, bs = 0, second = 0; const sc = new Map<number, number>();
    for (let o = -A.length; o < B.length; o++) { let s = 0; for (let i = Math.max(0, -o); i < A.length && i + o < B.length; i++) if (A[i]) s += A[i] * B[i + o]; sc.set(o, s); if (s > bs) { bs = s; best = o; } }
    for (const [o, s] of sc) if (Math.abs(o - best) > R * .08 && s > second) second = s;
    return bs > 1 && bs > second * 1.6 ? best / R * FPS : null;
  } catch { return null; }
}
/** For a repeated take: which frame of b matches each frame of a (dynamic time warping, smoothed). */
export function warp(a: Track, b: Track, skip = .1, slack = .2): Float32Array {
  const A = features(a), B = features(b), n = a.n, m = b.n, W = m + 1, C = new Float32Array((n + 1) * W).fill(Infinity), step = new Uint8Array((n + 1) * W);
  C[0] = 0;
  // skipping lead-in or lead-out is allowed, so takes need not start together, but costs enough to not discard motion
  for (let j = 1; j <= m; j++) { C[j] = j * skip; step[j] = 2; }
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) {
    let c = 0; for (let k = 0; k < D; k++) c += (A[(i - 1) * D + k] - B[(j - 1) * D + k]) ** 2; c = Math.sqrt(c);
    const p = [C[(i - 1) * W + j - 1], C[(i - 1) * W + j] + slack, C[i * W + j - 1] + slack], s = p[0] <= p[1] && p[0] <= p[2] ? 0 : p[1] <= p[2] ? 1 : 2;
    C[i * W + j] = c + p[s]; step[i * W + j] = s;
  }
  let j = m, bs = Infinity; for (let q = 1; q <= m; q++) { const s = C[n * W + q] + (m - q) * skip; if (s < bs) { bs = s; j = q; } }
  const sum = new Float32Array(n), cnt = new Float32Array(n);
  for (let i = n; i > 0 && j > 0;) { sum[i - 1] += j - 1; cnt[i - 1]++; const s = step[i * W + j]; if (s !== 2) i--; if (s !== 1) j--; }
  let last = 0; const u = sum.map((s, i) => (last = cnt[i] ? s / cnt[i] : last)), g = gauss(u, 1, 4);
  for (let i = 1; i < n; i++) g[i] = Math.max(g[i], g[i - 1]);
  return g;
}
/** Resample a track at fractional frames; frames outside the video get zero confidence. */
export function resample(t: Track, map: Float32Array): Track {
  const n = map.length, o: Track = { n, uv: new Float32Array(n * K * 2), conf: new Float32Array(n * K), m3d: new Float32Array(n * K * 3) };
  for (let i = 0; i < n; i++) {
    const u = Math.min(t.n - 1, Math.max(0, map[i])), a = Math.min(t.n - 1, Math.floor(u)), b = Math.min(t.n - 1, a + 1), w = u - a, inside = map[i] > -.75 && map[i] < t.n - .25;
    const mix = (s: Float32Array, d: Float32Array, c: number) => { for (let k = 0; k < c; k++) d[i * c + k] = s[a * c + k] * (1 - w) + s[b * c + k] * w; };
    mix(t.uv, o.uv, K * 2); mix(t.m3d, o.m3d, K * 3); if (inside) mix(t.conf, o.conf, K);
  }
  return o;
}
