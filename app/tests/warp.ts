// Timing of repeated takes against the known truth, with and without extra lead-in. Run: bun tests/warp.ts [grid]
import fs from "node:fs"; import { warp } from "../src/align"; import { K, type Track } from "../src/keypoints";
const O = new URL("../../experiments/01-solver/out/", import.meta.url), fx = JSON.parse(fs.readFileSync(new URL("fixture.json", O), "utf8")), truth: number[][] = JSON.parse(fs.readFileSync(new URL("true_maps.json", O), "utf8"));
const tr = (i: number): Track => ({ n: fx.T, uv: Float32Array.from(fx.views[i].uv), conf: Float32Array.from(fx.views[i].conf), m3d: Float32Array.from(fx.views[i].m3d) }), F = K * 3;
const lead = (t: Track, p: number): Track => { const m = new Float32Array((t.n + p) * F); for (let i = 0; i < p; i++) m.set(t.m3d.subarray(0, F), i * F); m.set(t.m3d, p * F); return { ...t, n: t.n + p, m3d: m }; };
const cut = (t: Track, a: number): Track => ({ ...t, n: t.n - a, m3d: t.m3d.slice(a * F) });
const err = (m: Float32Array, t: number[], o: number, from = 0) => { let s = 0, n = 0; for (let i = from; i < t.length; i++) { s += Math.abs(m[i] - t[i] - o); n++; } return s / n; };
const all = (sk?: number, sl?: number) => [2, 3].flatMap((v, i) => [err(warp(tr(0), tr(v), sk, sl), truth[i], 0), err(warp(tr(0), lead(tr(v), 45), sk, sl), truth[i], 45, 20), err(warp(tr(0), cut(tr(v), 12), sk, sl), truth[i], -12, 20)]);
if (process.argv[2]) for (const sk of [.01, .03, .06, .1, .15, .2]) for (const sl of [.02, .05, .1, .2]) { const r = all(sk, sl); console.log(sk, sl, r.map(x => x.toFixed(1)).join(" "), "| mean", (r.reduce((a, b) => a + b) / 6).toFixed(2)); }
else { const r = all(); console.log("take timing error, frames:", r.map(x => x.toFixed(1)).join(" ")); process.exit(Math.max(...r) < 7 ? 0 : 1); }
