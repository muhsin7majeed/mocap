// Solver check against tracks whose true 3D motion is known.
import fs from "node:fs";
const fx = JSON.parse(fs.readFileSync(new URL("../../experiments/01-solver/out/fixture.json", import.meta.url)));
const K = 23, T = fx.T, { instance: { exports: w } } = await WebAssembly.instantiate(fs.readFileSync(new URL("../src/solver.wasm", import.meta.url)));
const put = a => { const p = w.alloc(a.length); new Float64Array(w.memory.buffer, p, a.length).set(a); return p; };
export function run(ids, f0) {
  const vs = ids.map(i => fx.views[i]), cat = f => vs.flatMap(f), t0 = performance.now();
  w.init(T, vs.length, put(cat(v => v.uv.map((x, i) => x - (i % 2 ? 540 : 960)))), put(cat(v => v.conf)), put(cat(v => v.m3d)), put(vs.map(() => 10)), put(f0), fx.leg);
  let prev = Infinity, n = 0; for (; n < 40; n++) { const c = w.step(); if (Math.abs(prev - c) < 1e-3 * c) break; prev = c; }
  return { X: new Float64Array(w.memory.buffer, w.joints(), T * K * 3).slice(), ms: performance.now() - t0, n, cost: prev };
}
// mean error after one rigid alignment, by brute Kabsch (Horn, power iteration)
export function err(X, G = fx.truth) {
  const N = T * K, m = a => [0, 1, 2].map(d => { let s = 0; for (let i = 0; i < N; i++) s += a[i * 3 + d]; return s / N; }), a = m(X), b = m(G), S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < N; i++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r][c] += (X[i * 3 + r] - a[r]) * (G[i * 3 + c] - b[c]);
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S, M = [[xx + yy + zz, yz - zy, zx - xz, xy - yx], [yz - zy, xx - yy - zz, xy + yx, zx + xz], [zx - xz, xy + yx, yy - xx - zz, yz + zy], [xy - yx, zx + xz, yz + zy, zz - xx - yy]];
  const sh = Math.max(...M.map(r => r.reduce((s, x) => s + Math.abs(x), 0))); let q = [1, .1, .2, .3];
  for (let i = 0; i < 3000; i++) { q = M.map((r, j) => r.reduce((s, x, k) => s + x * q[k], 0) + sh * q[j]); const l = Math.hypot(...q); q = q.map(x => x / l); }
  const [w_, x, y, z] = q, R = [[1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y)], [2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x)], [2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)]];
  let e = 0; for (let i = 0; i < N; i++) { const p = [0, 1, 2].map(d => X[i * 3 + d] - a[d]); e += Math.hypot(...R.map((r, d) => r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + b[d] - G[i * 3 + d])); } return e / N * 100;
}
if (process.argv[1]?.endsWith("solver.mjs")) { let bad = 0;
  for (const [name, ids, f, max] of [["1 camera", [0], [1470], 14], ["2 cameras", [0, 1], [1470, 1344], 4.5]]) { const r = run(ids, f), e = err(r.X); bad ||= !(e < max); console.log(`${name}: ${e.toFixed(2)} cm, ${r.n} steps, ${r.ms.toFixed(0)} ms, cost ${r.cost.toFixed(0)}`); }
  process.exit(bad ? 1 : 0); }
