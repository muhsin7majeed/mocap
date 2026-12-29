import { I, K } from "./keypoints";
/** Combines two live cameras. Each sees sideways and vertical position well but depth poorly, so once the
 *  angle between them is known, each fills in the other's weak direction. The angle is learned as you move. */
export class Fuser {
  private S = new Float64Array(9); private q = [1, .01, .02, .03]; seen = 0;
  add(a: Float32Array, ca: Float32Array, b: Float32Array, cb: Float32Array): Float32Array {
    const A = centred(a), B = centred(b), S = this.S; for (let i = 0; i < 9; i++) S[i] *= .985;
    for (let k = 0; k < K; k++) { const w = Math.min(ca[k], cb[k]) ** 2; for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r * 3 + c] += w * B[k * 3 + r] * A[k * 3 + c]; } this.seen++;
    // Horn's method: the best rotation from b's axes to a's is the top eigenvector of this matrix
    const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = S, M = [[xx + yy + zz, yz - zy, zx - xz, xy - yx], [yz - zy, xx - yy - zz, xy + yx, zx + xz], [zx - xz, xy + yx, yy - xx - zz, yz + zy], [xy - yx, zx + xz, yz + zy, zz - xx - yy]], sh = Math.max(...M.map(r => r.reduce((s, x) => s + Math.abs(x), 0))) || 1;
    let q = this.q; for (let i = 0; i < (this.seen < 5 ? 300 : 40); i++) { q = M.map((r, j) => r[0] * q[0] + r[1] * q[1] + r[2] * q[2] + r[3] * q[3] + sh * q[j]); const l = Math.hypot(...q); q = q.map(x => x / l); } this.q = q;
    const [w, x, y, z] = q, R = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], n = [R[2], R[5], R[8]], out = new Float32Array(K * 3), DEPTH = .85;
    for (let k = 0; k < K; k++) {
      const p = [A[k * 3], A[k * 3 + 1], A[k * 3 + 2]], u = [B[k * 3], B[k * 3 + 1], B[k * 3 + 2]], v = [0, 1, 2].map(r => R[r * 3] * u[0] + R[r * 3 + 1] * u[1] + R[r * 3 + 2] * u[2]), wa = Math.max(.05, ca[k]) ** 2, wb = Math.max(.05, cb[k]) ** 2, d = [0, 0, 1];
      // weight = identity minus most of each camera's own viewing direction
      const m = [0, 1, 2].flatMap(r => [0, 1, 2].map(c => (r === c ? wa + wb : 0) - DEPTH * (wa * d[r] * d[c] + wb * n[r] * n[c]))), pa = p[2], vb = n[0] * v[0] + n[1] * v[1] + n[2] * v[2], h = [0, 1, 2].map(r => wa * (p[r] - DEPTH * d[r] * pa) + wb * (v[r] - DEPTH * n[r] * vb));
      const det = (e: number[]) => e[0] * (e[4] * e[8] - e[5] * e[7]) - e[1] * (e[3] * e[8] - e[5] * e[6]) + e[2] * (e[3] * e[7] - e[4] * e[6]), D = det(m); for (let c = 0; c < 3; c++) { const e = m.slice(); e[c] = h[0]; e[3 + c] = h[1]; e[6 + c] = h[2]; out[k * 3 + c] = det(e) / D; }
    }
    return out;
  }
  /** Degrees between the two cameras. */
  get angle() { const w = Math.min(1, Math.abs(this.q[0])); return 2 * Math.acos(w) * 180 / Math.PI; }
}
function centred(a: Float32Array) {
  const o = a.slice(), h = [0, 1, 2].map(d => (a[I.hipL * 3 + d] + a[I.hipR * 3 + d]) / 2), len = (i: number, j: number) => Math.hypot(a[i * 3] - a[j * 3], a[i * 3 + 1] - a[j * 3 + 1], a[i * 3 + 2] - a[j * 3 + 2]);
  const s = 1.65 / Math.max(.3, len(I.hipL, I.knL) + len(I.knL, I.anL) + len(I.hipR, I.knR) + len(I.knR, I.anR)); for (let i = 0; i < o.length; i++) o[i] = (o[i] - h[i % 3]) * s; return o;
}
