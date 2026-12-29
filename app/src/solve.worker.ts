import wasmUrl from "./solver.wasm?url";
import { K, type Track } from "./keypoints";
export interface SolveJob { id: number; views: Track[]; px: number[]; f0: number[]; leg: number }
export interface SolveDone { id: number; joints: Float32Array; cams: Float64Array }
type Ex = { memory: WebAssembly.Memory; alloc(n: number): number; init(...a: number[]): void; step(): number; joints(): number; cameras(): number };
const post = self.postMessage as (m: unknown) => void;
self.onmessage = async (e: MessageEvent<SolveJob>) => {
  const { id, views, px, f0, leg } = e.data;
  try {
    // a fresh instance per run returns all memory afterwards
    const w = (await WebAssembly.instantiate(await (await fetch(wasmUrl)).arrayBuffer())).instance.exports as unknown as Ex;
    const T = views[0].n, put = (a: ArrayLike<number>[]) => { const p = w.alloc(a.reduce((s, x) => s + x.length, 0)); let o = p; for (const x of a) { new Float64Array(w.memory.buffer, o, x.length).set(x); o += x.length * 8; } return p; };
    w.init(T, views.length, put(views.map(v => v.uv)), put(views.map(v => v.conf)), put(views.map(v => v.m3d)), put([px]), put([f0]), leg);
    let prev = Infinity;
    for (let i = 0; i < 40; i++) { const c = w.step(); post({ id, progress: Math.min(.98, (i + 1) / 14) }); if (!(Math.abs(prev - c) > 1e-3 * c)) break; prev = c; }
    const joints = Float32Array.from(new Float64Array(w.memory.buffer, w.joints(), T * K * 3)), cams = new Float64Array(w.memory.buffer, w.cameras(), views.length * 8).slice();
    if (!joints.every(Number.isFinite)) throw new Error("The solver couldn't find a consistent motion in these videos.");
    post({ id, done: { id, joints, cams } satisfies SolveDone });
  } catch (err) { post({ id, error: (err as Error).message }); }
};
