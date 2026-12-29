import * as THREE from "three";
import { FPS } from "./keypoints";
import type { Baked, Character } from "./rig";
/** Adds the animation to the original file byte for byte, so materials, textures and other clips are untouched. */
export function exportGLB(c: Character, b: Baked, o: { name: string; keepMesh: boolean; keepClips: boolean }): { blob: Blob; keys: number; full: number } {
  const dv = new DataView(c.source), jl = dv.getUint32(12, true), g = JSON.parse(new TextDecoder().decode(new Uint8Array(c.source, 20, jl)));
  const bo = 20 + jl; let bin = o.keepMesh && bo + 8 <= c.source.byteLength ? new Uint8Array(c.source, bo + 8, dv.getUint32(bo, true)) : new Uint8Array(0);
  const chunks: Uint8Array[] = [bin]; let size = bin.length; const pad = () => { const r = -size & 3; if (r) { chunks.push(new Uint8Array(r)); size += r; } };
  if (!o.keepMesh) { for (const k of ["meshes", "skins", "materials", "textures", "images", "samplers", "accessors", "bufferViews", "buffers", "animations", "extensionsUsed", "extensionsRequired", "extensions", "cameras"]) delete g[k]; for (const n of g.nodes) for (const k of ["mesh", "skin", "weights", "camera", "extensions"]) delete n[k]; }
  g.bufferViews ??= []; g.accessors ??= []; g.buffers ??= [{ byteLength: 0 }]; if (!o.keepClips) g.animations = []; g.animations ??= [];
  const acc = (a: Float32Array, type: string) => { pad(); g.bufferViews.push({ buffer: 0, byteOffset: size, byteLength: a.byteLength }); chunks.push(new Uint8Array(a.buffer, a.byteOffset, a.byteLength)); size += a.byteLength; const d = type === "SCALAR" ? 1 : type === "VEC3" ? 3 : 4; g.accessors.push({ bufferView: g.bufferViews.length - 1, componentType: 5126, count: a.length / d, type, ...(d === 1 ? { min: [a[0]], max: [a[a.length - 1]] } : {}) }); return g.accessors.length - 1; };
  const clip = { name: o.name, channels: [] as unknown[], samplers: [] as unknown[] }, node = (x: THREE.Object3D) => c.gltf.parser.associations.get(x as never)?.nodes as number | undefined;
  let keys = 0, full = 0;
  const add = (x: THREE.Object3D, path: string, data: Float32Array, d: 3 | 4, tol: number) => {
    const id = node(x); if (id === undefined) return; const n = g.nodes[id];
    if (n.matrix) { const p = new THREE.Vector3, q = new THREE.Quaternion, s = new THREE.Vector3; new THREE.Matrix4().fromArray(n.matrix).decompose(p, q, s); delete n.matrix; n.translation = p.toArray(); n.rotation = q.toArray(); n.scale = s.toArray(); }
    const k = reduce(data, d, tol), v = new Float32Array(k.length * d); k.forEach((f, i) => v.set(data.subarray(f * d, f * d + d), i * d)); keys += k.length; full += data.length / d;
    clip.samplers.push({ input: acc(Float32Array.from(k, f => f / FPS), "SCALAR"), output: acc(v, d === 3 ? "VEC3" : "VEC4"), interpolation: "LINEAR" }); clip.channels.push({ sampler: clip.samplers.length - 1, target: { node: id, path } });
  };
  b.bones.forEach((x, j) => { const a = new Float32Array(b.n * 4); for (let t = 0; t < b.n; t++) a.set(b.q.subarray((t * b.bones.length + j) * 4, (t * b.bones.length + j) * 4 + 4), t * 4); add(x, "rotation", a, 4, .0022); });
  const ws = c.map.hips!.parent!.getWorldScale(new THREE.Vector3).x || 1; add(c.map.hips!, "translation", b.hips, 3, .0007 / ws);
  // bones we don't drive (fingers, toes) are held in the skinning pose
  for (const x of c.bones) if (!b.bones.includes(x)) { const r = c.bindOf(x); add(x, "rotation", new Float32Array(r.q.toArray()), 4, 1); }
  g.animations.push(clip); pad(); g.buffers[0].byteLength = size; delete g.buffers[0].uri;
  let js = new TextEncoder().encode(JSON.stringify(g)); if (js.length & 3) { const p = new Uint8Array((js.length + 3) & ~3).fill(32); p.set(js); js = p; }
  const h = new DataView(new ArrayBuffer(20)), h2 = new DataView(new ArrayBuffer(8)); [0x46546c67, 2, 28 + js.length + size, js.length, 0x4e4f534a].forEach((x, i) => h.setUint32(i * 4, x, true)); h2.setUint32(0, size, true); h2.setUint32(4, 0x004e4942, true);
  return { blob: new Blob([h.buffer, js, h2.buffer, ...chunks] as BlobPart[], { type: "model/gltf-binary" }), keys, full };
}
/** Drop keyframes that straight-line interpolation already reproduces within the tolerance. */
export function reduce(a: Float32Array, d: number, tol: number): number[] {
  const n = a.length / d; if (n < 2) return [0]; const keep = new Set([0, n - 1]), stack = [[0, n - 1]];
  while (stack.length) { const [s, e] = stack.pop()!; let worst = tol, at = -1;
    for (let t = s + 1; t < e; t++) { const w = (t - s) / (e - s); let q = 0; for (let c = 0; c < d; c++) q += (a[s * d + c] * (1 - w) + a[e * d + c] * w - a[t * d + c]) ** 2; q = Math.sqrt(q); if (q > worst) { worst = q; at = t; } }
    if (at > 0) { keep.add(at); stack.push([s, at], [at, e]); } }
  const k = [...keep].sort((x, y) => x - y); return k.length === 2 && Array.from({ length: d }, (_, c) => Math.abs(a[c] - a[(n - 1) * d + c])).every(x => x < tol * .2) ? [0] : k;
}
