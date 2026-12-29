import * as THREE from "three";
import { GLTFLoader, type GLTF } from "three/examples/jsm/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/examples/jsm/loaders/DRACOLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { I, K, gauss } from "./keypoints";
import { basis, type Motion } from "./motion";
import { slotsFor } from "./names";
import { FINGERS, SIDES, fingerAngles, handAt, handAxes, type Hold, type Side } from "./hands";

export type Slot = "hips" | "neck" | "head" | "chest" | `${"shoulder" | "upperArm" | "lowerArm" | "hand" | "thumb" | "index" | "middle" | "ring" | "little" | "upperLeg" | "lowerLeg" | "foot" | "toes"}${"L" | "R"}`;
export const SLOTS: { id: Slot; label: string; group: string; need: boolean }[] = [
  { id: "hips", label: "Hips", group: "Body", need: true }, { id: "chest", label: "Chest", group: "Body", need: false }, { id: "neck", label: "Neck", group: "Body", need: false }, { id: "head", label: "Head", group: "Body", need: true },
  ...(["L", "R"] as const).flatMap(s => ([["shoulder", "Collarbone", false], ["upperArm", "Upper arm", true], ["lowerArm", "Forearm", true], ["hand", "Hand", true], ["thumb", "Thumb base", false], ["index", "Index knuckle", false], ["middle", "Middle knuckle", false], ["ring", "Ring knuckle", false], ["little", "Little knuckle", false], ["upperLeg", "Thigh", true], ["lowerLeg", "Shin", true], ["foot", "Foot", true], ["toes", "Toes", false]] as const)
    .map(([id, label, need]) => ({ id: `${id}${s}` as Slot, label, group: s === "L" ? "Left side" : "Right side", need })))];
export type Mapping = Partial<Record<Slot, THREE.Object3D>>;
export type PinJoint = "handL" | "handR" | "footL" | "footR" | "hips";
export interface Pin { id: number; joint: PinJoint; from: number; to: number; at: THREE.Vector3; ease: number }
/** Baked animation: local rotations per bone, plus hip position. */
export interface Baked { n: number; bones: THREE.Object3D[]; q: Float32Array; hips: Float32Array }
const V = THREE.Vector3, Q = THREE.Quaternion, sides = ["L", "R"] as const;

export class Character {
  root = new THREE.Group(); bones: THREE.Object3D[] = []; map: Mapping = {}; height = 1.7; name: string;
  private bind = new Map<THREE.Object3D, { p: THREE.Vector3; q: THREE.Quaternion; s: THREE.Vector3 }>();
  loose = false; headTilt = 0; weight = new Map<THREE.Object3D, number>(); private rest: Rest | null = null; private live = new Map<string, THREE.Vector3>();
  constructor(public gltf: GLTF, public source: ArrayBuffer, name: string) {
    this.name = name; this.root.add(gltf.scene); this.collect(); this.toBind(); this.fit(); this.map = this.autoMap();
  }
  static async load(buf: ArrayBuffer, name: string) {
    if (new DataView(buf).getUint32(0, true) !== 0x46546c67) throw new Error("That isn't a GLB file. In Blender, export as glTF Binary (.glb).");
    const l = new GLTFLoader(), d = new DRACOLoader().setDecoderPath(new URL("draco/", document.baseURI).href); l.setDRACOLoader(d); l.setMeshoptDecoder(MeshoptDecoder);
    const g = await l.parseAsync(buf.slice(0), ""); d.dispose(); const c = new Character(g, buf, name);
    if (!c.bones.length) throw new Error("This model has no skeleton, so it can't be animated yet. Rig it first (Mixamo or Blender can do this).");
    return c;
  }
  private collect() {
    const seen = new Set<THREE.Object3D>();
    this.gltf.scene.traverse(o => {
      const m = o as THREE.SkinnedMesh; if (!m.isSkinnedMesh) return; m.frustumCulled = false;
      const ix = m.geometry.getAttribute("skinIndex"), w = m.geometry.getAttribute("skinWeight");
      for (let i = 0; i < ix.count; i++) for (let j = 0; j < 4; j++) { const b = m.skeleton.bones[ix.getComponent(i, j)]; if (b) this.weight.set(b, (this.weight.get(b) ?? 0) + w.getComponent(i, j)); }
      m.skeleton.bones.forEach(b => b && seen.add(b));
    });
    this.gltf.scene.traverse(o => { if (seen.has(o)) this.bones.push(o); }); // parents first
  }
  /** Return to the pose the mesh was skinned in; files often ship frozen in some animation frame. */
  private toBind() {
    const inv = new Map<THREE.Object3D, THREE.Matrix4>();
    this.gltf.scene.traverse(o => { const m = o as THREE.SkinnedMesh; if (m.isSkinnedMesh) m.skeleton.bones.forEach((b, i) => b && !inv.has(b) && inv.set(b, m.skeleton.boneInverses[i])); });
    for (const b of this.bones) {
      const pi = b.parent && inv.get(b.parent), bi = inv.get(b);
      if (pi && bi && Math.abs(bi.determinant()) > 1e-18) {
        const p = new V, q = new Q, s = new V; pi.clone().multiply(bi.clone().invert()).decompose(p, q, s);
        // A joint's offset from its parent is the same in every pose. If it isn't, the skinning data uses another scale or axis here: keep the node as it is.
        const same = (x: number, y: number) => Math.abs(x - y) <= .05 * Math.max(Math.abs(x), Math.abs(y)) + 1e-6;
        if (q.toArray().every(Number.isFinite) && p.distanceTo(b.position) <= .05 * p.length() + 1e-6 && same(s.x, b.scale.x) && same(s.y, b.scale.y)) { b.position.copy(p); b.quaternion.copy(q); }
      }
      this.bind.set(b, { p: b.position.clone(), q: b.quaternion.clone(), s: b.scale.clone() });
    }
  }
  reset() { for (const [b, r] of this.bind) { b.position.copy(r.p); b.quaternion.copy(r.q); b.scale.copy(r.s); } this.live.clear(); this.root.updateMatrixWorld(true); }
  /** Stand the model on the floor at a sensible height for display. The exported file keeps its own scale. */
  private fit() {
    this.root.position.set(0, 0, 0); this.root.scale.setScalar(1); this.root.quaternion.identity(); this.root.updateMatrixWorld(true);
    const b = this.box(), h = Math.max(b.max.y - b.min.y, 1e-6), k = h > 1.2 && h < 2.4 ? 1 : 1.7 / h; this.root.scale.setScalar(k); this.root.position.y = -b.min.y * k; this.height = h * k; this.root.updateMatrixWorld(true);
  }
  private box() {
    const b = new THREE.Box3(), p = new V;
    this.gltf.scene.traverse(o => { const m = o as THREE.SkinnedMesh; if (!m.isSkinnedMesh) return; const n = m.geometry.getAttribute("position").count, st = Math.max(1, Math.floor(n / 4000)); for (let i = 0; i < n; i += st) { m.getVertexPosition(i, p); b.expandByPoint(p.applyMatrix4(m.matrixWorld)); } });
    return b;
  }
  autoMap(): Mapping {
    const out: Mapping = {}, score = new Map<string, number>();
    for (const b of this.bones) {
      const raw = (b.userData.name ?? b.name) as string;
      for (const id of slotsFor(raw) as Slot[]) {
        if (!SLOTS.some(s => s.id === id)) continue;
        const sc = Math.log(1 + (this.weight.get(b) ?? 0)) + (/^DEF/.test(raw) ? 5 : 0) + b.children.length * .1 - raw.length * .01;
        const cur = out[id]; // some exporters duplicate every bone as its own child: the outer one moves the limb
        if (cur && id !== "chest" && isUnder(b, cur)) continue;
        if (sc > (score.get(id) ?? -Infinity)) { score.set(id, sc); out[id] = b; }
      }
    }
    // some rigs call the thigh just "leg": then the leg's child is the shin
    for (const s of sides) { const leg = out[`lowerLeg${s}`]; if (!out[`upperLeg${s}`] && leg) { const shin = this.bones.find(b => b !== leg && isUnder(b, leg) && slotsFor((b.userData.name ?? b.name) as string).includes(`lowerLeg${s}`)); if (shin) { out[`upperLeg${s}`] = leg; out[`lowerLeg${s}`] = shin; } } }
    // an ankle chain should hang together: a joint must sit below the one above it
    for (const s of sides) for (const [a, b] of [["upperArm", "lowerArm"], ["lowerArm", "hand"], ["upperLeg", "lowerLeg"], ["lowerLeg", "foot"]] as const) { const A = out[`${a}${s}`], B = out[`${b}${s}`]; if (A && B && !isUnder(B, A)) { delete out[`${b}${s}`]; this.loose = true; } }
    return out;
  }
  missing() { return SLOTS.filter(s => s.need && !this.map[s.id]); }
  setMap(m: Mapping) { this.map = m; this.rest = null; }
  prepare(): Rest {
    if (this.rest) return this.rest; this.reset(); this.fit();
    const m = this.map, P = (s: Slot) => m[s]!.getWorldPosition(new V);
    // turn the model to face +z, judging by its own hips and head
    const left = P("upperLegL").sub(P("upperLegR")).add(P("upperArmL").sub(P("upperArmR"))), up = new V(0, 1, 0), fwd = new V().crossVectors(left, up).normalize();
    this.root.quaternion.setFromAxisAngle(up, -Math.atan2(fwd.x, fwd.z)); this.root.updateMatrixWorld(true);
    const hm = P("upperLegL").add(P("upperLegR")).multiplyScalar(.5); this.root.position.x -= hm.x; this.root.position.z -= hm.z; this.root.updateMatrixWorld(true);
    const hipMid = P("upperLegL").add(P("upperLegR")).multiplyScalar(.5), shMid = P("upperArmL").add(P("upperArmR")).multiplyScalar(.5), trunk = shMid.clone().sub(hipMid);
    const R = { q: new Map<THREE.Object3D, THREE.Quaternion>(), frame: {} as Record<string, THREE.Quaternion>, hipMid, hipOff: P("hips").sub(hipMid), spine: [] as THREE.Object3D[], leg: 0, ankle: 0, hinge: {} as Record<string, THREE.Vector3>, fingers: { L: this.fingerChains("L"), R: this.fingerChains("R") } };
    for (const b of this.bones) R.q.set(b, b.getWorldQuaternion(new Q));
    const f = (id: string, x: THREE.Vector3, h: THREE.Vector3) => { R.frame[id] = basis(x, h).invert(); }, F = new V(0, 0, 1), Lx = new V(1, 0, 0);
    f("hips", P("upperLegL").sub(P("upperLegR")), trunk); f("chest", P("upperArmL").sub(P("upperArmR")), trunk); f("head", Lx, F);
    for (const s of sides) {
      const ua = P(`lowerArm${s}`).sub(P(`upperArm${s}`)), la = P(`hand${s}`).sub(P(`lowerArm${s}`)), ha = new V().crossVectors(ua, F).normalize();
      f("upperArm" + s, ua, ha); f("lowerArm" + s, la, ha); R.hinge["arm" + s] = ha;
      if (m[`index${s}`] && m[`little${s}`]) f("hand" + s, P(`index${s}`).add(P(`little${s}`)).multiplyScalar(.5).sub(P(`hand${s}`)), P(`index${s}`).sub(P(`little${s}`)));
      const ul = P(`lowerLeg${s}`).sub(P(`upperLeg${s}`)), ll = P(`foot${s}`).sub(P(`lowerLeg${s}`)); f("upperLeg" + s, ul, Lx); f("lowerLeg" + s, ll, Lx); R.hinge["leg" + s] = Lx;
      const toe = m[`toes${s}`] ? P(`toes${s}`).sub(P(`foot${s}`)).setY(0) : F.clone(); f("foot" + s, toe.length() > .01 && toe.z > 0 ? toe : F, Lx);
      R.leg += (ul.length() + ll.length()) / 2; R.ankle += P(`foot${s}`).y / 2;
    }
    for (let b = (m.neck ?? m.head)!.parent; b && b !== m.hips; b = b.parent) if (this.bones.includes(b)) R.spine.unshift(b);
    return this.rest = R as Rest;
  }
  /** Only knuckles are matched by hand; the joints beyond them follow from the skeleton. */
  private fingerChains(side: Side): HandRig | null {
    const P = (b: THREE.Object3D) => b.getWorldPosition(new V), m = this.map, hand = m[`hand${side}`], first = m[`index${side}`] ?? m[`middle${side}`], last = m[`little${side}`] ?? m[`ring${side}`]; if (!hand || !first || !last || first === last) return null;
    const ax = handAxes(P(hand), P(first), P(last), side), size = P(hand).distanceTo(P(first)), next = (b: THREE.Object3D) => { const at = P(b), far = (o: THREE.Object3D): THREE.Object3D | null => { let best: THREE.Object3D | null = null, w = -1; for (const c of o.children) { const x = c.type !== "Bone" && !this.bones.includes(c) ? null : P(c).distanceTo(at) > size * .03 ? c : far(c); if (x && (this.weight.get(x) ?? 0) > w) { w = this.weight.get(x) ?? 0; best = x; } } return best; }; return far(b); };
    const fingers: HandRig["fingers"] = [];
    FINGERS.forEach((name, i) => {
      const a = m[`${name}${side}`]; if (!a || !isUnder(a, hand)) return; const b = next(a); if (!b) return; const c = next(b), tip = c && next(c);
      const u = P(b).sub(P(a)).normalize(), v = c ? P(c).sub(P(b)).normalize() : u.clone(), w = tip ? P(tip).sub(P(c!)).normalize() : null, rest = fingerAngles(i, u, v, w ?? v, ax); if (!w) rest[3] = rest[2] * .7;
      const curl = i ? new V().crossVectors(u, ax.m) : new V().crossVectors(u, ax.s.clone().negate().addScaledVector(ax.m, .4)); if (curl.lengthSq() < 1e-4) return;
      fingers.push({ i, bones: c ? [a, b, c] : [a, b], rest, dir: u, curl: curl.normalize() });
    });
    return fingers.length ? { ax, fingers } : null;
  }
  hasFingers() { if (this.missing().length) return false; const f = this.prepare().fingers; return !!(f.L || f.R); }
  private poseFingers(side: Side, a: Float32Array, hand: THREE.Quaternion) {
    const h = this.rest!.fingers[side]; if (!h) return; const { f, s, m } = h.ax, rot = (axis: THREE.Vector3, x: number) => new Q().setFromAxisAngle(axis, x);
    for (const g of h.fingers) {
      const t = a.subarray(g.i * 4, g.i * 4 + 4); let q: THREE.Quaternion;
      if (g.i) q = rot(new V().crossVectors(f, s), t[0] - g.rest[0]).multiply(rot(g.curl, t[1] - g.rest[1]));
      else { const x = Math.sin(t[0]), y = Math.sin(t[1]), d = s.clone().multiplyScalar(x).addScaledVector(m, y).addScaledVector(f, Math.sqrt(Math.max(.02, 1 - x * x - y * y))).normalize(); q = new Q().setFromUnitVectors(g.dir, d); limit(q, new Q, .85); }
      this.turn(g.bones[0], q = hand.clone().multiply(q));
      for (let j = 1; j < g.bones.length; j++) this.turn(g.bones[j], q = q.clone().multiply(rot(g.curl, t[j + 1] - g.rest[j + 1])));
    }
  }
  private setWorld(b: THREE.Object3D, w: THREE.Quaternion) { b.parent!.updateWorldMatrix(true, false); b.quaternion.copy(b.parent!.getWorldQuaternion(new Q).invert().multiply(w)); b.updateWorldMatrix(false, false); }
  private turn(b: THREE.Object3D, d: THREE.Quaternion) { this.setWorld(b, d.clone().multiply(this.rest!.q.get(b)!)); }

  /** Pose every mapped bone for one frame of a motion. */
  private pose(m: Motion, t: number, hinges: Hinges, lock: FootLock | null, pins: Pin[], inPlace: boolean, start: THREE.Vector3, holds: Hold[] = []) {
    const R = this.prepare(), M = this.map, P = (k: keyof typeof I) => new V().fromArray(m.p, (t * K + I[k]) * 3), k = R.leg / m.leg, D: Record<string, THREE.Quaternion> = {};
    const d = (id: string, x: THREE.Vector3, h: THREE.Vector3) => D[id] = basis(x, h).multiply(R.frame[id]);
    const hipMid = P("hipL").add(P("hipR")).multiplyScalar(.5), shMid = P("shL").add(P("shR")).multiplyScalar(.5), trunk = shMid.clone().sub(hipMid);
    d("hips", P("hipL").sub(P("hipR")), trunk); d("chest", P("shL").sub(P("shR")), trunk);
    const ear = P("earL").add(P("earR")).multiplyScalar(.5), face = P("nose").sub(ear), le = P("earL").sub(P("earR")); d("head", le, face);
    D.head.multiply(new Q().setFromAxisAngle(new V(1, 0, 0), -.19 - this.headTilt)); limit(D.head, D.chest, 1.2); // the nose sits a little below the ears
    // hips: scaled to this character's legs, feet on the floor
    const place = (p: THREE.Vector3) => new V((p.x - (inPlace ? hipMid.x : start.x)) * k, R.ankle + (p.y - m.ankle) * k, (p.z - (inPlace ? hipMid.z : start.z)) * k);
    const hips = place(hipMid), w = (p: Pin) => pinWeight(p, t);
    const feetAt = Object.fromEntries(sides.map(s => { const l = lock?.[s], a = P(`an${s}`); let x = place(a), c = 0; if (l) { c = l.w[t]; x.lerp(place(new V().fromArray(l.p, t * 3)).setY(R.ankle), c); } x.y = Math.max(x.y, R.ankle * .9); return [s, { x, c }]; }));
    hips.add(R.hipOff.clone().applyQuaternion(D.hips));
    for (const p of pins) if (p.joint === "hips") hips.lerp(p.at, w(p));
    const H = M.hips!; H.parent!.updateWorldMatrix(true, false); H.position.copy(H.parent!.worldToLocal(hips.clone())); this.turn(H, D.hips);
    const c = M.chest ? R.spine.indexOf(M.chest) : -1, top = c >= 0 ? c : R.spine.length - 1;
    R.spine.forEach((b, i) => this.turn(b, D.hips.clone().slerp(D.chest, Math.min(1, (i + 1) / (top + 1)))));
    if (M.neck && M.neck !== M.head) this.turn(M.neck, D.chest.clone().slerp(D.head, .4)); this.turn(M.head!, D.head);
    for (const s of sides) {
      if (M[`shoulder${s}`]) this.turn(M[`shoulder${s}`]!, D.chest);
      const ua = P(`el${s}`).sub(P(`sh${s}`)), la = P(`wr${s}`).sub(P(`el${s}`)), h = hinges("arm" + s, t, ua, la, R.hinge["arm" + s].clone().applyQuaternion(D.chest));
      const du = d("upperArm" + s, ua, h), dl = d("lowerArm" + s, la, h); let dh = dl.clone();
      if (R.frame["hand" + s]) { dh = d("hand" + s, P(`ix${s}`).add(P(`pk${s}`)).multiplyScalar(.5).sub(P(`wr${s}`)), P(`ix${s}`).sub(P(`pk${s}`))); limit(dh, dl, 1.3); }
      this.turn(M[`upperArm${s}`]!, du);
      // share half of the wrist's roll with the forearm, as real forearms do
      const ax = la.clone().normalize(), rel = dh.clone().multiply(dl.clone().invert()), roll = 2 * Math.atan2(rel.x * ax.x + rel.y * ax.y + rel.z * ax.z, rel.w), wrap = Math.atan2(Math.sin(roll), Math.cos(roll));
      this.turn(M[`lowerArm${s}`]!, new Q().setFromAxisAngle(ax, wrap * .5).multiply(dl)); this.turn(M[`hand${s}`]!, dh); const fa = handAt(m.fingers, holds, s, t, pinWeight); if (fa) this.poseFingers(s, fa, dh);
      const ul = P(`kn${s}`).sub(P(`hip${s}`)), ll = P(`an${s}`).sub(P(`kn${s}`)), hl = hinges("leg" + s, t, ul, ll, R.hinge["leg" + s].clone().applyQuaternion(D.hips));
      this.turn(M[`upperLeg${s}`]!, d("upperLeg" + s, ul, hl)); this.turn(M[`lowerLeg${s}`]!, d("lowerLeg" + s, ll, hl));
      const dir = P(`toe${s}`).sub(P(`heel${s}`)).normalize(), f = feetAt[s]; dir.y *= 1 - f.c; const df = d("foot" + s, dir, hl.clone().setY(hl.y * (1 - f.c)));
      const hipPin = Math.max(0, ...pins.filter(p => p.joint === "hips").map(w)); let tgt = f.x, on = Math.max(f.c, hipPin);
      for (const p of pins) if (p.joint === `foot${s}`) { const u = w(p); tgt = tgt.clone().lerp(p.at, u); on = Math.max(on, u); }
      if (on > 0) reach(M[`upperLeg${s}`]!, M[`lowerLeg${s}`]!, M[`foot${s}`]!, tgt, on);
      this.turn(M[`foot${s}`]!, df);
      for (const p of pins) if (p.joint === `hand${s}`) { const u = w(p); if (u > 0) { reach(M[`upperArm${s}`]!, M[`lowerArm${s}`]!, M[`hand${s}`]!, p.at, u); this.turn(M[`hand${s}`]!, dh); } }
    }
  }
  poseLive(m: Motion) {
    const hold = (id: string, _t: number, a: THREE.Vector3, b: THREE.Vector3, rest: THREE.Vector3) => { const h = bend(a, b, rest), p = this.live.get(id); if (p) h.lerp(p, .7).normalize(); this.live.set(id, h.clone()); return h; };
    this.pose(m, 0, hold, m.held ? footLock(m) : null, [], true, new V);
  }
  /** Bake a whole motion to bone rotations. Returns how far each pin is out of reach, in metres. */
  bake(m: Motion, o: { pins: Pin[]; holds?: Hold[]; lockFeet: boolean; inPlace: boolean; from: number; to: number }): { baked: Baked; short: Map<number, number> } {
    const R = this.prepare(), n = o.to - o.from + 1, holds = o.holds ?? [], moving = SIDES.filter(s => m.fingers?.[s] || holds.some(h => h.side === s)), used = [...new Set([...[...new Set([this.map.hips!, ...R.spine, ...Object.values(this.map).filter(Boolean) as THREE.Object3D[]])].filter(b => ![this.map.indexL, this.map.indexR, this.map.littleL, this.map.littleR, this.map.toesL, this.map.toesR].includes(b) && !["thumb", "middle", "ring"].some(x => sides.some(s => this.map[`${x}${s}` as Slot] === b))), ...moving.flatMap(s => R.fingers[s]?.fingers.flatMap(f => f.bones) ?? [])])];
    const out: Baked = { n, bones: used, q: new Float32Array(n * used.length * 4), hips: new Float32Array(n * 3) }, short = new Map<number, number>();
    // elbow and knee axes are only visible while bent, so let bent frames inform straight ones
    const cache = new Map<string, Float32Array>(), rests = new Map<string, THREE.Vector3>();
    const hinges: Hinges = (id, t, a, b, rest) => {
      let c = cache.get(id);
      if (!c) { const [x, y, z] = id.startsWith("arm") ? ["sh", "el", "wr"] : ["hip", "kn", "an"], s = id.slice(-1), g = (u: number, j: string) => new V().fromArray(m.p, (u * K + I[(j + s) as keyof typeof I]) * 3); const raw = new Float32Array(m.n * 3);
        for (let u = 0; u < m.n; u++) { const A = g(u, y).sub(g(u, x)).normalize(), B = g(u, z).sub(g(u, y)).normalize(); new V().crossVectors(A, B).toArray(raw, u * 3); } c = gauss(raw, 3, 3); cache.set(id, c); rests.set(id, rest.clone()); }
      const h = new V().fromArray(c, t * 3), r = perp(rest, a); if (h.dot(r) < 0 && h.length() < .35) h.multiplyScalar(.2); return perp(h.addScaledVector(r, .18), a);
    };
    const lock = o.lockFeet || m.held ? footLock(m) : null, start = new V().fromArray(m.p, I.hipL * 3).add(new V().fromArray(m.p, I.hipR * 3)).multiplyScalar(.5);
    this.reset();
    for (let i = 0; i < n; i++) {
      this.pose(m, o.from + i, hinges, lock, o.pins, o.inPlace, start, holds);
      used.forEach((b, j) => { const q = b.quaternion, a = (i * used.length + j) * 4; if (i) { const p = a - used.length * 4; if (q.x * out.q[p] + q.y * out.q[p + 1] + q.z * out.q[p + 2] + q.w * out.q[p + 3] < 0) q.set(-q.x, -q.y, -q.z, -q.w); } q.toArray(out.q, a); });
      this.map.hips!.position.toArray(out.hips, i * 3);
      for (const p of o.pins) if (pinWeight(p, o.from + i) > .999) short.set(p.id, Math.max(short.get(p.id) ?? 0, this.map[p.joint]!.getWorldPosition(new V).distanceTo(p.at)));
    }
    return { baked: out, short };
  }
  show(b: Baked, t: number) {
    const a = Math.min(b.n - 1, Math.max(0, Math.floor(t))), c = Math.min(b.n - 1, a + 1), w = Math.min(1, Math.max(0, t - a)), q = new Q, j4 = b.bones.length * 4;
    b.bones.forEach((x, j) => x.quaternion.fromArray(b.q, a * j4 + j * 4).slerp(q.fromArray(b.q, c * j4 + j * 4), w));
    this.map.hips!.position.fromArray(b.hips, a * 3).lerp(new V().fromArray(b.hips, c * 3), w); this.root.updateMatrixWorld(true);
  }
  bindOf(b: THREE.Object3D) { return this.bind.get(b)!; }
}
interface Rest { q: Map<THREE.Object3D, THREE.Quaternion>; frame: Record<string, THREE.Quaternion>; hipMid: THREE.Vector3; hipOff: THREE.Vector3; spine: THREE.Object3D[]; leg: number; ankle: number; hinge: Record<string, THREE.Vector3>; fingers: Record<Side, HandRig | null> }
/** Finger bones with their resting angles and the axes they turn about, all in the resting pose. */
interface HandRig { ax: ReturnType<typeof handAxes>; fingers: { i: number; bones: THREE.Object3D[]; rest: number[]; dir: THREE.Vector3; curl: THREE.Vector3 }[] }
type Hinges = (id: string, t: number, upper: THREE.Vector3, lower: THREE.Vector3, rest: THREE.Vector3) => THREE.Vector3;
type FootLock = Record<"L" | "R", { p: Float32Array; w: Float32Array }>;
const isUnder = (o: THREE.Object3D, a: THREE.Object3D) => { for (let p = o.parent; p; p = p.parent) if (p === a) return true; return false; };
const perp = (h: THREE.Vector3, a: THREE.Vector3) => { const x = a.clone().normalize(), r = h.clone().addScaledVector(x, -h.dot(x)); return r.lengthSq() < 1e-8 ? new V(1, 0, 0).addScaledVector(x, -x.x).normalize() : r.normalize(); };
const bend = (a: THREE.Vector3, b: THREE.Vector3, rest: THREE.Vector3) => perp(new V().crossVectors(a.clone().normalize(), b.clone().normalize()).addScaledVector(perp(rest, a), .18), a);
function limit(q: THREE.Quaternion, ref: THREE.Quaternion, max: number) { const a = q.angleTo(ref); if (a > max) q.copy(ref.clone().slerp(q, max / a)); }
const ease = (x: number) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
export const pinWeight = (p: { from: number; to: number; ease: number }, t: number) => t < p.from ? ease(1 - (p.from - t) / (p.ease + 1)) : t > p.to ? ease(1 - (t - p.to) / (p.ease + 1)) : 1;
function footLock(m: Motion): FootLock {
  const out = {} as FootLock;
  for (const s of sides) {
    const p = new Float32Array(m.n * 3), w = new Float32Array(m.n), k = I[`an${s}`]; for (let t = 0; t < m.n; t++) p.set(m.p.subarray((t * K + k) * 3, (t * K + k) * 3 + 3), t * 3);
    for (const c of m.feet) if (c.side === s) {
      const a = new V; for (let t = c.from; t <= c.to; t++) a.add(new V().fromArray(m.p, (t * K + k) * 3)); a.divideScalar(c.to - c.from + 1);
      for (let t = Math.max(0, c.from - 4); t <= Math.min(m.n - 1, c.to + 4); t++) { const u = t < c.from ? ease(1 - (c.from - t) / 5) : t > c.to ? ease(1 - (t - c.to) / 5) : 1; if (u > w[t]) { w[t] = u; a.toArray(p, t * 3); } }
    }
    out[s] = { p, w };
  }
  return out;
}
/** Two-bone reach: bend the middle joint and swing the first so the end lands on the target. */
function reach(a: THREE.Object3D, b: THREE.Object3D, c: THREE.Object3D, target: THREE.Vector3, w: number) {
  a.updateWorldMatrix(true, true); const A = a.getWorldPosition(new V), B = b.getWorldPosition(new V), C = c.getWorldPosition(new V), T = C.clone().lerp(target, w);
  const l1 = A.distanceTo(B), l2 = B.distanceTo(C), d = Math.min(Math.max(A.distanceTo(T), Math.abs(l1 - l2) + 1e-4), (l1 + l2) * .9995), ab = B.clone().sub(A).normalize(), ac = C.clone().sub(A).normalize();
  const spin = (o: THREE.Object3D, q: THREE.Quaternion) => { o.quaternion.copy(o.parent!.getWorldQuaternion(new Q).invert().multiply(q).multiply(o.getWorldQuaternion(new Q))); o.updateWorldMatrix(false, true); };
  const cos = (x: number, y: number, z: number) => Math.acos(Math.min(1, Math.max(-1, (x * x + y * y - z * z) / (2 * x * y)))), ax = new V().crossVectors(ac, ab); if (ax.lengthSq() < 1e-8) ax.set(1, 0, 0); ax.normalize();
  const el0 = Math.PI - B.clone().sub(A).angleTo(C.clone().sub(B)), el1 = cos(l1, l2, d);
  spin(b, new Q().setFromAxisAngle(ax, el1 - el0)); const C2 = c.getWorldPosition(new V); spin(a, new Q().setFromUnitVectors(C2.sub(A).normalize(), T.sub(A).normalize()));
}
