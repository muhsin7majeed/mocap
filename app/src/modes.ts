import { Quaternion, Vector3 } from "three";
import { I, K, type KP } from "./keypoints";
import { basis, type Motion } from "./motion";
/**
 * Capture modes: which body parts follow the performer, and what the rest of the body does meanwhile.
 * To add one, add an entry to MODES (and to POSES if it needs a new base pose). Nothing else has to change:
 * the interface, live preview, solver and export all read from these tables.
 */
export type Part = "hips" | "torso" | "head" | "armL" | "armR" | "handL" | "handR" | "legL" | "legR" | "fingersL" | "fingersR";
export const PARTS: Record<Part, KP[]> = {
  hips: ["hipL", "hipR"], torso: ["shL", "shR"], head: ["nose", "earL", "earR"], armL: ["elL", "wrL"], armR: ["elR", "wrR"], handL: ["ixL", "pkL"], handR: ["ixR", "pkR"],
  legL: ["knL", "anL", "toeL", "heelL"], legR: ["knR", "anR", "toeR", "heelR"],
  fingersL: [], fingersR: [], // from the hand model, not from body points
};
type Dir = [out: number, up: number, forward: number];
/** Limb directions; `out` points away from the body on each side. */
interface BasePose { thigh: Dir; shin: Dir; upperArm: Dir; forearm: Dir }
export const POSES = {
  stand: { thigh: [.04, -1, .02], shin: [.02, -1, -.04], upperArm: [.18, -1, 0], forearm: [.08, -1, .22] },
  sit: { thigh: [.14, -.04, 1], shin: [.02, -1, .04], upperArm: [.15, -1, .15], forearm: [-.12, -.12, 1] },
} satisfies Record<string, BasePose>;
export interface Mode { id: string; label: string; pose: keyof typeof POSES; track: Part[]; tip?: string }
const UPPER: Part[] = ["torso", "head", "armL", "armR", "handL", "handR"];
export const MODES: Mode[] = [
  { id: "full", label: "Full body", pose: "stand", track: ["hips", ...UPPER, "legL", "legR"] },
  { id: "sit-upper", label: "Sitting, upper body", pose: "sit", track: [...UPPER, "fingersL", "fingersR"], tip: "The legs stay seated. Keep your head, elbows and hands in view, and start by sitting up straight, facing the way your character should face." },
];
export const modeById = (id: string) => MODES.find(m => m.id === id) ?? MODES[0];
export const tracks = (m: Mode, p: Part) => m.track.includes(p);
export const isFull = (m: Mode) => (Object.keys(PARTS) as Part[]).every(p => !PARTS[p].length || m.track.includes(p));
/** With the hips held, "straight" has to be learned from the performer; see Neutral. */
export const needsNeutral = (m: Mode) => !tracks(m, "hips");
const TRACKED = new Map(MODES.map(m => [m.id, new Set(m.track.flatMap(p => PARTS[p].map(k => I[k])))]));
export const trackedPoints = (m: Mode) => TRACKED.get(m.id)!;

const V = Vector3, leg = .835, ANKLE = .08, sides = ["L", "R"] as const;
/** The 23 points of a base pose for a person with the given leg length: y up, floor at 0, facing +z. */
export function posePoints(name: keyof typeof POSES, legLength: number): Vector3[] {
  const P = POSES[name], s = legLength / leg, out = Array.from({ length: K }, () => new V), d = (a: Dir, side: number, l: number) => new V(a[0] * side, a[1], a[2]).normalize().multiplyScalar(l * s), set = (k: string, v: Vector3) => out[I[k as KP]].copy(v);
  const hip = new V(0, ANKLE * s - d(P.thigh, 1, leg * .49).y - d(P.shin, 1, leg * .51).y, 0);
  for (const c of sides) {
    const x = c === "L" ? 1 : -1, h = hip.clone().add(new V(.09 * s * x, 0, 0)), kn = h.clone().add(d(P.thigh, x, leg * .49)), an = kn.clone().add(d(P.shin, x, leg * .51));
    set("hip" + c, h); set("kn" + c, kn); set("an" + c, an); set("heel" + c, new V(an.x, 0, an.z - .05 * s)); set("toe" + c, new V(an.x + .03 * s * x, 0, an.z + .15 * s));
    const sh = hip.clone().add(new V(.18 * s * x, .5 * s, 0)), el = sh.clone().add(d(P.upperArm, x, .28)), wr = el.clone().add(d(P.forearm, x, .26)), f = d(P.forearm, x, .08);
    set("sh" + c, sh); set("el" + c, el); set("wr" + c, wr); set("ix" + c, wr.clone().add(f).add(new V(-.02 * s * x, .025 * s, .01 * s))); set("pk" + c, wr.clone().add(f).add(new V(.02 * s * x, -.025 * s, -.01 * s)));
    set("ear" + c, hip.clone().add(new V(.075 * s * x, .72 * s, .01 * s)));
  }
  set("nose", hip.clone().add(new V(0, .70 * s, .11 * s))); return out;
}
const at = (p: Float32Array, t: number, k: KP) => new V().fromArray(p, (t * K + I[k]) * 3), mid = (a: Vector3, b: Vector3) => a.clone().add(b).multiplyScalar(.5);
const trunk = (shL: Vector3, shR: Vector3, hips: Vector3) => ({ left: shL.clone().sub(shR).normalize(), up: mid(shL, shR).sub(hips).normalize() });

/** Learns which way the performer sits when upright and facing forward, so a tilted or off-centre camera doesn't tilt the character. */
export class Neutral {
  private left = new V; private up = new V; n = 0;
  constructor(readonly need = 15) { }
  add(p: Float32Array, t = 0) { const f = trunk(at(p, t, "shL"), at(p, t, "shR"), mid(at(p, t, "hipL"), at(p, t, "hipR"))); this.left.add(f.left); this.up.add(f.up); this.n++; }
  get ready() { return this.n >= this.need; }
  /** Rotation from the performer's axes to the character's. */
  get turn() { return this.n ? basis(this.up, this.left).invert().premultiply(basis(new V(0, 1, 0), new V(1, 0, 0))) : new Quaternion; }
  /** Average around one frame of a recorded motion. */
  static around(m: Motion, frame: number) { const n = new Neutral; for (let t = Math.max(0, frame - 5); t <= Math.min(m.n - 1, frame + 5); t++) n.add(m.p, t); return n; }
}
/** Replaces every part the mode doesn't track with its base pose. Tracked parts stay attached to whatever they hang from. */
export function applyMode(m: Motion, mode: Mode, neutral: Neutral | null): Motion {
  if (isFull(mode)) return m;
  const out = new Float32Array(m.p.length), base = posePoints(mode.pose, m.leg), B = (k: KP) => base[I[k]].clone(), on = (p: Part) => tracks(mode, p), turn = on("hips") || !neutral ? new Quaternion : neutral.turn, one = new Quaternion;
  const baseHips = mid(B("hipL"), B("hipR")), baseTrunk = trunk(B("shL"), B("shR"), baseHips), baseFrame = basis(baseTrunk.up, baseTrunk.left).invert();
  for (let t = 0; t < m.n; t++) {
    const S = (k: KP) => at(m.p, t, k).applyQuaternion(turn), O = (k: KP) => at(out, t, k), put = (k: KP, v: Vector3) => v.toArray(out, (t * K + I[k]) * 3);
    /** from/base/to: where the part's parent joint is in the capture, in the base pose, and in the result */
    const part = (p: Part, from: Vector3, rest: Vector3, to: Vector3, turned: Quaternion) => { for (const k of PARTS[p]) put(k, on(p) ? S(k).sub(from).add(to) : B(k).sub(rest).applyQuaternion(turned).add(to)); };
    const hips = mid(S("hipL"), S("hipR")), hipsTo = on("hips") ? hips : baseHips; part("hips", hips, baseHips, hipsTo, one);
    const l = O("hipL").sub(O("hipR")), yaw = new Quaternion().setFromAxisAngle(new V(0, 1, 0), -Math.atan2(l.z, l.x)); part("torso", hips, baseHips, hipsTo, yaw);
    const f = trunk(O("shL"), O("shR"), hipsTo), chest = basis(f.up, f.left).multiply(baseFrame); part("head", mid(S("shL"), S("shR")), mid(B("shL"), B("shR")), mid(O("shL"), O("shR")), chest);
    for (const c of sides) {
      part(`arm${c}`, S(`sh${c}`), B(`sh${c}`), O(`sh${c}`), chest);
      const fore = B(`wr${c}`).sub(B(`el${c}`)).applyQuaternion(chest).normalize(), now = O(`wr${c}`).sub(O(`el${c}`)).normalize(); part(`hand${c}`, S(`wr${c}`), B(`wr${c}`), O(`wr${c}`), new Quaternion().setFromUnitVectors(fore, now).multiply(chest));
      part(`leg${c}`, S(`hip${c}`), B(`hip${c}`), O(`hip${c}`), yaw);
    }
  }
  // held legs keep their feet planted for the whole motion
  const held = sides.filter(c => !on("hips") && !on(`leg${c}`)), feet = [...m.feet.filter(f => !held.includes(f.side) && on(`leg${f.side}`)), ...held.map(side => ({ side, from: 0, to: m.n - 1 }))];
  return { ...m, p: out, feet, held: held.length > 0, ankle: held.length ? ANKLE * m.leg / leg : m.ankle };
}
