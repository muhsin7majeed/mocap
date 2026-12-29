/** Bone naming conventions: Mixamo, Unreal, Rigify, VRM/Unity, 3ds Max Biped and common Sketchfab exports. */
export const RULES: [string, RegExp][] = [
  ["hips", /^(hips?|pelvis|root_?hips?)$/], ["neck", /^neck_?0*1?$/], ["head", /^head$/], ["chest", /^(upper_?chest|chest|spine_?0*[23]|ribcage)$/],
  ["shoulder", /^(shoulder|clavicle|collar_?bone|collar)$/], ["upperArm", /^(upper_?arm|arm|shoulder_?joint)$/], ["lowerArm", /^(lower_?arm|fore_?arm|elbow)$/], ["hand", /^(hand|palm|wrist)$/],
  ["thumb", /^(hand_?thumb_?0*1|f?_?thumb_?0*1|thumb_?(metacarpal|proximal)|finger_?(thumb|0))$/], ["middle", /^(hand_?middle_?0*1|f?_?middle_?0*1|middle_?proximal|finger_?middle|digit_?31)$/], ["ring", /^(hand_?ring_?0*1|f?_?ring_?0*1|ring_?proximal|finger_?ring|digit_?41)$/],
  ["index", /^(hand_?index_?0*1|f?_?index_?0*1|index_?proximal|finger_?index|digit_?21)$/], ["little", /^(hand_?(pinky|little)_?0*1|f?_?(pinky|little)_?0*1|(little|pinky)_?proximal|finger_?(little|pinky)|digit_?51)$/],
  ["upperLeg", /^(up_?leg|upper_?leg|thigh)$/], ["lowerLeg", /^(leg|lower_?leg|calf|shin|knee)$/], ["foot", /^(foot|ankle)$/], ["toes", /^(toes?|toe_?base|ball|digit_?11)$/]];
/** Slots a bone name could fill. Exporters often append a running number, so names are also tried without it. */
export function slotsFor(raw: string): string[] {
  const { side, base } = parseName(raw), hit = (b: string) => RULES.filter(([, re]) => re.test(b)).map(([s]) => ["hips", "neck", "head", "chest"].includes(s) ? s : s + side);
  const a = hit(base); return a.length ? a : hit(base.replace(/_\d+$/, ""));
}
/** "mixamorig:LeftForeArm_24" -> { side: "L", base: "forearm" } */
export function parseName(raw: string): { side: "L" | "R" | ""; base: string } {
  let n = raw.replace(/^.*[:|]/, "").replace(/^(mixamorig\d*[-_ ]*|(DEF|ORG|bip\d*|CC_Base|J_Bip|rig)[-_ ]+|Base ?Human)/i, ""), side: "L" | "R" | "" = "";
  const take = (re: RegExp, s: "L" | "R", rep = "") => { if (!side && re.test(n)) { side = s; n = n.replace(re, rep); } };
  take(/left[-_. ]?/i, "L"); take(/right[-_. ]?/i, "R");
  n = n.replace(/_0\d{1,2}(_\d)?$/, "").replace(/(?<=[A-Za-z])_\d{2,3}$/, m => /^_0[1-9]$/.test(m) ? m : "");
  take(/[-_. ]l(?=$|[-_. ])/i, "L"); take(/[-_. ]r(?=$|[-_. ])/i, "R"); take(/^l[-_. ]/i, "L"); take(/^r[-_. ]/i, "R"); take(/^L(?=[A-Z])/, "L"); take(/^R(?=[A-Z])/, "R");
  n = n.replace(/(?<=[a-z])_\d+$/i, m => /^_0*[1-3]$/.test(m) ? m : "");
  return { side, base: n.toLowerCase().replace(/[-. ]+/g, "_").replace(/^_+|_+$/g, "") };
}

