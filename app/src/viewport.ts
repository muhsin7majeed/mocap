import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import type { Character } from "./rig";
/** The 3D stage: character, joint markers, props and drag handles. */
export class Viewport {
  scene = new THREE.Scene(); cam = new THREE.PerspectiveCamera(38, 1, .01, 200); gl = new THREE.WebGLRenderer({ antialias: true }); orbit: OrbitControls; gizmo: TransformControls;
  props = new THREE.Group(); private dots: THREE.InstancedMesh | null = null; private dotBones: THREE.Object3D[] = []; private pinDots = new THREE.Group(); character: Character | null = null;
  onBone: ((b: THREE.Object3D) => void) | null = null; onSurface: ((p: THREE.Vector3) => void) | null = null; onMoved: (() => void) | null = null; color: (b: THREE.Object3D) => string | null = () => null;
  constructor(private el: HTMLElement) {
    this.gl.setPixelRatio(Math.min(2, devicePixelRatio)); el.prepend(this.gl.domElement); this.scene.background = new THREE.Color("#c6ced2");
    this.scene.add(new THREE.HemisphereLight("#ffffff", "#8a979d", 2.2)); const sun = new THREE.DirectionalLight("#fff", 2.2); sun.position.set(2.5, 5, 4); sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024); Object.assign(sun.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3 }); this.scene.add(sun);
    this.gl.shadowMap.enabled = true; const floor = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), new THREE.ShadowMaterial({ opacity: .22 })); floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; this.scene.add(floor);
    const grid = new THREE.GridHelper(20, 20, "#8d9ba2", "#adb8bd"); grid.position.y = -.002; this.scene.add(grid, this.props, this.pinDots);
    this.orbit = new OrbitControls(this.cam, this.gl.domElement); this.cam.position.set(1.1, 1.5, 4.4); this.orbit.target.set(0, .9, 0); this.orbit.maxDistance = 25;
    this.gizmo = new TransformControls(this.cam, this.gl.domElement); this.gizmo.setSize(.7); this.scene.add(this.gizmo.getHelper()); let moved = false;
    this.gizmo.addEventListener("dragging-changed", e => { this.orbit.enabled = !e.value; if (!e.value && moved) this.onMoved?.(); moved = false; }); this.gizmo.addEventListener("objectChange", () => { moved = true; });
    new ResizeObserver(() => { const w = el.clientWidth, h = el.clientHeight; if (!w || !h) return; this.gl.setSize(w, h); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); }).observe(el);
    let dx = 0, dy = 0; const c = this.gl.domElement; c.addEventListener("pointerdown", e => { dx = e.clientX; dy = e.clientY; }); c.addEventListener("pointerup", e => { if (Math.hypot(e.clientX - dx, e.clientY - dy) < 4 && !this.gizmo.dragging) this.click(e); });
  }
  private click(e: PointerEvent) {
    const r = this.gl.domElement.getBoundingClientRect(), m = new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), ray = new THREE.Raycaster(); ray.setFromCamera(m, this.cam);
    if (this.onSurface) { const h = ray.intersectObjects(this.props.children, true)[0]; if (h) this.onSurface(h.point); return; }
    if (this.onBone && this.dots) { // nearest marker on screen is easier to hit than an exact ray
      let best: THREE.Object3D | null = null, bd = 18; const p = new THREE.Vector3; for (const b of this.dotBones) { b.getWorldPosition(p).project(this.cam); const d = Math.hypot((p.x - m.x) * r.width / 2, (p.y - m.y) * r.height / 2); if (d < bd) { bd = d; best = b; } } if (best) this.onBone(best); }
  }
  setCharacter(c: Character | null) { if (this.character) this.scene.remove(this.character.root); this.character = c; if (c) { c.root.traverse(o => { if ((o as THREE.Mesh).isMesh) o.castShadow = true; }); this.scene.add(c.root); } this.showDots(false); }
  showDots(on: boolean) {
    if (this.dots) { this.scene.remove(this.dots); this.dots.dispose(); this.dots = null; } if (!on || !this.character) return; this.dotBones = this.character.bones;
    this.dots = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 12, 8), new THREE.MeshBasicMaterial({ depthTest: false, transparent: true }), this.dotBones.length); this.dots.renderOrder = 10; this.dots.frustumCulled = false; this.scene.add(this.dots);
  }
  setPins(list: { id: number; at: THREE.Vector3; on: boolean }[]) { this.gizmo.detach(); this.pinDots.clear(); for (const p of list) { const m = new THREE.Mesh(new THREE.SphereGeometry(.022, 16, 12), new THREE.MeshBasicMaterial({ color: p.on ? "#b3261e" : "#1b2327", depthTest: false, transparent: true })); m.renderOrder = 11; m.position.copy(p.at); m.userData.id = p.id; this.pinDots.add(m); if (p.on) { this.gizmo.setMode("translate"); this.gizmo.attach(m); } } }
  pinPosition() { return this.gizmo.object?.userData.id !== undefined ? { id: this.gizmo.object.userData.id as number, at: this.gizmo.object.position.clone() } : null; }
  render() {
    this.orbit.update();
    if (this.dots) { const m = new THREE.Matrix4, p = new THREE.Vector3, c = new THREE.Color, k = this.cam.position.distanceTo(this.orbit.target) * .0032; this.dotBones.forEach((b, i) => { const col = this.color(b); b.getWorldPosition(p); this.dots!.setMatrixAt(i, m.makeScale(...(Array(3).fill(col ? k * 1.9 : k) as [number, number, number])).setPosition(p)); this.dots!.setColorAt(i, c.set(col ?? "#5d6b72")); }); this.dots.instanceMatrix.needsUpdate = true; this.dots.instanceColor!.needsUpdate = true; }
    this.gl.render(this.scene, this.cam);
  }
}
