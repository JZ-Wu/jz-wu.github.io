// Interactive asset viewer: loads an exported asset bundle (model.glb + asset.json + behavior.json [+ tour.json]),
// runs the asset's BDL program in the browser with the same executor the pipeline is cross-checked against, and
// explains every reaction: which input changed, which rule fired, what it set, and what holds a part in place.
//
// Fidelity to the pipeline: the program starts with the pipeline's own reset configuration (joint limits, button
// travel, encoder turn steps) and each joint's rest reading, both computed by the exporter with the pipeline's code;
// touch keys are sampled like the simulator (closest hit inside exactly one body-local region); mate readings measure
// position, orientation and tilt, to the slide segment when declared; program joint locks and mate locks are enforced;
// drives reach a joint only through an engaged power connection; gear-coupled joints turn together.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { reset as bdlReset, step as bdlStep, groundIntent } from "./bdl-runtime.js";

const ASSET_ROOT = "../assets/";
// Recording mode (?capture=1): the stage fills the window and shows where the hand acts, the tour step and the
// program's answers; the recorder drives the page clock frame by frame.
const CAPTURE = new URLSearchParams(location.search).has("capture");
const CAP_LIFE = 7000; // ms a note of the program's answer stays in a recording
// Viewing directions tried when the camera turns to a part (three.js frame: y up, the asset's front faces +z).
const VIEW_DIRS = [[0.55, 0.42, 1], [-0.55, 0.42, 1], [0, 0.35, 1], [0, 0.35, -1], [1, 0.35, 0], [-1, 0.35, 0], [0, 1, 0.25], [0.3, -0.5, 1]];
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
// A countdown as a clock face, m:ss, in whole seconds passed down (as the devices' own displays count)
const clock = (s) => { const t = Math.max(0, Math.floor(s + 1e-6)); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`; };
const LONG_WAIT = 2; // s: a tour's wait this long is shown as a wait; a timer shorter than this (a lamp's blink) is no countdown

function showFatal(msg) {
  const el = $("fatal");
  el.hidden = false;
  el.textContent = String(msg);
}
window.addEventListener("error", (e) => showFatal(e.message));
window.addEventListener("unhandledrejection", (e) => showFatal(e.reason && e.reason.stack ? e.reason.stack : e.reason));

async function getJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

// ---------------------------------------------------------------------------------------------
// Small math helpers (asset space: Z up, meters; three.js matrices, column-vector convention)
// ---------------------------------------------------------------------------------------------

const AXES = { X: new THREE.Vector3(1, 0, 0), Y: new THREE.Vector3(0, 1, 0), Z: new THREE.Vector3(0, 0, 1) };
const TOUCH_THICKNESS = 0.003; // a touch counts when the hit lies within 3 mm of the key's plane, as in the simulator
const TAU = 2 * Math.PI;
const foldPi = (a) => { const x = ((a + Math.PI) % TAU + TAU) % TAU - Math.PI; return x === -Math.PI ? Math.PI : x; };

function quatWXYZ(o) {
  // Asset poses store orientation as [w, x, y, z].
  if (!o || o.length !== 4) return new THREE.Quaternion();
  return new THREE.Quaternion(o[1], o[2], o[3], o[0]).normalize();
}

function poseMatrix(pose) {
  const p = (pose && pose.position) || [0, 0, 0];
  return new THREE.Matrix4().compose(new THREE.Vector3(...p), quatWXYZ(pose && pose.orientation), new THREE.Vector3(1, 1, 1));
}

function frameMatrix(frame) {
  // Mate frames: {xyz, rpy}, roll-pitch-yaw about fixed X, Y, Z axes (R = Rz·Ry·Rx).
  if (!frame) return new THREE.Matrix4();
  const xyz = frame.xyz || [0, 0, 0];
  const rpy = frame.rpy || [0, 0, 0];
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rpy[0], rpy[1], rpy[2], "ZYX"));
  return new THREE.Matrix4().compose(new THREE.Vector3(...xyz), q, new THREE.Vector3(1, 1, 1));
}

function jointMotion(kind, axis, q) {
  const m = new THREE.Matrix4();
  if (kind === "prismatic") m.makeTranslation(axis.x * q, axis.y * q, axis.z * q);
  else if (kind === "revolute" || kind === "continuous") m.makeRotationAxis(axis, q);
  return m;
}

function splitPose(m) {
  const p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  m.decompose(p, q, s);
  return { p, q, s };
}

function lerpMatrix(a, b, t) {
  const A = splitPose(a), B = splitPose(b);
  return new THREE.Matrix4().compose(A.p.lerp(B.p, t), A.q.slerp(B.q, t), A.s.lerp(B.s, t));
}

function pathLength(poses) {
  let len = 0;
  for (let i = 1; i < poses.length; i++) {
    const a = splitPose(poses[i - 1]), b = splitPose(poses[i]);
    len += a.p.distanceTo(b.p) + 0.05 * a.q.angleTo(b.q);
  }
  return len;
}

const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

function carryAnim(keys, length) {
  // A carried part's motion along its keyframes (the live target closes the last leg). A removal in steps of its own
  // (forward, tilt, then out) shows each step: every leg starts and stops by itself and takes at least 0.65 s. A plain
  // pull and set-down is one smooth motion.
  const ms = Math.max(600, Math.min(1600, 500 + 1800 * length));
  const legs = keys.length;
  return legs >= 3 ? { keys, start: performance.now(), ms: Math.max(ms, 650 * legs), legs: true } : { keys, start: performance.now(), ms };
}

// ---------------------------------------------------------------------------------------------
// Rule text: rebuild readable rule text from the closed IR (leaves carry their source text)
// ---------------------------------------------------------------------------------------------

function irText(ir) {
  if (!ir || !ir.nodes) return "";
  const nodes = ir.nodes;
  const rec = (id) => {
    const n = nodes[id];
    if (!n) return "?";
    if (n.op === "bool.and") return n.args.map((a) => (nodes[a] && nodes[a].op === "bool.or" ? `(${rec(a)})` : rec(a))).join(" and ");
    if (n.op === "bool.or") return n.args.map(rec).join(" or ");
    if (n.op === "bool.not") return `not (${rec(n.args[0])})`;
    return n.src || n.op;
  };
  return rec(ir.root);
}

function irLeaves(ir) {
  if (!ir || !ir.nodes) return [];
  return Object.values(ir.nodes).filter((n) => n.var).map((n) => ({ var: n.var, op: n.op, value: n.value, src: n.src }));
}

function actionText(a) {
  if ("timer" in a) return `${a.do} timer ${a.timer}`;
  if ("to_expr" in a) return `${a.set} = ${a.src}`;
  return `${a.set} = ${a.to}`;
}

function ruleText(rule, isWhile) {
  const head = isWhile ? `while ${irText(rule.while)}` : `when ${rule.when && rule.when.src ? rule.when.src : "?"}` + (rule.if ? `\n  if ${irText(rule.if)}` : "");
  return `${head}\n  → ${rule.then.map(actionText).join(", ")}`;
}

const pretty = (s) => String(s).replace(/_/g, " ");
// A label as written on the device, unless it is in a script the (English) page does not use: then the caller's fallback.
const readable = (s) => (s && !/[　-鿿가-힯]/.test(s) ? s : "");
const uniq = (xs) => xs.filter((v, i, a) => a.indexOf(v) === i);
const fmtNum = (v) => (Number.isInteger(v) ? String(v) : String(Math.round(v * 100) / 100));

function parseEvent(ev) {
  // Executor event strings: "<name> becomes <value>", "<role> turned_<dir>", "<timer> expires".
  let m = /^(\S+) becomes (\S+)$/.exec(ev);
  if (m) return { kind: "becomes", a: m[1], b: m[2] };
  m = /^(\S+) turned_(\S+)$/.exec(ev);
  if (m) return { kind: "turned", a: m[1], b: m[2] };
  m = /^(\S+) expires$/.exec(ev);
  if (m) return { kind: "expires", a: m[1], b: "" };
  return null;
}

function whenKey(w) {
  if (!w) return null;
  if (w.op === "event.becomes") return `becomes|${w.var}|${w.value}`;
  if (w.op === "event.turned") return `turned|${w.role}|${w.dir}`;
  if (w.op === "event.expires") return `expires|${w.timer}|`;
  return null;
}

function unmet(ir, look) {
  // Why a rule condition is false: the comparisons (or groups of alternatives) that do not hold, with current values.
  // Rule conditions are enum comparisons joined by and / or / not; any other op is not blamed.
  if (!ir || !ir.nodes) return [];
  const nodes = ir.nodes;
  const ev = (id) => {
    const n = nodes[id];
    if (!n) return { ok: true, why: [] };
    if (n.op === "cmp.enum.eq" || n.op === "cmp.enum.ne") {
      const now = look(n.var);
      const ok = n.op === "cmp.enum.eq" ? now === n.value : now !== n.value;
      return { ok, why: ok ? [] : [{ leaf: n, now }] };
    }
    if (n.op === "bool.and") {
      const bad = n.args.map(ev).filter((r) => !r.ok);
      return { ok: !bad.length, why: bad.flatMap((r) => r.why) };
    }
    if (n.op === "bool.or") {
      const rs = n.args.map(ev);
      if (rs.some((r) => r.ok)) return { ok: true, why: [] };
      return { ok: false, why: [{ any: rs.map((r) => r.why) }] };
    }
    if (n.op === "bool.not") {
      const r = ev(n.args[0]);
      return r.ok ? { ok: false, why: [{ not: irText({ root: n.args[0], nodes }) }] } : { ok: true, why: [] };
    }
    return { ok: true, why: [] };
  };
  return ev(ir.root).why;
}

const reasonSize = (why) => why.reduce((k, w) => k + (w.any ? 1 + 0.1 * w.any.length : 1), 0);

function irNames(ir) {
  // Every variable or number a closed IR expression reads.
  if (!ir || !ir.nodes) return [];
  return Object.values(ir.nodes).map((n) => n.var || n.name).filter(Boolean);
}

let glowTexture = null;
function haloTexture() {
  if (glowTexture) return glowTexture;
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  const grd = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grd.addColorStop(0, "rgba(255,255,255,0.95)");
  grd.addColorStop(0.25, "rgba(255,255,255,0.45)");
  grd.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, 64, 64);
  glowTexture = new THREE.CanvasTexture(c);
  glowTexture.colorSpace = THREE.SRGBColorSpace;
  return glowTexture;
}

// ---------------------------------------------------------------------------------------------
// The device
// ---------------------------------------------------------------------------------------------

class Device {
  constructor({ entry, asset, pack, tour, gltf }) {
    this.entry = entry;
    this.asset = asset;
    this.spec = asset.spec;
    this.pack = pack;
    this.tour = tour;
    this.dt = 1 / (pack.tick_hz || 30);
    this.speed = Number($("speed").value) || 1;
    this.restQ = asset.rest_q || {};
    this.resetCfg = asset.reset_config || null;
    this.mech = asset.mechanisms || { detents: {}, latches: {} };
    this.setupThree();
    this.setupModel(gltf);
    this.setupLinks();
    this.setupKinematics();
    this.setupAccessories();
    this.setupLampsAndScreens();
    this.setupTouches();
    this.setupCouplings();
    this.setupInputs();
    if (CAPTURE) this.setupCapture();
    this.setupUi();
    this.resetDevice();
    this.frameCamera(true);
    $("loading").hidden = true;
    this.lastTime = performance.now();
    this.lastSim = performance.now();
    this.acc = 0;
    this.simTimer = setInterval(() => this.simulate(), 10);
    this.renderer.setAnimationLoop(() => this.frame());
  }

  // ---- three.js scene ----
  setupThree() {
    const canvas = $("canvas");
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.01, 50);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.key = new THREE.DirectionalLight(0xffffff, 1.6);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.bias = -0.0004;
    this.scene.add(this.key);
    this.scene.add(this.key.target);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xb8bcc4, 0.45));
    this.root = new THREE.Group();
    this.root.rotation.x = -Math.PI / 2; // asset Z-up → three.js Y-up (asset front −Y faces +Z)
    this.scene.add(this.root);
    const resize = () => {
      const r = canvas.parentElement.getBoundingClientRect();
      this.renderer.setSize(r.width, r.height, false);
      this.camera.aspect = r.width / Math.max(r.height, 1);
      this.camera.updateProjectionMatrix();
      // a recording draws the scene 8 % to the right of centre, clear of the notes down the left side
      if (CAPTURE) this.camera.setViewOffset(r.width, r.height, -0.08 * r.width, 0, r.width, r.height);
    };
    new ResizeObserver(resize).observe(canvas.parentElement);
    resize();
  }

  setupModel(gltf) {
    this.root.add(gltf.scene);
    this.bodies = new Map(); // body id → { id, obj, rest, box (body frame) }
    this.meshByPrim = new Map();
    this.meshes = [];
    for (const obj of gltf.scene.children) {
      const id = obj.userData && obj.userData.body;
      if (!id) continue;
      obj.updateMatrix();
      obj.matrixAutoUpdate = false;
      const box = new THREE.Box3();
      obj.traverse((m) => {
        if (!m.isMesh) return;
        m.castShadow = true;
        m.receiveShadow = true;
        m.material = m.material.clone();
        m.userData.baseEmissive = m.material.emissive ? m.material.emissive.clone() : new THREE.Color(0, 0, 0);
        m.userData.baseIntensity = m.material.emissiveIntensity ?? 1;
        m.userData.bodyId = id;
        if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
        box.union(m.geometry.boundingBox); // mesh nodes carry no transform: vertices are in the body frame
        this.meshes.push(m);
        if (m.userData.prim) this.meshByPrim.set(m.userData.prim, m);
      });
      this.bodies.set(id, { id, obj, rest: obj.matrix.clone(), box });
    }
    const box = new THREE.Box3().setFromObject(gltf.scene);
    const size = box.getSize(new THREE.Vector3());
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShadowMaterial({ opacity: 0.16 }));
    ground.scale.setScalar(Math.max(size.x, size.y, size.z) * 8);
    ground.receiveShadow = true;
    this.root.add(ground); // assets rest on z = 0 in asset space
    if (CAPTURE) {
      // a soft round floor, so shadows and parts set aside rest on something
      const c = document.createElement("canvas");
      c.width = c.height = 256;
      const g = c.getContext("2d");
      const grd = g.createRadialGradient(128, 128, 0, 128, 128, 128);
      grd.addColorStop(0, "rgba(214, 219, 226, 0.95)");
      grd.addColorStop(0.55, "rgba(222, 226, 232, 0.7)");
      grd.addColorStop(1, "rgba(232, 235, 239, 0)");
      g.fillStyle = grd;
      g.fillRect(0, 0, 256, 256);
      const tex = new THREE.CanvasTexture(c);
      tex.colorSpace = THREE.SRGBColorSpace;
      const floor = new THREE.Mesh(new THREE.CircleGeometry(1, 64), new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false }));
      const ab = new THREE.Box3(); // the device in asset space (root space: Z up, standing on z = 0)
      for (const b of this.bodies.values()) ab.union(b.box.clone().applyMatrix4(b.rest));
      const c0 = ab.getCenter(new THREE.Vector3());
      const s0 = ab.getSize(new THREE.Vector3());
      floor.scale.setScalar(Math.max(s0.x, s0.y, s0.z) * 1.6);
      floor.position.set(c0.x, c0.y, -0.0008);
      floor.renderOrder = -1;
      this.root.add(floor);
    }
    this.restBox = box;
  }

  // ---- part names: release welds fixed parts into the body that carries them ----
  setupLinks() {
    // `links[part] = {body, prim, matrix}`: the exported body carrying a welded part and the part's rest pose in it.
    const links = this.asset.links || {};
    this.linkFrame = (name) => {
      if (!name) return null;
      if (this.bodies.has(name)) return { body: name, M: new THREE.Matrix4() };
      const l = links[name];
      if (l && this.bodies.has(l.body)) return { body: l.body, M: new THREE.Matrix4().fromArray(l.matrix) };
      return null;
    };
    // Surfaces listed by their pre-release prim path (`/Asset/<part>/...`) moved under the carrying body's prim.
    const moved = [];
    for (const b of this.spec.bodies || []) if (links[b.id] && b.visual_prim) moved.push([b.visual_prim.replace(/\/$/, "") + "/", links[b.id].prim + "/"]);
    this.meshOfPrim = (path) => {
      const m = this.meshByPrim.get(path);
      if (m || !path) return m || null;
      for (const [from, to] of moved) if (path.startsWith(from)) return this.meshByPrim.get(to + path.slice(from.length)) || null;
      return null;
    };
  }

  // ---- joints: forward kinematics from the joint tree, rest poses as reference ----
  setupKinematics() {
    const map = this.spec.bdl_joint_map || {};
    this.bdlToAsset = (name) => map[name] || name;
    this.assetToBdl = new Map(Object.entries(map).map(([b, a]) => [a, b]));
    this.joints = new Map(); // asset joint id → { kind, parent, child, axis, Jp, JpInv, Rp, lower, upper, q0 }
    this.parentJointOf = new Map(); // child body → joint id
    for (const j of this.spec.joints || []) {
      const p = this.linkFrame(j.body0);
      const c = this.linkFrame(j.body1);
      if (!p || !c || p.body === c.body) continue; // a welded part moves with the body that carries it
      if (this.parentJointOf.has(c.body)) continue;
      const parent = this.bodies.get(p.body);
      const child = this.bodies.get(c.body);
      const Rp = parent.rest.clone().invert().multiply(child.rest);
      const Jp = Rp.clone().multiply(c.M).multiply(poseMatrix(j.frame1));
      this.joints.set(j.id, {
        id: j.id, kind: j.kind, parent: p.body, child: c.body, axis: (AXES[j.axis] || AXES.X).clone(),
        Rp, Jp, JpInv: Jp.clone().invert(), lower: j.lower ?? null, upper: j.upper ?? null, q0: this.restQ[j.id] ?? 0,
      });
      this.parentJointOf.set(c.body, j.id);
    }
  }

  worldOf(bodyId, q, memo) {
    if (memo.has(bodyId)) return memo.get(bodyId);
    memo.set(bodyId, this.bodies.get(bodyId).rest); // cycle guard
    const acc = this.accessories.get(bodyId);
    const w = acc ? this.accessoryWorld(acc, q, memo) : this.jointWorld(bodyId, q, memo);
    memo.set(bodyId, w);
    return w;
  }

  jointWorld(bodyId, q, memo) {
    // The exported pose is the joint at its rest reading q0; draw the displacement from there.
    const jid = this.parentJointOf.get(bodyId);
    if (!jid) return this.bodies.get(bodyId).rest;
    const j = this.joints.get(jid);
    const pw = this.worldOf(j.parent, q, memo);
    const d = (q[jid] ?? j.q0) - j.q0;
    return pw.clone().multiply(j.Jp.clone().multiply(jointMotion(j.kind, j.axis, d)).multiply(j.JpInv).multiply(j.Rp));
  }

  boxAt(bodyId, world) {
    return this.bodies.get(bodyId).box.clone().applyMatrix4(world);
  }

  // ---- detachable parts (mates) ----
  setupAccessories() {
    this.accessories = new Map(); // body id → accessory
    const used = JSON.stringify(["rules", "while_rules", "effects", "observables", "invariants"].map((k) => this.pack[k] || null));
    const reads = (name) => new RegExp(`(^|[^A-Za-z0-9_])${name}([^A-Za-z0-9_]|$)`).test(used);
    const states = new Map((this.pack.mates || []).map((m) => [m.name, m.values || ["joined", "apart"]]));
    const placeOf = new Map();
    for (const [place, row] of Object.entries((this.asset.bindings && this.asset.bindings.places) || {})) {
      for (const a of Object.values(row.accessories || {})) if (a.mate) placeOf.set(a.mate, place);
    }
    for (const m of (this.pack.bindings && this.pack.bindings.mates) || []) {
      const fb = this.linkFrame(m.body_link);
      const fa = this.linkFrame(m.base_link);
      if (!fb || !fa || fb.body === fa.body) continue;
      // A part that moves on a joint (a rack on its rails, a hinged door) is offered as removable only when the program
      // reacts to its mate; otherwise the mate only describes a cleaning disassembly and the part keeps its joint.
      if (this.parentJointOf.has(fb.body) && !reads(m.name)) continue;
      let acc = this.accessories.get(fb.body);
      if (!acc) {
        acc = { body: fb.body, mates: [], mode: "rest", mate: null, out: null, anim: null, lastMate: null, home: null, unlocked: false };
        this.accessories.set(fb.body, acc);
      }
      const values = states.get(m.name) || ["joined", "apart"];
      acc.mates.push({
        name: m.name, base: fa.body, bodyF: fb.M.clone().multiply(frameMatrix(m.body_frame)),
        baseF: fa.M.clone().multiply(frameMatrix(m.base_frame)), doc: m.doc || null,
        slide: typeof m.slide === "number" ? m.slide : null, removal: Array.isArray(m.removal) ? m.removal : [],
        twist: values.length === 3 && typeof m.misaligned_turn === "number" ? m.misaligned_turn : null,
        midState: values.length === 3 ? values[1] : null, place: placeOf.get(m.name) || null,
      });
    }
  }

  seatPose(mate, q, memo, unlocked = false) {
    // Pose of the accessory body seated in `mate` (turned by misaligned_turn when placed but not locked).
    const base = this.worldOf(mate.base, q, memo).clone().multiply(mate.baseF);
    if (unlocked && mate.twist) base.multiply(new THREE.Matrix4().makeRotationZ(mate.twist));
    return base.multiply(mate.bodyF.clone().invert());
  }

  accessoryWorld(acc, q, memo) {
    let target;
    if (acc.mode === "out" && acc.out) target = acc.out;
    else if (acc.mode === "attached" && acc.mate && !(this.parentJointOf.has(acc.body) && acc.mate === acc.home)) target = this.seatPose(acc.mate, q, memo, acc.unlocked);
    else target = this.jointWorld(acc.body, q, memo);
    if (acc.anim) {
      const a = acc.anim;
      const t = Math.min(1, (performance.now() - a.start) / a.ms);
      if (t >= 1) acc.anim = null;
      else {
        // Walk the keyframes (removal steps, final pull, counter spot), ending on the live target: one smooth motion, or
        // leg by leg when the removal has steps of its own.
        const keys = [...a.keys, target];
        const n = keys.length - 1;
        const s = t * n;
        const e = a.legs ? Math.min(n - 1, Math.floor(s)) + ease(s - Math.min(n - 1, Math.floor(s))) : ease(t) * n;
        const i = Math.min(keys.length - 2, Math.floor(e));
        return lerpMatrix(keys[i], keys[i + 1], e - i);
      }
    }
    return target;
  }

  mateReadings(q) {
    // [position, orientation, tilt] per mate, as the simulator measures them (SPEC §3.2b).
    const memo = new Map();
    const out = {};
    for (const acc of this.accessories.values()) {
      for (const mate of acc.mates) {
        const A = splitPose(this.worldOf(mate.base, q, memo).clone().multiply(mate.baseF));
        const B = splitPose(this.worldOf(acc.body, q, memo).clone().multiply(mate.bodyF));
        let pos;
        const d = B.p.clone().sub(A.p);
        if (mate.slide) {
          // Distance to the segment [0, slide] on the base frame's +Z (a part pulled out on its rails stays seated).
          const local = d.clone().applyQuaternion(A.q.clone().invert());
          local.z -= Math.max(0, Math.min(mate.slide, local.z));
          pos = local.length();
        } else pos = d.length();
        const rot = 2 * Math.acos(Math.min(1, Math.abs(A.q.dot(B.q))));
        const za = new THREE.Vector3(0, 0, 1).applyQuaternion(A.q);
        const zb = new THREE.Vector3(0, 0, 1).applyQuaternion(B.q);
        const tilt = Math.acos(Math.max(-1, Math.min(1, za.dot(zb))));
        out[mate.name] = [pos, rot, tilt];
      }
    }
    return out;
  }

  mateLockOf(acc) {
    for (const cmd of Object.values(this.mateCommands || {})) if (acc.mates.some((m) => m.name === cmd.mate)) return cmd;
    return null;
  }

  occupant(mate, except) {
    // The accessory already seated in this mate's place (bindings.places, or the same mount point on the same base).
    for (const other of this.accessories.values()) {
      if (other === except || other.mode !== "attached" || !other.mate) continue;
      const om = other.mate;
      if (mate.place && om.place === mate.place) return other;
      if (!mate.place && om.base === mate.base) {
        const a = new THREE.Vector3().setFromMatrixPosition(mate.baseF), b = new THREE.Vector3().setFromMatrixPosition(om.baseF);
        if (a.distanceTo(b) < 0.01) return other;
      }
    }
    return null;
  }

  removalPath(acc, mate, seated) {
    // Seated pose → removal steps (in the base frame) → straight pull along base +Z until clear.
    const memo = new Map();
    const base = this.worldOf(mate.base, this.qAsset, memo).clone().multiply(mate.baseF);
    const toLocal = base.clone().invert();
    let local = toLocal.clone().multiply(seated); // body pose in the base frame
    const poses = [];
    if (mate.twist && acc.mode === "attached" && !acc.unlocked) {
      local = new THREE.Matrix4().makeRotationZ(mate.twist).multiply(local);
      poses.push(base.clone().multiply(local));
    }
    for (const step of mate.removal || []) {
      if (step.move) local = new THREE.Matrix4().makeTranslation(...step.move).multiply(local);
      else if (step.turn) {
        const t = step.turn;
        const about = new THREE.Vector3(...(t.about || [0, 0, 0]));
        const R = new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(...t.axis).normalize(), t.angle);
        local = new THREE.Matrix4().makeTranslation(about.x, about.y, about.z).multiply(R).multiply(new THREE.Matrix4().makeTranslation(-about.x, -about.y, -about.z)).multiply(local);
      }
      poses.push(base.clone().multiply(local));
    }
    // Final pull: past the part's own extent along the pull axis (+Z of the base frame).
    const box = this.bodies.get(acc.body).box.clone().applyMatrix4(local);
    const pull = Math.min(0.6, Math.max(0.03, box.max.z - box.min.z + 0.02));
    local = new THREE.Matrix4().makeTranslation(0, 0, pull).multiply(local);
    poses.push(base.clone().multiply(local));
    return poses;
  }

  bodiesUnder(bodyId) {
    // The body and every body it carries through joints (a push cap on a knob, a lid hinged to a carafe).
    const out = new Set([bodyId]);
    for (let grew = true; grew;) {
      grew = false;
      for (const j of this.joints.values()) if (out.has(j.parent) && !out.has(j.child)) { out.add(j.child); grew = true; }
    }
    return out;
  }

  carriedBy(acc) {
    // Bodies that travel with a removed part: its jointed children and the parts seated on it, recursively.
    const out = new Set();
    const add = (body) => {
      for (const b of this.bodiesUnder(body)) if (b !== acc.body) out.add(b);
      for (const o of this.accessories.values()) {
        if (o === acc || o.mode !== "attached" || !o.mate || o.mate.base !== body || out.has(o.body)) continue;
        out.add(o.body);
        add(o.body);
      }
    };
    add(acc.body);
    return out;
  }

  counterSpot(acc, from) {
    // Where a part taken out is set down (asset front is −Y; assets stand on z = 0): the free spot nearest the device's
    // front that does not hide its face (front left or right, or beside it), never on the device or on parts already out.
    // A slab the device stands on (a worktop, at or below z = 0) is support, not device, and parts stay on it when they
    // fit. The part is sized together with what it carries (a handheld with its wand and floor head).
    const memo = new Map();
    const carried = this.carriedBy(acc);
    const rel = from.clone().multiply(this.worldOf(acc.body, this.qAsset, memo).clone().invert());
    const box = this.boxAt(acc.body, from);
    for (const id of carried) box.union(this.boxAt(id, rel.clone().multiply(this.worldOf(id, this.qAsset, memo))));
    const w = box.max.x - box.min.x;
    const d = box.max.y - box.min.y;
    const gap = 0.03 + 0.1 * Math.max(w, d);
    // Every body is an obstacle on its own (loose parts lying around leave gaps); the device proper (its fixed and
    // jointed structure) sets where its front is.
    const core = new THREE.Box3();
    const slab = new THREE.Box3();
    const blocked = [];
    for (const b of this.bodies.values()) {
      const other = this.accessories.get(b.id);
      if (b.id === acc.body || carried.has(b.id)) continue;
      const bb = other && other.mode === "out" ? (other.out ? this.boxAt(b.id, other.out) : null) : this.boxAt(b.id, this.worldOf(b.id, this.qAsset, memo));
      if (!bb) continue;
      if (bb.max.z <= 0.005) { slab.union(bb); continue; }
      blocked.push(bb.clone().expandByScalar(gap / 2));
      if (!other) core.union(bb); // fixed and jointed structure only: a part riding on one already out is not the device
    }
    const front = core.isEmpty() ? box.min.y : core.min.y;
    const cx = core.isEmpty() ? (box.min.x + box.max.x) / 2 : (core.min.x + core.max.x) / 2;
    const mid = (box.min.x + box.max.x) / 2;
    const rowY = front - gap - d / 2; // centre line of the first row in front of the device
    const overlap = (p, q) => p.min.x < q.max.x && p.max.x > q.min.x && p.min.y < q.max.y && p.max.y > q.min.y;
    const onSlab = (q) => slab.isEmpty() || (q.min.x >= slab.min.x - 1e-4 && q.max.x <= slab.max.x + 1e-4 && q.min.y >= slab.min.y - 1e-4 && q.max.y <= slab.max.y + 1e-4);
    let best = null;
    let bestScore = Infinity;
    let loose = null;
    let looseScore = Infinity;
    for (let r = -6; r <= 8; r++) {
      for (let j = -10; j <= 10; j++) {
        const tx = cx + j * 0.5 * (w + gap) - mid;
        const ty = front - gap - box.max.y - r * 0.5 * (d + gap);
        const at = box.clone().translate(new THREE.Vector3(tx, ty, -box.min.z));
        if (blocked.some((q) => overlap(q, at))) continue;
        const c = at.getCenter(new THREE.Vector3());
        // nearest the front first; a spot right in front of the device's face (its controls) costs as much as moving
        // aside, and one behind its front line costs a little
        const face = core.isEmpty() ? 0 : Math.max(0, Math.min(at.max.x, core.max.x) - Math.max(at.min.x, core.min.x)) / Math.max(w, 1e-6);
        const score = Math.hypot(c.x - cx, c.y - rowY) + 2 * Math.max(0, c.y - front) + face * (core.max.x - core.min.x + w);
        if (onSlab(at)) { if (score < bestScore) { bestScore = score; best = [tx, ty]; } }
        else if (score < looseScore) { looseScore = score; loose = [tx, ty]; }
      }
    }
    const t = best || loose || [0, front - gap - box.max.y];
    return new THREE.Matrix4().makeTranslation(t[0], t[1], -box.min.z).multiply(from);
  }

  takeOut(acc) {
    acc.touchedAt = performance.now();
    const op = this.opOfAccessory(acc);
    const lock = this.mateLockOf(acc);
    if (lock) {
      this.explainLock(op, lock.id, lock.mate);
      return false;
    }
    const memo = new Map();
    const from = this.worldOf(acc.body, this.qAsset, memo).clone();
    const mate = acc.mate || acc.lastMate;
    const keys = [from];
    let last = from;
    if (mate) {
      const path = this.removalPath(acc, mate, from);
      keys.push(...path);
      last = path[path.length - 1];
    }
    acc.out = this.counterSpot(acc, last);
    acc.lastMate = mate || acc.lastMate;
    acc.mode = "out";
    acc.mate = null;
    acc.unlocked = false;
    keys.push(acc.out);
    acc.anim = carryAnim(keys.slice(0, -1), pathLength(keys));
    return true;
  }

  putIn(acc, mate) {
    acc.touchedAt = performance.now();
    const op = this.opOfAccessory(acc);
    const wanted = mate || acc.lastMate;
    const free = (m) => !this.occupant(m, acc);
    let target = wanted && free(wanted) ? wanted : null;
    if (!target && !mate) target = acc.mates.find(free) || null;
    if (!target) {
      const holder = wanted ? this.occupant(wanted, acc) : null;
      this.toast(holder ? `${pretty(this.opOfAccessory(holder).label)} is already in that place` : `No free place for ${op.label}`);
      return false;
    }
    const memo = new Map();
    const from = this.worldOf(acc.body, this.qAsset, memo).clone();
    const twistFirst = !!target.twist; // a twist-lock part is set down turned, then turned to lock
    const seated = this.seatPose(target, this.qAsset, memo, false);
    acc.mode = "attached"; // removalPath reads the attached state for the twist step
    acc.unlocked = false;
    const path = this.removalPath(acc, target, seated).reverse();
    acc.mate = target;
    acc.lastMate = target;
    acc.out = null;
    acc.unlocked = twistFirst;
    const keys = [from, ...path.slice(0, twistFirst ? path.length - 1 : path.length)];
    acc.anim = carryAnim(keys, pathLength([...keys, seated]));
    // Back in its home mount, a part on rails is pushed all the way in (its joint returns to rest).
    const jid = this.parentJointOf.get(acc.body);
    if (jid && target === acc.home) {
      const bdl = this.assetToBdl.get(jid) || jid;
      const j = this.joints.get(jid);
      if (bdl in this.q && Math.abs(this.q[bdl] - j.q0) > 1e-6) this.drives.set(bdl, { target: j.q0, speed: j.kind === "prismatic" ? 0.25 : 2.5 });
    }
    return true;
  }

  turnSeated(acc, lock) {
    // Twist-lock parts: turn between "placed but not turned" and "locked" (misaligned_turn about the mount axis).
    if (acc.mode !== "attached" || !acc.mate || !acc.mate.twist) return false;
    if (!lock) {
      const l = this.mateLockOf(acc);
      if (l) { this.explainLock(this.opOfAccessory(acc), l.id, l.mate); return false; }
    }
    acc.touchedAt = performance.now();
    const memo = new Map();
    const from = this.worldOf(acc.body, this.qAsset, memo).clone();
    acc.unlocked = !lock;
    acc.anim = { keys: [from], start: performance.now(), ms: 600 };
    return true;
  }

  // ---- lamps and screens ----
  setupLampsAndScreens() {
    this.lampMeshes = new Map(); // part → [mesh]
    for (const e of this.spec.emissives || []) {
      const list = (e.surface_prims || []).map((p) => this.meshOfPrim(p)).filter(Boolean);
      this.lampMeshes.set(e.part || e.id, list);
    }
    // A lit lamp also gets a soft halo so it reads at a glance (mesh vertices are in their body's frame).
    this.glows = [];
    for (const [part, list] of this.lampMeshes) {
      for (const m of list) {
        const body = this.bodies.get(m.userData.bodyId);
        if (!body || !m.geometry.boundingBox) continue;
        const bb = m.geometry.boundingBox;
        const ext = bb.getSize(new THREE.Vector3());
        const big = Math.max(ext.x, ext.y, ext.z);
        const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
          map: haloTexture(), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false,
        }));
        const size = Math.min(0.06, Math.max(0.012, big * 1.8 + 0.006));
        sprite.scale.set(size, size, size);
        sprite.visible = false;
        sprite.renderOrder = 2;
        sprite.raycast = () => {};
        body.obj.add(sprite);
        this.glows.push({ part, sprite, obj: body.obj, center: bb.getCenter(new THREE.Vector3()), lift: big * 0.6 + 0.002 });
      }
    }
    this.screens = new Map(); // part → { canvas, ctx, tex, text }
    for (const d of this.spec.displays || []) {
      const f = this.linkFrame(d.body);
      if (!f) continue;
      const body = this.bodies.get(f.body);
      const [w, h] = d.size || [0.05, 0.02];
      const canvas = document.createElement("canvas");
      canvas.width = 512;
      canvas.height = Math.max(64, Math.round((512 * h) / w));
      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      const mat = new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, toneMapped: false });
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
      f.M.clone().multiply(poseMatrix(d.pose)).decompose(plane.position, plane.quaternion, plane.scale);
      plane.translateZ(0.0006);
      body.obj.add(plane);
      plane.raycast = () => {};
      const scr = { canvas, ctx: canvas.getContext("2d"), tex, text: null, part: d.part || d.id, plane };
      this.screens.set(scr.part, scr);
      this.drawScreen(scr, "");
    }
  }

  drawScreen(scr, text) {
    if (scr.text === text) return;
    scr.text = text;
    const { ctx, canvas } = scr;
    ctx.fillStyle = "#0d1512";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (text) {
      let size = canvas.height * 0.62;
      ctx.font = `600 ${size}px "JetBrains Mono", monospace`;
      while (ctx.measureText(text).width > canvas.width * 0.92 && size > 10) {
        size *= 0.9;
        ctx.font = `600 ${size}px "JetBrains Mono", monospace`;
      }
      ctx.fillStyle = "#7dffb2";
      ctx.shadowColor = "#3dff8a";
      ctx.shadowBlur = size * 0.25;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(text, canvas.width / 2, canvas.height / 2);
      ctx.shadowBlur = 0;
    }
    scr.tex.needsUpdate = true;
  }

  // ---- touch keys: body-local regions, sampled like the simulator (closest hit inside a region of its body) ----
  setupTouches() {
    this.touchRegions = [];
    const rows = new Map(((this.asset.bindings && this.asset.bindings.touch_controls) || []).map((r) => [r.role, r]));
    for (const t of (this.pack.bindings && this.pack.bindings.touches) || []) {
      const row = rows.get(t.role);
      const f = (row && this.linkFrame(row.body)) || this.linkFrame(t.link);
      const rect = row && row.center ? { center: row.center, normal: row.normal, up: row.up, size: row.size } : t.rect;
      if (!f || !rect) continue;
      const [w, h] = rect.size || [0.02, 0.02];
      const z = new THREE.Vector3(...rect.normal).normalize();
      const y = new THREE.Vector3(...rect.up).normalize();
      const x = new THREE.Vector3().crossVectors(y, z).normalize();
      const local = new THREE.Matrix4().makeBasis(x, y, z).setPosition(new THREE.Vector3(...rect.center));
      const M = f.M.clone().multiply(local); // region frame in the body frame: x right, y up, z out of the key
      const plane = new THREE.Mesh(
        new THREE.PlaneGeometry(w, h),
        new THREE.MeshBasicMaterial({ color: 0x2f6fb0, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide }),
      );
      M.clone().multiply(new THREE.Matrix4().makeTranslation(0, 0, 0.0008)).decompose(plane.position, plane.quaternion, plane.scale);
      plane.raycast = () => {}; // highlight only; picking uses the region test
      this.bodies.get(f.body).obj.add(plane);
      this.touchRegions.push({ role: t.role, body: f.body, M, w, h, plane, pressTicks: t.press_ticks || 1 });
    }
  }

  // ---- power connections and gear couplings ----
  setupCouplings() {
    this.power = [];
    for (const row of (this.asset.bindings && this.asset.bindings.power_connections) || []) {
      const s = this.linkFrame(row.source_body), c = this.linkFrame(row.carrier_body);
      if (!s || !c || !this.joints.has(row.joint)) continue;
      this.power.push({
        id: row.id, joint: row.joint, src: s, srcF: s.M.clone().multiply(poseMatrix({ position: row.source_frame.position, orientation: row.source_frame.orientation })),
        car: c, carF: c.M.clone().multiply(poseMatrix({ position: row.carrier_frame.position, orientation: row.carrier_frame.orientation })),
        axis: (AXES[row.axis] || AXES.Z).clone(), engage: [row.engage_distance ?? 0.005, row.engage_angle ?? 0.05],
        release: [row.release_distance ?? 0.01, row.release_angle ?? 0.1], engaged: true,
      });
    }
    this.gears = Object.values((this.asset.bindings && this.asset.bindings.gear_couplings) || {})
      .filter((g) => this.joints.has(g.joint0) && this.joints.has(g.joint1))
      .map((g) => ({ a: g.joint0, b: g.joint1, ratio: g.ratio || 1 }));
  }

  poweredOff() {
    // Joints whose power connection is not engaged (a blade in a jug lifted off its motor base gets no drive).
    const off = new Set();
    if (!this.power.length) return off;
    const memo = new Map();
    for (const row of this.power) {
      const A = splitPose(this.worldOf(row.src.body, this.qAsset, memo).clone().multiply(row.srcF));
      const B = splitPose(this.worldOf(row.car.body, this.qAsset, memo).clone().multiply(row.carF));
      const dist = A.p.distanceTo(B.p);
      const angle = row.axis.clone().applyQuaternion(A.q).angleTo(row.axis.clone().applyQuaternion(B.q));
      row.engaged = row.engaged ? dist < row.release[0] && angle < row.release[1] : dist <= row.engage[0] && angle <= row.engage[1];
      if (!row.engaged) off.add(row.joint);
    }
    return off;
  }

  // ---- inputs: controls, touches, accessories, world inputs ----
  setupInputs() {
    const pb = this.pack.bindings || {};
    this.bdlJoints = (pb.joints || []).map((j) => ({ ...j, asset: this.bdlToAsset(j.joint) }));
    const bdlNames = new Set(this.bdlJoints.map((j) => j.joint));
    const steps = (this.resetCfg && this.resetCfg.turn_steps) || {};
    this.ops = [];
    for (const c of this.spec.controls || []) {
      // controls[].joint is a program joint name (mapped to the asset joint through bdl_joint_map).
      const assetJoint = this.bdlToAsset(c.joint);
      const bdl = bdlNames.has(c.joint) ? c.joint : this.assetToBdl.get(c.joint) || c.joint;
      const joint = this.joints.get(assetJoint) || this.joints.get(c.joint);
      const binding = this.bdlJoints.find((j) => j.joint === bdl);
      const choices = c.choices || {};
      const values = Object.entries(choices).map(([name, v]) => ({ name, v })).sort((a, b) => a.v - b.v);
      const detent = this.mech.detents[assetJoint] || this.mech.detents[bdl] || null;
      const latch = this.mech.latches[assetJoint] || this.mech.latches[bdl] || null;
      const isButton = c.press_choice in choices && c.release_choice in choices;
      const op = {
        id: c.handle, label: readable(c.label) || pretty(c.handle), joint: assetJoint, bdl, role: binding ? binding.role : null,
        values, dir: 1, prims: c.surface_prims || [], body: joint ? joint.child : null, prismatic: joint ? joint.kind === "prismatic" : false,
        lower: joint ? joint.lower : null, upper: joint ? joint.upper : null, wrap: !!(binding && binding.wrap),
      };
      if (isButton) {
        op.kind = "button";
        op.press = choices[c.press_choice];
        op.release = choices[c.release_choice];
        if (latch || c.latch_choice) {
          // Push-on/push-off: every press toggles where the button rests (released ↔ latched).
          op.latch = latch ? latch.latched : choices[c.latch_choice];
          op.mechLatched = false;
        }
      } else if ((binding && binding.turn) || (Object.keys(choices).length === 2 && "detent_0" in choices && "detent_1" in choices)) {
        // A detent grid: an encoder (turn role) or a dial, turned any number of detents from detent_0.
        op.kind = "turn";
        const pair = steps[bdl];
        op.encoder = !!(binding && binding.turn);
        op.base = pair ? pair[0] : "detent_0" in choices ? choices.detent_0 : values.length ? values[0].v : 0;
        op.step = pair ? pair[1] - pair[0] : "detent_1" in choices ? choices.detent_1 - choices.detent_0 : TAU / 24; // encoders: + = clockwise
      } else if (detent && (detent.stops || []).length === 1 && values.length > 1) {
        // Spring return to a single stop: hold it at a position, it returns when let go.
        op.kind = "momentary";
        op.restValue = detent.stops[0];
        op.holds = values.filter((x) => Math.abs(x.v - op.restValue) > 1e-9);
      } else {
        op.kind = "selector";
      }
      this.ops.push(op);
    }
    const touchRows = new Map(((this.asset.bindings && this.asset.bindings.touch_controls) || []).map((r) => [r.role, r]));
    for (const t of pb.touches || []) {
      const region = this.touchRegions.find((r) => r.role === t.role);
      const row = touchRows.get(t.role);
      const label = readable(row && row.label) || pretty(t.role.replace(/_(touch|key|tap|press|input)$/, ""));
      this.ops.push({ kind: "touch", id: t.role, label, role: t.role, region, pressTicks: t.press_ticks || 1 });
    }
    for (const acc of this.accessories.values()) {
      this.ops.push({ kind: "accessory", id: acc.body, label: pretty(acc.body.replace(/_body$/, "")), acc, body: acc.body });
    }
    // Picking: every mesh lists the operations on it (a push-to-turn knob has two).
    this.opsByMesh = new Map();
    const add = (mesh, op) => {
      const list = this.opsByMesh.get(mesh) || [];
      if (!list.includes(op)) list.push(op);
      this.opsByMesh.set(mesh, list);
    };
    // A control also acts through the parts it carries (pressing a push-to-turn knob pushes the knob on its shaft; the
    // glass of a door opens the door), except parts that are keys themselves or removable parts.
    const keyBodies = new Set(this.ops.filter((o) => o.kind === "button" || o.kind === "momentary").map((o) => o.body).filter(Boolean));
    for (const op of this.ops) {
      op.meshes = this.meshesOf(op);
      if (op.kind === "touch") continue;
      for (const m of op.meshes) add(m, op);
      if (!op.body || op.kind === "accessory") continue;
      for (const bid of this.bodiesUnder(op.body)) {
        if (bid !== op.body && (keyBodies.has(bid) || this.accessories.has(bid))) continue;
        const body = this.bodies.get(bid);
        if (body) body.obj.traverse((m) => { if (m.isMesh && m.userData.bodyId === bid) add(m, op); });
      }
    }
    this.opByName = new Map();
    for (const op of this.ops) {
      if (op.role) this.opByName.set(op.role, op);
      if (op.kind === "accessory") for (const m of op.acc.mates) this.opByName.set(m.name, op);
    }
    // World inputs (owner: scene enums and source: scene numbers).
    this.envEnums = [];
    this.envNumbers = [];
    const defaults = this.spec.environment_defaults || {};
    for (const v of this.pack.vars || []) {
      if (v.kind === "scene") this.envEnums.push({ name: v.name, values: v.values, init: defaults[v.name] ?? v.init ?? v.values[0] });
      else if (v.kind === "number" && v.source === "scene") this.envNumbers.push({ name: v.name, unit: v.unit, min: v.min, max: v.max, init: defaults[v.name] ?? v.init ?? 0 });
    }
    this.progVars = new Set((this.pack.vars || []).filter((v) => v.kind === "var").map((v) => v.name));
    this.mateNames = new Set([...(this.pack.mates || []).map((m) => m.name), ...(this.pack.vars || []).filter((v) => v.kind === "mate").map((v) => v.name)]);
    this.sceneNames = new Set(this.envEnums.map((e) => e.name));
    this.worldNames = new Set([...this.sceneNames, ...this.envNumbers.map((n) => n.name)]);
    // Event rules by the event they wait for, to explain a press that nothing answered.
    this.rulesByEvent = new Map();
    for (const r of this.pack.rules || []) {
      const k = !r.disabled && whenKey(r.when);
      if (!k) continue;
      if (!this.rulesByEvent.has(k)) this.rulesByEvent.set(k, []);
      this.rulesByEvent.get(k).push(r);
    }
    // Program states and numbers the device shows: read by a display, a lamp, a motor or a lock (a sound is not seen).
    // A recording notes a rule only by such a change; the rest is the program's bookkeeping.
    // A state the program itself marks hidden is internal even when an output reads it.
    this.shownVars = new Set();
    for (const e of this.pack.effects || []) {
      if (e.do === "sound") continue;
      for (const ir of [e.while, e.text_expr, e.trigger, ...Object.values(e.fields || {})]) for (const n of irNames(ir)) this.shownVars.add(n);
    }
    for (const v of this.pack.vars || []) if (v.hidden) this.shownVars.delete(v.name);
    // Numbers kept in a unit of time (a delay that the clock runs down), in seconds per unit.
    const PER = { s: 1, sec: 1, second: 1, seconds: 1, min: 60, minute: 60, minutes: 60, h: 3600, hr: 3600, hour: 3600, hours: 3600 };
    this.timeUnit = new Map((this.pack.vars || []).filter((v) => v.kind === "number" && PER[v.unit]).map((v) => [v.name, PER[v.unit]]));
    // Self-rearming timer rules (blink clocks) and what they toggle: internal oscillators, kept out of the log.
    this.periodic = new Set();
    this.periodicVars = new Set();
    for (const r of this.pack.rules || []) {
      const w = r.when || {};
      if (w.op === "event.expires" && r.then.some((a) => a.timer === w.timer && (a.do === "start" || a.do === "restart"))) {
        this.periodic.add(r.id);
        for (const a of r.then) if (a.set) this.periodicVars.add(a.set);
      }
    }
    // ... and those built from a time-driven number and a band of it: a rule fired by the band that resets the number
    // driving the band (a blink clock without a timer)
    for (const sense of (this.pack.runtime && this.pack.runtime.senses) || []) {
      if (!sense.from) continue;
      for (const r of this.pack.rules || []) {
        const w = r.when || {};
        if (w.op !== "event.becomes" || w.var !== sense.name || !r.then.some((a) => a.set === sense.from)) continue;
        this.periodic.add(r.id);
        this.periodicVars.add(sense.name);
        for (const a of r.then) if (a.set) this.periodicVars.add(a.set);
      }
    }
    this.blinkEffects = new Set((this.pack.effects || []).filter((e) => irLeaves(e.while).some((l) => this.periodicVars.has(l.var))).map((e) => e.id));
    this.timerNames = new Set((this.pack.vars || []).filter((v) => v.kind === "timer").map((v) => v.name));
    this.worldSenses = new Set(((this.pack.runtime && this.pack.runtime.senses) || [])
      .filter((x) => [x.from, ...(x.delta || [])].some((n) => n && this.worldNames.has(n))).map((x) => x.name));
    this.latched = new Set();
  }

  opOfAccessory(acc) {
    return this.ops.find((o) => o.kind === "accessory" && o.acc === acc);
  }

  meshesOf(op) {
    if (!op) return [];
    if (op.meshes) return op.meshes;
    if (op.kind === "touch") return op.region ? [op.region.plane] : [];
    const fromPrims = (op.prims || []).map((p) => this.meshOfPrim(p)).filter(Boolean);
    if (fromPrims.length) return fromPrims;
    const body = op.body && this.bodies.get(op.body);
    if (!body) return [];
    const out = [];
    body.obj.traverse((m) => { if (m.isMesh && m.userData.bodyId === op.body) out.push(m); }); // screens/touch planes carry no bodyId
    return out;
  }

  // ---- executor ----
  resetDevice() {
    this.q = {}; // BDL joint name → reading (tick accurate)
    this.qAsset = {}; // asset joint id → reading
    this.qVis = {}; // asset joint id → displayed value (smoothed)
    for (const [id, j] of this.joints) {
      this.qAsset[id] = j.q0;
      this.qVis[id] = j.q0;
    }
    for (const j of this.bdlJoints) {
      const aj = this.joints.get(j.asset);
      this.q[j.joint] = aj ? aj.q0 : this.restQ[j.asset] ?? 0;
    }
    this.held = new Map(); // BDL joint → reading while held
    this.releasing = new Map(); // BDL joint → reading to return to on the next tick
    this.pendingRelease = new Set(); // presses still waiting for their minimum sampled duration
    this.drives = new Map(); // BDL joint → { target, speed }
    this.latched = new Set();
    this.holding = new Set(); // presses made by a pointer or key (time runs at 1× while any is held)
    this.pointerOps = new Map();
    this.touches = {};
    for (const t of (this.pack.bindings && this.pack.bindings.touches) || []) this.touches[t.role] = false;
    for (const op of this.ops) if (op.latch != null) op.mechLatched = false;
    for (const acc of this.accessories.values()) Object.assign(acc, { mode: "rest", mate: null, out: null, anim: null, lastMate: null, home: null, unlocked: false });
    for (const row of this.power) row.engaged = true;
    this.mateCommands = {};
    this.lockShown = new Set();
    this.soundsOn = new Set();
    this.scene0 = {};
    for (const e of this.envEnums) this.scene0[e.name] = e.init;
    for (const n of this.envNumbers) this.scene0[n.name] = n.init;
    // Power-on start (`power_on_start_v1`, as in the pipeline's BDL bridge): 2 preparation ticks use the program's
    // declared scene enum initial values; the first visible tick supplies the actual world inputs, so the program
    // sees "plugged in" and the other start-up changes as events.
    const prepScene = { ...this.scene0 };
    for (const v of this.pack.vars || []) if (v.kind === "scene" && v.init != null) prepScene[v.name] = v.init;
    this.sceneVals = prepScene;
    const cfg = this.resetCfg || this.fallbackResetConfig();
    this.state = bdlReset(this.pack, { ...cfg, mates: this.mateReadings(this.qAsset), touches: { ...this.touches } });
    this.lastCommands = {};
    this.prevTrace = null;
    this.tick = 0;
    $("log").innerHTML = "";
    this.lastLogKey = null;
    this.doTick();
    this.doTick();
    // Parts the program sees as joined start seated (they then follow their base, e.g. a rack on a door).
    const mates = (this.prevTrace && this.prevTrace.mates) || {};
    for (const acc of this.accessories.values()) {
      const seated = acc.mates.find((m) => mates[m.name] && mates[m.name].value === "joined");
      if (seated) Object.assign(acc, { mode: "attached", mate: seated, lastMate: seated, home: seated });
    }
    this.tick = 0; // the episode clock starts after the preparation ticks
    this.sceneVals = { ...this.scene0 };
    this.renderEnv();
    if (this.tour) this.setTourStep(0);
  }

  fallbackResetConfig() {
    // Bundles exported before reset_config existed: derive the same shape from the controls.
    const button_travel = {}, joint_limits = {};
    for (const j of this.bdlJoints) {
      const aj = this.joints.get(j.asset);
      if (aj && aj.lower != null && aj.upper != null) joint_limits[j.joint] = [aj.lower, aj.upper];
      if (j.kind === "button") {
        const c = this.ops.find((c) => c.kind === "button" && c.bdl === j.joint);
        if (c) button_travel[j.joint] = [c.release, c.press];
      }
    }
    return { button_travel, joint_limits };
  }

  doTick() {
    const dt = this.dt;
    for (const op of [...this.pendingRelease]) if (this.tick >= op.minRelease) { this.pendingRelease.delete(op); this.doRelease(op); }
    const intent = {};
    for (const [j, q] of this.held) intent[j] = q;
    for (const [j, q] of this.releasing) intent[j] = q;
    this.releasing.clear();
    for (const [j, d] of this.drives) {
      const cur = this.q[j] ?? 0;
      const delta = d.target - cur;
      const stepAmt = d.speed * dt;
      intent[j] = Math.abs(delta) <= stepAmt ? d.target : cur + Math.sign(delta) * stepAmt;
    }
    // Drives reach a joint only through an engaged power connection.
    let commands = this.lastCommands;
    const off = this.poweredOff();
    if (off.size) {
      commands = {};
      for (const [role, cmd] of Object.entries(this.lastCommands)) {
        const bj = cmd.joint || (this.bdlJoints.find((b) => b.role === role) || {}).joint;
        if (cmd.verb !== "joint_clamp" && off.has(this.bdlToAsset(bj))) continue;
        commands[role] = cmd;
      }
    }
    const before = { ...this.q };
    const g = groundIntent({ pack: this.pack, lastCommands: commands, currentQpos: this.q, intent, dt });
    for (const j of g.blocked || []) this.onBlocked(j);
    for (const [j, d] of this.drives) if (Math.abs((g.qpos[j] ?? 0) - d.target) < 1e-9) this.drives.delete(j);
    this.q = g.qpos;
    for (const j of this.bdlJoints) this.qAsset[j.asset] = this.q[j.joint] ?? this.qAsset[j.asset];
    this.applyGears(before);
    const mates = this.mateReadings(this.qAsset);
    const res = bdlStep(this.pack, this.state, { ...this.q }, dt, { ...this.sceneVals }, mates, { ...this.touches });
    this.state = res.values;
    this.lastCommands = res.joint_commands || {};
    this.mateCommands = res.mate_commands || {};
    this.driven = new Set(Object.keys(intent));
    this.tick += 1;
    this.applyOutputs(res);
    this.explain(res.trace);
    if (this.cap) this.capTimers(res.trace);
    this.prevTrace = res.trace;
    if (this.tour) this.checkTour(res.trace);
  }

  applyGears(before) {
    // Gear-coupled joints turn together: whichever end moved this tick carries the other by the ratio.
    for (const g of this.gears) {
      const ba = this.assetToBdl.get(g.a) || g.a, bb = this.assetToBdl.get(g.b) || g.b;
      const prevA = before[ba] ?? this.qAsset[g.a], prevB = before[bb] ?? this.qAsset[g.b];
      const da = (this.q[ba] ?? this.qAsset[g.a]) - prevA, db = (this.q[bb] ?? this.qAsset[g.b]) - prevB;
      if (Math.abs(da) > 1e-12 && Math.abs(db) < 1e-12) {
        this.qAsset[g.b] += g.ratio * da;
        if (bb in this.q) this.q[bb] = this.qAsset[g.b];
      } else if (Math.abs(db) > 1e-12 && Math.abs(da) < 1e-12) {
        this.qAsset[g.a] += db / g.ratio;
        if (ba in this.q) this.q[ba] = this.qAsset[g.a];
      }
    }
  }

  onBlocked(joint) {
    // The visitor pushed a joint that a program `joint_clamp` holds: stop pushing and say why.
    const cmd = Object.values(this.lastCommands).find((c) => c.verb === "joint_clamp" && (c.joint === joint || this.bdlJoints.find((b) => b.role === c.role && b.joint === joint)));
    const op = this.ops.find((o) => o.bdl === joint && o.kind !== "button") || this.ops.find((o) => o.bdl === joint);
    if (this.drives.has(joint)) this.drives.delete(joint);
    if (!op || !cmd) return;
    if (this.held.has(joint)) {
      if (this.lockShown.has(op)) return; // one note per press of a held control
      this.lockShown.add(op);
    }
    this.explainLock(op, cmd.id, cmd.role);
  }

  explainLock(op, effectId, target) {
    const now = performance.now();
    this.lockCount = (this.lockCount || 0) + 1;
    const eff = (this.pack.effects || []).find((e) => e.id === effectId);
    const cond = eff && eff.while ? irText(eff.while) : "";
    const deps = [];
    const holds = [];
    for (const leaf of irLeaves(eff && eff.while)) {
      const dep = this.opByName.get(leaf.var);
      if (!dep || dep === op || deps.includes(dep)) continue;
      deps.push(dep);
      if ((dep.kind === "button" || dep.kind === "touch" || dep.kind === "momentary") && leaf.value === "released") holds.push(dep);
    }
    const label = op ? op.label : pretty(target);
    let hint = "";
    if (holds.length) hint = `Keep ${holds.map((d) => `<b>${esc(d.label)}</b>`).join(", ")} pressed (Shift-click it, or its 📌 in the panel) while you do this.`;
    else if (deps.length) hint = `Change first: ${deps.map((d) => `<b>${esc(d.label)}</b>`).join(", ")}.`;
    else if (eff && eff.while) hint = `It stays locked while ${esc(this.plainCond(eff.while))}.`;
    this.addLog([{
      cls: "ev-lock", badge: "locked",
      html: `<span class="effect">${esc(label)}</span> is held in place by <code>${esc(effectId)}</code>${hint ? `<div class="hint">${hint}</div>` : ""}`,
      text: eff ? `while ${cond}\n  → ${eff.do.replace("_", " ")} ${eff.target}` : "",
    }]);
    // a recording names the parts without their seats, as its refusals do
    this.toast(`🔒 ${label} is locked${eff && eff.while ? ` while ${this.plainCond(eff.while, !!this.cap)}` : ""}`, 4000);
    const until = now + 2600;
    this.flashes = (this.flashes || []).filter((f) => f.until > now).concat(deps.map((d) => ({ op: d, until })));
    for (const d of deps) if (d.button) { d.button.classList.remove("pulse"); void d.button.offsetWidth; d.button.classList.add("pulse"); }
  }

  applyOutputs(res) {
    this.lit = new Map();
    for (const e of res.emissives || []) {
      if ((e.level ?? 1) <= 0) continue;
      const had = this.lit.get(e.part);
      if (!had || (e.level ?? 1) > (had.level ?? 1)) this.lit.set(e.part, e);
    }
    const shown = new Map();
    for (const h of res.hud || []) {
      const key = h.part || h.id;
      shown.set(key, shown.has(key) ? `${shown.get(key)} ${h.text}` : String(h.text ?? ""));
    }
    for (const [part, scr] of this.screens) this.drawScreen(scr, shown.get(part) || "");
    this.renderState(res.trace, shown);
    // Sounds: announce when one starts (a looping sound repeats its trigger every tick).
    const now = new Set();
    for (const t of res.triggers || []) {
      if (t.verb !== "sound" && t.do !== "sound") continue;
      const key = String(t.id || t.clip || "sound");
      now.add(key);
      if (!this.soundsOn.has(key)) this.toast(`♪ ${pretty(key)}`);
    }
    this.soundsOn = now;
    this.updateOutputs(shown);
  }

  setupOutputs() {
    // The stage panel lists every display (with what it shows) and every lamp; a change makes its row flash.
    const box = $("outputs"), body = $("out-body");
    body.innerHTML = "";
    this.outDisplays = new Map();
    this.outLamps = new Map();
    const displays = (this.spec.displays || []).filter((d) => this.screens.has(d.part || d.id));
    const lamps = [...this.lampMeshes.keys()];
    box.hidden = !displays.length && !lamps.length;
    if (box.hidden) return;
    $("out-title").textContent = displays.length && lamps.length ? "Displays & lights" : displays.length ? "Displays" : "Lights";
    const hudOf = (part) => (this.pack.effects || []).filter((e) => e.do === "hud" && (e.target === part || (e.fields && e.fields.part === part)));
    this.displayOfVar = new Map(); // a state or number -> the display whose text shows it (a recording's countdown reads it there)
    for (const d of displays) {
      const part = d.part || d.id;
      for (const e of hudOf(part)) if (e.text_expr) for (const n of irNames(e.text_expr)) if (!this.displayOfVar.has(n)) this.displayOfVar.set(n, part);
      const reads = uniq(hudOf(part).flatMap((e) => {
        if (e.text_expr) return irNames(e.text_expr);
        const vars = irLeaves(e.while).map((l) => l.var);
        return vars.length && vars.every((n) => this.worldNames.has(n)) ? vars : [];
      })).filter((n) => this.worldNames.has(n));
      const row = document.createElement("div");
      row.className = "out-row";
      row.innerHTML = `<span class="out-name"></span><span class="lcd blank">—</span>`;
      if (CAPTURE) row.classList.add("cap-quiet");
      row.querySelector(".out-name").textContent = pretty(part);
      row.title = "Click to look at this display";
      if (reads.length) {
        row.dataset.world = "1"; // left out of recordings: operating the device never changes it
        row.title = `Shows the simulator setting ${reads.map((n) => `“${pretty(n)}”`).join(", ")}, which operating the device does not change (see Simulator settings at the bottom). Click to look at this display.`;
      }
      row.addEventListener("click", () => this.showPart(part));
      body.append(row);
      this.outDisplays.set(part, { row, lcd: row.querySelector(".lcd"), text: null, flashed: 0 });
    }
    if (lamps.length) {
      const wrap = document.createElement("div");
      wrap.className = "out-lamps";
      for (const part of lamps) {
        const el = document.createElement("button");
        el.type = "button";
        el.className = "lamp";
        el.innerHTML = `<i></i><span></span>`;
        el.querySelector("span").textContent = pretty(part);
        el.title = "Click to look at this light";
        el.addEventListener("click", () => this.showPart(part));
        wrap.append(el);
        this.outLamps.set(part, { el, dot: el.querySelector("i"), on: null });
      }
      if (CAPTURE) {
        // lit lamps a recording has no room for are counted, so that one leaving the list does not read as going dark
        this.capMore = document.createElement("span");
        this.capMore.className = "cap-more";
        this.capMore.hidden = true;
        wrap.append(this.capMore);
      }
      body.append(wrap);
    }
    this.outSounds = document.createElement("div");
    this.outSounds.className = "out-sounds";
    body.append(this.outSounds);
    this.outCompact = displays.length > 8 || lamps.length > 10;
    this.outAll = false;
    this.outFold = document.createElement("button");
    this.outFold.type = "button";
    this.outFold.className = "out-fold";
    this.outFold.addEventListener("click", () => { this.outAll = !this.outAll; this.foldOutputs(); });
    body.append(this.outFold);
    this.foldOutputs();
    if (CAPTURE && !lamps.length && displays.length === body.querySelectorAll(".out-row[data-world]").length) box.hidden = true;
    let closed = !CAPTURE && $("canvas").clientWidth < 640;
    try { const v = localStorage.getItem("artilogic.outputs"); if (v) closed = v === "closed"; } catch (e) { /* storage unavailable */ }
    box.classList.toggle("closed", closed);
    $("out-head").onclick = () => {
      box.classList.toggle("closed");
      try { localStorage.setItem("artilogic.outputs", box.classList.contains("closed") ? "closed" : "open"); } catch (e) { /* storage unavailable */ }
    };
  }

  foldOutputs() {
    // Compact mode (many displays or lamps): show the displays that show something and the lamps that are lit.
    let blank = 0, off = 0;
    for (const o of this.outDisplays.values()) {
      const hide = this.outCompact && !this.outAll && !o.text;
      o.row.hidden = hide;
      if (!o.text) blank += 1;
    }
    for (const o of this.outLamps.values()) {
      const hide = this.outCompact && !this.outAll && !o.on;
      o.el.hidden = hide;
      if (!o.on) off += 1;
    }
    const parts = [];
    if (blank) parts.push(`${blank} blank display${blank > 1 ? "s" : ""}`);
    if (off) parts.push(`${off} light${off > 1 ? "s" : ""} off`);
    this.outFold.hidden = !this.outCompact || !parts.length;
    this.outFold.textContent = this.outAll ? "Show only what is on" : `+ ${parts.join(", ")} · show all`;
  }

  updateOutputs(shown) {
    if (!this.outDisplays) return;
    let folded = false;
    const now = performance.now();
    for (const [part, o] of this.outDisplays) {
      const text = shown.get(part) || "";
      if (o.text === text) continue;
      const first = o.text === null;
      if (!o.text !== !text) folded = true;
      // a blink (shown briefly, blank for less than 1.5 s, back with the same text) is not a change
      const blink = !!text && !o.text && text === o.lastText && now - (o.blankAt ?? -1e9) < 1500;
      if (o.text && !text) { o.blankAt = now; o.textSpan = now - (o.textSince ?? -1e9); }
      if (text && !o.text) o.textSince = now;
      if (text) o.lastText = text;
      o.text = text;
      o.lcd.textContent = text || "—";
      o.lcd.classList.toggle("blank", !text);
      if (!first && !blink && now - o.flashed > 1200) { o.flashed = now; o.row.classList.remove("flash"); void o.row.offsetWidth; o.row.classList.add("flash"); }
      if (!first && !blink && this.cap && !this.cap.awaitMove) o.changedAt = now; // changed by the hand's moves (not by powering up)
    }
    for (const [part, o] of this.outLamps) {
      const e = this.lit.get(part);
      const color = e ? e.color || "#ffd34d" : "";
      if (o.on === color) continue;
      if (!o.on !== !color) folded = true;
      // a blink (dark for less than 1.5 s) is not a new lighting: the lamp keeps its place in a recording's list
      if (color && !o.on && now - (o.offAt ?? -1e9) > 1500) o.litAt = now;
      if (color && !o.on) o.onSince = now;
      if (!color && o.on) { o.offAt = now; o.onSpan = now - (o.onSince ?? -1e9); }
      o.on = color;
      o.el.classList.toggle("on", !!e);
      // a lit lamp: a filled dot with a dark ring; a white one is drawn warm, so it does not read as an empty circle
      const hex = /^#?([0-9a-f]{6})$/i.exec(color || "");
      const lum = hex ? ["0x" + hex[1].slice(0, 2), "0x" + hex[1].slice(2, 4), "0x" + hex[1].slice(4, 6)].map(Number).reduce((a, v, i) => a + v * [0.299, 0.587, 0.114][i], 0) / 255 : 0;
      const fill = lum > 0.85 ? "#ffd84a" : color;
      o.dot.style.background = fill;
      o.dot.style.boxShadow = e ? `0 0 0 2px rgba(0, 0, 0, 0.55), 0 0 9px 2px ${fill}` : "";
    }
    if (folded && this.outCompact) this.foldOutputs();
    if (this.cap) {
      // A recording lists the two displays the hand's moves changed last and the six lamps lit last (a blinking lamp keeps
      // its row through its dark moments); nothing else.
      // blinking (lit or shown for less than 1.5 s at a time, dark or blank for less than 1.5 s) still counts as on, so
      // its row stays; a lamp or display switched off after a long time on leaves the list at once
      const blinking = (offAt, span) => offAt != null && now - offAt < 1500 && (span ?? Infinity) < 1500;
      const showing = (o) => !!o.text || blinking(o.blankAt, o.textSpan);
      const shownD = new Set([...this.outDisplays.values()].filter((o) => o.changedAt && showing(o) && !o.row.dataset.world).sort((a, b) => b.changedAt - a.changedAt).slice(0, 2));
      for (const o of this.outDisplays.values()) o.row.classList.toggle("cap-quiet", !shownD.has(o));
      const glowing = (o) => !!o.on || blinking(o.offAt, o.onSpan);
      const lit = [...this.outLamps.values()].filter(glowing).sort((a, b) => (b.litAt || 0) - (a.litAt || 0));
      const shownL = new Set(lit.slice(0, 6));
      // what a recording lists it shows, a blinking lamp through its dark moments too (the folding of the viewer's panel
      // hides lamps that are off at this instant)
      for (const o of this.outLamps.values()) { o.el.classList.toggle("cap-quiet", !shownL.has(o)); if (shownL.has(o)) o.el.hidden = false; }
      for (const o of shownD) o.row.hidden = false;
      if (this.capMore) {
        const more = lit.slice(shownL.size).filter((o) => o.on).length; // lit at this instant (not lamps just switched off)
        this.capMore.hidden = more <= 0;
        if (more > 0) this.capMore.textContent = `+ ${more} more lit`;
      }
      $("outputs").hidden = !shownD.size && !shownL.size;
    }
    const snd = [...(this.soundsOn || [])].map((k) => `<span>♪ ${esc(pretty(k))}</span>`).join("");
    if (snd !== this.outSoundHtml) { this.outSounds.innerHTML = snd; this.outSoundHtml = snd; }
  }

  showPart(part) {
    // Look at a display or a lamp from the side it faces.
    const meshes = [...(this.lampMeshes.get(part) || [])];
    const scr = this.screens.get(part);
    if (scr) meshes.push(scr.plane);
    if (!meshes.length) return;
    this.root.updateMatrixWorld(true);
    const box = new THREE.Box3();
    for (const m of meshes) box.expandByObject(m);
    let dir = null;
    if (scr) dir = scr.plane.getWorldDirection(new THREE.Vector3()).add(new THREE.Vector3(0, 0.3, 0)).normalize();
    else {
      // a lamp faces away from the middle of the part that carries it (an LED array on the front of a lamp head)
      const body = this.bodies.get(meshes[0].userData.bodyId);
      let face = null;
      if (body) {
        const bb = new THREE.Box3().expandByObject(body.obj);
        const out = box.getCenter(new THREE.Vector3()).sub(bb.getCenter(new THREE.Vector3()));
        if (out.length() > 0.15 * bb.getSize(new THREE.Vector3()).length() / 2) face = out.normalize();
      }
      dir = this.viewDirFor({ kind: "part", meshes, face }, box);
    }
    this.focusBox(box, 2.6, false, dir);
    this.partFlash = { meshes: new Set(meshes), until: performance.now() + 2000 };
  }

  // ---- explanation log ----
  explain(trace) {
    const prev = this.prevTrace;
    if (!prev) return;
    const entries = [];
    const external = new Set([...this.bdlJoints.map((j) => j.role), ...Object.keys(this.touches), ...this.envEnums.map((e) => e.name),
      ...[...this.accessories.values()].flatMap((a) => a.mates.map((m) => m.name))]);
    const roleJoint = new Map(this.bdlJoints.map((j) => [j.role, j.joint]));
    const changed = new Map();
    for (const [k, v] of Object.entries(trace.vars || {})) if (prev.vars && prev.vars[k] !== v) changed.set(k, v);
    const stateChanged = [...changed.keys()].some((k) => this.progVars.has(k) && !this.periodicVars.has(k));
    // Lights, displays and locks switching on or off are effects too (blinking aside).
    const fx = (t) => new Set((t.effects || []).filter((id) => !this.blinkEffects.has(id)));
    const fxPrev = fx(prev), fxNow = fx(trace);
    const lockKey = [...Object.values(this.lastCommands || {}).filter((c) => c.verb === "joint_clamp").map((c) => c.id), ...Object.values(this.mateCommands || {}).map((c) => c.id)].sort().join("|");
    const effectsChanged = fxPrev.size !== fxNow.size || [...fxNow].some((id) => !fxPrev.has(id)) || lockKey !== this.lockKey;
    this.lockKey = lockKey;
    // A part moved by the device (a motor, a gear, a rack the program pushes out) is not the visitor's move.
    const mateByDevice = (name) => {
      const op = this.opByName.get(name);
      if (!op || op.kind !== "accessory") return false;
      const acc = op.acc;
      if (acc.anim || performance.now() - (acc.touchedAt || 0) < 2500) return false;
      const jid = this.parentJointOf.get(acc.body);
      const bj = jid && (this.assetToBdl.get(jid) || jid);
      return !!(bj && bj in this.q && !this.driven.has(bj));
    };
    const rules = new Map((this.pack.rules || []).map((r) => [r.id, r]));
    const whiles = new Map((this.pack.while_rules || []).map((r) => [r.id, r]));
    // What each fired rule actually changed: a cancel of an idle timer or a set to the current value changes nothing.
    const ruleId = (x) => (typeof x === "string" ? x : x && (x.rule || x.id));
    const idleBefore = (t) => prev.timers && prev.timers[t] && prev.timers[t].status === "idle";
    const noop = (rid, a) => (a.do === "cancel" && idleBefore(a.timer)) || (trace.timer_noops || []).some((n) => ruleId(n.rule) === rid && n.timer === a.timer);
    const numChanged = (k) => (prev.numbers || {})[k] !== (trace.numbers || {})[k];
    const effective = new Map();
    for (const id of trace.fired || []) {
      const r = rules.get(id);
      if (r) effective.set(id, r.then.filter((a) => ("timer" in a ? !noop(id, a) : "to_expr" in a ? numChanged(a.set) : changed.has(a.set))));
    }
    const shadowed = (trace.shadowed || []).map(ruleId);
    const answered = new Set([...[...effective].filter(([, acts]) => acts.length).map(([id]) => id), ...shadowed]);
    let anyPassing = false;
    let anySolid = false;
    for (const ev of trace.events || []) {
      const e = parseEvent(ev);
      if (!e || !external.has(e.a)) continue;
      const listeners = this.rulesByEvent.get(`${e.kind}|${e.a}|${e.b}`) || [];
      const heard = listeners.some((r) => answered.has(r.id));
      if (e.kind === "becomes" && e.b === "released" && !heard) continue; // letting go of a key nothing waits for
      // Motion the visitor did not drive this tick (a motor, a servo, a gear, a spring) is the device's.
      const joint = roleJoint.get(e.a);
      const byDevice = joint ? !this.driven.has(joint) : mateByDevice(e.a);
      const passing = joint && this.passingThrough(joint, e); // a knob on its way to a farther position
      const world = this.worldNames.has(e.a);
      if (passing) {
        anyPassing = true;
        this.sweep = joint;
      } else {
        anySolid = true;
        if (joint && joint === this.sweep) this.sweep = null; // the knob reached where it was going
      }
      entries.push({ cls: byDevice ? "ev-device" : world ? "ev-world" : "ev-input", badge: byDevice ? "device" : world ? "setting" : "you", html: this.eventHtml(e, byDevice), ev: e });
      const quiet = !heard && !stateChanged && !effectsChanged && !byDevice && !passing && this.tick > 1;
      const why = listeners.length && quiet ? this.noEffect(e, listeners, trace) : null;
      if (why) entries.push(why);
    }
    // Rules answer a crossed position up to a tick late, through program states, while the knob is still on its way:
    // those count as passing too.
    const sweep = this.sweep && this.drives.get(this.sweep);
    const sweeping = !!sweep && Math.abs(foldPi(sweep.target - (this.q[this.sweep] ?? 0))) > 1e-3;
    if (!sweeping) this.sweep = null;
    const passingTick = (anyPassing || sweeping) && !anySolid;
    for (const [id, acts] of effective) {
      if (!acts.length || this.periodic.has(id)) continue; // changed nothing, or a blink clock ticking
      entries.push({
        cls: "ev-event", badge: "when rule", html: `<code>${esc(id)}</code>: ${acts.map((a) => this.actionHtml(a, trace)).join(", ")}`, text: ruleText(rules.get(id), false),
        rid: id, acts: acts.map((a) => ({ html: this.actionHtml(a, trace), rank: "timer" in a ? 1 : "to_expr" in a ? 2 : 0, v: a.set || null })),
        passing: passingTick, // answers a knob crossing a position on its way elsewhere
      });
    }
    for (const id of trace.while_fired || []) {
      const r = whiles.get(id);
      if (!r) continue;
      const eff = r.then.filter((a) => "set" in a && changed.has(a.set) && changed.get(a.set) === a.to && !this.periodicVars.has(a.set));
      if (!eff.length) continue; // while rules hold their values every tick; show them only when they change something
      entries.push({
        cls: "ev-state", badge: "while rule", html: `<code>${esc(id)}</code>: ${eff.map((a) => this.actionHtml(a, trace)).join(", ")}`, text: ruleText(r, true),
        rid: id, acts: eff.map((a) => ({ html: this.actionHtml(a, trace), rank: 0, v: a.set || null })),
        passing: passingTick,
      });
    }
    this.addLog(entries);
  }

  passingThrough(joint, e) {
    // True while a driven control crosses an intermediate position: the position the drive heads for is not the one
    // the program just saw (role poses from the bindings; detent grids: more than half a detent still to go).
    const d = this.drives.get(joint);
    if (!d) return false;
    if (e.kind === "turned") {
      const op = this.ops.find((o) => o.bdl === joint && o.kind === "turn");
      return !!(op && op.step && Math.abs(d.target - (this.q[joint] ?? 0)) > 0.5 * Math.abs(op.step));
    }
    const binding = this.bdlJoints.find((j) => j.joint === joint);
    const poses = (binding && binding.poses) || [];
    if (!poses.length) return false;
    let best = poses[0];
    for (const p of poses) if (Math.abs(p.q - d.target) < Math.abs(best.q - d.target)) best = p;
    return best.value !== e.b;
  }

  labelOf(name) {
    // A control's own label for its role (its name when the label only lists positions, "OFF / QUIET / FAST"); the
    // name otherwise.
    const op = this.opByName.get(name);
    if (!op || op.kind === "accessory" || op.role !== name) return pretty(name);
    return / \/ /.test(op.label || "") ? pretty(op.id) : op.label;
  }

  stateWords(name, value, negate = false, brief = false) {
    // One state condition in words. Detachable parts read "in place" (the language's mate values joined / apart /
    // misaligned; mate names are <part>_at_<seat>; brief leaves the seat out), keys read "pressed" / "not pressed".
    if (this.mateNames.has(name)) {
      const [part, seat] = name.split("_at_");
      const yes = { joined: "in place", apart: "not in place", misaligned: "set in but not turned to lock" };
      const no = { joined: "not in place", apart: "in place", misaligned: "not set in unturned" };
      const words = (negate ? no : yes)[value] || `${negate ? "not " : ""}${pretty(value)}`;
      return `${pretty(part)} is ${words}${seat && !brief ? ` (${pretty(seat)})` : ""}`;
    }
    const op = this.opByName.get(name);
    if (op && (op.kind === "button" || op.kind === "touch") && (value === "pressed" || value === "released")) {
      return `${this.labelOf(name)} is ${(value === "pressed") !== negate ? "pressed" : "not pressed"}`;
    }
    return `${this.nameOf(name)} ${negate ? "is not" : "is"} ${pretty(value)}`;
  }

  valueWords(name, value) {
    // The current value of a state, in the words stateWords uses.
    if (value == null) return "unknown";
    if (this.mateNames.has(name)) return { joined: "in place", apart: "not in place", misaligned: "set in, not turned" }[value] || pretty(value);
    const op = this.opByName.get(name);
    if (op && (op.kind === "button" || op.kind === "touch") && (value === "pressed" || value === "released")) return value === "pressed" ? "pressed" : "not pressed";
    return pretty(value);
  }

  nameOf(name) {
    if (this.worldNames.has(name)) return `simulator setting “${pretty(name)}”`;
    return this.labelOf(name);
  }

  plainCond(ir, brief = false) {
    // A closed condition in words: control labels and readable names instead of program identifiers (brief: parts
    // without the seat they sit in).
    if (!ir || !ir.nodes) return "";
    const nodes = ir.nodes;
    const rec = (id) => {
      const n = nodes[id];
      if (!n) return "?";
      if (n.op === "bool.and") return n.args.map((a) => (nodes[a] && nodes[a].op === "bool.or" ? `(${rec(a)})` : rec(a))).join(" and ");
      if (n.op === "bool.or") return n.args.map(rec).join(" or ");
      if (n.op === "bool.not") return `not (${rec(n.args[0])})`;
      if (n.op === "cmp.enum.eq") return this.stateWords(n.var, n.value, false, brief);
      if (n.op === "cmp.enum.ne") return this.stateWords(n.var, n.value, true, brief);
      return pretty(n.src || n.op);
    };
    return rec(ir.root);
  }

  eventHtml(e, byDevice) {
    const label = esc(this.labelOf(e.a));
    const value = esc(pretty(e.b));
    if (e.kind === "turned") return `${byDevice ? "The device turned" : "You turned"} <b>${label}</b> one step ${e.b === "cw" ? "clockwise" : "counter-clockwise"}`;
    if (this.worldNames.has(e.a)) return `${esc(pretty(e.a))} → <b>${value}</b>`;
    const op = this.opByName.get(e.a);
    if (op && op.kind === "accessory") return `${label} → <b>${value}</b>`;
    if (e.b === "pressed") return `You pressed <b>${label}</b>`;
    if (e.b === "released") return `You let go of <b>${label}</b>`;
    return `${byDevice ? "The device moved" : "You moved"} <b>${label}</b> to <b>${value}</b>`;
  }

  actionHtml(a, trace) {
    if ("timer" in a) {
      const verb = { start: "starts", cancel: "cancels", pause: "pauses", resume: "resumes", restart: "restarts" }[a.do] || a.do;
      return `${esc(verb)} timer <i>${esc(pretty(a.timer))}</i>`;
    }
    if ("to_expr" in a) {
      const v = trace.numbers && trace.numbers[a.set];
      return `<i>${esc(pretty(a.set))}</i> = <b>${esc(typeof v === "number" ? fmtNum(v) : a.src)}</b>`;
    }
    return `<i>${esc(pretty(a.set))}</i> → <b>${esc(pretty(a.to))}</b>`;
  }

  setterHint(name, values) {
    // How the visitor can bring a program state about: the triggers of the rules that set it.
    const hits = [];
    for (const r of this.pack.rules || []) {
      if (r.disabled || !r.then.some((a) => a.set === name && values.includes(a.to))) continue;
      const w = r.when || {};
      if (w.op === "event.becomes" && (this.worldNames.has(w.var) || this.worldSenses.has(w.var))) continue; // a setting is not an operation
      let how = null;
      if (w.op === "event.becomes") {
        const op = this.opByName.get(w.var);
        if (op && op.kind !== "accessory" && op.role === w.var) how = w.value === "pressed" ? `press ${op.label}` : `move ${op.label} to ${pretty(w.value)}`;
        else how = `${this.nameOf(w.var)} becomes ${pretty(w.value)}`;
      } else if (w.op === "event.turned") how = `turn ${this.labelOf(w.role)}`;
      else if (w.op === "event.expires") how = `timer ${pretty(w.timer)} runs out`;
      const same = how && hits.find((h) => h.how === how);
      if (same) same.id += `, ${r.id}`;
      else if (how) hits.push({ how, id: r.id });
      if (hits.length >= 2) break;
    }
    if (!hits.length) {
      const r = (this.pack.while_rules || []).find((x) => x.then.some((a) => a.set === name && values.includes(a.to)));
      if (r) hits.push({ how: `while ${this.plainCond(r.while)}`, id: r.id });
    }
    return hits;
  }

  reasonText(w, html = true, hints = false, brief = false) {
    // brief: the condition alone, without the current value or the seat (a recording's one-line note)
    const b = (t) => (html ? `<b>${esc(t)}</b>` : t);
    const e = (t) => (html ? esc(t) : t);
    const hint = (name, values) => {
      if (!html || !hints || !this.progVars.has(name)) return "";
      const hs = this.setterHint(name, values);
      return hs.length ? `<span class="via"> — ${hs.map((h) => `${esc(h.how)} (<code>${esc(h.id)}</code>)`).join(" or ")}</span>` : "";
    };
    if (w.not) return `not (${e(w.not)})`;
    if (w.leaf) {
      const n = w.leaf;
      const ne = n.op === "cmp.enum.ne";
      if (brief) return e(this.stateWords(n.var, n.value, ne, true));
      return `${e(this.stateWords(n.var, n.value, ne))} (now ${e(this.valueWords(n.var, w.now))})${ne ? "" : hint(n.var, [n.value])}`;
    }
    if (w.any) {
      const singles = w.any.every((alt) => alt.length === 1 && alt[0].leaf && alt[0].leaf.op === "cmp.enum.eq");
      const vars = uniq(w.any.map((alt) => alt[0] && alt[0].leaf && alt[0].leaf.var));
      if (singles && vars.length === 1) {
        const vals = w.any.map((alt) => alt[0].leaf.value);
        if (brief) return `${e(this.nameOf(vars[0]))} is ${vals.map((v) => b(pretty(v))).join(" or ")}`;
        return `${e(this.nameOf(vars[0]))} is ${vals.map((v) => b(pretty(v))).join(" or ")} (now ${e(pretty(w.any[0][0].now ?? "unknown"))})${hint(vars[0], vals)}`;
      }
      return `either ${w.any.map((alt) => alt.map((x) => this.reasonText(x, html, false, brief)).join(" and ")).join(", or ")}`;
    }
    return "";
  }

  noEffect(e, listeners, trace) {
    // An input nothing answered: list the rules waiting for it and the conditions that are not met yet.
    const look = (name) => {
      if (trace.roles && name in trace.roles) return trace.roles[name];
      if (trace.vars && name in trace.vars) return trace.vars[name];
      if (trace.senses && name in trace.senses) return trace.senses[name];
      if (trace.mates && trace.mates[name]) return trace.mates[name].value;
      if (trace.timers && trace.timers[name]) return trace.timers[name].status;
      if (trace.touches && trace.touches[name]) return trace.touches[name].value;
      return undefined;
    };
    const worldFix = (why) => why.some((w) => w.leaf && this.sceneNames.has(w.leaf.var));
    // Conditions that ask to undo something ("is not in place": usually a fault message) or wait on an internal timer
    // are rarely what the visitor is after: list them last.
    const leavesOf = (why) => why.flatMap((w) => (w.leaf ? [w.leaf] : w.any ? w.any.flat().filter((x) => x.leaf).map((x) => x.leaf) : []));
    const penalty = (why) => (leavesOf(why).some((l) => l.op === "cmp.enum.ne") ? 1 : 0) + (leavesOf(why).some((l) => this.timerNames.has(l.var)) ? 1 : 0);
    const order = (a, b) => penalty(a.why) - penalty(b.why) || reasonSize(a.why) - reasonSize(b.why) || worldFix(b.why) - worldFix(a.why);
    const cands = listeners.map((r) => ({ r, why: unmet(r.if, look) })).filter((c) => c.why.length).sort(order);
    if (!cands.length) return null; // every waiting rule's condition holds (it ran and changed nothing): nothing to explain
    const keyOf = (w) => (w.leaf ? `${w.leaf.var}|${w.leaf.op}|${w.leaf.value}` : w.any ? `any(${w.any.map((alt) => alt.map(keyOf).sort().join("&")).sort().join("|")})` : `not(${w.not})`);
    const common = cands.length > 1 ? cands[0].why.filter((w) => cands.every((c) => c.why.some((x) => keyOf(x) === keyOf(w)))) : [];
    const shared = new Set(common.map(keyOf));
    const rest = cands.map((c) => ({ r: c.r, why: c.why.filter((w) => !shared.has(keyOf(w))) })).sort(order);
    const SHOW = 4;
    const line = (c, hints) => `<li><code>${esc(c.r.id)}</code>${c.why.length ? ` needs ${c.why.map((w) => this.reasonText(w, true, hints)).join(" and ")}` : ""}</li>`;
    // "did not respond", not "nothing happened": a door the program ignores still opens
    let html = "The program did not respond. ";
    if (common.length) {
      html += `The ${cands.length} rules waiting for this all need ${common.map((w) => this.reasonText(w, true, true)).join(" and ")}`;
      const differing = rest.filter((c) => c.why.length);
      if (differing.length) html += `<div class="then">and then, depending on the rule:</div><ul class="needs">${differing.slice(0, SHOW).map((c) => line(c, false)).join("")}${differing.length > SHOW ? `<li class="more">and ${differing.length - SHOW} more</li>` : ""}</ul>`;
    } else {
      html += `It answers this only when:<ul class="needs">${cands.slice(0, SHOW).map((c, i) => line(c, i === 0)).join("")}${cands.length > SHOW ? `<li class="more">or ${cands.length - SHOW} more rules, each with its own condition</li>` : ""}</ul>`;
    }
    const first = common.length ? common[0] : cands[0].why[0];
    if (!this.worldNames.has(e.a) && e.a in (trace.roles || {})) {
      // a recording names the move just above the note, so the note only says what the input waits for
      if (this.cap) this.cap.pending.push({ cls: "ev-noeffect", badge: "No response", html: esc(`works only when ${this.reasonText(first, false, false, true)}`) });
      else this.toast(`No response to ${this.labelOf(e.a)}: needs ${this.reasonText(first, false)}`, 4500);
      this.flashDeps(common.length ? common : cands[0].why);
    }
    return { cls: "ev-noeffect", badge: "no response", html };
  }

  flashDeps(why) {
    const now = performance.now();
    const names = uniq(why.flatMap((w) => (w.leaf ? [w.leaf.var] : w.any ? w.any.flat().filter((x) => x.leaf).map((x) => x.leaf.var) : [])));
    const ops = names.map((n) => this.opByName.get(n)).filter(Boolean);
    this.flashes = (this.flashes || []).filter((f) => f.until > now).concat(ops.map((op) => ({ op, until: now + 2600 })));
    for (const op of ops) if (op.button) { op.button.classList.remove("pulse"); void op.button.offsetWidth; op.button.classList.add("pulse"); }
    for (const n of names) {
      const el = this.worldNames.has(n) && $(`env-${n}`);
      if (el) { el.classList.remove("pulse"); void el.offsetWidth; el.classList.add("pulse"); }
    }
  }

  setWorld(name, value) {
    // Set a simulator setting as in the Simulator settings card (numbers are logged; enums log as events).
    if (!this.worldNames.has(name)) return;
    const num = this.envNumbers.find((n) => n.name === name);
    const v = num ? Number(value) : value;
    if (num && !Number.isFinite(v)) return;
    this.sceneVals[name] = v;
    const el = $(`env-${name}`);
    if (el) { el.value = v; el.classList.remove("pulse"); void el.offsetWidth; el.classList.add("pulse"); }
    if (num) this.addLog([{ cls: "ev-world", badge: "setting", html: `${esc(pretty(name))} → <b>${esc(fmtNum(v))}${num.unit ? ` ${esc(num.unit)}` : ""}</b>` }]);
    this.toast(`Simulator setting “${pretty(name)}” is now ${num ? fmtNum(v) : pretty(v)}`);
  }

  addLog(entries) {
    if (!entries.length) return;
    if (this.cap) {
      for (const e of entries) this.capLog(e);
      this.capFlush();
    }
    const t = (this.tick * this.dt).toFixed(1);
    const log = $("log");
    for (const e of [...entries].reverse()) {
      const key = `${e.cls}|${e.html}`;
      if (key === this.lastLogKey && log.firstChild) {
        const n = log.firstChild;
        n.dataset.count = String(Number(n.dataset.count || 1) + 1);
        n.querySelector(".t").textContent = `t=${t}s ×${n.dataset.count}`;
        continue;
      }
      this.lastLogKey = key;
      const li = document.createElement("li");
      li.className = `${e.cls} fresh${e.text ? " has-rule" : ""}`;
      const tip = { "when rule": "A when rule fires once, when its trigger happens.", "while rule": "A while rule acts for as long as its condition holds." }[e.badge];
      li.innerHTML = `<div class="why"><span class="t">t=${t}s</span><span class="badge"${tip ? ` title="${tip}"` : ""}>${e.badge}</span>${e.html}${e.text ? `<span class="show-rule" title="Show the rule's program text">rule ▸</span>` : ""}</div>` + (e.text ? `<pre class="rule">${esc(e.text)}</pre>` : "");
      log.prepend(li);
    }
    while (log.children.length > 60) log.lastChild.remove();
  }

  // ---- panel ----
  setupUi() {
    $("asset-name").textContent = this.entry.name || this.asset.asset;
    $("asset-type").textContent = this.entry.type || "";
    const nRules = (this.pack.rules || []).length + (this.pack.while_rules || []).length;
    $("asset-blurb").textContent = `Click a part in 3D, or a control below. Every reaction comes from this device's control program (${nRules} rules), running in your browser; the log says which rule did what, and why a press did nothing. Names of parts and states are the generated asset's own.`;
    this.setupOutputs();
    $("log").addEventListener("click", (e) => {
      const li = e.target.closest("li.has-rule");
      if (li && !e.target.closest("button")) li.classList.toggle("open");
    });
    document.title = `ArtiLogic · ${this.entry.name || this.asset.asset}`;
    const box = $("controls");
    box.innerHTML = "";
    for (const c of this.ops) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ctl";
      b.dataset.id = c.id;
      b.innerHTML = `<span class="lbl"></span><span class="val"></span>`;
      b.querySelector(".lbl").textContent = c.label;
      b.title = c.label;
      if (c.kind === "button" || c.kind === "touch" || c.kind === "momentary") this.bindHold(b, c);
      else b.addEventListener("click", (e) => this.operate(c, { shift: e.shiftKey, anchor: b }));
      c.button = b;
      box.appendChild(b);
    }
    $("btn-reset").onclick = () => { this.stopTour(); this.resetDevice(); };
    $("btn-view").onclick = () => this.frameCamera(false);
    $("speed").onchange = (e) => { this.speed = Number(e.target.value) || 1; };
    const canvas = $("canvas");
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.hover = null;
    canvas.addEventListener("pointermove", (e) => { this.pendingMove = e; });
    canvas.addEventListener("pointerdown", (e) => this.onPointerDown(e));
    window.addEventListener("pointerup", (e) => this.onPointerUp(e));
    window.addEventListener("pointercancel", (e) => this.onPointerUp(e));
    canvas.addEventListener("pointerleave", () => { this.pendingMove = null; this.setHover(null); $("tooltip").hidden = true; });
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    document.addEventListener("pointerdown", (e) => { if (!$("popup").contains(e.target)) this.hidePopup(); }, true);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") this.hidePopup(); });
    if (this.tour) {
      this.tourMissing = this.tourProblems();
      $("tour-card").hidden = false;
      $("tour-prev").onclick = () => { this.stopTour(); this.setTourStep(this.tourIdx - 1); };
      $("tour-next").onclick = () => { this.stopTour(); this.setTourStep(this.tourIdx + 1); };
      $("tour-show").onclick = () => this.showTarget(this.tour.steps[this.tourIdx].target, true);
      $("tour-play").onclick = () => (this.playing ? this.stopTour() : this.playTour());
      if (new URLSearchParams(location.search).get("autoplay")) setTimeout(() => this.playTour(), 600);
    }
  }

  bindHold(b, c) {
    // Press-and-hold buttons in the panel: mouse, pen, touch (a short delay lets a swipe scroll instead) and keyboard.
    const pin = document.createElement("span");
    pin.className = "pin";
    pin.textContent = "📌";
    pin.title = "Keep pressed";
    pin.addEventListener("pointerdown", (e) => { e.stopPropagation(); e.preventDefault(); this.toggleLatch(c); });
    b.appendChild(pin);
    let timer = null, start = null, pressed = false;
    const down = () => { pressed = true; this.press(c, { hold: true }); };
    b.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || e.ctrlKey || e.metaKey) return;
      if (e.shiftKey) { this.toggleLatch(c); return; }
      if (e.pointerType === "touch") {
        start = { x: e.clientX, y: e.clientY };
        timer = setTimeout(() => { timer = null; down(); }, 90);
      } else {
        e.preventDefault();
        down();
      }
    });
    b.addEventListener("pointermove", (e) => {
      if (timer && start && Math.hypot(e.clientX - start.x, e.clientY - start.y) > 8) { clearTimeout(timer); timer = null; }
    });
    const up = (e) => {
      if (timer) {
        clearTimeout(timer);
        timer = null;
        if (e && e.type === "pointerup") { down(); this.release(c); pressed = false; } // a quick tap still presses
        return;
      }
      if (pressed) { pressed = false; this.release(c); }
    };
    b.addEventListener("pointerup", up);
    b.addEventListener("pointerleave", up);
    b.addEventListener("pointercancel", () => { if (timer) { clearTimeout(timer); timer = null; } if (pressed) { pressed = false; this.release(c); } });
    b.addEventListener("keydown", (e) => {
      if ((e.key === " " || e.key === "Enter") && !e.repeat) { e.preventDefault(); if (!pressed) down(); }
    });
    b.addEventListener("keyup", (e) => {
      if (e.key === " " || e.key === "Enter") { e.preventDefault(); if (pressed) { pressed = false; this.release(c); } }
    });
  }

  // ---- operating things ----
  operate(op, { shift = false, anchor = null, event = null } = {}) {
    // One click's meaning per kind. Shift: keep a button pressed / step a switch backwards.
    if (op.kind === "button" || op.kind === "touch" || op.kind === "momentary") {
      if (shift) this.toggleLatch(op);
      else if (op.kind === "momentary" && op.holds.length > 1 && (anchor || event)) this.showPopup([op], { anchor, event });
      else this.press(op, { hold: true, pointer: event ? event.pointerId : null });
    } else if (op.kind === "selector") {
      this.stepSelector(op, shift ? -1 : 1);
    } else if (op.kind === "turn") {
      this.stepTurn(op, shift ? -1 : 1);
    } else if (op.kind === "accessory") {
      const acc = op.acc;
      if (acc.mode === "attached" && acc.mate && acc.mate.twist && acc.unlocked) this.turnSeated(acc, true);
      else if (acc.mode === "attached") this.takeOut(acc);
      else if (acc.mates.length > 1 && (anchor || event)) this.showPopup([op], { anchor, event, putChoices: true });
      else this.putIn(acc);
    }
  }

  driveTo(op, target) {
    const speed = op.prismatic ? 0.25 : 2.5;
    this.drives.set(op.bdl, { target, speed });
  }

  currentTarget(op) {
    return this.drives.has(op.bdl) ? this.drives.get(op.bdl).target : this.q[op.bdl] ?? 0;
  }

  stepSelector(op, dir) {
    if (!op.values.length) return;
    const cur = this.currentTarget(op);
    const n = op.values.length;
    if (op.wrap) {
      // A ring of settings (wraps across ±π): one step to the neighbour, the short way round.
      const folded = foldPi(cur);
      let idx = 0;
      for (let i = 1; i < n; i++) if (Math.abs(foldPi(op.values[i].v - folded)) < Math.abs(foldPi(op.values[idx].v - folded))) idx = i;
      const next = op.values[(idx + dir + n) % n];
      this.driveTo(op, cur + foldPi(next.v - folded));
      return;
    }
    let idx = 0;
    for (let i = 1; i < n; i++) if (Math.abs(op.values[i].v - cur) < Math.abs(op.values[idx].v - cur)) idx = i;
    let d = dir * op.dir;
    if (idx + d < 0 || idx + d >= n) {
      d = -d;
      if (dir > 0) op.dir = -op.dir; // bounce at the ends so repeated clicks sweep back and forth
    }
    this.driveTo(op, op.values[Math.max(0, Math.min(n - 1, idx + d))].v);
  }

  stepTurn(op, dir) {
    // One detent clockwise (dir = +1) or counterclockwise, on the pipeline's detent grid; clamped to the joint limits.
    const cur = this.currentTarget(op);
    const k = Math.round((cur - op.base) / op.step);
    let target = op.base + (k + dir) * op.step;
    if (op.lower != null && op.upper != null && !op.wrap) target = Math.max(op.lower, Math.min(op.upper, target));
    this.driveTo(op, target);
  }

  press(c, { hold = false, pointer = null, at = null } = {}) {
    if (c.kind === "button") {
      c.fromLatched = c.mechLatched;
      this.held.set(c.bdl, c.press);
    } else if (c.kind === "momentary") {
      this.held.set(c.bdl, at != null ? at : c.holds[0].v);
    } else if (c.kind === "touch") this.touches[c.role] = true;
    else return;
    this.pendingRelease.delete(c);
    // A press lasts at least long enough to be sampled: touch keys need press_ticks consecutive ticks of contact.
    c.minRelease = this.tick + (c.kind === "touch" ? (c.pressTicks || 1) + 1 : 2);
    if (hold) this.holding.add(c);
    if (pointer != null) this.pointerOps.set(pointer, c);
  }

  release(c, force = false) {
    if (!c) return;
    this.holding.delete(c);
    if (this.latched.has(c) && !force) return;
    this.lockShown.delete(c);
    if (this.tick < (c.minRelease ?? 0)) this.pendingRelease.add(c);
    else this.doRelease(c);
  }

  doRelease(c) {
    if (this.latched.has(c)) return;
    if (c.kind === "button" && this.held.has(c.bdl)) {
      this.held.delete(c.bdl);
      let to = c.release;
      if (c.latch != null) {
        c.mechLatched = !c.fromLatched; // push-on/push-off: rest at the other position
        to = c.mechLatched ? c.latch : c.release;
      }
      this.releasing.set(c.bdl, to);
    } else if (c.kind === "momentary" && this.held.has(c.bdl)) {
      this.held.delete(c.bdl);
      this.driveTo(c, c.restValue); // springs back to its stop
    } else if (c.kind === "touch") this.touches[c.role] = false;
  }

  toggleLatch(c) {
    if (this.latched.has(c)) {
      this.latched.delete(c);
      this.release(c, true);
      this.toast(`${c.label}: let go`);
    } else {
      this.latched.add(c);
      this.press(c);
      this.toast(`${c.label}: kept pressed (Shift-click or 📌 again to let go)`);
    }
  }

  // ---- popup: a part with several operations, or a choice of where/how ----
  showPopup(ops, { anchor = null, event = null, putChoices = false } = {}) {
    const pop = $("popup");
    pop.innerHTML = "";
    const add = (text, handler, hold = null) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = text;
      if (hold) {
        b.addEventListener("pointerdown", (e) => { e.preventDefault(); hold.down(); });
        const up = () => hold.up();
        b.addEventListener("pointerup", up);
        b.addEventListener("pointerleave", up);
      } else {
        b.addEventListener("click", () => { handler(); this.hidePopup(); });
      }
      pop.appendChild(b);
    };
    const title = document.createElement("div");
    title.className = "popup-title";
    title.textContent = uniq(ops.map((o) => o.label)).join(" · ");
    if (ops.length > 1 && ops.every((o) => o.kind === "touch")) title.textContent = "Touch keys overlap here (the screen shows one of them at a time): choose one";
    pop.appendChild(title);
    const compact = ops.length > 3;
    for (const op of ops) {
      if (op.kind === "button" || op.kind === "touch") {
        add(`Press ${op.label} (hold)`, null, { down: () => this.press(op, { hold: true }), up: () => this.release(op) });
        if (!compact) add(this.latched.has(op) ? `Let go of ${op.label}` : `Keep ${op.label} pressed`, () => this.toggleLatch(op));
      } else if (op.kind === "momentary") {
        for (const h of op.holds) add(`Hold ${op.label} at ${pretty(h.name)}`, null, { down: () => this.press(op, { hold: true, at: h.v }), up: () => this.release(op) });
      } else if (op.kind === "selector") {
        const cur = this.q[op.bdl] ?? 0;
        let idx = 0;
        for (let i = 1; i < op.values.length; i++) if (Math.abs(op.values[i].v - cur) < Math.abs(op.values[idx].v - cur)) idx = i;
        for (const [i, v] of op.values.entries()) if (i !== idx) add(`${op.label}: ${pretty(v.name)}`, () => this.driveTo(op, op.wrap ? cur + foldPi(v.v - foldPi(cur)) : v.v));
      } else if (op.kind === "turn") {
        add(`Turn ${op.label} one step ${op.encoder ? "clockwise" : "up"}`, () => this.stepTurn(op, 1));
        add(`Turn ${op.label} one step ${op.encoder ? "counterclockwise" : "down"}`, () => this.stepTurn(op, -1));
      } else if (op.kind === "accessory") {
        const acc = op.acc;
        if (acc.mode === "attached" && acc.mate && acc.mate.twist) {
          add(acc.unlocked ? `Turn ${op.label} to lock` : `Turn ${op.label} to unlock`, () => this.turnSeated(acc, acc.unlocked));
        }
        if (acc.mode === "attached") add(`Take out ${op.label}`, () => this.takeOut(acc));
        if (acc.mode !== "attached" || putChoices) {
          for (const m of acc.mates) add(`Put ${op.label} in: ${pretty(m.place || m.name)}`, () => this.putIn(acc, m));
        } else if (acc.mates.length > 1) {
          for (const m of acc.mates) if (m !== acc.mate) add(`Move ${op.label} to: ${pretty(m.place || m.name)}`, () => this.putIn(acc, m));
        }
      }
    }
    const stage = $("canvas").parentElement.getBoundingClientRect();
    let x, y;
    if (event) { x = event.clientX - stage.left; y = event.clientY - stage.top; }
    else if (anchor) { const r = anchor.getBoundingClientRect(); x = r.left - stage.left - 250; y = r.top - stage.top; }
    else { x = stage.width / 2; y = stage.height / 2; }
    pop.hidden = false;
    const pw = pop.offsetWidth, ph = pop.offsetHeight;
    pop.style.left = `${Math.max(8, Math.min(stage.width - pw - 8, x + 10))}px`;
    pop.style.top = `${Math.max(8, Math.min(stage.height - ph - 8, y + 10))}px`;
  }

  hidePopup() {
    const pop = $("popup");
    if (!pop.hidden) pop.hidden = true;
  }

  pickAt(clientX, clientY) {
    const r = $("canvas").getBoundingClientRect();
    this.pointer.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.meshes, false);
    if (!hits.length) return null;
    const h = hits[0];
    const bodyId = h.object.userData.bodyId;
    // Touch keys as the simulator samples them: the closest hit must lie inside a region of its body.
    const inside = [];
    for (const t of this.touchRegions) {
      if (t.body !== bodyId) continue;
      const world = this.bodies.get(t.body).obj.matrixWorld.clone().multiply(t.M);
      const p = h.point.clone().applyMatrix4(world.invert());
      if (Math.abs(p.z) <= TOUCH_THICKNESS && Math.abs(p.x) <= t.w / 2 && Math.abs(p.y) <= t.h / 2) inside.push(t);
    }
    const touchOps = inside.map((t) => this.ops.find((o) => o.kind === "touch" && o.role === t.role)).filter(Boolean);
    if (touchOps.length) return { ops: touchOps };
    return { ops: this.opsByMesh.get(h.object) || [] };
  }

  hintFor(ops) {
    if (ops.length > 1 && ops.every((o) => o.kind === "touch")) return `${ops.length} touch keys overlap here · click to choose`;
    if (ops.length > 1) return "click for options";
    const c = ops[0];
    if (c.kind === "button" || c.kind === "touch") return this.latched.has(c) ? "kept pressed · Shift-click to let go" : "press and hold · Shift-click keeps it pressed";
    if (c.kind === "momentary") return c.holds.length > 1 ? "click to choose where to hold it" : "press and hold · springs back";
    if (c.kind === "selector") return "click to switch · Shift-click back";
    if (c.kind === "turn") return c.encoder ? "click: one step clockwise · Shift-click: counterclockwise" : "click: one step up · Shift-click: down";
    const acc = c.acc;
    if (acc.mode === "attached" && acc.mate && acc.mate.twist && acc.unlocked) return "click to turn it to lock";
    return acc.mode === "attached" ? "click to take out" : "click to put in place";
  }

  processHover() {
    const e = this.pendingMove;
    this.pendingMove = null;
    if (!e || this.pointerOps.size) return;
    const hit = this.pickAt(e.clientX, e.clientY);
    const ops = hit ? hit.ops : [];
    this.setHover(ops.length ? ops : null);
    const tip = $("tooltip");
    if (ops.length) {
      tip.innerHTML = `<b>${esc(uniq(ops.map((o) => o.label)).join(" · "))}</b> <span>· ${this.hintFor(ops)}</span>`;
      const r = $("canvas").getBoundingClientRect();
      tip.style.left = `${e.clientX - r.left}px`;
      tip.style.top = `${e.clientY - r.top}px`;
      tip.hidden = false;
      $("canvas").style.cursor = "pointer";
    } else {
      tip.hidden = true;
      $("canvas").style.cursor = "";
    }
  }

  onPointerDown(e) {
    if (e.button !== 0 || e.ctrlKey || e.metaKey) return; // right/middle buttons and Ctrl/Cmd keep their camera roles
    const hit = this.pickAt(e.clientX, e.clientY);
    if (!hit || !hit.ops.length) return;
    this.controls.enabled = false; // the click operates the part, not the camera
    this.orbitPaused = true;
    $("tooltip").hidden = true;
    if (hit.ops.length > 1) this.showPopup(hit.ops, { event: e });
    else this.operate(hit.ops[0], { shift: e.shiftKey, event: e });
  }

  onPointerUp(e) {
    const c = e && this.pointerOps.get(e.pointerId);
    if (c) {
      this.pointerOps.delete(e.pointerId);
      this.release(c);
    }
    if (this.orbitPaused && !this.pointerOps.size) {
      this.controls.enabled = true;
      this.orbitPaused = false;
    }
  }

  setHover(ops) {
    this.hover = ops;
  }

  // ---- autoplay: perform each step's demo actions, wait for its check, move on ----
  sleep(ms) {
    return new Promise((r) => setTimeout(r, ms));
  }

  async sleepSim(seconds, run) {
    // Wait in device time (the tour's waits follow the Time setting).
    const until = this.tick * this.dt + seconds;
    const cap = performance.now() + seconds * 1000 + 5000;
    while (this.playing === run && this.tick * this.dt < until && performance.now() < cap) await this.sleep(40);
  }

  partWorldBox(acc, M) {
    // three.js world box of a part's body at asset-space pose M.
    this.root.updateMatrixWorld(true);
    return this.boxAt(acc.body, M).applyMatrix4(this.root.matrixWorld);
  }

  motionOf(op, a) {
    // Where a tour action will move things: boxes (three.js world) of the moved bodies now and at the end, or null when
    // the motion stays inside the part's own box (a key, a knob).
    const toWorld = (b) => b.applyMatrix4(this.root.matrixWorld);
    this.root.updateMatrixWorld(true);
    const boxOf = (ids, q, extra = null) => {
      const memo = new Map();
      const box = new THREE.Box3();
      for (const id of ids) box.union(this.boxAt(id, extra && extra.has(id) ? extra.get(id) : this.worldOf(id, q, memo)));
      return toWorld(box);
    };
    if (op.kind === "accessory" && (a.take || a.put)) {
      const acc = op.acc;
      const moving = new Set([acc.body, ...this.carriedBy(acc)]);
      const memo = new Map();
      const from = this.worldOf(acc.body, this.qAsset, memo).clone();
      const at = (M) => toWorld(this.boxAt(acc.body, M));
      if (a.take && acc.mode === "attached") {
        const mate = acc.mate || acc.lastMate;
        const path = mate ? this.removalPath(acc, mate, from) : [];
        const last = path.length ? path[path.length - 1] : from;
        // the top of the lift counts half: the start and the end matter, a part may brush the top edge on its way
        const start = at(from);
        const lift = at(last);
        lift.max.y = Math.min(lift.max.y, start.max.y + 0.5 * Math.max(0, lift.max.y - start.max.y));
        lift.min.y = Math.min(lift.min.y, lift.max.y);
        return { boxes: [start, lift, at(this.counterSpot(acc, last))], moving };
      }
      if (a.put && acc.mode !== "attached") {
        const free = (m) => !this.occupant(m, acc);
        const target = acc.lastMate && free(acc.lastMate) ? acc.lastMate : acc.mates.find(free);
        if (!target) return null;
        return { boxes: [at(from), at(this.seatPose(target, this.qAsset, memo, false))], moving };
      }
      return null;
    }
    if (a.switch && a.to != null && op.body && op.kind !== "accessory") {
      const v = (op.values || []).find((x) => x.name === a.to);
      if (!v || !this.joints.has(op.joint)) return null;
      const moving = this.bodiesUnder(op.body);
      for (let grew = true; grew;) {
        grew = false; // parts seated on what moves ride along (pans on a rack)
        for (const o of this.accessories.values()) {
          if (o.mode === "attached" && o.mate && moving.has(o.mate.base) && !moving.has(o.body)) { moving.add(o.body); grew = true; }
        }
      }
      const start = boxOf(moving, this.qAsset);
      const end = boxOf(moving, { ...this.qAsset, [op.joint]: v.v });
      const both = start.clone().union(end);
      if (both.getSize(new THREE.Vector3()).length() < 1.25 * start.getSize(new THREE.Vector3()).length()) return null;
      return { boxes: [start, end], moving };
    }
    return null;
  }

  frameMotion(boxes, moving) {
    // Frame a motion's start and end from the direction (above the counter where possible) that sees most of both:
    // sample points of each box, with the moving parts themselves not counted as obstacles.
    const union = new THREE.Box3();
    for (const b of boxes) union.union(b);
    if (union.isEmpty()) return;
    const obstacles = this.meshes.filter((m) => !moving.has(m.userData.bodyId));
    const size = union.getSize(new THREE.Vector3());
    const dist = Math.max(size.length(), (this.modelRadius || 0.3) * 0.9) * 2.2;
    const pts = [];
    for (const b of boxes) {
      const c = b.getCenter(new THREE.Vector3());
      const s = b.getSize(new THREE.Vector3());
      pts.push(c);
      for (const [ax, k] of [["x", 0.3], ["x", -0.3], ["y", 0.3], ["y", -0.3], ["z", 0.3], ["z", -0.3]]) {
        const q = c.clone();
        q[ax] += k * s[ax];
        pts.push(q);
      }
    }
    const current = this.camera.position.clone().sub(this.controls.target).normalize();
    const cands = [current, ...VIEW_DIRS.map((d) => new THREE.Vector3(...d).normalize())];
    const travel = boxes[boxes.length - 1].getCenter(new THREE.Vector3()).sub(boxes[0].getCenter(new THREE.Vector3()));
    let best = current;
    let bestScore = -Infinity;
    for (const dir of cands) {
      let seen = 0;
      for (const p of pts) {
        this.raycaster.set(p.clone().addScaledVector(dir, dist), dir.clone().negate());
        const hit = this.raycaster.intersectObjects(obstacles, false)[0];
        if (!hit || hit.distance > dist - 1e-4) seen += 1;
      }
      // the current view wins ties (no needless swings); a view from straight above (which flattens a lift into nothing)
      // must see clearly more; views from below the counter only as a last resort; a view that sees the motion
      // across the picture beats one that sees it coming straight at the camera
      const across = travel.lengthSq() > 1e-10 ? travel.clone().addScaledVector(dir, -travel.dot(dir)).length() / travel.length() : 0;
      const score = seen + (dir === current ? 0.5 : 0) + 0.25 * pts.length * across - (dir.y > 0.8 ? 0.3 * pts.length : 0) - (dir.y < -0.05 ? pts.length : 0);
      if (score > bestScore) { bestScore = score; best = dir; }
    }
    this.focusFit(union, best);
  }

  focusFit(box, dir) {
    // Turn the camera to look along −dir at the box from the distance at which all eight corners just fit the picture
    // (a margin around it; a recording leaves more room for its notes).
    const c = box.getCenter(new THREE.Vector3());
    const f = dir.clone().negate().normalize();
    let r = new THREE.Vector3().crossVectors(f, new THREE.Vector3(0, 1, 0));
    if (r.lengthSq() < 1e-6) r = new THREE.Vector3(1, 0, 0);
    r.normalize();
    const u = new THREE.Vector3().crossVectors(r, f).normalize();
    const tanV = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const tanH = tanV * this.camera.aspect;
    let dist = 0;
    for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) {
      const v = new THREE.Vector3(x, y, z).sub(c);
      const depth = v.dot(f);
      dist = Math.max(dist, Math.abs(v.dot(r)) / tanH - depth, Math.abs(v.dot(u)) / tanV - depth);
    }
    dist = Math.max(dist * (this.cap ? 1.18 : 1.1), (this.modelRadius || 0.3) * 0.9); // never closer than a part-sized close-up
    const pos = c.clone().addScaledVector(dir.clone().normalize(), dist);
    this.camAnim = { fromT: this.controls.target.clone(), toT: c, fromP: this.camera.position.clone(), toP: pos, start: performance.now(), ms: 700 };
  }

  followPart(acc, before) {
    // Keep a moved part in view: frame where it was and where it ends up.
    const end = acc.mode === "out" ? acc.out : acc.mate ? this.seatPose(acc.mate, this.qAsset, new Map(), acc.unlocked) : null;
    if (end) this.focusBox(before.clone().union(this.partWorldBox(acc, end)), 1.3, false);
  }

  async doAction(a, run) {
    const find = (id) => this.ops.find((x) => x.id === id || (x.kind === "touch" && x.role === id) || (x.kind === "accessory" && x.acc.body === id));
    // Each operation first turns the camera to its part, unless the step keeps the view (to watch another part react). A part
    // that travels (a door, a rack, a part taken out or put back) is framed where it starts and where it ends up.
    let framed = false;
    const aim = async (c) => {
      if (!a.keepView) {
        const motion = this.motionOf(c, a);
        if (motion && this.lockedNow(c)) motion.boxes = motion.boxes.slice(0, 1); // a locked part will not travel: frame where it is
        if (motion) { this.frameMotion(motion.boxes, motion.moving); framed = true; } else this.showTarget({ op: c });
      }
      await this.sleep(a.keepView ? 250 : 700);
    };
    if (a.look) {
      if (a.look.part) this.showPart(a.look.part);
      else this.showTarget(a.look);
      await this.sleep(900);
    } else if (a.press) {
      const c = find(a.press);
      if (!c) return;
      await aim(c);
      this.capMark(c, true);
      this.capAction(a, c);
      this.press(c);
      await this.sleepSim(a.hold ?? 0.3, run);
      this.release(c);
      this.capDone();
    } else if (a.latch) {
      const c = find(a.latch);
      if (!c) return;
      await aim(c);
      this.capMark(c, true);
      this.toggleLatch(c);
      this.capAction(a, c);
      this.capDone(300);
    } else if (a.switch) {
      const c = find(a.switch);
      if (!c) return;
      await aim(c);
      this.capMark(c, false, c.kind === "accessory");
      if (a.to != null) {
        const v = c.values && c.values.find((x) => x.name === a.to);
        if (v) this.driveTo(c, v.v);
      } else this.operate(c, { shift: !!a.back });
      this.capAction(a, c);
      this.capDone();
      await this.untilStill(() => c.bdl && this.drives.has(c.bdl), run); // one hand: the part reaches its place first
    } else if (a.take || a.put) {
      const c = find(a.take || a.put);
      if (!c || c.kind !== "accessory") return;
      await aim(c);
      const attached = c.acc.mode === "attached";
      const before = this.partWorldBox(c.acc, this.worldOf(c.acc.body, this.qAsset, new Map()));
      let moved = false;
      this.capMark(c, false);
      if (a.take && attached) moved = this.takeOut(c.acc);
      if (a.put && !attached) moved = this.putIn(c.acc);
      this.capAction(a, c);
      this.capDone();
      if (moved && !a.keepView && !framed) this.followPart(c.acc, before);
      if (moved) await this.untilStill(() => !!c.acc.anim, run); // one hand: the part is set down before the next move
    } else if (a.env) {
      this.showTarget({ env: a.env });
      await this.sleep(700);
      this.setWorld(a.env, a.value);
    } else if (a.wait) {
      this.capAction(a, null);
      await this.sleepSim(a.wait, run);
    }
  }

  tourProblems() {
    // A rebuilt asset may name its parts, positions, displays or lamps differently. Every name the tour uses is looked up
    // once, with the same lookups the tour steps use; a name this asset lacks is reported as a console error, instead of
    // the step quietly doing nothing.
    const op = (id) => this.ops.find((x) => x.id === id || (x.kind === "touch" && x.role === id) || (x.kind === "accessory" && x.acc.body === id));
    const target = (t) => (t.control && !this.ops.some((x) => x.id === t.control) && `control "${t.control}"`)
      || (t.accessory && !this.ops.some((x) => x.kind === "accessory" && x.acc.body === t.accessory) && `loose part "${t.accessory}"`)
      || (t.touch && !this.ops.some((x) => x.kind === "touch" && x.role === t.touch) && `touch key "${t.touch}"`) || null;
    // a step's goal ("done") names program states and values, checked against the ones the program declares
    const states = new Map();
    for (const v of this.pack.vars || []) states.set(v.name, Array.isArray(v.values) && v.values.length ? v.values : null);
    for (const m of this.pack.mates || []) if (!states.has(m.name)) states.set(m.name, Array.isArray(m.values) && m.values.length ? m.values : null);
    const pressable = new Set(["button", "momentary", "touch"]); // what press() moves; it ignores knobs, selectors and loose parts
    const out = [];
    this.tour.steps.forEach((s, i) => {
      const bad = (what) => out.push(`Tour step ${i + 1}: this asset has no ${what}`);
      if (s.target && typeof s.target === "object" && target(s.target)) bad(target(s.target));
      for (const a of s.do || []) {
        const id = a.press || a.latch || a.switch || a.take || a.put;
        if (id != null) {
          const c = op(id);
          if (!c) bad(`part "${id}"`);
          else if ((a.take || a.put) && c.kind !== "accessory") bad(`loose part "${id}"`);
          else if ((a.press || a.latch) && !pressable.has(c.kind)) bad(`button or key "${id}" (${c.label} is a ${c.kind}, which a press does not move)`);
          else if (a.switch && a.to != null && !(c.values || []).some((v) => v.name === a.to)) bad(`position "${a.to}" for ${c.label}`);
        }
        if (a.look && a.look.part) {
          if (!(this.lampMeshes.get(a.look.part) || []).length && !this.screens.has(a.look.part)) bad(`display or lamp "${a.look.part}"`);
        } else if (a.look && target(a.look)) bad(target(a.look));
      }
      for (const [k, v] of Object.entries(s.done && typeof s.done === "object" ? s.done : {})) {
        if (!states.has(k)) { bad(`program state "${k}" (named in the step's goal)`); continue; }
        const allowed = states.get(k);
        const off = allowed ? (Array.isArray(v) ? v : [v]).filter((x) => !allowed.includes(x)) : [];
        if (off.length) bad(`value ${off.map((x) => JSON.stringify(x)).join(", ")} of program state "${k}" (named in the step's goal)`);
      }
    });
    for (const m of out) console.error(m);
    return out;
  }

  async untilStill(moving, run) {
    // Wait while a part the hand moved is still on its way (a tour plays one move at a time, as one hand would).
    const t0 = performance.now();
    while (moving() && (!run || this.playing === run) && performance.now() - t0 < 8000) await this.sleep(40);
  }

  lockedNow(op) {
    // A lock of the program holds this part right now (a door locked while the drum turns): it will not travel.
    if (op.kind === "accessory") return !!this.mateLockOf(op.acc);
    const joint = op.bdl;
    return !!joint && Object.values(this.lastCommands || {}).some((c) => c.verb === "joint_clamp"
      && (c.joint === joint || this.bdlJoints.some((b) => b.role === c.role && b.joint === joint)));
  }

  async playTour() {
    if (!this.tour) return;
    const run = Symbol("tour"); // a newer Play or a Stop ends this run
    if (this.tourIdx === this.tour.steps.length - 1) { this.resetDevice(); this.setTourStep(0); }
    this.playing = run;
    $("tour-play").textContent = "Stop";
    $("panel").classList.add("touring"); // the tour card stays in view while the tour plays
    for (let i = this.tourIdx; i < this.tour.steps.length && this.playing === run; i++) {
      this.setTourStep(i);
      await this.sleep(this.cap ? 800 : 1400);
      for (const a of this.tour.steps[i].do || []) {
        if (this.playing !== run) break;
        await this.doAction(a, run);
      }
      const t0 = performance.now();
      while (this.playing === run && !this.tourDone && this.tour.steps[i].done && performance.now() - t0 < 8000) await this.sleep(100);
      if (this.playing === run && this.cap) {
        // a recording holds until the step's last note has been up long enough to read
        const t1 = performance.now();
        while (this.playing === run && performance.now() - t1 < 4500 && (performance.now() - t1 < 1200 || performance.now() - (this.cap.lastLineAt || 0) < 2600)) await this.sleep(100);
      } else if (this.playing === run) await this.sleep(1800);
    }
    if (this.playing === run) this.stopTour();
  }

  stopTour() {
    this.playing = null;
    $("panel").classList.remove("touring");
    if (this.tour) { $("tour-play").textContent = "Play tour"; this.showTourStatus(); }
  }

  showTourStatus() {
    // Under the step: the tour playing it by itself, or the step waiting for the visitor's own moves (until it is done).
    const s = this.tour && this.tour.steps[this.tourIdx];
    if (!s || this.tourDone) return;
    $("tour-status").textContent = this.playing ? "Playing…" : s.done ? "Waiting for you…" : "";
  }

  renderEnv() {
    // Simulator settings: what the simulation does not model (mains power, water, food, time of day); not operations.
    const env = $("env");
    env.innerHTML = "";
    const items = [...this.envEnums.map((e) => ({ ...e, kind: "enum" })), ...this.envNumbers.map((n) => ({ ...n, kind: "num" }))];
    $("world").hidden = !items.length;
    const LIMIT = 8;
    items.forEach((it, i) => {
      const cell = document.createElement("div");
      cell.className = "wi";
      cell.hidden = i >= LIMIT && !this.envAll;
      const name = document.createElement("span");
      name.className = "wn";
      name.textContent = pretty(it.name) + (it.unit ? ` (${it.unit})` : "");
      name.title = it.name;
      cell.append(name);
      if (it.kind === "enum") {
        const sel = document.createElement("select");
        sel.id = `env-${it.name}`;
        sel.setAttribute("aria-label", pretty(it.name));
        for (const v of it.values) sel.append(new Option(pretty(v), v));
        sel.value = this.sceneVals[it.name];
        sel.onchange = () => { this.sceneVals[it.name] = sel.value; };
        cell.append(sel);
      } else {
        const row = document.createElement("span");
        row.className = "num";
        const inp = document.createElement("input");
        inp.id = `env-${it.name}`;
        inp.type = "number";
        inp.step = "any";
        inp.setAttribute("aria-label", pretty(it.name));
        if (it.min != null) inp.min = it.min;
        if (it.max != null) inp.max = it.max;
        inp.value = this.sceneVals[it.name];
        const set = (v) => {
          if (!Number.isFinite(v)) { inp.value = this.sceneVals[it.name]; return; }
          if (it.min != null) v = Math.max(it.min, v);
          if (it.max != null) v = Math.min(it.max, v);
          v = Math.round(v * 1000) / 1000;
          inp.value = v;
          if (v === this.sceneVals[it.name]) return;
          this.sceneVals[it.name] = v;
          this.addLog([{ cls: "ev-world", badge: "setting", html: `${esc(pretty(it.name))} → <b>${esc(fmtNum(v))}${it.unit ? ` ${esc(it.unit)}` : ""}</b>` }]);
        };
        const btn = (txt, d) => {
          const b = document.createElement("button");
          b.type = "button";
          b.textContent = txt;
          b.setAttribute("aria-label", `${d < 0 ? "Decrease" : "Increase"} ${pretty(it.name)}`);
          b.onclick = () => set(Number(inp.value) + d);
          return b;
        };
        inp.onchange = () => set(Number(inp.value));
        row.append(btn("−", -1), inp, btn("+", 1));
        cell.append(row);
      }
      env.append(cell);
    });
    if (items.length > LIMIT) {
      const more = document.createElement("button");
      more.type = "button";
      more.className = "env-more";
      more.textContent = this.envAll ? "Show fewer" : `Show all ${items.length} settings`;
      more.onclick = () => { this.envAll = !this.envAll; this.renderEnv(); };
      env.append(more);
    }
  }

  renderState(trace, shown) {
    const st = $("state");
    const vars = (this.pack.vars || []).filter((v) => v.kind === "var" && !v.hidden);
    if (!this.stateCells) {
      st.innerHTML = "";
      this.stateCells = new Map();
      for (const v of vars) {
        const k = document.createElement("div");
        k.className = "k";
        k.textContent = pretty(v.name);
        k.title = v.name;
        const val = document.createElement("div");
        val.className = "v";
        st.append(k, val);
        this.stateCells.set(v.name, val);
      }
    }
    for (const v of vars) {
      const cell = this.stateCells.get(v.name);
      const value = pretty(trace.vars[v.name]);
      if (cell.textContent !== value) {
        cell.textContent = value;
        cell.classList.remove("changed");
        void cell.offsetWidth;
        cell.classList.add("changed");
      }
    }
    const chips = [];
    for (const [name, tm] of Object.entries(trace.timers || {})) {
      if (tm.status === "idle") continue;
      chips.push(`<span class="chip timer">⏱ ${esc(pretty(name))} ${clock(tm.remaining)}${tm.status === "frozen" ? " (paused)" : ""}</span>`);
    }
    for (const cmd of Object.values(this.lastCommands || {})) {
      if (cmd.verb === "joint_clamp") chips.push(`<span class="chip lock" title="${esc(cmd.id)}">🔒 ${esc(pretty(cmd.role))}</span>`);
    }
    for (const cmd of Object.values(this.mateCommands || {})) chips.push(`<span class="chip lock" title="${esc(cmd.id)}">🔒 ${esc(pretty(cmd.mate))}</span>`);
    for (const row of this.power) if (!row.engaged) chips.push(`<span class="chip off" title="power connection ${esc(row.id)}">⏻ ${esc(pretty(row.joint))} unpowered</span>`);
    const html = chips.join("");
    if (html !== this.chipHtml) {
      $("timers").innerHTML = html;
      this.chipHtml = html;
    }
    for (const c of this.ops) {
      if (!c.button) continue;
      let v = "";
      if (c.kind === "selector" || c.kind === "button" || c.kind === "momentary") v = c.role ? trace.roles[c.role] : "";
      else if (c.kind === "turn") {
        const n = trace.turns && trace.turns[c.role] ? trace.turns[c.role].reported : null;
        v = n ? `${n > 0 ? "+" : ""}${n} click${Math.abs(n) === 1 ? "" : "s"}` : "";
      }
      else if (c.kind === "touch") v = this.touches[c.role] ? "touched" : "";
      else if (c.kind === "accessory") {
        const a = c.acc;
        v = a.mode === "out" ? "taken out" : a.mode === "attached" ? (a.unlocked ? "set in, not turned" : "in place") : "loose";
      }
      const text = v && v !== "released" ? pretty(v) : "";
      const val = c.button.querySelector(".val");
      if (val.textContent !== text) val.textContent = text;
      c.button.classList.toggle("active", v === "pressed" || v === "touched" || this.held.has(c.bdl));
      c.button.classList.toggle("latched", this.latched.has(c));
    }
    $("sim-clock").textContent = `t = ${(this.tick * this.dt).toFixed(1)} s`;
  }

  toast(msg, ms = 2600) {
    if (this.cap) { this.capToast(msg); return; }
    const box = $("toasts");
    if (box.lastChild && box.lastChild.textContent === msg) return;
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    el.style.animationDuration = `${ms}ms`;
    box.appendChild(el);
    while (box.children.length > 3) box.firstChild.remove();
    setTimeout(() => el.remove(), ms);
  }

  // ---- recording mode ----
  setupCapture() {
    document.body.classList.add("capture");
    const make = (tag, id, cls) => { const e = document.createElement(tag); if (id) e.id = id; if (cls) e.className = cls; return e; };
    const marks = make("canvas", "cap-marks");
    const head = make("div", "cap-head");
    const kicker = make("div", null, "cap-kicker");
    const title = make("div", null, "cap-title");
    kicker.textContent = this.entry.name || "";
    head.append(kicker, title);
    const feed = make("div", "cap-feed");
    document.querySelector(".stage").append(marks, head, feed);
    // Notes come in groups: what the hand did, then what followed from it (rules, the device's own moves, refusals).
    this.cap = { marks, ctx: marks.getContext("2d"), head, title, feed, groups: [], pending: [], shown: "", seq: 0 };
    window.__capSteps = [];
  }

  capAction(a, c) {
    // Head of a new group: the hand's move in words (called right after the move starts, before the device answers).
    if (!this.cap) return;
    if (!a.wait) this.cap.awaitMove = false;
    let text = "";
    let icon = "hand";
    // a wait says no number: the pause is the tour's, the device's own timer is in the step's text
    if (a.wait) { text = "Wait"; icon = "wait"; }
    else if (!c) return;
    else {
      // a label that lists the positions ("OFF / QUIET / FAST / BOOST") names the control badly: use its name instead
      const name = / \/ /.test(c.label || "") ? pretty(c.id) : c.label;
      if (a.press) text = a.hold ? `Hold ${name} for ${fmtNum(a.hold)} s` : `Press ${name}`;
      else if (a.latch) text = this.latched.has(c) ? `Push in and hold ${name}` : `Let go of ${name}`;
      else if (a.switch && c.kind === "accessory") text = c.acc.unlocked ? `Twist ${name} loose` : `Twist ${name} until it locks`;
      else if (a.switch && c.kind === "turn") text = `Turn ${name} one click ${a.back ? "counter-clockwise" : "clockwise"}`;
      else if (a.switch) {
        const verb = /knob|dial|selector|ring/i.test(`${c.label} ${c.id}`) ? "Turn" : "Move";
        const d = this.drives.get(c.bdl);
        const v = d && (c.values || []).find((x) => Math.abs(foldPi(x.v - d.target)) < 1e-4);
        text = v ? `${verb} ${name} to ${pretty(v.name)}` : `${verb} ${name}`;
      } else if (a.take) text = `Take out ${name}`;
      else if (a.put) text = `Put ${name} in place`;
    }
    const now = performance.now();
    this.cap.seq += 1;
    // a long wait is shown as soon as the hand's move before it is over (waiting is what the step is about); a short one
    // only once something happens in it
    this.cap.groups.push({ id: this.cap.seq, head: text, icon, lines: [], born: now, at: now, ver: 0, long: !!(a.wait && a.wait >= LONG_WAIT) });
    if (this.cap.groups.length > 8) this.cap.groups.shift();
    if (!a.wait && this.mark) this.mark.group = this.cap.seq; // the contact ring belongs to this move
    this.capFlush(); // refusals the move itself produced (a locked part) belong to it
  }

  capMoveOn(g, now) {
    // The hand's move is still the news: just made, or its part still moving under the contact ring (a rack carried out
    // in three moves, a lid swinging open).
    if (!g || g.icon !== "hand") return false;
    const m = this.mark;
    const moving = m && m.group === g.id && (m.down || (m.until != null && now < m.until) || now - m.movedAt < 700 || !!(m.acc && m.acc.anim));
    return moving || now - g.born < 1500;
  }

  capGroup() {
    // The group a new line goes under: the latest move's while that move is still on (a knob still turning when the
    // tour starts waiting answers under the turn, not under the wait), or a new one when the latest is long over.
    const now = performance.now();
    const groups = this.cap.groups;
    let g = groups[groups.length - 1];
    if (g && g.icon === "wait" && !g.shown && groups.length > 1 && this.capMoveOn(groups[groups.length - 2], now)) g = groups[groups.length - 2];
    if (!g || now - g.at > CAP_LIFE - 1500) {
      this.cap.seq += 1;
      g = { id: this.cap.seq, head: "", icon: "", lines: [], born: now, at: now, ver: 0 };
      this.cap.groups.push(g);
    }
    return g;
  }

  capLine(cls, badge, html, key = null, names = null, place = null) {
    // A line under the latest move; the same rule again counts up and shows its latest effect. Lines that collect names
    // (several bolts moved to the same place) are rewritten instead of counted. Before the step's first move nothing is
    // noted (the device powering up, the previous step's tail).
    if (this.cap.awaitMove) return;
    this.cap.lastLineAt = performance.now();
    const g = this.capGroup();
    const k = key || `${cls}|${html}`;
    const line = g.lines.find((l) => l.key === k);
    if (line) {
      line.html = html;
      if (names) line.names = names;
      else line.n += 1;
    } else g.lines.push({ key: k, cls, badge, html, n: 1, names, place });
    g.at = performance.now();
    g.ver += 1;
  }

  capFlush() {
    for (const p of this.cap.pending.splice(0)) this.capLine(p.cls, p.badge, p.html);
  }

  capLog(e) {
    // The visitor's own events are the group head already; refusals arrive as one-line notes (toasts).
    if (e.cls === "ev-input" || e.cls === "ev-noeffect" || e.cls === "ev-lock") return;
    if (e.passing) return; // a knob sweeping past positions: only where it stops counts
    // the device turning a part round and round (a blade, a roller) shows in the picture; a seat reading changed by the
    // device (a rack pushed out) is told by the rules it fires
    if (e.ev && e.cls === "ev-device" && (e.ev.kind === "turned" || this.mateNames.has(e.ev.a))) return;
    if (e.rid && e.acts) {
      // A rule in one short line: its main change that the device shows (a state a display, lamp, motor or lock reads; a
      // state before a number, so a program key that loads ten parameters reads as "selected program → air fry"). The
      // rule's own name is left out (it reads as a sentence about the wrong thing). A rule that changes nothing shown (it
      // starts a timer, sets an internal flag or counter) is the program's bookkeeping: what it leads to is noted when it
      // happens.
      const acts = e.acts.filter((a) => a.rank !== 1 && a.v && this.shownVars.has(a.v)).sort((x, y) => x.rank - y.rank);
      if (!acts.length) return;
      this.capLine(e.cls, "Rule", acts[0].html, `rule|${e.rid}`);
      return;
    }
    const moved = e.cls === "ev-device" && /^The device moved <b>(.+?)<\/b> to <b>(.+?)<\/b>$/.exec(e.html);
    if (moved) {
      // A part the device moves is listed once, where it went last; parts that went to the same place share one line,
      // and more than two read "bolt one and 3 more".
      const [, part, place] = moved;
      const said = (names, at) => `The device moved <b>${names.length > 2 ? `${names[0]} and ${names.length - 1} more` : names.join(" and ")}</b> to <b>${at}</b>`;
      const g = this.capGroup();
      for (const l of g.lines) {
        if (!l.names || l.place === place || !l.names.includes(part)) continue;
        l.names = l.names.filter((x) => x !== part);
        l.html = said(l.names, l.place);
      }
      g.lines = g.lines.filter((l) => !l.names || l.names.length);
      const key = `dev|${place}`;
      const line = g.lines.find((l) => l.key === key);
      const names = uniq([...((line && line.names) || []), part]);
      this.capLine("ev-device", "Device", said(names, place), key, names, place);
      return;
    }
    const div = document.createElement("div");
    div.innerHTML = e.html;
    for (const x of div.querySelectorAll(".hint, .needs, .then, .via, .show-rule")) x.remove();
    const code = div.querySelector("code");
    for (const c of div.querySelectorAll("code")) c.textContent = pretty(c.textContent);
    const badge = { "ev-device": "Device", "ev-world": "Setting", "ev-event": "Rule", "ev-state": "Rule" }[e.cls] || e.badge;
    this.capLine(e.cls, badge, div.innerHTML.trim(), code ? `rule|${code.textContent}` : null);
  }

  capToast(msg) {
    // Kept until the tick's log is in, so a refusal lands under the move that caused it.
    const note = (cls, badge, text) => this.cap.pending.push({ cls, badge, html: esc(text) });
    if (msg.startsWith("🔒")) note("ev-lock", "Locked", msg.replace(/^🔒\s*/, ""));
    else if (/^No response to /.test(msg)) note("ev-noeffect", "No response", msg);
    else if (/already in that place|No free place/.test(msg)) note("ev-noeffect", "Blocked", msg);
  }

  capMark(op, pressing, twist = false) {
    // The hand's contact point on the part it operates: a yellow ring that rides on the part, with the path it travels.
    // On a part being twisted it sits on the rim (to the right as seen from the camera), so the turn draws an arc.
    if (!this.cap || !op) return;
    let body = null;
    let local = null;
    if (op.kind === "touch") {
      if (!op.region) return;
      body = op.region.body;
      local = new THREE.Vector3().setFromMatrixPosition(op.region.M);
    } else {
      body = op.kind === "accessory" ? op.acc.body : op.body;
      if (!body || !this.bodies.has(body)) return;
      local = this.grabPoint(op, body);
      if (twist) {
        const b = this.bodies.get(body);
        this.root.updateMatrixWorld(true);
        const wb = b.box.clone().applyMatrix4(b.obj.matrixWorld);
        const right = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0).setY(0);
        if (right.lengthSq() < 1e-8) right.set(1, 0, 0);
        right.normalize();
        const center = wb.getCenter(new THREE.Vector3());
        const span = Math.max(wb.max.x - wb.min.x, wb.max.z - wb.min.z);
        // on the part's own surface: straight down onto it (a domed lid is lower toward its rim than its top), moving in
        // toward the middle until the part is there
        const own = this.meshes.filter((m) => m.userData.bodyId === body);
        let rim = null;
        for (const k of [0.38, 0.3, 0.22, 0.14, 0]) {
          const p = center.clone().addScaledVector(right, k * span);
          this.raycaster.set(p.setY(wb.max.y + span), new THREE.Vector3(0, -1, 0));
          const hit = this.raycaster.intersectObjects(own, false)[0];
          if (hit) { rim = hit.point.clone(); break; }
        }
        if (!rim) rim = center.clone().addScaledVector(right, 0.38 * span).setY(wb.max.y);
        local = rim.applyMatrix4(b.obj.matrixWorld.clone().invert());
      }
    }
    this.mark = { body, local, trail: [], start: performance.now(), down: pressing, until: null, movedAt: 0, acc: op.kind === "accessory" ? op.acc : null };
  }

  capDone(ms = 0) {
    if (!this.mark) return;
    this.mark.down = false;
    this.mark.until = performance.now() + 700 + ms;
  }

  capAvoid(now, pts) {
    // The panel at the top right and the notes at the bottom left step aside (to the bottom right, and to the right)
    // once the hand's contact point, or the path of the part it moves, has run under them in this step, and stay aside
    // for the rest of the step (one move per step at most, so the eye need not chase them). Only one of them is aside
    // at a time, so they never meet in the same corner; a box whose other place is crossed too stays where it is.
    const cap = this.cap;
    const seen = cap.stepPts || (cap.stepPts = []);
    for (const [x, y] of pts) if (!seen.some(([a, b]) => Math.abs(a - x) < 6 && Math.abs(b - y) < 6)) seen.push([x, y]);
    const W = cap.marks.clientWidth;
    const H = cap.marks.clientHeight;
    const hit = (r) => seen.some(([x, y]) => x > r.l - 16 && x < r.r + 16 && y > r.t - 16 && y < r.b + 16);
    const box = $("outputs");
    if (box && !box.hidden && !cap.panelAway && !cap.feedAway) {
      const bw = box.offsetWidth;
      const bh = box.offsetHeight;
      if (hit({ l: W - 18 - bw, r: W - 18, t: 18, b: 18 + bh }) && !hit({ l: W - 18 - bw, r: W - 18, t: H - 18 - bh, b: H - 18 })) cap.panelAway = true;
    }
    if (box) box.classList.toggle("cap-low", !!cap.panelAway);
    const feed = cap.feed;
    if (feed.childElementCount && !cap.feedAway && !cap.panelAway) {
      const fw = feed.offsetWidth;
      const fh = feed.offsetHeight;
      const bottom = parseFloat(getComputedStyle(feed).bottom) || 0;
      if (hit({ l: 26, r: 26 + fw, t: H - bottom - fh, b: H - bottom }) && !hit({ l: W - 26 - fw, r: W - 26, t: H - bottom - fh, b: H - bottom })) cap.feedAway = true;
    }
    feed.classList.toggle("cap-right", !!cap.feedAway);
    // A box the hand is working under at this moment turns see-through, so the part under it shows: the title, which never
    // moves, and the panel or the notes when their other place is taken too. The notes stay more legible (they name the move).
    const cr = cap.marks.getBoundingClientRect();
    const recent = pts.length ? [pts[0], ...pts.slice(-6)] : []; // the contact point and the latest stretch of its path
    const thin = cap.thin || (cap.thin = new Map());
    const dt = cap.thinAt ? Math.min(100, now - cap.thinAt) : 16;
    cap.thinAt = now;
    for (const [el, low] of [[cap.head, 0.22], [box, 0.22], [feed, 0.5]]) {
      if (!el) continue;
      let under = false;
      if (recent.length && !el.hidden && el.offsetWidth) {
        const r = el.getBoundingClientRect();
        const l = r.left - cr.left, t = r.top - cr.top;
        under = recent.some(([x, y]) => x > l - 6 && x < l + r.width + 6 && y > t - 6 && y < t + r.height + 6);
      }
      const v = (thin.get(el) ?? 1) + ((under ? low : 1) - (thin.get(el) ?? 1)) * Math.min(1, dt / 150);
      thin.set(el, v);
      el.style.opacity = v > 0.995 ? "" : v.toFixed(3);
    }
  }

  capTimers(trace) {
    // When each program timer last started (from idle, or restarted with more time left), and when each number kept in
    // a unit of time was last set (it rose) and whether the clock is running it down, so that a long wait shows the
    // device's own countdown of what the step started.
    const prev = this.prevTrace || {};
    const now = performance.now();
    const at = this.cap.timerAt || (this.cap.timerAt = {});
    const span = this.cap.timerSpan || (this.cap.timerSpan = {}); // how long each run was set for, in seconds
    for (const [name, tm] of Object.entries(trace.timers || {})) {
      const p = (prev.timers || {})[name];
      if (tm.status === "running" && (!p || p.status !== "running" || tm.remaining > p.remaining + 1e-6)) { at[name] = now; span[name] = tm.remaining; }
    }
    const pn = prev.numbers || {};
    const rose = this.cap.numRose || (this.cap.numRose = {});
    const falling = this.cap.numFalling || (this.cap.numFalling = {});
    for (const [name, v] of Object.entries(trace.numbers || {})) {
      if (!this.timeUnit.has(name) || typeof v !== "number" || typeof pn[name] !== "number") continue;
      if (v > pn[name] + 1e-9) { rose[name] = now; span[`#${name}`] = v * this.timeUnit.get(name); }
      falling[name] = v < pn[name] - 1e-9;
    }
  }

  capCountdown(g) {
    // The device's own countdown during a wait, as the viewer's timer chips show it: of the timers started and the time
    // numbers set in this step (and being run down), the one that runs out first. A timer set for less than a long wait
    // (a lamp's blink, restarted every second) is no countdown. The wait follows its countdown to the end and then says
    // just "Wait" (another timer the step started is not what the step waits for).
    const trace = this.prevTrace;
    if (!trace) return "";
    const falling = this.cap.numFalling || {};
    const span = this.cap.timerSpan || {};
    const secsOf = (kind, name) => {
      if (kind === "timer") { const tm = (trace.timers || {})[name]; return tm && tm.status === "running" ? tm.remaining : null; }
      const v = (trace.numbers || {})[name];
      return typeof v === "number" && falling[name] ? v * this.timeUnit.get(name) : null;
    };
    if (!g.clock) {
      const at = this.cap.timerAt || {};
      const rose = this.cap.numRose || {};
      let best = null;
      const consider = (kind, name, set) => {
        const s = secsOf(kind, name);
        if (s != null && s >= 1 && set >= LONG_WAIT && (!best || s < best.secs)) best = { kind, name, secs: s };
      };
      for (const name of Object.keys(trace.timers || {})) if (at[name] >= this.cap.stepT0) consider("timer", name, span[name] || 0);
      for (const name of Object.keys(trace.numbers || {})) if (this.timeUnit.has(name) && rose[name] >= this.cap.stepT0) consider("number", name, span[`#${name}`] || 0);
      if (!best) return "";
      g.clock = { kind: best.kind, name: best.name };
    }
    const secs = secsOf(g.clock.kind, g.clock.name);
    if (secs == null || secs < 1) return ""; // its last second and after: just "Wait"
    // the time as the device's own display shows it, when one shows this one (devices round their seconds differently)
    const shown = this.displayOfVar && this.outDisplays && this.outDisplays.get(this.displayOfVar.get(g.clock.name));
    const text = shown && shown.text && /\d:\d\d/.test(shown.text) ? shown.text.trim() : clock(secs);
    return `⏱ ${pretty(g.clock.name)} ${text}`;
  }

  grabPoint(op, bodyId) {
    // Where a hand takes hold, in the body's own frame: the middle of what it presses or carries; a turning part away
    // from its axis (a door near its free edge, a knob at its rim), so the dot travels with the turn.
    const box = new THREE.Box3();
    const grip = op.kind !== "accessory" && (op.prims || []).some((p) => this.meshOfPrim(p)); // the part's own grip surface
    if (op.kind !== "accessory") {
      for (const m of this.meshesOf(op)) if (m.userData.bodyId === bodyId && m.geometry && m.geometry.boundingBox) box.union(m.geometry.boundingBox);
    }
    const bodyBox = this.bodies.get(bodyId).box;
    if (box.isEmpty()) box.copy(bodyBox);
    const c = box.getCenter(new THREE.Vector3());
    const jid = this.parentJointOf.get(bodyId);
    const j = jid && this.joints.get(jid);
    if (!j || j.kind === "prismatic" || op.kind === "button" || op.kind === "accessory") return c;
    const F = j.Rp.clone().invert().multiply(j.Jp); // the joint frame in the body's frame
    const o = new THREE.Vector3().setFromMatrixPosition(F);
    const ax = j.axis.clone().transformDirection(F);
    const rel = c.clone().sub(o);
    const along = rel.dot(ax);
    const perp = rel.clone().addScaledVector(ax, -along);
    const size = box.getSize(new THREE.Vector3());
    if (perp.length() > 0.12 * Math.max(size.x, size.y, size.z)) {
      if (grip) return c; // a handle off the axis: held where it is
      return o.clone().addScaledVector(ax, along).addScaledVector(perp, 1.7).clamp(bodyBox.min, bodyBox.max);
    }
    let u = new THREE.Vector3(0, 0, 1).addScaledVector(ax, -ax.z); // up, across the axis (the asset frame is Z-up)
    if (u.lengthSq() < 0.05) u = new THREE.Vector3(0, -1, 0).addScaledVector(ax, ax.y); // an upright axis: toward the front
    u.normalize();
    const ext = Math.abs(u.x) * size.x + Math.abs(u.y) * size.y + Math.abs(u.z) * size.z;
    return c.clone().addScaledVector(u, 0.4 * ext);
  }

  drawCapture(now) {
    const cap = this.cap;
    this.capFlush();
    const latest = cap.groups[cap.groups.length - 1];
    const prev = cap.groups[cap.groups.length - 2];
    // a long wait right after a move shows once the move is over (the rack carried out, the lid swung open); from then on
    // it stays
    const held = !!(latest && latest.long && !latest.shown && !latest.lines.length && this.capMoveOn(prev, now));
    if (held) latest.born = now; // so it fades in when it shows
    if (latest && latest.long && !latest.lines.length) latest.at = now; // a long wait stays up while it lasts
    if (latest && latest.long && !held) {
      latest.shown = true;
      // and counts down the device's own timer, when the step started one
      const left = this.capCountdown(latest);
      const head = left ? `Wait · ${left}` : "Wait";
      if (head !== latest.head) { latest.head = head; latest.ver += 1; }
    }
    const live = held ? [prev] : cap.groups.filter((g) => now - g.at < CAP_LIFE && (g.icon === "wait" ? g.lines.length || g.long : g.head || g.lines.length)).slice(-1);
    const key = live.map((g) => `${g.id}.${g.ver}`).join(",");
    if (key !== cap.shown) {
      cap.shown = key;
      // The move's two most telling answers: a refusal first, then a part the device moved itself, then the rules it fired
      // (each kind in the order it came).
      const SHOW = 2;
      const rank = (l) => ({ "ev-noeffect": 0, "ev-lock": 0, "ev-device": 1 })[l.cls] ?? 2;
      cap.feed.innerHTML = live.map((g) => {
        const top = g.lines.map((l, i) => ({ l, i })).sort((a, b) => rank(a.l) - rank(b.l) || a.i - b.i).slice(0, SHOW).map((x) => x.l);
        const lines = top.map((l) => `<div class="cap-item ${l.cls}"><span class="cap-badge">${esc(l.badge)}</span><span class="cap-text">${l.html}${l.n > 1 ? ` <span class="cap-n">×${l.n}</span>` : ""}</span></div>`).join("");
        return `<div class="cap-group">${g.head ? `<div class="cap-hand ${g.icon}"><i></i>${esc(g.head)}</div>` : ""}${lines}</div>`;
      }).join("");
    }
    live.forEach((g, i) => {
      const el = cap.feed.children[i];
      if (!el) return;
      const born = now - g.born;
      const fade = Math.max(0, Math.min(1, born / 250, (CAP_LIFE - (now - g.at)) / 700));
      el.style.opacity = fade.toFixed(3);
      el.style.transform = `translateY(${((1 - Math.min(1, born / 250)) * 10).toFixed(1)}px)`;
    });
    cap.title.style.opacity = cap.stepAt == null ? "1" : Math.min(1, (now - cap.stepAt) / 400).toFixed(3);
    const cv = cap.marks;
    const dpr = this.renderer.getPixelRatio();
    const w = cv.clientWidth;
    const h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cap.ctx;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const m = this.mark;
    if (!m) { this.capAvoid(now, []); return; }
    const p = m.local.clone().applyMatrix4(this.bodies.get(m.body).obj.matrixWorld);
    const last = m.trail[m.trail.length - 1];
    if (!last || last.distanceTo(p) > (this.modelRadius || 0.3) * 0.003) {
      if (last) m.movedAt = now;
      m.trail.push(p.clone());
    }
    let alpha = 1;
    if (m.until != null) {
      const from = Math.max(m.until, m.movedAt + 700); // stays while the part still moves
      if (now > from) alpha = 1 - (now - from) / 450;
      if (alpha <= 0) { this.mark = null; this.capAvoid(now, []); return; }
    }
    const scr = (v) => { const q = v.clone().project(this.camera); return [((q.x + 1) / 2) * w, ((1 - q.y) / 2) * h]; };
    this.capAvoid(now, [scr(p), ...m.trail.slice(-40).map(scr)]);
    g.globalAlpha = alpha;
    if (m.trail.length > 1) {
      g.lineCap = "round";
      g.lineJoin = "round";
      g.beginPath();
      m.trail.forEach((v, i) => { const [x, y] = scr(v); if (i) g.lineTo(x, y); else g.moveTo(x, y); });
      g.strokeStyle = "rgba(10, 40, 20, 0.35)";
      g.lineWidth = 7;
      g.stroke();
      g.strokeStyle = "#3ddc84";
      g.lineWidth = 3.5;
      g.stroke();
    }
    const [x, y] = scr(p);
    if (m.down) {
      const ph = ((now - m.start) % 800) / 800;
      g.strokeStyle = `rgba(255, 212, 0, ${(1 - ph).toFixed(3)})`;
      g.lineWidth = 3;
      g.beginPath();
      g.arc(x, y, 9 + ph * 20, 0, TAU);
      g.stroke();
    }
    // a ring, so the part under it stays visible
    const r = m.down ? 6 : 7;
    g.beginPath();
    g.arc(x, y, r, 0, TAU);
    g.strokeStyle = "rgba(20, 20, 20, 0.75)";
    g.lineWidth = 4.5;
    g.stroke();
    g.strokeStyle = "#ffd400";
    g.lineWidth = 2.5;
    g.stroke();
    g.beginPath();
    g.arc(x, y, 1.6, 0, TAU);
    g.fillStyle = "#ffd400";
    g.fill();
    g.globalAlpha = 1;
  }

  // ---- tour ----
  setTourStep(i) {
    const steps = this.tour.steps;
    this.tourIdx = Math.max(0, Math.min(steps.length - 1, i));
    const s = steps[this.tourIdx];
    $("tour-count").textContent = `Step ${this.tourIdx + 1} of ${steps.length}`;
    $("tour-title").textContent = s.title;
    $("tour-text").textContent = s.text;
    $("tour-manual").textContent = s.manual ? `Manual: ${s.manual}` : "";
    $("tour-prev").disabled = this.tourIdx === 0;
    $("tour-next").disabled = this.tourIdx === steps.length - 1;
    this.tourDone = false;
    this.clearTarget();
    $("tour-status").classList.remove("done");
    this.showTourStatus();
    if (this.prevTrace) this.checkTour(this.prevTrace);
    if (this.cap) {
      const now = performance.now();
      this.cap.title.textContent = s.title;
      this.cap.stepAt = null; // the title shows at once: a clip cut at this step starts on it
      this.cap.groups = []; // and with no notes or contact mark from the step before
      this.cap.pending = [];
      this.cap.shown = "";
      this.cap.feed.innerHTML = "";
      this.cap.awaitMove = true;
      this.cap.stepT0 = now;
      this.cap.stepPts = []; // the panel and the notes start each step in their places
      this.cap.panelAway = false;
      this.cap.feedAway = false;
      this.mark = null;
      window.__capSteps.push({ step: this.tourIdx, t: now });
    }
  }

  checkTour(trace) {
    const s = this.tour.steps[this.tourIdx];
    if (!s || !s.done || this.tourDone) return;
    const env = { ...(trace.roles || {}), ...(trace.vars || {}) };
    for (const [k, m] of Object.entries(trace.mates || {})) env[k] = m.value;
    for (const [k, tm] of Object.entries(trace.timers || {})) env[k] = tm.status;
    const ok = Object.entries(s.done).every(([k, v]) => (Array.isArray(v) ? v.includes(env[k]) : env[k] === v));
    if (ok) {
      this.tourDone = true;
      this.clearTarget();
      $("tour-status").textContent = "✓ Done";
      $("tour-status").classList.add("done");
    }
  }

  markTarget(op) {
    // "Where is it?": the step's part glows with a pulsing ring on the spot to touch (as in the recordings), and its
    // control is outlined, until the step is done or left.
    this.clearTarget();
    this.tourMark = op;
    if (op.button) op.button.classList.add("target");
    if (!this.whereCanvas) {
      this.whereCanvas = document.createElement("canvas");
      this.whereCanvas.className = "where-mark";
      document.querySelector(".stage").append(this.whereCanvas);
    }
  }

  clearTarget() {
    if (this.tourMark && this.tourMark.button) this.tourMark.button.classList.remove("target");
    this.tourMark = null;
    if (this.whereCanvas) this.whereCanvas.getContext("2d").clearRect(0, 0, this.whereCanvas.width, this.whereCanvas.height);
  }

  drawWhere(now) {
    const cv = this.whereCanvas;
    const op = this.tourMark;
    if (!cv || !op) return;
    const dpr = this.renderer.getPixelRatio();
    const w = cv.clientWidth;
    const h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    let body = null;
    let local = null;
    if (op.kind === "touch") {
      if (!op.region) return;
      body = op.region.body;
      local = new THREE.Vector3().setFromMatrixPosition(op.region.M);
    } else {
      body = op.kind === "accessory" ? op.acc.body : op.body;
      if (!body || !this.bodies.has(body)) return;
      local = this.grabPoint(op, body);
    }
    const q = local.clone().applyMatrix4(this.bodies.get(body).obj.matrixWorld).project(this.camera);
    if (q.z > 1) return;
    const x = ((q.x + 1) / 2) * w;
    const y = ((1 - q.y) / 2) * h;
    const ph = (now % 1000) / 1000;
    g.strokeStyle = `rgba(255, 212, 0, ${(1 - ph).toFixed(3)})`;
    g.lineWidth = 3;
    g.beginPath();
    g.arc(x, y, 10 + ph * 24, 0, TAU);
    g.stroke();
    g.beginPath();
    g.arc(x, y, 8, 0, TAU);
    g.strokeStyle = "rgba(20, 20, 20, 0.75)";
    g.lineWidth = 5;
    g.stroke();
    g.strokeStyle = "#ffd400";
    g.lineWidth = 3;
    g.stroke();
  }

  showTarget(target, persist = false) {
    if (!target) return;
    let c = target.op || null;
    if (target.control) c = this.ops.find((x) => x.id === target.control);
    if (target.accessory) c = this.ops.find((x) => x.kind === "accessory" && x.acc.body === target.accessory);
    if (target.touch) c = this.ops.find((x) => x.kind === "touch" && x.role === target.touch);
    if (target.env) {
      $("world").open = true;
      if ($(`env-${target.env}`) && $(`env-${target.env}`).closest(".wi").hidden) { this.envAll = true; this.renderEnv(); }
      const el = $(`env-${target.env}`);
      if (el) { el.classList.remove("pulse"); void el.offsetWidth; el.classList.add("pulse"); el.scrollIntoView({ block: "center", behavior: "smooth" }); }
      return;
    }
    if (!c) return;
    const now = performance.now();
    if (!this.cap) this.flashes = (this.flashes || []).filter((f) => f.until > now).concat([{ op: c, until: now + 2400 }]); // a recording marks the contact point instead
    if (persist && !this.cap && !this.tourDone) this.markTarget(c);
    if (c.button) { c.button.classList.remove("pulse"); void c.button.offsetWidth; c.button.classList.add("pulse"); }
    const box = new THREE.Box3();
    this.root.updateMatrixWorld(true);
    for (const m of this.meshesOf(c)) box.expandByObject(m);
    // a little of what surrounds the part stays in the picture (a pot seen from above inside its housing)
    if (!box.isEmpty()) this.focusBox(box, 2.6, false, this.viewDirFor(c, box), 1.35);
  }

  viewDirFor(op, box) {
    // The viewing direction that shows most of the part: rays from 7 points spread over the part's box count the ones
    // that land on the part itself (or on a part it carries, such as the push cap on a knob; for a touch key, inside
    // its region). The current direction is kept when it reaches the part's center and shows a fair share of it.
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const dev = new THREE.Box3();
    for (const b of this.bodies.values()) dev.expandByObject(b.obj);
    const out = center.clone().sub(dev.getCenter(new THREE.Vector3()));
    out.y = 0;
    const current = this.camera.position.clone().sub(this.controls.target).normalize();
    const cands = [current];
    if (out.lengthSq() > 1e-8) cands.push(out.normalize().add(new THREE.Vector3(0, 0.45, 0)).normalize());
    for (const d of VIEW_DIRS) cands.push(new THREE.Vector3(...d).normalize());
    const meshes = new Set(this.meshesOf(op));
    const carried = op.body && op.kind !== "accessory" ? this.bodiesUnder(op.body) : new Set();
    const dist = Math.max(size.length(), (this.modelRadius || 0.3) * 0.9) * 2.2;
    const points = [center];
    for (const [ax, k] of [["x", 0.3], ["x", -0.3], ["y", 0.3], ["y", -0.3], ["z", 0.3], ["z", -0.3]]) {
      const q = center.clone();
      q[ax] += k * size[ax];
      points.push(q);
    }
    const touchWorld = op.kind === "touch" ? this.bodies.get(op.region.body).obj.matrixWorld.clone().multiply(op.region.M).invert() : null;
    const lands = (hit) => {
      if (!hit) return false;
      if (touchWorld) {
        const p = hit.point.clone().applyMatrix4(touchWorld);
        return hit.object.userData.bodyId === op.region.body && Math.abs(p.z) <= TOUCH_THICKNESS
          && Math.abs(p.x) <= op.region.w / 2 && Math.abs(p.y) <= op.region.h / 2;
      }
      return meshes.has(hit.object) || carried.has(hit.object.userData.bodyId);
    };
    // Views from below the counter are a last resort: used only when no view from above shows the part at all. A key
    // is best seen from the front: views that face it win, and the current view is kept only if it faces the key.
    const face = this.faceNormal(op);
    let best = null, bestScore = -Infinity, low = null, lowSeen = 0;
    for (const dir of cands) {
      let seen = 0, centerSeen = false;
      points.forEach((pt, i) => {
        this.raycaster.set(pt.clone().addScaledVector(dir, dist), dir.clone().negate());
        if (lands(this.raycaster.intersectObjects(this.meshes, false)[0])) { seen += 1; if (i === 0) centerSeen = true; }
      });
      const facing = face ? dir.dot(face) : 1;
      if (dir === current && centerSeen && seen >= 3 && facing > 0.3) return dir; // the current view already shows it well enough
      if (dir.y < -0.05) { if (seen > lowSeen) { lowSeen = seen; low = dir; } continue; }
      if (!seen) continue;
      const score = seen + (face ? 4 * facing : 0);
      if (score > bestScore) { bestScore = score; best = dir; }
    }
    return best || low;
  }

  faceNormal(op) {
    // Which way the operated face looks (three.js world): out of a touch key's plane, or against a key's press
    // direction (where the key sits released, seen from where it sits pressed). Other parts: none.
    this.root.updateMatrixWorld(true);
    if (op.face) return op.face;
    if (op.kind === "touch" && op.region) {
      const M = this.bodies.get(op.region.body).obj.matrixWorld.clone().multiply(op.region.M);
      return new THREE.Vector3(0, 0, 1).transformDirection(M).normalize();
    }
    const j = op.kind === "button" && op.body ? this.joints.get(op.joint) : null;
    if (j && j.kind === "prismatic" && op.press != null && op.release != null) {
      const at = (v) => new THREE.Vector3().setFromMatrixPosition(this.worldOf(op.body, { ...this.qAsset, [op.joint]: v }, new Map())).applyMatrix4(this.root.matrixWorld);
      const d = at(op.release).sub(at(op.press));
      if (d.lengthSq() > 1e-12) return d.normalize();
    }
    return null;
  }

  // ---- camera ----
  frameCamera(initial) {
    this.root.updateMatrixWorld(true);
    const box = new THREE.Box3();
    for (const b of this.bodies.values()) box.expandByObject(b.obj);
    // The device's own size sets how close the camera comes to a control: the parts laid out beside it (removable parts
    // and the props of a cleaning kit) would make every close-up of a many-part device a distant view. The device is the
    // body most joints hang from, and every body touching it, directly or through bodies that touch it; parts set down
    // apart from it are left out. The overview still frames everything.
    const boxes = new Map([...this.bodies.values()].map((b) => [b.id, new THREE.Box3().setFromObject(b.obj)]));
    const hangs = new Map();
    for (const j of this.joints.values()) hangs.set(j.parent, (hangs.get(j.parent) || 0) + 1);
    let root = [...this.bodies.keys()][0];
    for (const [id, n] of hangs) if (boxes.has(id) && n > (hangs.get(root) || 0)) root = id;
    const core = boxes.get(root).clone();
    const inCore = new Set([root]);
    for (let grew = true; grew;) {
      grew = false;
      const reach = core.clone().expandByScalar(0.012);
      for (const [id, bb] of boxes) {
        if (inCore.has(id) || bb.isEmpty() || !reach.intersectsBox(bb)) continue;
        if (![...inCore].some((c) => boxes.get(c).clone().expandByScalar(0.012).intersectsBox(bb))) continue;
        inCore.add(id);
        core.union(bb);
        grew = true;
      }
    }
    this.modelRadius = (core.isEmpty() ? box : core).getSize(new THREE.Vector3()).length() / 2;
    this.focusBox(box, 1.0, initial);
    const size = box.getSize(new THREE.Vector3());
    const r = Math.max(size.x, size.y, size.z);
    this.key.position.copy(box.getCenter(new THREE.Vector3())).add(new THREE.Vector3(r * 1.2, r * 2.2, r * 1.6));
    this.key.target.position.copy(box.getCenter(new THREE.Vector3()));
    const cam = this.key.shadow.camera;
    cam.left = cam.bottom = -r * 1.5;
    cam.right = cam.top = r * 1.5;
    cam.near = 0.01;
    cam.far = r * 8;
    cam.updateProjectionMatrix();
  }

  focusBox(box, zoom, instant, viewDir = null, context = 1) {
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const radius = Math.max((size.length() / 2) * context, this.modelRadius ? this.modelRadius * (this.cap ? 0.36 : 0.45) : 0.02); // a recording comes closer to small controls
    const dist = (radius / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2))) * (zoom >= 2 ? 1.1 : 1.15) * (this.cap ? 1.12 : 1); // a recording keeps a little more context
    const dir = viewDir || (instant || !this.camera.position.lengthSq() ? new THREE.Vector3(0.55, 0.42, 1).normalize() : this.camera.position.clone().sub(this.controls.target).normalize());
    const pos = center.clone().addScaledVector(dir, dist);
    const far = Math.max(dist * 20, (this.modelRadius || 1) * 40);
    if (instant) {
      this.controls.target.copy(center);
      this.camera.position.copy(pos);
      this.camera.near = Math.max(0.001, dist / 100);
      this.camera.far = far;
      this.camera.updateProjectionMatrix();
    } else {
      this.camAnim = { fromT: this.controls.target.clone(), toT: center, fromP: this.camera.position.clone(), toP: pos, start: performance.now(), ms: 700 };
    }
  }

  // ---- frame loop ----
  simulate() {
    const now = performance.now();
    const real = Math.min(0.25, (now - this.lastSim) / 1000);
    this.lastSim = now;
    // While the visitor holds a control, time runs at 1× so a held key means what it means on the real device.
    this.acc += real * (this.holding.size || this.playing ? 1 : this.speed);
    let n = 0;
    while (this.acc >= this.dt && n < 600) {
      this.doTick();
      this.acc -= this.dt;
      n += 1;
    }
    if (this.cap) this.capFlush(); // notes from these ticks land before the tour's next move starts its group
  }

  frame() {
    const now = performance.now();
    const real = Math.min(0.1, (now - this.lastTime) / 1000);
    this.lastTime = now;
    const k = Math.min(1, real * 18);
    for (const j of Object.keys(this.qAsset)) this.qVis[j] += (this.qAsset[j] - this.qVis[j]) * k;
    const memo = new Map();
    for (const b of this.bodies.values()) b.obj.matrix.copy(this.worldOf(b.id, this.qVis, memo));
    this.root.updateMatrixWorld(true);
    this.processHover();
    const flashOn = Math.floor(now / 300) % 2 === 0;
    const hoverSet = new Set((this.hover || []).flatMap((o) => this.meshesOf(o)));
    const flashSet = new Set((this.flashes || []).filter((f) => f.until > now).flatMap((f) => this.meshesOf(f.op)));
    if (this.partFlash && this.partFlash.until > now) for (const m of this.partFlash.meshes) flashSet.add(m);
    const latchSet = new Set([...this.latched].flatMap((o) => this.meshesOf(o)));
    const markSet = new Set(this.tourMark ? this.meshesOf(this.tourMark) : []);
    for (const m of this.meshes) {
      const mat = m.material;
      if (!mat.emissive) continue;
      mat.emissive.copy(m.userData.baseEmissive);
      mat.emissiveIntensity = m.userData.baseIntensity;
      if (latchSet.has(m)) { mat.emissive.setRGB(0.35, 0.25, 0.02); mat.emissiveIntensity = 1; }
      if (markSet.has(m)) { mat.emissive.setRGB(1, 0.62, 0.05); mat.emissiveIntensity = flashOn ? 1 : 0.6; }
      if (hoverSet.has(m)) { mat.emissive.setRGB(0.12, 0.3, 0.55); mat.emissiveIntensity = 1; }
      if (flashSet.has(m) && flashOn) { mat.emissive.setRGB(0.95, 0.6, 0.1); mat.emissiveIntensity = 1; }
    }
    for (const [part, list] of this.lampMeshes) {
      const e = this.lit && this.lit.get(part);
      if (!e) continue;
      for (const m of list) {
        m.material.emissive.set(e.color || "#ffffff");
        m.material.emissiveIntensity = 2.2 * (e.level ?? 1);
      }
    }
    if (this.glows.length) {
      const cam = this.camera.position;
      for (const g of this.glows) {
        const e = this.lit && this.lit.get(g.part);
        g.sprite.visible = !!e;
        if (!e) continue;
        g.sprite.material.color.set(e.color || "#ffffff");
        g.sprite.material.opacity = Math.min(1, 0.9 * (e.level ?? 1));
        // Lift the halo toward the camera so the lamp's own face does not swallow it.
        const toCam = g.obj.worldToLocal(cam.clone()).sub(g.center).normalize();
        g.sprite.position.copy(g.center).addScaledVector(toCam, g.lift);
      }
    }
    for (const t of this.touchRegions) {
      const p = t.plane;
      p.material.opacity = hoverSet.has(p) || (flashSet.has(p) && flashOn) ? 0.35 : this.touches[t.role] ? 0.25 : 0;
    }
    if (this.camAnim) {
      const A = this.camAnim;
      const t = Math.min(1, (now - A.start) / A.ms);
      const e = ease(t);
      this.controls.target.lerpVectors(A.fromT, A.toT, e);
      // The camera swings round the point it looks at (its direction turned, its distance eased) instead of travelling
      // in a straight line, which can cut through the device on the way from one side of it to another.
      if (!A.turn) {
        const o0 = A.fromP.clone().sub(A.fromT), o1 = A.toP.clone().sub(A.toT);
        A.r0 = o0.length();
        A.r1 = o1.length();
        A.d0 = o0.normalize();
        A.turn = new THREE.Quaternion().setFromUnitVectors(A.d0, o1.normalize());
      }
      if (A.r0 > 1e-9 && A.r1 > 1e-9) {
        const q = new THREE.Quaternion().slerp(A.turn, e); // from no turn to the whole turn
        this.camera.position.copy(this.controls.target).addScaledVector(A.d0.clone().applyQuaternion(q), A.r0 + (A.r1 - A.r0) * e);
      } else this.camera.position.lerpVectors(A.fromP, A.toP, e);
      if (t >= 1) this.camAnim = null;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    if (this.cap) this.drawCapture(now);
    else if (this.tourMark) this.drawWhere(now);
  }
}

// ---------------------------------------------------------------------------------------------

async function main() {
  const catalog = await getJson(`${ASSET_ROOT}index.json`);
  const params = new URLSearchParams(location.search);
  const id = params.get("asset") || catalog.default || catalog.assets[0].id;
  const picker = $("asset-picker");
  for (const a of catalog.assets) picker.append(new Option(`${a.name}${a.tour ? "  · guided tour" : ""}`, a.id));
  if (!catalog.assets.some((a) => a.id === id)) picker.append(new Option(id, id));
  picker.value = id;
  picker.onchange = () => { location.search = `?asset=${encodeURIComponent(picker.value)}`; };
  const entry = catalog.assets.find((a) => a.id === id) || { id, name: id };
  const base = `${ASSET_ROOT}${id}/`;
  const [asset, pack, tour] = await Promise.all([
    getJson(`${base}asset.json`),
    getJson(`${base}behavior.json`),
    entry.tour ? getJson(`${base}tour.json`).catch(() => null) : Promise.resolve(null),
  ]);
  const gltf = await new GLTFLoader().loadAsync(`${base}model.glb`);
  window.device = new Device({ entry, asset, pack, tour, gltf });
}

main();
