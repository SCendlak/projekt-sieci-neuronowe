// Wizualizacja sieci 65 → 128 → 64 → 1 w three.js.
// Wejście: dwie płaszczyzny 4×8 w układzie planszy (owce, wilk) i węzeł strony na ruchu.
// Postęp animacji p ∈ [0, 4]: 0–1 wejścia, 1–2 warstwa 1 (z połączeniami), 2–3 warstwa 2, 3–4 wyjście.

import * as THREE from 'three';
import { OrbitControls } from '../vendor/three/OrbitControls.js';

const C = {
  bg: 0x0b0f17,
  off: new THREE.Color(0x232c3b),
  sheep: new THREE.Color(0xf8f9fa),
  wolf: new THREE.Color(0xff6b6b),
  side: new THREE.Color(0x74c0fc),
  hot: new THREE.Color(0xffd43b),
  pos: new THREE.Color(0xff9f43),
  neg: new THREE.Color(0x4dabf7),
  arch: new THREE.Color(0x5c6b80),
};
const EDGES = [160, 160, 64]; // ile połączeń rysujemy między kolejnymi warstwami

// Warstwy stoją przodem do kamery (płaszczyzna x-y) i następują po sobie od lewej do prawej.
function gridPositions(n, rows, cols, xCenter, dx, dy) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const r = Math.floor(i / cols);
    const c = i % cols;
    out.push(new THREE.Vector3(xCenter + (c - (cols - 1) / 2) * dx, ((rows - 1) / 2 - r) * dy, 0));
  }
  return out;
}

const X_SHEEP = -16.2;
const X_WOLF = -11.4;

function inputPositions() {
  // pole n: wiersz n>>2 (0 na dole), kolumna ciemnych pól n&3, przesunięcie jak na szachownicy
  const pos = [];
  for (const x0 of [X_SHEEP, X_WOLF]) {
    for (let n = 0; n < 32; n++) {
      const row = n >> 2;
      const col = (n & 3) + (row & 1 ? 0.5 : 0);
      pos.push(new THREE.Vector3(x0 + (col - 1.75) * 1.0, (row - 3.5) * 1.0, 0));
    }
  }
  pos.push(new THREE.Vector3((X_SHEEP + X_WOLF) / 2, -5.0, 0));
  return pos;
}

export class NetViz {
  constructor(canvas, labelsEl) {
    this.canvas = canvas;
    this.labelsEl = labelsEl;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(C.bg);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.userMoved = false;
    this.controls.addEventListener('start', () => { this.userMoved = true; });
    this.positions = [inputPositions(), gridPositions(128, 16, 8, -2.6, 0.62, 0.56),
      gridPositions(64, 8, 8, 5.6, 0.8, 0.95), [new THREE.Vector3(12.6, 0, 0)]];
    this.meshes = this.positions.map((pos, li) => {
      const geo = new THREE.SphereGeometry(li === 3 ? 0.75 : li === 0 ? 0.36 : 0.24, 18, 12);
      const mesh = new THREE.InstancedMesh(geo, new THREE.MeshBasicMaterial(), pos.length);
      const m = new THREE.Matrix4();
      pos.forEach((p, i) => { m.setPosition(p); mesh.setMatrixAt(i, m); mesh.setColorAt(i, C.off); });
      this.scene.add(mesh);
      return mesh;
    });
    const maxSeg = EDGES.reduce((a, b) => a + b, 0);
    this.edgeGeo = new THREE.BufferGeometry();
    this.edgePos = new Float32Array(maxSeg * 6);
    this.edgeCol = new Float32Array(maxSeg * 6);
    this.edgeGeo.setAttribute('position', new THREE.BufferAttribute(this.edgePos, 3));
    this.edgeGeo.setAttribute('color', new THREE.BufferAttribute(this.edgeCol, 3));
    this.edgeGeo.setDrawRange(0, 0);
    this.edges = new THREE.LineSegments(this.edgeGeo, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
    this.scene.add(this.edges);
    this.trace = null;
    this.progress = 0;
    this.arch = false;
    this.focus = null; // zbiór jasnych warstw w przewodniku (null = wszystkie)
    this.labels = [];
    this.frames = [];
    this.makeLabels();
    this.resetView();
    this.resize();
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.renderer.setAnimationLoop(() => this.render());
  }

  makeLabels() {
    const L = (text, pos, cls = '') => {
      const el = document.createElement('div');
      el.className = `vlabel ${cls}`;
      el.textContent = text;
      this.labelsEl.appendChild(el);
      this.labels.push({ el, pos, base: text });
      return this.labels[this.labels.length - 1];
    };
    this.labelLayer = new Map();
    this.lab = {
      sheep: L('owce (32)', new THREE.Vector3(X_SHEEP, 4.4, 0)),
      wolf: L('wilk (32)', new THREE.Vector3(X_WOLF, 4.4, 0)),
      side: L('strona na ruchu', new THREE.Vector3((X_SHEEP + X_WOLF) / 2, -5.6, 0), 'small'),
      h1: L('128 neuronów, ReLU', new THREE.Vector3(-2.6, 5.2, 0)),
      h2: L('64 neurony, ReLU', new THREE.Vector3(5.6, 4.4, 0)),
      out: L('wyjście V, tanh', new THREE.Vector3(12.6, 1.5, 0)),
    };
    for (const [k, li] of Object.entries({ sheep: 0, wolf: 0, side: 0, h1: 1, h2: 2, out: 3 })) {
      this.labelLayer.set(this.lab[k], li);
    }
  }

  resetView() {
    // lekko z góry i z boku, żeby było widać głębię, ale wszystkie warstwy przodem
    this.camera.position.set(-3, 3.5, 25);
    this.controls.target.set(-2.0, -0.2, 0);
    this.controls.update();
    this.userMoved = false;
    this.fit();
  }

  /** Odległość kamery tak, żeby cała sieć (szerokość ok. 34 jednostek) zmieściła się w kadrze. */
  fit() {
    const aspect = this.camera.aspect || 1.6;
    const half = Math.tan((this.camera.fov * Math.PI) / 360);
    const dist = Math.max(19.5 / (half * aspect), 7.8 / half) * 1.04;
    const dir = this.camera.position.clone().sub(this.controls.target).normalize();
    this.camera.position.copy(this.controls.target).addScaledVector(dir, dist);
    this.controls.update();
  }

  resize() {
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (!this.userMoved) this.fit();
  }

  /** Ustawia przebieg sieci do pokazania: trace = [x, h1, h2, out], net: warstwy gęste z wagami. */
  setTrace(net, trace) {
    this.net = net;
    this.trace = trace;
    // najważniejsze połączenia według |waga × aktywacja|
    this.edgeList = [];
    const dense = net.dense;
    for (let li = 0; li < 3; li++) {
      const a = trace[li];
      const { nIn, nOut, W } = dense[li];
      const cand = [];
      for (let i = 0; i < nIn; i++) {
        if (a[i] === 0) continue;
        for (let j = 0; j < nOut; j++) cand.push([i, j, a[i] * W[i * nOut + j]]);
      }
      cand.sort((p, q) => Math.abs(q[2]) - Math.abs(p[2]));
      const top = cand.slice(0, EDGES[li]);
      const max = top.length ? Math.abs(top[0][2]) : 1;
      this.edgeList.push(top.map(([i, j, c]) => ({ i, j, c, w: Math.abs(c) / max })));
    }
    this.maxAct = [1, ...[1, 2].map((k) => Math.max(1e-9, ...trace[k]))];
    this.applyColors();
  }

  /** Przewodnik: jasne zostają tylko warstwy z listy (null = wszystkie). */
  setFocus(layers) {
    this.focus = layers ? new Set(layers) : null;
    for (const l of this.labels) {
      const on = !this.focus || this.focus.has(this.labelLayer.get(l));
      l.el.style.opacity = on ? '1' : '0.2';
    }
    this.applyColors();
  }

  /** Stan sceny do odtworzenia po przewodniku. */
  snapshot() {
    return { net: this.net, trace: this.trace, progress: this.progress };
  }

  restore(snap) {
    this.focus = null;
    for (const l of this.labels) l.el.style.opacity = '1';
    if (snap.trace) this.setTrace(snap.net, snap.trace);
    else this.clear();
    this.setProgress(snap.progress);
  }

  setProgress(p) {
    this.progress = p;
    this.applyColors();
  }

  setArchitecture(on) {
    this.arch = on;
    this.applyColors();
    const set = (l, html) => { l.el.innerHTML = on ? html : l.base; };
    set(this.lab.h1, '128 × ReLU<br><small>8 448 param.</small>');
    set(this.lab.h2, '64 × ReLU<br><small>8 256 param.</small>');
    set(this.lab.out, '1 × tanh<br><small>65 param.</small>');
    set(this.lab.sheep, 'owce: 32 bity<br><small>1 = owca na polu</small>');
    set(this.lab.wolf, 'wilk: 32 bity<br><small>one-hot</small>');
    set(this.lab.side, 'strona: 1 bit (1 = owce)');
  }

  applyColors() {
    const p = this.progress;
    const t = this.trace;
    const tmp = new THREE.Color();
    const stage = (k) => Math.max(0, Math.min(1, p - k)); // 0..1 w etapie k
    const dim = (li) => (this.focus && !this.focus.has(li) ? 0.13 : 1);
    this.meshes.forEach((mesh, li) => {
      const n = this.positions[li].length;
      const k = dim(li);
      for (let i = 0; i < n; i++) {
        if (this.arch || !t) {
          mesh.setColorAt(i, this.arch ? C.arch : C.off);
          continue;
        }
        const s = stage(li);
        if (li === 0) {
          const on = t[0][i] > 0;
          const col = i < 32 ? C.sheep : i < 64 ? C.wolf : C.side;
          tmp.copy(C.off).lerp(col, on ? s : 0);
        } else if (li < 3) {
          tmp.copy(C.off).lerp(C.hot, Math.min(1, t[li][i] / this.maxAct[li]) * s);
        } else {
          const v = t[3][0];
          tmp.copy(C.off).lerp(v >= 0 ? C.pos : C.neg, Math.abs(v) * s);
        }
        if (k < 1) tmp.multiplyScalar(k);
        mesh.setColorAt(i, tmp);
      }
      mesh.instanceColor.needsUpdate = true;
    });
    // połączenia: etap li+1 pokazuje krawędzie z warstwy li do li+1
    let seg = 0;
    if (t && !this.arch) {
      for (let li = 0; li < 3; li++) {
        const s = stage(li + 1) * (this.focus && !(this.focus.has(li) && this.focus.has(li + 1)) ? 0.08 : 1);
        if (s <= 0) continue;
        const from = this.positions[li];
        const to = this.positions[li + 1];
        for (const e of this.edgeList[li]) {
          const a = from[e.i];
          const b = to[e.j];
          const k = seg * 6;
          this.edgePos.set([a.x, a.y, a.z, b.x, b.y, b.z], k);
          const col = e.c >= 0 ? C.pos : C.neg;
          const inten = (0.15 + 0.85 * e.w) * s;
          for (const off of [0, 3]) {
            this.edgeCol[k + off] = col.r * inten;
            this.edgeCol[k + off + 1] = col.g * inten;
            this.edgeCol[k + off + 2] = col.b * inten;
          }
          seg++;
        }
      }
    }
    this.edgeGeo.setDrawRange(0, seg * 2);
    this.edgeGeo.attributes.position.needsUpdate = true;
    this.edgeGeo.attributes.color.needsUpdate = true;
    if (t && !this.arch) {
      const v = t[3][0];
      this.lab.out.el.textContent = p >= 3 ? `V = ${fmt(v)}` : this.lab.out.base;
    }
  }

  clear() {
    this.trace = null;
    this.applyColors();
    this.lab.out.el.textContent = this.lab.out.base;
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    const v = new THREE.Vector3();
    for (const l of this.labels) {
      v.copy(l.pos).project(this.camera);
      l.el.style.left = `${((v.x + 1) / 2) * w}px`;
      l.el.style.top = `${((1 - v.y) / 2) * h}px`;
      l.el.style.display = v.z < 1 ? '' : 'none';
    }
    this.frames.push(performance.now());
    if (this.frames.length > 600) this.frames.shift();
  }

  /** Średnia liczba klatek na sekundę z ostatnich ``ms`` milisekund. */
  fps(ms = 2000) {
    const now = performance.now();
    const f = this.frames.filter((x) => x > now - ms);
    return f.length > 1 ? ((f.length - 1) * 1000) / (f[f.length - 1] - f[0]) : 0;
  }
}

export function fmt(v) {
  return (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2).replace('.', ',');
}
