// Widok „Graf gry”: wszystkie osiągalne pozycje Wilka i owiec i przejścia między nimi.
// Poziom A: przegląd (kubełki warstwa × klasa, wstęgi przejść), dowód skończoności, canvas 2D.
// Poziom B: wszystkie 1,79 mln pozycji jako punkty, WebGL; najechanie, kliknięcie, nakładki.
// Poziom C: strategie (idealne owce, sieć RL za owce, sieć RL za wilka), canvas 2D.
// Poziom D: policzalność (lejek liczb od wszystkich ustawień do pozycji z partii w aplikacji).
// Dane: presentation/data/graph_meta.json, graph_points.bin, graph_flags.bin (scripts/export_graph.py).

import {
  WOLF, SHEEP, SIDE_NAMES, coords, sheepSquares, stateIndex, legalMoves, apply, isTerminal, N_COMB, WOLF_NB,
  squareName, moveName,
} from './game.js';

const C = {
  sheep: [0x33, 0x8c, 0xed], wolf: [0xe7, 0x66, 0x24], sheepEnd: [0xa5, 0xd8, 0xff], wolfEnd: [0xff, 0xc9, 0xa8],
  decision: '#ffd43b', critical: '#b197fc', error: '#ff4dd2', ideal: '#ffffff', game: '#51cf66', lose: '#ff4d4d',
  other: '#ffd43b', bg: '#0b0f17', ink: '#f1f3f5', ink2: '#aeb6c2', grey: '#5c6370',
};
const rgb = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const hex3 = (h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16) / 255);
const CLASS_COL = [C.sheep, C.wolf, C.sheepEnd, C.wolfEnd];
const N_STATES = 32 * N_COMB * 2;
const SIDE_W = 400; // panel z opisem po prawej
// bity graph_flags.bin
const F = { start: 1, term: 2, decision: 4, error: 8, ideal: 16, seenRL: 32, seenSup: 64, critical: 128 };
// nakładki rysowane drugim przebiegiem (tylko wybrane punkty), w tej kolejności
const HI = [
  { key: 'decision', bit: F.decision, col: C.decision },
  { key: 'critical', bit: F.critical, col: C.critical },
  { key: 'errors', bit: F.error, col: C.error },
  { key: 'ideal', bit: F.ideal, col: C.ideal },
];

const BINOM = Array.from({ length: 33 }, (_, n) => Array.from({ length: 5 }, (_, k) => {
  if (k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return Math.round(r);
}));

/** Stan z indeksu: odwrotność stateIndex (kombinatoryczny system liczbowy). */
export function stateFromIndex(i) {
  const turn = i % 2;
  const rest = Math.floor(i / 2);
  const wolf = Math.floor(rest / N_COMB);
  let k = rest % N_COMB;
  let mask = 0;
  let p = 31;
  for (let j = 4; j >= 1; j--) {
    while (BINOM[p][j] > k) p--;
    k -= BINOM[p][j];
    mask |= 1 << p;
    p--;
  }
  return { sheep: mask >>> 0, wolf, turn };
}

/** Pozycje, z których jednym ruchem dochodzi się do ``s`` (rodzice), bez stanów końcowych. */
export function parentsOf(s) {
  const out = [];
  const occ = (sq, st) => ((st.sheep >>> sq) & 1) || st.wolf === sq;
  if (s.turn === SHEEP) { // ostatni ruszał wilk
    for (const from of WOLF_NB[s.wolf]) {
      if ((s.sheep >>> from) & 1) continue;
      const p = { sheep: s.sheep, wolf: from, turn: WOLF };
      if (!isTerminal(p)) out.push(p);
    }
  } else { // ostatnio ruszała owca: przyszła z pola o wiersz niżej
    for (const sq of sheepSquares(s.sheep)) {
      for (const from of WOLF_NB[sq]) {
        if ((from >> 2) !== (sq >> 2) - 1 || occ(from, s)) continue;
        const p = { sheep: ((s.sheep & ~(1 << sq)) | (1 << from)) >>> 0, wolf: s.wolf, turn: SHEEP };
        if (!isTerminal(p)) out.push(p);
      }
    }
  }
  return out;
}

/** Ruch prowadzący z ``a`` do ``b`` (sąsiednie stany grafu). */
export function moveBetween(a, b) {
  if (a.wolf !== b.wolf) return [a.wolf, b.wolf];
  const gone = (a.sheep & ~b.sheep) >>> 0;
  const came = (b.sheep & ~a.sheep) >>> 0;
  return [31 - Math.clz32(gone), 31 - Math.clz32(came)];
}

/**
 * Ruchy w pozycji ``s`` z oceną solvera i ruch idealny jak w Pythonie: ``min(best_moves(fastest=True))``,
 * czyli najszybsza wygrana (albo najdłuższa obrona), przy remisie najmniejszy (skąd, dokąd).
 */
export function solvedMoves(s, solver) {
  const moves = legalMoves(s).map((m) => {
    const child = apply(s, m);
    const c = solver[stateIndex(child)];
    return { m, child, win: c < 0, plies: Math.abs(c) };
  });
  const wins = moves.filter((x) => x.win);
  const pool = wins.length ? wins : moves;
  const target = wins.length ? Math.min(...pool.map((x) => x.plies)) : Math.max(...pool.map((x) => x.plies));
  let ideal = null;
  for (const x of pool) {
    if (x.plies !== target) continue;
    if (!ideal || x.m[0] * 64 + x.m[1] < ideal.m[0] * 64 + ideal.m[1]) ideal = x;
  }
  return { moves, ideal, nWin: wins.length };
}

/** Typ pozycji (jak ws_graph.position_types): 0 koniec, 1 przegrana, 2 pewna, 3 decyzyjna, 4 krytyczna. */
export function positionType(s, solver) {
  const code = solver[stateIndex(s)];
  if (Math.abs(code) === 1) return 0;
  if (code < 0) return 1;
  const { moves, nWin } = solvedMoves(s, solver);
  if (nWin === moves.length) return 2;
  return nWin === 1 ? 4 : 3;
}

export function drawMiniBoard(ctx, s, x, y, size, opts = {}) {
  const c = size / 8;
  for (let r = 0; r < 8; r++) for (let col = 0; col < 8; col++) {
    ctx.fillStyle = (r + col) % 2 ? '#e9dcc6' : '#8b6f4e';
    ctx.fillRect(x + col * c, y + (7 - r) * c, c, c);
  }
  const dot = (sq, fill, stroke) => {
    const [r, col] = coords(sq);
    ctx.beginPath();
    ctx.arc(x + (col + 0.5) * c, y + (7.5 - r) * c, c * 0.36, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = Math.max(1, c * 0.08);
    ctx.strokeStyle = stroke;
    ctx.stroke();
  };
  for (const sq of sheepSquares(s.sheep)) dot(sq, '#f8f9fa', '#343a40');
  dot(s.wolf, '#212529', '#ff6b6b');
  if (opts.frame) {
    ctx.lineWidth = 2;
    ctx.strokeStyle = opts.frame;
    ctx.strokeRect(x - 1, y - 1, size + 2, size + 2);
  }
}

async function fetchWithProgress(url, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`brak pliku ${url}`);
  const total = Number(r.headers.get('content-length')) || 0;
  if (!r.body || !total) return new Uint8Array(await r.arrayBuffer());
  const out = new Uint8Array(total);
  const reader = r.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, got);
    got += value.length;
    onProgress(got);
  }
  return out;
}

const VS = `
attribute vec2 p; attribute vec4 a;
uniform vec2 s; uniform vec2 o; uniform vec2 res; uniform float size; uniform float mode;
uniform float dimAll; uniform float dimMask; uniform vec3 hiCol;
varying vec3 c;
float bit(float f, float b) { return mod(floor(f / b + 0.001), 2.0); }
void main() {
  vec2 sp = p * s + o;
  gl_Position = vec4(sp.x / res.x * 2.0 - 1.0, 1.0 - sp.y / res.y * 2.0, 0.0, 1.0);
  if (mode > 0.5) { c = hiCol; gl_PointSize = size * 1.8 + 2.0; return; }
  float term = bit(a.z, 2.0);
  vec3 base = a.x < 0.5 ? vec3(0.2, 0.549, 0.929) : vec3(0.906, 0.4, 0.141);
  vec3 col = mix(base * (0.35 + 0.65 * (1.0 - a.y / 44.0)), vec3(1.0), term * 0.55);
  if (dimAll > 0.5) col *= 0.45;
  if (dimMask > 0.5 && bit(a.z, dimMask) < 0.5) col = col * 0.1 + vec3(0.03);
  c = col;
  gl_PointSize = size + term;
}`;
const FS = 'precision mediump float; varying vec3 c; void main() { gl_FragColor = vec4(c, 1.0); }';
// krawędzie poziomu C: cienkie linie w WebGL (tysiące krawędzi bez kosztu ścieżek canvas 2D)
const VS_L = `
attribute vec2 p; attribute vec4 col;
uniform vec2 s; uniform vec2 o; uniform vec2 res;
varying vec4 c;
void main() {
  vec2 sp = p * s + o;
  gl_Position = vec4(sp.x / res.x * 2.0 - 1.0, 1.0 - sp.y / res.y * 2.0, 0.0, 1.0);
  c = col;
}`;
const FS_L = 'precision mediump float; varying vec4 c; void main() { gl_FragColor = c; }';
// style krawędzi C: [kolor 2D, grubość, rgba dla WebGL albo null = rysuj grubo w 2D]
const EDGE_STYLE = {
  idealOnly: [C.grey, 0.8, [92, 99, 112, 255]],
  wolf: [rgb(C.wolf, 0.3), 0.8, [231, 102, 36, 80]],
  sheepFaint: [rgb(C.sheep, 0.45), 0.8, [51, 140, 237, 115]],
  sheep: [rgb(C.sheep, 0.9), 1.3, [51, 140, 237, 235]],
  other: [C.other, 1.4, [255, 212, 59, 255]],
  wolfGood: [rgb(C.wolf, 0.8), 1.1, [231, 102, 36, 205]],
  wolfBad: [C.error, 2.5, null],
  lose: [C.lose, 4, null],
};
const EDGE_ORDER = ['idealOnly', 'wolf', 'sheepFaint', 'sheep', 'other', 'wolfGood', 'wolfBad', 'lose'];

const num = (x) => Math.round(x).toLocaleString('pl-PL').replace(/\s/g, ' ');
const plies = (n) => `${n} ${n === 1 ? 'półruch' : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? 'półruchy' : 'półruchów'}`;
const pctOf = (x, total) => {
  const v = (100 * x) / total;
  const s = v >= 10 ? v.toFixed(1) : v >= 0.1 ? v.toFixed(2) : v >= 0.001 ? v.toFixed(4) : v.toFixed(6);
  return `${s.replace('.', ',')}%`;
};

const VARIANTS = {
  default: 'idealne owce, start domyślny',
  all: 'idealne owce, wszystkie 8 startów',
  wolfnet: 'sieć RL za wilka, start domyślny',
};

const DESCRIPTIONS = {
  A: {
    title: 'A. Przegląd całej gry',
    text: (m) => `Każda kolumna to warstwa: suma wierszy owiec P i strona na ruchu. Owce chodzą tylko do przodu, więc P rośnie przy każdym ruchu owiec i gra płynie od lewej do prawej, nigdy nie wraca. P ma najwyżej 28 (4 owce w wierszu 7), więc każda partia kończy się najpóźniej po 57 półruchach: gra jest skończona. Prostokąty to kubełki pozycji według wyniku przy idealnej grze (wysokość ∝ √liczby), wstęgi to ruchy do następnej warstwy. Razem ${num(m.aggregate.states)} pozycji i ${num(m.aggregate.transitions)} przejść. Biała linia: najdłuższa idealna partia (${plies(m.ideal_paths[m.longest_ideal].length - 1)}).`,
  },
  B: {
    title: 'B. Wszystkie pozycje',
    text: (m) => `Każdy z ${num(m.n)} punktów to jedna osiągalna pozycja. Kolumna to warstwa (jak w przeglądzie), w kolumnie: na górze wygrane owiec, niżej wygrane wilka, posortowane według wiersza wilka i odległości do końca. Jaśniej = bliżej końca gry. Kółko myszy przybliża, przeciąganie przesuwa; najechanie pokazuje pozycję, kliknięcie: typ pozycji, ruch idealny i ruch sieci RL.`,
  },
  C: {
    title: 'C. Strategie',
    text: (m, v, net) => {
      const st = m.strategy[v].stats;
      if (v === 'wolfnet') {
        return `Sieć RL gra za wilka, owce wszystkimi ruchami optymalnymi. Wilk przegrywa z każdego startu, więc liczy się obrona: w ${num(st.wolf_longest_defence)} z ${num(st.wolf_moves)} decyzji sieć wybiera ruch najdłużej odwlekający przegraną (pomarańczowe), w ${num(st.wolf_faster_loss)} przegrywa szybciej (różowe). Graf ma ${num(st.nodes)} pozycji; gdyby wilk grał wszystkimi ruchami, byłoby ich ${num(st.all_wolf_nodes)}.`;
      }
      const base = `Owce grają jeden ustalony ruch optymalny, wilk odpowiada wszystkimi legalnymi ruchami: pełna strategia wygrywająca owiec, ${num(st.ideal_nodes)} pozycji i ${num(st.ideal_edges)} przejść, każda ścieżka kończy się zamknięciem wilka. Sieć tego grafu nie zna, uczyła się tylko z partii.`;
      if (!net) return `${base} Włącz „strategia sieci RL”, żeby porównać.`;
      return `Nakładka: sieć RL gra za owce, wilk wszystkimi ruchami (graf ucięty tam, gdzie sieć traci wygraną). ${num(st.net_nodes)} pozycji, wspólnych z idealną ${num(st.common_nodes)}. Z ${num(st.net_sheep_moves)} ruchów sieci ${num(st.net_same_as_ideal)} to ruch idealny (niebieskie), ${num(st.net_other_but_wins)} inny, ale nadal wygrywający (żółte), a ${num(st.net_loses_win)} traci wygraną (czerwone): tam wilk, który zna te pozycje, ogrywa sieć. Bez ucinania graf sieci ma ${num(st.net_full_nodes)} pozycji.`;
    },
  },
  D: {
    title: 'D. Policzalność',
    text: () => 'Gra jest skończona i da się ją policzyć w całości: od wszystkich ustawień pionków na szachownicy, przez pozycje legalne i osiągalne, aż do tych, które naprawdę widziała sieć i które pojawiły się w partiach w tej aplikacji. Paski w skali logarytmicznej; procent liczony od pozycji osiągalnych.',
  },
};

export class GraphView {
  constructor(hooks) {
    // { solver: () => Int8Array, gameStates: () => [stan...], sessionStates: () => Set(indeksów),
    //   rlMove: (stan) => ruch sieci RL (d = 1), close: () => void }
    this.hooks = hooks;
    this.active = false;
    this.loaded = false;
    this.level = 'A';
    this.variant = 'default';
    this.netOverlay = false;
    this.overlays = { ideal: false, decision: false, critical: false, errors: false, game: false };
    this.background = 'all';
    this.cut = 0;
    this.selected = null;
    this.hover = null;
    this.build();
  }

  build() {
    const root = document.createElement('div');
    root.id = 'graph-view';
    root.className = 'hidden';
    root.innerHTML = `
      <div class="g-head">
        <div class="g-tabs">
          <button data-level="A">A. Przegląd</button>
          <button data-level="B">B. Pozycje</button>
          <button data-level="C">C. Strategie</button>
          <button data-level="D">D. Policzalność</button>
        </div>
        <div class="g-toggles" data-for="A"></div>
        <div class="g-toggles" data-for="B">
          <label><input type="checkbox" data-ov="ideal"> idealne partie</label>
          <label><input type="checkbox" data-ov="decision"> decyzyjne</label>
          <label><input type="checkbox" data-ov="critical"> krytyczne</label>
          <label><input type="checkbox" data-ov="errors"> błędy sieci RL</label>
          <label><input type="checkbox" data-ov="game"> partie w aplikacji</label>
          <select class="g-bg" title="które pozycje zostawić jasne">
            <option value="all">tło: wszystkie pozycje</option>
            <option value="seenRL">tło: widziane przez sieć RL</option>
            <option value="seenSup">tło: trening sieci nadzorowanej</option>
          </select>
        </div>
        <div class="g-toggles" data-for="C">
          <select class="g-variant">${Object.entries(VARIANTS).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select>
          <label class="g-netov"><input type="checkbox" data-net> strategia sieci RL (owce)</label>
        </div>
        <div class="g-toggles" data-for="D"></div>
        <button class="g-reset" title="dopasuj widok (R)">⟲ Widok</button>
        <button class="g-close" title="G albo Esc">Wróć do gry</button>
      </div>
      <div class="g-body">
        <canvas class="g-gl"></canvas><canvas class="g-2d"></canvas>
        <div class="g-funnel hidden"></div>
        <aside class="g-side"><h3></h3><p class="g-desc"></p><div class="g-actions"></div><div class="g-legend"></div>
          <div class="g-live"></div><div class="g-info"></div></aside>
        <div class="g-tip hidden"><canvas width="132" height="132"></canvas><div class="txt"></div></div>
        <div class="g-progress hidden"><div class="g-bar"><div></div></div><span>Wczytywanie grafu…</span></div>
      </div>`;
    document.body.appendChild(root);
    this.root = root;
    this.gl_canvas = root.querySelector('.g-gl');
    this.c2 = root.querySelector('.g-2d');
    this.ctx = this.c2.getContext('2d');
    this.tip = root.querySelector('.g-tip');
    this.tipCtx = this.tip.querySelector('canvas').getContext('2d');
    root.querySelectorAll('.g-tabs button').forEach((b) => b.addEventListener('click', () => this.setLevel(b.dataset.level)));
    root.querySelectorAll('[data-ov]').forEach((cb) => cb.addEventListener('change', () => {
      this.overlays[cb.dataset.ov] = cb.checked;
      this.draw();
    }));
    // po wyborze z listy oddajemy fokus, żeby klawisze 1 do 4, R, S działały dalej
    root.querySelector('.g-bg').addEventListener('change', (e) => { this.background = e.target.value; e.target.blur(); this.draw(); });
    root.querySelector('.g-variant').addEventListener('change', (e) => { this.variant = e.target.value; e.target.blur(); this.setLevel('C'); });
    root.querySelector('[data-net]').addEventListener('change', (e) => { this.netOverlay = e.target.checked; this.setLevel('C'); });
    root.querySelector('.g-close').addEventListener('click', () => this.hooks.close());
    root.querySelector('.g-reset').addEventListener('click', () => { this.fit(); this.draw(); });
    this.bindMouse();
    new ResizeObserver(() => { if (this.active) { this.resize(); this.fit(); this.draw(); } }).observe(root);
  }

  // --- dane ------------------------------------------------------------------------

  async load() {
    const prog = this.root.querySelector('.g-progress');
    prog.classList.remove('hidden');
    const bar = prog.querySelector('.g-bar div');
    const meta = await (await fetch('data/graph_meta.json')).json();
    const n = meta.n;
    const total = n * 5;
    let doneA = 0;
    let doneB = 0;
    const upd = () => { bar.style.width = `${(100 * (doneA + doneB)) / total}%`; };
    const [pts, flags] = await Promise.all([
      fetchWithProgress('data/graph_points.bin', (g) => { doneA = g; upd(); }),
      fetchWithProgress('data/graph_flags.bin', (g) => { doneB = g; upd(); }),
    ]);
    this.meta = meta;
    this.idx = new Uint32Array(pts.buffer, pts.byteOffset, n);
    this.flags = flags;
    this.n = n;
    this.idealSet = new Set(meta.strategy.all.nodes.filter((_, k) => meta.strategy.all.nflags[k] & 1));
    this.computeLayout();
    this.initGL();
    prog.classList.add('hidden');
    this.loaded = true;
  }

  computeLayout() {
    const { offsets, max_count: maxCount, layers } = this.meta;
    const n = this.n;
    this.pos = new Float32Array(2 * n);
    this.attr = new Uint8Array(4 * n);
    this.pointOf = new Int32Array(N_STATES).fill(-1);
    this.band = [];
    const solver = this.hooks.solver();
    for (let li = 0; li < layers; li++) {
      const a = offsets[li];
      const cnt = offsets[li + 1] - a;
      const cols = Math.max(1, Math.ceil(Math.sqrt(cnt) * 0.35));
      const rows = Math.max(1, Math.ceil(cnt / cols));
      const h = Math.max(0.06, Math.sqrt(cnt / maxCount));
      this.band.push({ a, cnt, cols, rows, h });
      for (let r = 0; r < cnt; r++) {
        const p = a + r;
        this.pos[2 * p] = li + 0.1 + (((r % cols) + 0.5) / cols) * 0.8;
        this.pos[2 * p + 1] = 0.5 - h / 2 + (h * (Math.floor(r / cols) + 0.5)) / rows;
      }
    }
    const hiLists = Object.fromEntries(HI.map((o) => [o.key, []]));
    for (let p = 0; p < n; p++) {
      const i = this.idx[p];
      this.pointOf[i] = p;
      const code = solver ? solver[i] : 1;
      const turn = i % 2;
      const winner = code > 0 ? turn : 1 - turn;
      const f = this.flags[p];
      this.attr[4 * p] = winner === SHEEP ? 0 : 1;
      this.attr[4 * p + 1] = Math.abs(code) - 1;
      this.attr[4 * p + 2] = f;
      for (const o of HI) if (f & o.bit) hiLists[o.key].push(p);
    }
    this.hiLists = hiLists;
  }

  initGL() {
    const gl = this.gl_canvas.getContext('webgl', { antialias: false });
    this.gl = gl;
    this.uintIdx = !!gl.getExtension('OES_element_index_uint');
    const sh = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    // oba programy mają atrybuty w lokacjach 0 i 1, więc przy przełączaniu wystarczy podpiąć bufory
    const program = (vs, fs, a0, a1) => {
      const pr = gl.createProgram();
      gl.attachShader(pr, sh(gl.VERTEX_SHADER, vs));
      gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fs));
      gl.bindAttribLocation(pr, 0, a0);
      gl.bindAttribLocation(pr, 1, a1);
      gl.linkProgram(pr);
      return pr;
    };
    this.prog = program(VS, FS, 'p', 'a');
    this.lineProg = program(VS_L, FS_L, 'p', 'col');
    const buf = (data) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      return b;
    };
    this.bufPos = buf(this.pos);
    this.bufAttr = buf(this.attr);
    gl.enableVertexAttribArray(0);
    gl.enableVertexAttribArray(1);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    this.lineBufs = {};
    // bufory indeksów nakładek: drugi przebieg rysuje tylko wyróżnione punkty
    this.hiBuf = {};
    for (const o of HI) {
      const list = this.hiLists[o.key];
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.uintIdx ? new Uint32Array(list) : new Uint16Array(0), gl.STATIC_DRAW);
      this.hiBuf[o.key] = { buf: b, count: this.uintIdx ? list.length : 0 };
    }
    this.u = Object.fromEntries(['s', 'o', 'res', 'size', 'mode', 'dimAll', 'dimMask', 'hiCol']
      .map((k) => [k, gl.getUniformLocation(this.prog, k)]));
    this.uL = Object.fromEntries(['s', 'o', 'res'].map((k) => [k, gl.getUniformLocation(this.lineProg, k)]));
  }

  /** Wspólne dla punktów i linii: czyszczenie i przekształcenie świat → ekran. */
  glBegin(uniforms) {
    const gl = this.gl;
    gl.viewport(0, 0, this.gl_canvas.width, this.gl_canvas.height);
    gl.clearColor(0.043, 0.059, 0.09, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const d = this.dpr;
    gl.uniform2f(uniforms.s, this.view.sx * d, this.view.sy * d);
    gl.uniform2f(uniforms.o, this.view.tx * d, this.view.ty * d);
    gl.uniform2f(uniforms.res, this.gl_canvas.width, this.gl_canvas.height);
  }

  /** Bufor linii WebGL dla krawędzi poziomu C (pozycje świata i kolory), budowany raz na wariant. */
  lineBuffer(key, groups) {
    if (this.lineBufs[key]) return this.lineBufs[key];
    const sg = this.meta.strategy[this.variant];
    const gl = this.gl;
    let n = 0;
    for (const g of EDGE_ORDER) if (groups[g] && EDGE_STYLE[g][2]) n += groups[g].length;
    const pos = new Float32Array(2 * n);
    const col = new Uint8Array(4 * n);
    let v = 0;
    for (const g of EDGE_ORDER) {
      const list = groups[g];
      const rgba = EDGE_STYLE[g][2];
      if (!list || !rgba) continue;
      for (const k of list) {
        pos[2 * v] = sg.layer[k];
        pos[2 * v + 1] = sg.y[k];
        col.set(rgba, 4 * v);
        v++;
      }
    }
    const mk = (data) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      return b;
    };
    this.lineBufs[key] = { pos: mk(pos), col: mk(col), count: n };
    return this.lineBufs[key];
  }

  // --- widok -----------------------------------------------------------------------

  async open() {
    this.active = true;
    this.root.classList.remove('hidden');
    this.resize();
    if (!this.loaded) await this.load();
    this.setLevel(this.level);
  }

  close() {
    this.active = false;
    this.cut = 0;
    this.animating = false;
    this.root.classList.add('hidden');
    this.tip.classList.add('hidden');
  }

  /** Zwolnienie danych (ok. 60 MB w tablicach i buforach GPU); przy następnym otwarciu wczytujemy je od nowa. */
  unload() {
    if (!this.loaded) return;
    const gl = this.gl;
    if (gl) {
      for (const b of [this.bufPos, this.bufAttr, ...Object.values(this.hiBuf || {}).map((x) => x.buf),
        ...Object.values(this.lineBufs || {}).flatMap((x) => [x.pos, x.col])]) gl.deleteBuffer(b);
      gl.deleteProgram(this.prog);
      gl.deleteProgram(this.lineProg);
    }
    for (const k of ['idx', 'flags', 'pos', 'attr', 'pointOf', 'hiLists', 'hiBuf', 'lineBufs', 'band', 'meta', 'idealSet',
      '_sankey', '_groups', '_where', 'selInfo']) this[k] = null;
    this.selected = null;
    this.hover = null;
    this.loaded = false;
  }

  setLevel(level) {
    this.level = level;
    this.selected = null;
    this.hover = null;
    this.cut = 0;
    this.tip.classList.add('hidden');
    this.root.querySelectorAll('.g-tabs button').forEach((b) => b.classList.toggle('on', b.dataset.level === level));
    this.root.querySelectorAll('.g-toggles').forEach((t) => t.classList.toggle('hidden', t.dataset.for !== level));
    this.root.querySelector('.g-netov').classList.toggle('hidden', this.variant === 'wolfnet');
    this.gl_canvas.classList.toggle('hidden', level !== 'B' && level !== 'C');
    this.c2.classList.toggle('hidden', level === 'D');
    this.root.querySelector('.g-funnel').classList.toggle('hidden', level !== 'D');
    this.root.querySelector('.g-reset').classList.toggle('hidden', level === 'D');
    if (!this.loaded) return;
    const d = DESCRIPTIONS[level];
    this.root.querySelector('.g-side h3').textContent = d.title;
    this.root.querySelector('.g-desc').textContent = d.text(this.meta, this.variant, this.netOverlay);
    this.root.querySelector('.g-legend').innerHTML = this.legendHTML(level);
    this.root.querySelector('.g-info').innerHTML = '';
    const act = this.root.querySelector('.g-actions');
    act.innerHTML = level === 'A' || level === 'B'
      ? '<button class="g-solver" title="S">▶ Jak liczył solver: od końca do startu</button>' : '';
    const sb = act.querySelector('.g-solver');
    if (sb) sb.addEventListener('click', () => this.animateSolver());
    this.updateLive();
    if (level === 'D') this.renderFunnel();
    this.resize();
    this.fit();
    this.draw();
  }

  /** Licznik „ile z rozwiązań widzimy”: pozycje bieżącej partii i wszystkich partii od otwarcia strony. */
  liveCounts() {
    const cur = new Set(this.hooks.gameStates().map(stateIndex));
    const all = this.hooks.sessionStates ? this.hooks.sessionStates() : cur;
    return { current: cur.size, session: all.size };
  }

  updateLive() {
    const el = this.root.querySelector('.g-live');
    if (!this.loaded || this.level !== 'B') { el.innerHTML = ''; return; }
    const { current, session } = this.liveCounts();
    el.innerHTML = `<hr><b>Ile z rozwiązań widzimy</b><br>ta partia: ${num(current)} pozycji (${pctOf(current, this.n)} osiągalnych)<br>`
      + `od otwarcia strony: ${num(session)} (${pctOf(session, this.n)})`;
  }

  legendHTML(level) {
    const sw = (col, label, shape = 'sq') => `<div class="g-lg"><span class="${shape}" style="background:${col}"></span>${label}</div>`;
    const m = this.meta.counts;
    if (level === 'A') {
      return CLASS_COL.map((c, k) => sw(rgb(c), this.meta.classes[k])).join('')
        + sw('#ffffff', `najdłuższa idealna partia (${plies(this.meta.ideal_paths[this.meta.longest_ideal].length - 1)})`, 'line')
        + sw('#ffd43b', 'postęp gry: P rośnie, gra się kończy', 'line');
    }
    if (level === 'B') {
      const R = this.n;
      return sw(rgb(C.sheep), 'wygrywają owce (jaśniej: bliżej końca)') + sw(rgb(C.wolf), 'wygrywa wilk (jaśniej: bliżej końca)')
        + sw('#ffffff', `koniec gry (${num(m.terminal)})`) + '<hr>'
        + sw(C.ideal, `idealne partie z 8 startów (${num(m.ideal)} poz.)`, 'dot')
        + sw(C.decision, `decyzyjne: wygrana, ale któryś ruch ją traci (${num(m.decision)})`, 'dot')
        + sw(C.critical, `krytyczne: dokładnie jeden ruch wygrywa (${num(m.critical)})`, 'dot')
        + sw(C.error, `błędy sieci RL: oddaje wygraną (${num(m.rl_errors)})`, 'dot')
        + sw(C.game, 'partie w aplikacji (bieżąca: linia)', 'dot')
        + `<p class="g-note">Sieć RL gra poprawnie w ${num(m.rl_decision_ok)} z ${num(m.decision)} pozycji decyzyjnych `
        + `(${pctOf(m.rl_decision_ok, m.decision)}) i w ${num(m.rl_critical_ok)} z ${num(m.critical)} krytycznych `
        + `(${pctOf(m.rl_critical_ok, m.critical)}). Tło „widziane przez sieć RL”: ${num(m.seen_rl)} pozycji (${pctOf(m.seen_rl, R)}).</p>`;
    }
    if (level === 'C') {
      if (this.variant === 'wolfnet') {
        return sw(rgb(C.wolf), 'wilk (sieć RL): ruch najdłuższej obrony', 'line') + sw(C.error, 'wilk (sieć RL): przegrywa szybciej, niż musi', 'line')
          + sw(rgb(C.sheep, 0.6), 'owce: wszystkie ruchy optymalne', 'line') + sw('#ffffff', 'koniec: wilk zamknięty', 'dot')
          + sw('#ffd43b', 'start', 'dot');
      }
      const base = sw(rgb(C.sheep), 'owce: ruch strategii', 'line') + sw(rgb(C.wolf, 0.6), 'wilk: wszystkie odpowiedzi', 'line')
        + sw('#ffffff', 'koniec: wilk zamknięty', 'dot') + sw('#ffd43b', 'start', 'dot');
      if (!this.netOverlay) return base;
      const st = this.meta.strategy[this.variant].stats;
      return sw(C.grey, `tylko strategia idealna (${num(st.ideal_only_nodes)} poz.)`, 'line')
        + sw(rgb(C.sheep), `sieć gra ruch idealny (${num(st.net_same_as_ideal)})`, 'line')
        + sw(C.other, `sieć gra inny ruch, nadal wygrywa (${num(st.net_other_but_wins)})`, 'line')
        + sw(C.lose, `sieć traci wygraną (${num(st.net_loses_win)})`, 'line')
        + sw(rgb(C.wolf, 0.6), 'wilk: wszystkie odpowiedzi', 'line') + sw('#ffd43b', 'start', 'dot');
    }
    return '';
  }

  resize() {
    const r = this.root.querySelector('.g-body').getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (const c of [this.gl_canvas, this.c2]) {
      c.width = Math.round(r.width * dpr);
      c.height = Math.round(r.height * dpr);
      c.style.width = `${r.width}px`;
      c.style.height = `${r.height}px`;
    }
    this.dpr = dpr;
    this.W = r.width;
    this.H = r.height;
  }

  /** Dopasowanie świata [x0, x1] × [0, 1] do obszaru rysowania (bez panelu po prawej). */
  fit() {
    let x0 = -0.5;
    let x1 = this.meta ? this.meta.layers + 0.5 : 58;
    if (this.level === 'C' && this.meta) {
      const L = this.meta.strategy[this.variant].layer;
      x0 = Math.min(...L) - 1;
      x1 = Math.max(...L) + 1;
    }
    const w = this.W - SIDE_W - 60;
    const h = this.H - 90;
    this.view = { sx: w / (x1 - x0), sy: h, tx: 30 - x0 * (w / (x1 - x0)), ty: 34, zoom: 1 };
  }

  toScreen(x, y) { return [x * this.view.sx + this.view.tx, y * this.view.sy + this.view.ty]; }
  toWorld(px, py) { return [(px - this.view.tx) / this.view.sx, (py - this.view.ty) / this.view.sy]; }

  draw() {
    if (!this.loaded || !this.active || this.level === 'D') return;
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.W, this.H);
    if (this.level === 'A') this.drawOverview();
    else if (this.level === 'B') this.drawPoints();
    else this.drawStrategy();
    this.frames = (this.frames || []);
    this.frames.push(performance.now());
    if (this.frames.length > 300) this.frames.shift();
  }

  /** Klatki na sekundę z ostatnich ``ms`` (liczone przy rysowaniu, np. w trakcie przesuwania). */
  fps(ms = 1000) {
    const now = performance.now();
    const f = (this.frames || []).filter((t) => t > now - ms);
    return f.length > 1 ? ((f.length - 1) * 1000) / (f[f.length - 1] - f[0]) : 0;
  }

  /** Pomiar: ``frames`` pełnych przerysowań w kolejnych klatkach animacji, wynik w kl./s. */
  bench(frames = 60) {
    return new Promise((resolve) => {
      let k = 0;
      let t0 = 0;
      const step = (t) => {
        if (k === 0) t0 = t;
        this.draw();
        if (++k <= frames) requestAnimationFrame(step);
        else {
          if (this.gl) this.gl.finish();
          resolve((frames * 1000) / (performance.now() - t0));
        }
      };
      requestAnimationFrame(step);
    });
  }

  /** Animacja: warstwy wypełniają się od P = 28 w dół, w kolejności, w jakiej liczył je solver. */
  animateSolver(ms = 7000) {
    if (this.animating || (this.level !== 'A' && this.level !== 'B')) return;
    this.animating = true;
    const L = this.meta.layers;
    const t0 = performance.now();
    const step = (t) => {
      const f = Math.min(1, (t - t0) / ms);
      this.cut = Math.round((1 - f) * L);
      this.draw();
      if (f < 1 && this.active && this.animating) requestAnimationFrame(step);
      else { this.animating = false; this.cut = 0; this.draw(); }
    };
    requestAnimationFrame(step);
  }

  solverCaption() {
    if (!this.cut) return;
    const ctx = this.ctx;
    const [x] = this.toScreen(this.cut, 0);
    ctx.strokeStyle = '#ffd43b';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 6]);
    ctx.beginPath();
    ctx.moveTo(x, 20);
    ctx.lineTo(x, this.H - 40);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#ffd43b';
    ctx.font = 'bold 18px -apple-system, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(`solver: P = ${Math.floor(this.cut / 2)}; wynik każdej pozycji wynika z warstwy po prawej`, x - 10, 24);
  }

  axis(labelEvery = 4) {
    const ctx = this.ctx;
    ctx.fillStyle = C.ink2;
    ctx.font = '15px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    for (let li = 0; li < this.meta.layers; li += labelEvery) {
      const [x] = this.toScreen(li + 0.5, 0);
      if (x > 0 && x < this.W - SIDE_W) ctx.fillText(`P=${li / 2}`, x, this.H - 14);
    }
  }

  // --- poziom A --------------------------------------------------------------------

  sankey() {
    if (this._sankey) return this._sankey;
    const agg = this.meta.aggregate;
    const counts = new Map(agg.nodes.map(([l, c, n]) => [`${l},${c}`, n]));
    const maxn = Math.max(...counts.values());
    const nodes = new Map();
    for (let li = 0; li < this.meta.layers; li++) {
      const cls = [0, 1, 2, 3].filter((c) => counts.has(`${li},${c}`));
      const hs = cls.map((c) => (0.92 * Math.sqrt(counts.get(`${li},${c}`) / maxn)) / 2.2);
      let y = 0.5 - (hs.reduce((a, b) => a + b, 0) + 0.012 * (hs.length - 1)) / 2;
      cls.forEach((c, k) => { nodes.set(`${li},${c}`, { li, c, y, h: hs[k], n: counts.get(`${li},${c}`) }); y += hs[k] + 0.012; });
    }
    const outT = new Map();
    const inT = new Map();
    for (const [li, a, b, n] of agg.edges) {
      outT.set(`${li},${a}`, (outT.get(`${li},${a}`) || 0) + n);
      inT.set(`${li + 1},${b}`, (inT.get(`${li + 1},${b}`) || 0) + n);
    }
    const outU = new Map();
    const inU = new Map();
    const ribbons = [...agg.edges].sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2]).map(([li, a, b, n]) => {
      const s = nodes.get(`${li},${a}`);
      const t = nodes.get(`${li + 1},${b}`);
      const so = outU.get(`${li},${a}`) || 0;
      const ti = inU.get(`${li + 1},${b}`) || 0;
      outU.set(`${li},${a}`, so + n);
      inU.set(`${li + 1},${b}`, ti + n);
      const ot = outT.get(`${li},${a}`);
      const it = inT.get(`${li + 1},${b}`);
      return { li, a, b, n, s0: s.y + (s.h * so) / ot, s1: s.y + (s.h * (so + n)) / ot, t0: t.y + (t.h * ti) / it, t1: t.y + (t.h * (ti + n)) / it };
    });
    // najdłuższa idealna partia przez środki kubełków
    const solver = this.hooks.solver();
    const longest = this.meta.ideal_paths[this.meta.longest_ideal].map((i) => {
      const code = solver[i];
      const turn = i % 2;
      const winner = code > 0 ? turn : 1 - turn;
      const s = stateFromIndex(i);
      const P = sheepSquares(s.sheep).reduce((acc, sq) => acc + (sq >> 2), 0);
      const li = 2 * P + (turn === SHEEP ? 1 : 0);
      const c = (winner === SHEEP ? 0 : 1) + (Math.abs(code) === 1 ? 2 : 0);
      return nodes.get(`${li},${c}`);
    });
    this._sankey = { nodes, ribbons, longest };
    return this._sankey;
  }

  drawOverview() {
    const ctx = this.ctx;
    const { nodes, ribbons, longest } = this.sankey();
    const w = 0.32;
    const cut = this.cut;
    for (const r of ribbons) {
      if (r.li < cut) continue;
      const [xa, ya0] = this.toScreen(r.li + w, r.s0);
      const [, ya1] = this.toScreen(r.li + w, r.s1);
      const [xb, yb0] = this.toScreen(r.li + 1, r.t0);
      const [, yb1] = this.toScreen(r.li + 1, r.t1);
      const xm = (xa + xb) / 2;
      ctx.beginPath();
      ctx.moveTo(xa, ya0);
      ctx.bezierCurveTo(xm, ya0, xm, yb0, xb, yb0);
      ctx.lineTo(xb, yb1);
      ctx.bezierCurveTo(xm, yb1, xm, ya1, xa, ya1);
      ctx.closePath();
      ctx.fillStyle = rgb(CLASS_COL[r.a], 0.33);
      ctx.fill();
    }
    for (const nd of nodes.values()) {
      if (nd.li < cut) continue;
      const [x, y] = this.toScreen(nd.li, nd.y);
      const [x2, y2] = this.toScreen(nd.li + w, nd.y + nd.h);
      ctx.fillStyle = rgb(CLASS_COL[nd.c], 0.95);
      ctx.fillRect(x, y, Math.max(2, x2 - x), Math.max(1.5, y2 - y));
      if (this.hover && this.hover.node === nd) {
        ctx.strokeStyle = '#ffd43b';
        ctx.lineWidth = 2;
        ctx.strokeRect(x - 2, y - 2, x2 - x + 4, y2 - y + 4);
      }
    }
    this.axis();
    if (cut) { this.solverCaption(); return; }
    // najdłuższa idealna partia
    ctx.beginPath();
    longest.forEach((nd, k) => {
      const [x, y] = this.toScreen(nd.li + w / 2, nd.y + nd.h / 2);
      if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    });
    ctx.strokeStyle = 'rgba(255,255,255,0.9)';
    ctx.lineWidth = 2;
    ctx.stroke();
    const end = longest[longest.length - 1];
    const [ex, ey] = this.toScreen(end.li + w / 2, end.y + end.h / 2);
    ctx.beginPath();
    ctx.arc(ex, ey, 6, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    // dowód skończoności: strzałka postępu
    const [ax0, ay] = this.toScreen(0, 1.02);
    const [ax1] = this.toScreen(this.meta.layers - 0.5, 1.02);
    ctx.strokeStyle = '#ffd43b';
    ctx.fillStyle = '#ffd43b';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(ax0, ay);
    ctx.lineTo(ax1, ay);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(ax1 + 12, ay);
    ctx.lineTo(ax1 - 2, ay - 7);
    ctx.lineTo(ax1 - 2, ay + 7);
    ctx.closePath();
    ctx.fill();
    ctx.font = 'bold 17px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('owce idą tylko do przodu, więc P rośnie: każda partia kończy się najpóźniej po 57 półruchach',
      (ax0 + ax1) / 2, ay - 10);
    // podpisy dla narracji
    ctx.font = 'bold 17px -apple-system, sans-serif';
    ctx.textAlign = 'left';
    const note = (text, li, y, col) => {
      const [x, yy] = this.toScreen(li, y);
      ctx.fillStyle = col;
      ctx.fillText(text, x, yy);
    };
    note('← start: 8 pozycji', 0.6, 0.47, C.ink);
    note('środek gry: najwięcej pozycji', 22, 0.04, C.ink);
    note(`najdłuższa idealna partia: ${plies(longest.length - 1)}`, end.li + 0.8, end.y + end.h / 2 + 0.01, '#ffffff');
  }

  // --- poziom B --------------------------------------------------------------------

  pointSize() { return Math.min(7, Math.max(1, this.view.zoom * 1.1)); }

  drawPoints() {
    const gl = this.gl;
    const d = this.dpr;
    gl.useProgram(this.prog);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPos);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufAttr);
    gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, false, 0, 0);
    this.glBegin(this.u);
    gl.uniform1f(this.u.size, this.pointSize() * d);
    const active = this.cut ? [] : HI.filter((o) => this.overlays[o.key] && this.hiBuf[o.key].count);
    gl.uniform1f(this.u.mode, 0);
    gl.uniform1f(this.u.dimAll, active.length ? 1 : 0);
    gl.uniform1f(this.u.dimMask, this.background === 'seenRL' ? F.seenRL : this.background === 'seenSup' ? F.seenSup : 0);
    const first = this.meta.offsets[this.cut];
    gl.drawArrays(gl.POINTS, first, this.n - first);
    gl.uniform1f(this.u.mode, 1);
    for (const o of active) {
      gl.uniform3fv(this.u.hiCol, hex3(o.col));
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.hiBuf[o.key].buf);
      gl.drawElements(gl.POINTS, this.hiBuf[o.key].count, gl.UNSIGNED_INT, 0);
    }
    const ctx = this.ctx;
    this.axis();
    if (this.cut) { this.solverCaption(); return; }
    const pathLine = (states, col, width) => {
      const pts = states.map((i) => this.pointOf[i]).filter((p) => p >= 0);
      if (pts.length < 2) return;
      ctx.beginPath();
      pts.forEach((p, k) => {
        const [x, y] = this.toScreen(this.pos[2 * p], this.pos[2 * p + 1]);
        if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      });
      ctx.strokeStyle = col;
      ctx.lineWidth = width;
      ctx.stroke();
    };
    if (this.overlays.ideal) for (const path of this.meta.ideal_paths) pathLine(path, 'rgba(255,255,255,0.85)', 1.5);
    if (this.overlays.game) {
      const seen = this.hooks.sessionStates ? this.hooks.sessionStates() : new Set();
      ctx.fillStyle = C.game;
      for (const i of seen) {
        const p = this.pointOf[i];
        if (p < 0) continue;
        const [x, y] = this.toScreen(this.pos[2 * p], this.pos[2 * p + 1]);
        ctx.fillRect(x - 2.5, y - 2.5, 5, 5);
      }
      const g = this.hooks.gameStates().map(stateIndex);
      pathLine(g, C.game, 3);
      if (g.length) this.ring(this.pointOf[g[g.length - 1]], C.game, 9);
    }
    if (this.selected !== null) this.drawSelection();
    if (this.hover && this.hover.point !== undefined) this.ring(this.hover.point, '#ffffff', 7);
  }

  ring(p, col, r) {
    if (p === undefined || p < 0) return;
    const [x, y] = this.toScreen(this.pos[2 * p], this.pos[2 * p + 1]);
    const ctx = this.ctx;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.strokeStyle = col;
    ctx.lineWidth = 2.5;
    ctx.stroke();
  }

  /** Ruch idealny i ruch sieci RL w pozycji o indeksie ``i`` (null w pozycji końcowej). */
  choices(i) {
    const s = stateFromIndex(i);
    const solver = this.hooks.solver();
    if (isTerminal(s) || !solver) return null;
    const sm = solvedMoves(s, solver);
    const rlMove = this.hooks.rlMove ? this.hooks.rlMove(s) : null;
    const rl = rlMove ? sm.moves.find((x) => x.m[0] === rlMove[0] && x.m[1] === rlMove[1]) : null;
    return { s, ...sm, rl };
  }

  drawSelection() {
    const p = this.selected;
    const i = this.idx[p];
    const s = stateFromIndex(i);
    const ch = this.choices(i);
    const kids = ch ? ch.moves : [];
    const pars = parentsOf(s).map((q) => this.pointOf[stateIndex(q)]).filter((q) => q >= 0);
    const ctx = this.ctx;
    const [x0, y0] = this.toScreen(this.pos[2 * p], this.pos[2 * p + 1]);
    const line = (q, col, width = 2, dash = []) => {
      if (q < 0) return;
      const [x, y] = this.toScreen(this.pos[2 * q], this.pos[2 * q + 1]);
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x, y);
      ctx.strokeStyle = col;
      ctx.lineWidth = width;
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
    };
    pars.forEach((q) => line(q, '#74c0fc'));
    kids.forEach((k) => line(this.pointOf[stateIndex(k.child)], k.win ? '#ffd43b' : '#868e96'));
    if (ch && ch.ideal) line(this.pointOf[stateIndex(ch.ideal.child)], '#ffffff', 5);
    if (ch && ch.rl) line(this.pointOf[stateIndex(ch.rl.child)], C.error, 3, [8, 6]);
    this.ring(p, '#ffd43b', 10);
    this.selInfo = { pars: pars.length, kids: kids.length };
  }

  pointAt(px, py) {
    const [X, Y] = this.toWorld(px, py);
    const li = Math.floor(X);
    const b = this.band[li];
    if (!b || !b.cnt) return null;
    const fx = (X - li - 0.1) / 0.8;
    const fy = (Y - (0.5 - b.h / 2)) / b.h;
    if (fx < 0 || fx >= 1 || fy < 0 || fy >= 1) return null;
    const rank = Math.floor(fy * b.rows) * b.cols + Math.floor(fx * b.cols);
    if (rank >= b.cnt) return null;
    const p = b.a + rank;
    const [sx, sy] = this.toScreen(this.pos[2 * p], this.pos[2 * p + 1]);
    return Math.hypot(sx - px, sy - py) < Math.max(6, this.pointSize() * 2) ? p : null;
  }

  // --- poziom C --------------------------------------------------------------------

  /** Grupy krawędzi poziomu C (styl → lista krawędzi) dla bieżącego wariantu i nakładki. */
  edgeGroups() {
    const key = `${this.variant}|${this.netOverlay}`;
    if (this._groups && this._groups.key === key) return this._groups;
    const sg = this.meta.strategy[this.variant];
    const groups = {};
    const add = (g, a, b) => (groups[g] = groups[g] || []).push(a, b);
    const visible = new Uint8Array(sg.nodes.length);
    for (const [a, b, f] of sg.edges) {
      const sheepMove = sg.nodes[a] % 2 === SHEEP;
      let g = null;
      if (this.variant === 'wolfnet') g = sheepMove ? 'sheepFaint' : f & 32 ? 'wolfBad' : 'wolfGood';
      else if (!this.netOverlay) { if (f & 1) g = sheepMove ? 'sheep' : 'wolf'; }
      else if (!(f & 2)) g = 'idealOnly';
      else if (!sheepMove) g = 'wolf';
      else g = f & 8 ? 'lose' : f & 4 ? 'other' : 'sheep';
      if (g) { add(g, a, b); visible[a] = 1; visible[b] = 1; }
    }
    sg.starts.forEach((k) => { visible[k] = 1; });
    this._groups = { key, groups, visible };
    return this._groups;
  }

  drawStrategy() {
    const ctx = this.ctx;
    const sg = this.meta.strategy[this.variant];
    const solver = this.hooks.solver();
    const { key, groups, visible } = this.edgeGroups();
    const X = new Float32Array(sg.nodes.length);
    const Y = new Float32Array(sg.nodes.length);
    for (let k = 0; k < sg.nodes.length; k++) [X[k], Y[k]] = this.toScreen(sg.layer[k], sg.y[k]);
    const gl = this.gl;
    if (gl) {
      const lb = this.lineBuffer(key, groups);
      gl.useProgram(this.lineProg);
      gl.bindBuffer(gl.ARRAY_BUFFER, lb.pos);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, lb.col);
      gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 0, 0);
      this.glBegin(this.uL);
      gl.drawArrays(gl.LINES, 0, lb.count);
    }
    for (const g of EDGE_ORDER) {
      const list = groups[g];
      if (!list || (gl && EDGE_STYLE[g][2])) continue;
      ctx.beginPath();
      for (let e = 0; e < list.length; e += 2) {
        ctx.moveTo(X[list[e]], Y[list[e]]);
        ctx.lineTo(X[list[e + 1]], Y[list[e + 1]]);
      }
      [ctx.strokeStyle, ctx.lineWidth] = EDGE_STYLE[g];
      ctx.stroke();
    }
    // odstęp między sąsiednimi węzłami w kolumnie decyduje, czy rysować mini plansze
    const spacing = this.view.sy / 60;
    const boards = spacing > 34 || this.view.zoom > 6;
    const bs = Math.min(70, Math.max(26, spacing * 0.8, this.view.sx * 0.7));
    const dots = new Map();
    let hovered = null;
    for (let k = 0; k < sg.nodes.length; k++) {
      if (!visible[k]) continue;
      const x = X[k];
      const y = Y[k];
      if (x < -80 || y < -80 || x > this.W + 80 || y > this.H + 80) continue;
      const i = sg.nodes[k];
      const term = solver && Math.abs(solver[i]) === 1;
      const isStart = sg.starts.includes(k);
      const lost = sg.nflags[k] & 4 && this.netOverlay;
      const col = isStart ? '#ffd43b' : lost ? C.lose : term ? '#ffffff' : i % 2 === SHEEP ? rgb(C.sheep) : rgb(C.wolf);
      if (boards) drawMiniBoard(ctx, stateFromIndex(i), x - bs / 2, y - bs / 2, bs, { frame: col });
      else {
        // kropki zbierane w jedną ścieżkę na kolor (tysiące węzłów, jedno wypełnienie na grupę)
        const r = isStart ? 7 : lost ? 6 : term ? 4 : 2.6;
        let path = dots.get(col);
        if (!path) dots.set(col, (path = new Path2D()));
        path.moveTo(x + r, y);
        path.arc(x, y, r, 0, Math.PI * 2);
      }
      if (this.hover && this.hover.node === k) hovered = [x, y];
    }
    for (const [col, path] of dots) {
      ctx.fillStyle = col;
      ctx.fill(path);
    }
    if (hovered) {
      ctx.strokeStyle = '#ffd43b';
      ctx.lineWidth = 2;
      const r = boards ? bs / 2 : 7;
      ctx.strokeRect(hovered[0] - r - 2, hovered[1] - r - 2, 2 * r + 4, 2 * r + 4);
    }
    if (this.selected !== null) this.drawStrategySelection(X, Y);
    ctx.fillStyle = C.ink2;
    ctx.font = '15px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    const L = sg.layer;
    const step = Math.max(2, 2 * Math.ceil(70 / this.view.sx / 2)); // podpisy co najmniej 70 px od siebie
    for (let li = Math.min(...L) + (Math.min(...L) % 2); li <= Math.max(...L); li += step) {
      const [x] = this.toScreen(li, 0);
      if (x > 0 && x < this.W - SIDE_W) ctx.fillText(`P=${li >> 1}`, x, this.H - 14);
    }
  }

  /** Po kliknięciu węzła C: krawędź ruchu idealnego (biała) i ruchu sieci RL (różowa przerywana). */
  drawStrategySelection(X, Y) {
    const sg = this.meta.strategy[this.variant];
    const k = this.selected;
    const ch = this.choices(sg.nodes[k]);
    const ctx = this.ctx;
    if (ch) {
      const where = this.nodeIndex();
      const edge = (x, col, width, dash = []) => {
        if (!x) return;
        const j = where.get(stateIndex(x.child));
        if (j === undefined) return;
        ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(X[k], Y[k]);
        ctx.lineTo(X[j], Y[j]);
        ctx.strokeStyle = col;
        ctx.lineWidth = width;
        ctx.stroke();
        ctx.setLineDash([]);
      };
      edge(ch.ideal, '#ffffff', 5);
      edge(ch.rl, C.error, 3, [8, 6]);
    }
    ctx.beginPath();
    ctx.arc(X[k], Y[k], 10, 0, Math.PI * 2);
    ctx.strokeStyle = '#ffd43b';
    ctx.lineWidth = 2.5;
    ctx.stroke();
  }

  nodeIndex() {
    if (!this._where || this._where.v !== this.variant) {
      this._where = { v: this.variant, map: new Map(this.meta.strategy[this.variant].nodes.map((i, k) => [i, k])) };
    }
    return this._where.map;
  }

  nodeAt(px, py) {
    const sg = this.meta.strategy[this.variant];
    const { visible } = this.edgeGroups();
    let best = null;
    let bd = 12;
    for (let k = 0; k < sg.nodes.length; k++) {
      if (!visible[k]) continue;
      const [x, y] = this.toScreen(sg.layer[k], sg.y[k]);
      const d = Math.hypot(x - px, y - py);
      if (d < bd) { bd = d; best = k; }
    }
    return best;
  }

  overviewNodeAt(px, py) {
    const [X, Y] = this.toWorld(px, py);
    for (const nd of this.sankey().nodes.values()) {
      if (X >= nd.li - 0.1 && X <= nd.li + 0.42 && Y >= nd.y - 0.004 && Y <= nd.y + nd.h + 0.004) return nd;
    }
    return null;
  }

  // --- poziom D --------------------------------------------------------------------

  renderFunnel() {
    const m = this.meta;
    const c = m.counts;
    const R = m.n;
    const { current, session } = this.liveCounts();
    const rows = [...m.funnel];
    const maxLog = Math.log10(rows[0].n);
    const bar = (n, col = '#338ced') => `<div class="f-bar"><div style="width:${Math.max(0.5, (100 * Math.log10(Math.max(1, n))) / maxLog)}%;background:${col}"></div></div>`;
    const row = (r, col) => `<div class="f-row">${bar(r.n, col)}<div class="f-num">${num(r.n)}</div>`
      + `<div class="f-txt"><b>${r.label}</b> <span class="f-pct">${r.n <= R ? `${pctOf(r.n, R)} osiągalnych` : `${(r.n / R).toFixed(1).replace('.', ',')} × więcej niż osiągalnych`}</span><br>${r.text}</div></div>`;
    const sd = m.strategy.default.stats;
    const sa = m.strategy.all.stats;
    const wn = m.strategy.wolfnet.stats;
    this.root.querySelector('.g-funnel').innerHTML = `
      <h2>Gra jest skończona i policzalna</h2>
      ${rows.map((r) => row(r)).join('')}
      ${row({ label: 'pozycje z partii od otwarcia strony', n: session, text: 'Wszystkie różne pozycje, które pojawiły się w partiach w tej aplikacji (licznik rośnie na żywo).' }, C.game)}
      ${row({ label: 'pozycje bieżącej partii', n: current, text: 'Różne pozycje partii, która jest teraz na planszy.' }, C.game)}
      <h2>Po jakich rozwiązaniach porusza się sieć RL</h2>
      <div class="f-facts">
        <p>Pozycje <b>decyzyjne</b> (wygrana, ale któryś ruch ją traci): ${num(c.decision)}; sieć RL gra w nich poprawnie w ${num(c.rl_decision_ok)} (${pctOf(c.rl_decision_ok, c.decision)}).
        <b>Krytyczne</b> (dokładnie jeden ruch wygrywa): ${num(c.critical)}; sieć trafia jedyny ruch w ${num(c.rl_critical_ok)} (${pctOf(c.rl_critical_ok, c.critical)}).</p>
        <p>Na podgrafie idealnej gry (poziom C, 8 startów): ${num(c.ideal_sub_decision)} pozycji decyzyjnych, w tym ${num(c.ideal_sub_critical)} krytycznych; sieć myli się w ${num(c.ideal_sub_rl_errors)} z nich.</p>
        <p><b>Strategia sieci za owce</b> przeciw każdemu wilkowi: ze startu domyślnego ${num(sd.net_nodes)} pozycji do utraty wygranej (idealna strategia: ${num(sd.ideal_nodes)}), wspólnych ${num(sd.common_nodes)}; sieć traci wygraną w ${num(sd.net_loses_win)} ruchach. Z 8 startów: ${num(sa.net_nodes)} pozycji, ${num(sa.net_loses_win)} ruchów tracących wygraną.</p>
        <p><b>Sieć za wilka</b> przeciw owcom grającym optymalnie (start domyślny): ${num(wn.nodes)} pozycji zamiast ${num(wn.all_wolf_nodes)} przy wilku grającym wszystkimi ruchami; najdłuższa obrona w ${pctOf(wn.wolf_longest_defence, wn.wolf_moves)} decyzji.</p>
      </div>`;
  }

  // --- mysz ------------------------------------------------------------------------

  bindMouse() {
    const c = this.c2;
    let drag = null;
    c.addEventListener('wheel', (e) => {
      if (this.level === 'A' || !this.loaded) return;
      e.preventDefault();
      const f = Math.exp(-e.deltaY * 0.0015);
      this.zoomAt(e.offsetX, e.offsetY, f);
    }, { passive: false });
    c.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY, moved: false }; c.setPointerCapture(e.pointerId); });
    c.addEventListener('pointermove', (e) => {
      if (!this.loaded) return;
      if (drag && this.level !== 'A') {
        const dx = e.clientX - drag.x;
        const dy = e.clientY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
        if (drag.moved) {
          this.view.tx += dx;
          this.view.ty += dy;
          drag.x = e.clientX;
          drag.y = e.clientY;
          this.tip.classList.add('hidden');
          this.draw();
          return;
        }
      }
      this.onHover(e.offsetX, e.offsetY);
    });
    c.addEventListener('pointerup', (e) => {
      const wasDrag = drag && drag.moved;
      drag = null;
      if (!wasDrag) this.onClick(e.offsetX, e.offsetY);
    });
    c.addEventListener('pointerleave', () => { this.hover = null; this.tip.classList.add('hidden'); this.draw(); });
  }

  zoomAt(px, py, f) {
    const v = this.view;
    const nz = Math.max(0.5, Math.min(400, v.zoom * f));
    const k = nz / v.zoom;
    v.tx = px - (px - v.tx) * k;
    v.ty = py - (py - v.ty) * k;
    v.sx *= k;
    v.sy *= k;
    v.zoom = nz;
    this.draw();
  }

  stateText(i) {
    const s = stateFromIndex(i);
    const solver = this.hooks.solver();
    const code = solver ? solver[i] : 0;
    const d = Math.abs(code) - 1;
    const winner = code > 0 ? s.turn : 1 - s.turn;
    const res = d === 0 ? `koniec gry: ${winner === SHEEP ? 'wygrały owce' : 'wygrał wilk'}`
      : `${winner === SHEEP ? 'wygrywają owce' : 'wygrywa wilk'} w ${plies(d)}`;
    const t = solver ? positionType(s, solver) : 0;
    return `<b>${SIDE_NAMES[s.turn]} na ruchu</b><br>${res}<br>pozycja <b class="t${t}">${this.meta.types[t]}</b>`
      + `<br>wilk ${squareName(s.wolf)}, owce ${sheepSquares(s.sheep).map(squareName).join(' ')}`;
  }

  /** Pełny opis klikniętej pozycji: wynik, typ, przynależność do zbiorów, ruch idealny i ruch sieci RL. */
  positionInfo(i) {
    const s = stateFromIndex(i);
    const solver = this.hooks.solver();
    const t = positionType(s, solver);
    const p = this.pointOf[i];
    const f = p >= 0 ? this.flags[p] : 0;
    const yes = (b) => (b ? 'tak' : 'nie');
    const ch = this.choices(i);
    let moves = '';
    if (ch) {
      const nm = (x) => (x ? moveName(x.m) : 'brak');
      let verdict;
      if (!ch.rl) verdict = '';
      else if (ch.ideal && ch.rl.m[0] === ch.ideal.m[0] && ch.rl.m[1] === ch.ideal.m[1]) verdict = 'sieć gra ruch idealny';
      else if (ch.nWin === 0) verdict = ch.rl.plies === ch.ideal.plies ? 'pozycja przegrana; sieć broni się najdłużej, jak się da'
        : `pozycja przegrana; sieć przegrywa szybciej (${plies(ch.rl.plies)} zamiast ${plies(ch.ideal.plies)})`;
      else if (ch.rl.win) verdict = `sieć gra inny ruch, ale nadal wygrywa (${plies(ch.rl.plies)} zamiast ${plies(ch.ideal.plies)})`;
      else verdict = '<span style="color:#ff4d4d">sieć traci tu wygraną</span>';
      moves = `<p><span class="g-key" style="background:#fff"></span> ruch idealny: <b>${nm(ch.ideal)}</b><br>`
        + `<span class="g-key dash"></span> ruch sieci RL: <b>${nm(ch.rl)}</b><br>${verdict}<br>`
        + `ruchy wygrywające: ${ch.nWin} z ${ch.moves.length}</p>`;
    }
    return `<h4>Wybrana pozycja</h4>${this.stateText(i)}<p class="g-note">${this.meta.type_text[t]}.</p>`
      + `<p>na podgrafie idealnej gry (poziom C): ${yes(this.idealSet.has(i))}<br>`
      + `na jednej z 8 idealnych partii: ${yes(f & F.ideal)}<br>`
      + `widziana przez sieć RL w treningu: ${yes(f & F.seenRL)}<br>`
      + `w zbiorze treningowym sieci nadzorowanej: ${t === 0 ? 'nie (koniec gry)' : yes(f & F.seenSup)}</p>${moves}`;
  }

  showTip(px, py, i, extra = '') {
    this.tipCtx.clearRect(0, 0, 132, 132);
    drawMiniBoard(this.tipCtx, stateFromIndex(i), 2, 2, 128);
    this.tip.querySelector('.txt').innerHTML = this.stateText(i) + extra;
    this.tip.classList.remove('hidden');
    const tw = this.tip.offsetWidth;
    const th = this.tip.offsetHeight;
    this.tip.style.left = `${Math.min(px + 18, this.W - SIDE_W - tw - 8)}px`;
    this.tip.style.top = `${Math.min(py + 18, this.H - th - 8)}px`;
  }

  onHover(px, py) {
    if (this.level === 'B') {
      const p = this.pointAt(px, py);
      const prev = this.hover && this.hover.point;
      this.hover = p === null ? null : { point: p };
      if (p === null) this.tip.classList.add('hidden');
      else {
        const f = this.flags[p];
        const tags = [f & F.error ? '<span style="color:#ff4dd2">sieć RL tu oddaje wygraną</span>' : '',
          f & F.ideal ? 'na idealnej partii' : '', f & F.seenRL ? 'widziana przez sieć RL' : 'sieć RL jej nie widziała'].filter(Boolean);
        this.showTip(px, py, this.idx[p], `<br>warstwa ${Math.floor(this.pos[2 * p])}${tags.length ? `<br>${tags.join(', ')}` : ''}`);
      }
      if (prev !== (p ?? null)) this.draw();
    } else if (this.level === 'C') {
      const k = this.nodeAt(px, py);
      const prev = this.hover && this.hover.node;
      this.hover = k === null ? null : { node: k };
      if (k === null) this.tip.classList.add('hidden');
      else this.showTip(px, py, this.meta.strategy[this.variant].nodes[k]);
      if (prev !== (k ?? null)) this.draw();
    } else if (this.level === 'A') {
      const nd = this.overviewNodeAt(px, py);
      const prev = this.hover && this.hover.node;
      this.hover = nd ? { node: nd } : null;
      if (!nd) this.tip.classList.add('hidden');
      else {
        this.tipCtx.clearRect(0, 0, 132, 132);
        this.tip.querySelector('.txt').innerHTML = `<b>${this.meta.classes[nd.c]}</b><br>P = ${nd.li >> 1}, na ruchu: ${nd.li % 2 ? 'owce' : 'wilk'}<br>${num(nd.n)} pozycji`;
        this.tip.classList.remove('hidden');
        this.tip.style.left = `${Math.min(px + 18, this.W - SIDE_W - 260)}px`;
        this.tip.style.top = `${py + 18}px`;
      }
      if (prev !== nd) this.draw();
    }
  }

  onClick(px, py) {
    const info = this.root.querySelector('.g-info');
    if (this.level === 'B') {
      this.selected = this.pointAt(px, py);
      this.draw();
      if (this.selected === null) { info.innerHTML = ''; return; }
      const i = this.idx[this.selected];
      info.innerHTML = `${this.positionInfo(i)}<p>Przejścia: <span style="color:#74c0fc">${this.selInfo.pars} od rodziców</span>, `
        + `<span style="color:#ffd43b">${this.selInfo.kids} do dzieci</span> (liczone regułami gry w przeglądarce; szare tracą wygraną).</p>`;
    } else if (this.level === 'C') {
      this.selected = this.nodeAt(px, py);
      this.draw();
      if (this.selected === null) { info.innerHTML = ''; return; }
      const sg = this.meta.strategy[this.variant];
      const i = sg.nodes[this.selected];
      const outs = sg.edges.filter((e) => e[0] === this.selected);
      const s = stateFromIndex(i);
      const names = outs.map((e) => moveName(moveBetween(s, stateFromIndex(sg.nodes[e[1]]))));
      info.innerHTML = `${this.positionInfo(i)}<p>W tym grafie z tej pozycji wychodzi ${outs.length} ${outs.length === 1 ? 'krawędź' : 'krawędzi'}`
        + `${names.length ? `: ${names.join(', ')}` : ' (koniec)'}.</p>`;
    }
  }

  key(e) {
    const k = e.key.toLowerCase();
    if (k === 'escape' || k === 'g') this.hooks.close();
    else if (['1', '2', '3', '4'].includes(k)) this.setLevel('ABCD'[Number(k) - 1]);
    else if (k === 'r') { this.fit(); this.draw(); }
    else if (k === 's') this.animateSolver();
    else if (k === '+' || k === '=') this.zoomAt((this.W - SIDE_W) / 2, this.H / 2, 1.4);
    else if (k === '-') this.zoomAt((this.W - SIDE_W) / 2, this.H / 2, 1 / 1.4);
  }
}
