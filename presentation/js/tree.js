// Widok „Drzewo ruchów”: chodzenie po grze ruch po ruchu.
// Fokus (duża plansza) z lewej, jego dzieci (wszystkie legalne ruchy) w kolumnie obok, wnuki mniejsze dalej
// w prawo, nad tym ścieżka od korzenia. Przy każdym ruchu: wynik z solvera, ocena sieci, liczba możliwych
// dalszych partii i udział wygranych owiec; grubość krawędzi ∝ log10(liczby partii).
// Dane: presentation/data/tree.bin i tree_meta.json (scripts/export_tree.py), solver.bin, wagi sieci.
// Widok nie wczytuje danych grafu gry.

import { WOLF, SHEEP, SIDE_NAMES, legalMoves, apply, isTerminal, stateIndex, moveName, winner } from './game.js';
import { stateFromIndex, drawMiniBoard, positionType } from './graph.js';

const N_STATES = 2301440;
const NO_MOVE = 255;
const TYPE_NAMES = ['koniec gry', 'przegrana', 'pewna', 'decyzyjna', 'krytyczna'];
const COL = { edge: '#5c6b80', rl: '#ff4dd2', ideal: '#ffd43b', lose: '#ff4d4d', game: '#51cf66', sheep: '#338ced', wolf: '#e76624' };
const MODES = { all: 'Wszystkie ruchy', net: 'Strategia sieci RL', ideal: 'Strategia idealna' };
const SUP = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹', '-': '⁻' };

const num = (x) => Math.round(x).toLocaleString('pl-PL').replace(/\s/g, ' ');
const plies = (n) => `${n} ${n === 1 ? 'półruch' : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? 'półruchy' : 'półruchów'}`;
/** Liczba partii czytelnie: do miliona w całości, dalej 5,5·10³². */
export function fmtCount(x) {
  if (!(x > 0)) return '0';
  if (x < 1e6) return num(x);
  const e = Math.floor(Math.log10(x));
  const m = x / 10 ** e;
  return `${m.toFixed(1).replace('.', ',')}·10${String(e).split('').map((c) => SUP[c]).join('')}`;
}
const pct = (x) => {
  if (x <= 0) return '0%';
  if (x >= 1) return '100%';
  const v = 100 * x;
  const s = v >= 99.95 ? (v >= 99.9999 ? '>99,999' : v.toFixed(3)) : v >= 10 ? v.toFixed(1) : v >= 0.1 ? v.toFixed(2) : v >= 0.001 ? v.toFixed(4) : '<0,001';
  return `${s.replace('.', ',')}%`;
};
const decode = (q) => (q === 0 ? 0 : 10 ** ((q - 1) / 1000));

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
    onProgress(got / total);
  }
  return out;
}

const nextTick = () => new Promise((r) => setTimeout(r, 0));

export class TreeView {
  constructor(hooks) {
    // { solver, rlNet: () => Net, rlMove: (s) => ruch, netScore: (s, m) => −V, gameStates: () => [stan...],
    //   netSide: () => strona sieci w bieżącej grze, playFrom: (stan, strona) => void, close: () => void }
    this.hooks = hooks;
    this.active = false;
    this.loaded = false;
    this.mode = 'all';
    this.side = SHEEP;
    this.path = [];
    this.sel = 0;
    this.memo = null;
    this.job = 0;
    this.frames = [];
    this.build();
  }

  build() {
    const root = document.createElement('div');
    root.id = 'tree-view';
    root.className = 'hidden';
    root.innerHTML = `
      <div class="t-head">
        <div class="seg t-mode">${Object.entries(MODES).map(([k, v]) => `<button data-mode="${k}">${v}</button>`).join('')}</div>
        <div class="seg t-side" title="strona, której ruchy przycina filtr"><span>strona:</span>
          <button data-side="${SHEEP}">owce</button><button data-side="${WOLF}">wilk</button></div>
        <button class="t-err" title="najbliższa pozycja w poddrzewie, w której sieć RL traci wygraną">Gdzie sieć się myli?</button>
        <button class="t-play" title="nowa gra od pozycji w fokusie">▶ Zagraj od tej pozycji</button>
        <span class="t-pop hidden">grasz: <button data-play="${WOLF}">🐺 wilkiem</button><button data-play="${SHEEP}">🐑 owcami</button></span>
        <button class="t-home" title="korzeń (Home)">⌂ Korzeń</button>
        <button class="t-close" title="T albo Esc">Wróć do gry</button>
      </div>
      <div class="t-crumbs"></div>
      <div class="t-status"></div>
      <div class="t-main"><svg class="t-edges"></svg><div class="t-nodes"></div></div>
      <div class="t-progress hidden"><div class="g-bar"><div></div></div><span>Wczytywanie liczby partii…</span></div>`;
    document.body.appendChild(root);
    this.root = root;
    this.main = root.querySelector('.t-main');
    this.svg = root.querySelector('.t-edges');
    this.nodes = root.querySelector('.t-nodes');
    this.crumbs = root.querySelector('.t-crumbs');
    this.status = root.querySelector('.t-status');
    root.querySelectorAll('[data-mode]').forEach((b) => b.addEventListener('click', () => this.setMode(b.dataset.mode)));
    root.querySelectorAll('[data-side]').forEach((b) => b.addEventListener('click', () => this.setSide(Number(b.dataset.side))));
    root.querySelector('.t-err').addEventListener('click', () => this.findError());
    root.querySelector('.t-play').addEventListener('click', () => root.querySelector('.t-pop').classList.toggle('hidden'));
    root.querySelectorAll('[data-play]').forEach((b) => b.addEventListener('click', () => {
      root.querySelector('.t-pop').classList.add('hidden');
      this.hooks.playFrom(this.focusState(), Number(b.dataset.play));
    }));
    root.querySelector('.t-home').addEventListener('click', () => this.go(this.path.slice(0, 1), -1));
    root.querySelector('.t-close').addEventListener('click', () => this.hooks.close());
    new ResizeObserver(() => { if (this.active && this.loaded) this.render(); }).observe(root);
    const tick = (t) => {
      if (this.active) { this.frames.push(t); if (this.frames.length > 600) this.frames.shift(); }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  // --- dane ------------------------------------------------------------------------

  async load() {
    const prog = this.root.querySelector('.t-progress');
    prog.classList.remove('hidden');
    const bar = prog.querySelector('.g-bar div');
    const [bytes, meta] = await Promise.all([
      fetchWithProgress('data/tree.bin', (f) => { bar.style.width = `${100 * f}%`; }),
      fetch('data/tree_meta.json').then((r) => r.json()),
    ]);
    this.qTotal = new Uint16Array(bytes.buffer, bytes.byteOffset, N_STATES);
    this.qSheep = new Uint16Array(bytes.buffer, bytes.byteOffset + 2 * N_STATES, N_STATES);
    this.rl = new Uint8Array(bytes.buffer, bytes.byteOffset + 4 * N_STATES, N_STATES);
    this.meta = meta;
    this.bytes = bytes.byteLength;
    prog.classList.add('hidden');
    this.loaded = true;
  }

  solver() { return this.hooks.solver(); }

  /** Numer ruchu sieci RL w pozycji (z tree.bin, a gdyby go brakło, liczony siecią w przeglądarce). */
  rlIndex(s, i = stateIndex(s)) {
    const k = this.rl[i];
    if (k !== NO_MOVE) return k;
    const m = this.hooks.rlMove(s);
    return legalMoves(s).findIndex((x) => x[0] === m[0] && x[1] === m[1]);
  }

  /** Ruchy optymalne jak Solution.best_moves(fastest=True): najszybsza wygrana albo najdłuższa obrona. */
  optimal(s, moves = legalMoves(s)) {
    const sv = this.solver();
    const info = moves.map((m) => { const c = sv[stateIndex(apply(s, m))]; return { win: c < 0, p: Math.abs(c) }; });
    const anyWin = info.some((x) => x.win);
    const pool = info.filter((x) => x.win === anyWin);
    const target = anyWin ? Math.min(...pool.map((x) => x.p)) : Math.max(...pool.map((x) => x.p));
    return moves.map((_, k) => info[k].win === anyWin && info[k].p === target);
  }

  /** Ruchy widoczne w drzewie przy bieżącym filtrze (po stronie this.side tylko wybór sieci albo optymalne). */
  allowed(s, i = stateIndex(s)) {
    const moves = legalMoves(s);
    if (this.mode === 'all' || s.turn !== this.side || !moves.length) return moves;
    if (this.mode === 'net') return [moves[this.rlIndex(s, i)]];
    const opt = this.optimal(s, moves);
    return moves.filter((_, k) => opt[k]);
  }

  /** Liczba partii i partii wygranych przez owce z pozycji ``i`` w bieżącym drzewie (null: jeszcze liczona). */
  games(i) {
    if (this.mode === 'all') return { total: decode(this.qTotal[i]), sheep: decode(this.qSheep[i]) };
    const m = this.memo;
    if (m && m.key === this.filterKey() && m.stamp[i] === m.gen) return { total: m.total[i], sheep: m.sheep[i] };
    return null;
  }

  filterKey() { return `${this.mode}|${this.side}`; }

  /**
   * Programowanie dynamiczne po poddrzewie fokusu dla filtra (iteracyjny DFS, wyniki w tablicach typowanych
   * zapamiętane dla danego filtra). Liczy w porcjach, żeby strona nie zamarzała; przerywa po ``limitMs``.
   */
  async computeFiltered(rootIdx, limitMs = 20000) {
    if (this.mode === 'all') return true;
    if (!this.memo) {
      this.memo = { total: new Float32Array(N_STATES), sheep: new Float32Array(N_STATES), stamp: new Uint8Array(N_STATES), gen: 0, key: '' };
    }
    const m = this.memo;
    if (m.key !== this.filterKey()) {
      m.gen = (m.gen + 1) % 256;
      if (m.gen === 0) { m.stamp.fill(0); m.gen = 1; }
      m.key = this.filterKey();
    }
    if (m.stamp[rootIdx] === m.gen) return true;
    const job = ++this.job;
    const t0 = performance.now();
    const stack = [rootIdx];
    let done = 0;
    while (stack.length) {
      const i = stack[stack.length - 1];
      if (m.stamp[i] === m.gen) { stack.pop(); continue; }
      const s = stateFromIndex(i);
      if (isTerminal(s)) {
        m.total[i] = 1;
        m.sheep[i] = winner(s) === SHEEP ? 1 : 0;
        m.stamp[i] = m.gen;
        stack.pop();
        done++;
        continue;
      }
      const kids = this.allowed(s, i).map((mv) => stateIndex(apply(s, mv)));
      let pending = false;
      for (const k of kids) if (m.stamp[k] !== m.gen) { stack.push(k); pending = true; }
      if (pending) continue;
      let t = 0;
      let sh = 0;
      for (const k of kids) { t += m.total[k]; sh += m.sheep[k]; }
      m.total[i] = t;
      m.sheep[i] = sh;
      m.stamp[i] = m.gen;
      stack.pop();
      if (++done % 20000 === 0) {
        this.status.textContent = `Liczę partie w drzewie z filtrem: ${num(done)} pozycji…`;
        await nextTick();
        if (job !== this.job || m.key !== this.filterKey()) return false;
        if (performance.now() - t0 > limitMs) {
          this.filterMsg = `Przerwano po ${num(done)} pozycjach (limit czasu); liczby partii są niedostępne dla tego poddrzewa.`;
          this.showStatus();
          return false;
        }
      }
    }
    this.lastCompute = { positions: done, ms: performance.now() - t0 };
    return true;
  }

  // --- widok -----------------------------------------------------------------------

  /** Otwiera drzewo; rootState (np. z edytora pozycji) zastępuje ścieżkę bieżącej partii. */
  async open(rootState = null) {
    this.active = true;
    this.root.classList.remove('hidden');
    if (!this.loaded) await this.load();
    const game = rootState ? [stateIndex(rootState)] : this.hooks.gameStates().map(stateIndex);
    this.gamePath = game.length ? game : [this.meta.default_start];
    this.path = [...this.gamePath];
    this.side = this.hooks.netSide();
    this.sel = 0;
    this.errPath = null;
    this.updateButtons();
    await this.refresh(0);
  }

  close() {
    this.active = false;
    this.job++;
    this.memo = null; // ok. 21 MB pamięci podręcznej filtrów; tree.bin zostaje na szybki powrót
    this.root.classList.add('hidden');
  }

  focusIdx() { return this.path[this.path.length - 1]; }
  focusState() { return stateFromIndex(this.focusIdx()); }

  setMode(mode) {
    this.mode = mode;
    this.updateButtons();
    this.refresh(0);
  }

  setSide(side) {
    this.side = side;
    this.updateButtons();
    this.refresh(0);
  }

  updateButtons() {
    this.root.querySelectorAll('[data-mode]').forEach((b) => b.classList.toggle('on', b.dataset.mode === this.mode));
    this.root.querySelectorAll('[data-side]').forEach((b) => b.classList.toggle('on', Number(b.dataset.side) === this.side));
  }

  /** Nowa ścieżka do fokusu; ``dir`` > 0 w głąb, < 0 w górę (kierunek animacji). */
  go(path, dir = 1, sel = 0) {
    if (!path.length) return;
    if (this.errPath && path.length < this.errPath.from) this.errPath = null;
    this.errMsg = '';
    this.path = path;
    this.sel = sel;
    this.root.querySelector('.t-pop').classList.add('hidden');
    this.refresh(dir);
  }

  async refresh(dir) {
    this.filterMsg = '';
    this.showStatus();
    this.render(dir);
    if (this.mode !== 'all') {
      const ok = await this.computeFiltered(this.focusIdx());
      if (ok && this.active) { this.filterMsg = this.filterNote(); this.showStatus(); this.render(0); }
    }
  }

  /** Pasek stanu: opis filtra i (po „Gdzie sieć się myli?”) wynik wyszukiwania. */
  showStatus() {
    this.status.innerHTML = [this.filterMsg, this.errMsg].filter(Boolean).join(' ');
  }

  filterNote() {
    if (this.mode === 'all') return '';
    const g = this.games(this.focusIdx());
    const who = this.side === SHEEP ? 'owce' : 'wilk';
    const what = this.mode === 'net' ? `${who} grają jak sieć RL` : `${who} grają tylko ruchy optymalne`;
    return g ? `Filtr: ${what.replace('wilk grają', 'wilk gra')}, przeciwnik wszystkimi ruchami. Z fokusu zostaje ${fmtCount(g.total)} partii, owce wygrywają ${pct(g.sheep / g.total)}.` : '';
  }

  /** Dzieci fokusu z opisem, posortowane: wybór sieci, ruchy optymalne, reszta. */
  children(i) {
    const s = stateFromIndex(i);
    if (isTerminal(s)) return [];
    const sv = this.solver();
    const all = legalMoves(s);
    const shown = this.allowed(s, i);
    const opt = this.optimal(s, all);
    const rlk = this.rlIndex(s, i);
    const winsHere = sv[i] > 0;
    const kids = all.map((m, k) => {
      const child = apply(s, m);
      const ci = stateIndex(child);
      const c = sv[ci];
      return { m, k, child, ci, code: c, opt: opt[k], rl: k === rlk, lose: winsHere && c > 0,
        score: this.hooks.netScore(s, m), visible: shown.some((x) => x[0] === m[0] && x[1] === m[1]) };
    }).filter((x) => x.visible);
    kids.sort((a, b) => (b.rl - a.rl) || (b.opt - a.opt) || (a.code - b.code) || (a.k - b.k));
    return kids;
  }

  onGamePath(depth, ci) {
    const g = this.gamePath;
    if (depth + 1 >= g.length || g[depth + 1] !== ci) return false;
    for (let k = 0; k <= depth; k++) if (g[k] !== this.path[k]) return false;
    return true;
  }

  board(state, size, cls = '') {
    const c = document.createElement('canvas');
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = Math.round(size * dpr);
    c.height = Math.round(size * dpr);
    c.style.width = `${size}px`;
    c.style.height = `${size}px`;
    if (cls) c.className = cls;
    const ctx = c.getContext('2d');
    ctx.scale(dpr, dpr);
    drawMiniBoard(ctx, state, 0, 0, size);
    return c;
  }

  resultText(code, turn) {
    const d = Math.abs(code) - 1;
    const w = code > 0 ? turn : 1 - turn;
    if (d === 0) return w === SHEEP ? 'koniec: wygrały owce' : 'koniec: wygrał wilk';
    return `${w === SHEEP ? 'owce wygrywają' : 'wilk wygrywa'} w ${d}`;
  }

  gamesHTML(i, small = false) {
    const g = this.games(i);
    if (!g) return `<div class="t-games muted">${this.mode === 'all' ? '' : 'liczę…'}</div>`;
    const share = g.total > 0 ? g.sheep / g.total : 0;
    return `<div class="t-games">${small ? '' : 'partie: '}<b>${fmtCount(g.total)}</b>${small ? '' : ` · owce ${pct(share)}`}</div>`
      + `<div class="t-share" title="udział partii wygranych przez owce (niebiesko) i wilka (pomarańczowo)">`
      + `<div style="width:${Math.max(share > 0 ? 1 : 0, 100 * share)}%"></div></div>`;
  }

  edgeWidth(i) {
    const g = this.games(i);
    if (!g || !(g.total > 0)) return 1.5;
    return 1.5 + (14 * Math.log10(Math.max(1, g.total))) / 33.2;
  }

  render(dir = 0) {
    if (!this.loaded) return;
    this.renderCrumbs(); // najpierw ścieżka: jej wysokość wpływa na wysokość obszaru drzewa
    const W = this.main.clientWidth;
    const H = this.main.clientHeight;
    const i = this.focusIdx();
    const s = stateFromIndex(i);
    const sv = this.solver();
    const kids = this.children(i);
    this.kids = kids;
    this.sel = Math.max(0, Math.min(this.sel, kids.length - 1));
    this.nodes.innerHTML = '';
    let svg = '';
    // fokus
    const F = Math.min(250, Math.round(H * 0.34));
    const fx = 24;
    const fy = Math.max(10, Math.round(H / 2 - F / 2 - 60));
    const focus = document.createElement('div');
    focus.className = 't-focus';
    focus.style.left = `${fx}px`;
    focus.style.top = `${fy}px`;
    focus.style.width = `${F + 20}px`;
    focus.appendChild(this.board(s, F));
    const t = sv ? positionType(s, sv) : 0;
    const info = document.createElement('div');
    info.className = 't-finfo';
    const term = isTerminal(s);
    info.innerHTML = `<div><b>${term ? 'koniec gry' : `${SIDE_NAMES[s.turn]} na ruchu`}</b> · półruch ${this.path.length - 1}</div>`
      + `<div>${sv ? this.resultText(sv[i], s.turn) : ''}${term ? '' : ` · pozycja <b class="t${t}">${TYPE_NAMES[t]}</b>`}</div>`
      + this.gamesHTML(i);
    focus.appendChild(info);
    this.nodes.appendChild(focus);
    // dzieci
    const n = Math.max(1, kids.length);
    const rh = Math.min(124, Math.floor((H - 16) / n));
    const kb = Math.max(40, rh - 14);
    const x0 = fx + F + 90;
    const y0 = Math.round(H / 2 - (n * rh) / 2);
    const rowW = kb + 340;
    const gx = x0 + rowW + 50;
    const gb = Math.max(24, Math.min(58, Math.round(rh * 0.5)));
    const depth = this.path.length - 1;
    kids.forEach((c, k) => {
      const y = y0 + k * rh;
      const row = document.createElement('div');
      row.className = `t-kid${k === this.sel ? ' sel' : ''}${c.lose ? ' lose' : ''}`;
      row.style.left = `${x0}px`;
      row.style.top = `${y}px`;
      row.style.height = `${rh - 6}px`;
      row.style.width = `${rowW}px`;
      const b = this.board(c.child, kb);
      row.appendChild(b);
      const game = this.onGamePath(depth, c.ci);
      const badges = [c.opt ? '<span class="bd ideal" title="ruch optymalny (solver)">★ idealny</span>' : '',
        c.rl ? '<span class="bd rl" title="ruch wybrany przez sieć RL">🤖 sieć RL</span>' : '',
        c.lose ? '<span class="bd lose">traci wygraną</span>' : '',
        game ? '<span class="bd game">● partia</span>' : ''].join('');
      const txt = document.createElement('div');
      txt.className = 't-ktxt';
      txt.innerHTML = `<div><b class="mv">${moveName(c.m)}</b> ${badges}</div>`
        + `<div>${this.resultText(c.code, c.child.turn)} · −V = ${c.score.toFixed(2).replace('.', ',')}</div>${this.gamesHTML(c.ci)}`;
      row.appendChild(txt);
      row.addEventListener('click', () => this.go([...this.path, c.ci], 1));
      this.nodes.appendChild(row);
      const col = c.lose ? COL.lose : c.rl ? COL.rl : c.opt ? COL.ideal : game ? COL.game : COL.edge;
      const sx = fx + F + 10;
      const sy = fy + F / 2;
      const ty = y + (rh - 6) / 2;
      svg += `<path d="M${sx},${sy} C${sx + 50},${sy} ${x0 - 50},${ty} ${x0 - 4},${ty}" stroke="${col}" stroke-width="${this.edgeWidth(c.ci).toFixed(1)}" fill="none" stroke-opacity="0.85"/>`;
      // wnuki
      const grand = this.children(c.ci);
      grand.slice(0, 8).forEach((gc, j) => {
        const gxj = gx + j * (gb + 14);
        const gy = ty - gb / 2;
        const el = document.createElement('div');
        el.className = `t-grand${gc.lose ? ' lose' : ''}`;
        el.style.left = `${gxj}px`;
        el.style.top = `${gy}px`;
        el.title = `${moveName(gc.m)}: ${this.resultText(gc.code, gc.child.turn)}`;
        el.appendChild(this.board(gc.child, gb));
        const mk = document.createElement('div');
        mk.className = 't-gmk';
        mk.textContent = `${gc.rl ? '🤖' : ''}${gc.opt ? '★' : ''}`;
        el.appendChild(mk);
        el.addEventListener('click', () => this.go([...this.path, c.ci, gc.ci], 1));
        this.nodes.appendChild(el);
        const gcol = gc.lose ? COL.lose : gc.rl ? COL.rl : gc.opt ? COL.ideal : COL.edge;
        svg += `<path d="M${x0 + rowW + 4},${ty} C${gx - 10},${ty} ${gxj - 30},${gy + gb / 2} ${gxj - 2},${gy + gb / 2}" stroke="${gcol}" stroke-width="${(this.edgeWidth(gc.ci) * 0.5).toFixed(1)}" fill="none" stroke-opacity="0.6"/>`;
      });
      if (grand.length > 8) {
        const more = document.createElement('div');
        more.className = 't-more';
        more.style.left = `${gx + 8 * (gb + 14)}px`;
        more.style.top = `${ty - 10}px`;
        more.textContent = `+${grand.length - 8}`;
        this.nodes.appendChild(more);
      }
    });
    if (!kids.length) {
      const end = document.createElement('div');
      end.className = 't-end';
      end.style.left = `${x0}px`;
      end.style.top = `${fy + F / 2 - 20}px`;
      end.textContent = term ? `Koniec gry: ${winner(s) === SHEEP ? 'wygrały owce' : 'wygrał wilk'}.` : 'Brak ruchów w tym filtrze.';
      this.nodes.appendChild(end);
    }
    this.svg.setAttribute('width', W);
    this.svg.setAttribute('height', H);
    this.svg.innerHTML = svg;
    if (dir) {
      this.main.classList.remove('t-in-right', 't-in-left');
      void this.main.offsetWidth; // restart animacji
      this.main.classList.add(dir > 0 ? 't-in-right' : 't-in-left');
    }
  }

  renderCrumbs() {
    this.crumbs.innerHTML = '';
    this.path.forEach((ci, k) => {
      const st = stateFromIndex(ci);
      const el = document.createElement('div');
      const game = k < this.gamePath.length && this.gamePath[k] === ci && this.path.slice(0, k).every((x, j) => x === this.gamePath[j]);
      const err = this.errPath && k >= this.errPath.from;
      el.className = `t-crumb${k === this.path.length - 1 ? ' cur' : ''}${game ? ' game' : ''}${err ? ' err' : ''}`;
      el.appendChild(this.board(st, 44));
      const lab = document.createElement('div');
      lab.textContent = k ? moveName(this.moveBetween(stateFromIndex(this.path[k - 1]), st)) : 'start';
      el.appendChild(lab);
      el.title = `półruch ${k}`;
      el.addEventListener('click', () => this.go(this.path.slice(0, k + 1), -1));
      this.crumbs.appendChild(el);
    });
    this.crumbs.scrollLeft = this.crumbs.scrollWidth;
  }

  moveBetween(a, b) {
    return legalMoves(a).find((m) => stateIndex(apply(a, m)) === stateIndex(b)) || [0, 0];
  }

  // --- „gdzie sieć się myli” -------------------------------------------------------

  /**
   * Najpłytsza pozycja w poddrzewie fokusu, w której sieć RL (grająca stroną this.side) traci wygraną:
   * przeszukiwanie wszerz drzewa, w którym ta strona gra jak sieć, a przeciwnik wszystkimi ruchami.
   */
  async findError(limit = 600000) {
    const sv = this.solver();
    const job = ++this.job;
    const start = this.focusIdx();
    const parent = new Map([[start, -1]]);
    let frontier = [start];
    let seen = 1;
    let found = -1;
    while (frontier.length && found < 0) {
      const next = [];
      for (const i of frontier) {
        const s = stateFromIndex(i);
        if (isTerminal(s)) continue;
        const moves = legalMoves(s);
        if (s.turn === this.side) {
          const mv = moves[this.rlIndex(s, i)];
          const ci = stateIndex(apply(s, mv));
          if (sv[i] > 0 && sv[ci] > 0) { found = i; break; }
          if (!parent.has(ci)) { parent.set(ci, i); next.push(ci); }
        } else {
          for (const mv of moves) {
            const ci = stateIndex(apply(s, mv));
            if (!parent.has(ci)) { parent.set(ci, i); next.push(ci); }
          }
        }
      }
      seen += next.length;
      frontier = next;
      this.status.textContent = `Szukam błędu sieci: ${num(seen)} pozycji…`;
      await nextTick();
      if (job !== this.job) return null;
      if (seen > limit) break;
    }
    const who = this.side === SHEEP ? 'owce' : 'wilka';
    if (found < 0) {
      this.errPath = null;
      this.errMsg = `Sieć grająca za ${who} nie traci wygranej w tym poddrzewie (sprawdzono ${num(seen)} pozycji).`;
      this.showStatus();
      return null;
    }
    const tail = [];
    for (let x = found; x !== start; x = parent.get(x)) tail.unshift(x);
    const from = this.path.length;
    // w pozycji z błędem pokazujemy wszystkie ruchy, żeby obok ruchu sieci było widać ruchy wygrywające
    const switched = this.mode !== 'all';
    if (switched) { this.mode = 'all'; this.updateButtons(); }
    this.go([...this.path, ...tail], 1);
    this.errPath = { from, len: tail.length };
    const k = this.kids.findIndex((c) => c.rl);
    this.sel = Math.max(0, k);
    this.render(0);
    this.errMsg = `<span class="t-errmsg">Najbliższy błąd sieci (za ${who}): ${plies(tail.length)} od poprzedniego fokusu, `
      + `sprawdzono ${num(seen)} pozycji. Tu sieć wybiera ruch tracący wygraną (czerwona ramka), ★ to ruchy wygrywające.`
      + `${switched ? ' Filtr przełączony na wszystkie ruchy.' : ''}</span>`;
    this.showStatus();
    return tail.length;
  }

  // --- klawiatura i pomiar ---------------------------------------------------------

  key(e) {
    const k = e.key;
    if (k === 'Escape' || k.toLowerCase() === 't') this.hooks.close();
    else if (k === 'ArrowRight' || k === 'Enter') {
      e.preventDefault();
      const c = this.kids && this.kids[this.sel];
      if (c) this.go([...this.path, c.ci], 1);
    } else if (k === 'ArrowLeft' || k === 'Backspace') {
      e.preventDefault();
      if (this.path.length > 1) {
        const prev = this.focusIdx();
        const up = this.path.slice(0, -1);
        this.path = up;
        const j = this.children(this.focusIdx()).findIndex((c) => c.ci === prev);
        this.go(up, -1, Math.max(0, j));
      }
    } else if (k === 'ArrowDown' || k === 'ArrowUp') {
      e.preventDefault();
      if (this.kids && this.kids.length) {
        this.sel = (this.sel + (k === 'ArrowDown' ? 1 : -1) + this.kids.length) % this.kids.length;
        this.nodes.querySelectorAll('.t-kid').forEach((el, j) => el.classList.toggle('sel', j === this.sel));
      }
    } else if (k === 'Home') { e.preventDefault(); this.go(this.path.slice(0, 1), -1); }
  }

  fps(ms = 1000) {
    const now = performance.now();
    const f = this.frames.filter((t) => t > now - ms);
    return f.length > 1 ? ((f.length - 1) * 1000) / (f[f.length - 1] - f[0]) : 0;
  }
}
