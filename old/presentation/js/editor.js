// Edytor pozycji: dowolne ustawienie wilka i owiec, sprawdzenie legalności, wynik z solvera
// i „nowość” pozycji dla sieci (czy była osiągalna ze startów, czy sieć ją widziała w treningu).
// Z edytora można zagrać, puścić AI kontra AI albo otworzyć pozycję w drzewie ruchów.
//
// Dane: presentation/data/novelty.bin (bajt na indeks stanu, bity jak w src/wilk/ws_novelty.py)
// i presentation/data/generalization.json (wyniki testu uogólniania i przykłady na pokaz).
// Pozycję zapisuje parametr adresu ?pos=a1,c1,e1,g1-h8-w (owce, wilk, kto ma ruch: w wilk, o owce).

import {
  WOLF, SHEEP, SIDE_NAMES, square, sheepSquares, stateIndex, isTerminal, winner, squareName,
  legalMoves, initialState,
} from './game.js';
import { stateFromIndex } from './graph.js';

export const LEGAL = 1;
export const REACHABLE = 2;
export const SEEN_RL = 4;
export const SEEN_SUP = 8;

const GROUP_NAMES = {
  A: 'widziane w treningu',
  B: 'osiągalne, ale niewidziane w treningu',
  C: 'nieosiągalne ze standardowych startów',
};

/** Pozycja jako tekst do adresu: owce, wilk i strona na ruchu, np. a1,c1,e1,g1-h8-w. */
export function encodePos(s) {
  return `${sheepSquares(s.sheep).map(squareName).join(',')}-${squareName(s.wolf)}-${s.turn === WOLF ? 'w' : 'o'}`;
}

function parseSquare(name) {
  const m = /^([a-h])([1-8])$/.exec(name.trim().toLowerCase());
  if (!m) return -1;
  return square(Number(m[2]) - 1, m[1].charCodeAt(0) - 97);
}

/** Odwrotność encodePos; null, gdy tekst nie opisuje pozycji (4 owce, wilk na wolnym ciemnym polu). */
export function decodePos(text) {
  const parts = String(text).split('-');
  if (parts.length !== 3) return null;
  const sheep = parts[0].split(',').map(parseSquare);
  const wolf = parseSquare(parts[1]);
  const turn = parts[2] === 'w' ? WOLF : parts[2] === 'o' ? SHEEP : -1;
  if (sheep.length !== 4 || sheep.some((s) => s < 0) || new Set(sheep).size !== 4 || wolf < 0 || turn < 0) return null;
  if (sheep.includes(wolf)) return null;
  let mask = 0;
  for (const s of sheep) mask |= 1 << s;
  return { sheep: mask >>> 0, wolf, turn };
}

/** Opis legalności: { ok, reason }. Pozycja końcowa jest legalna, ale nie da się od niej grać. */
export function checkPosition(s) {
  const n = sheepSquares(s.sheep).length;
  if (n !== 4) return { ok: false, reason: `owiec musi być dokładnie 4 (jest ${n})` };
  if (s.wolf < 0) return { ok: false, reason: 'brak wilka' };
  if ((s.sheep >>> s.wolf) & 1) return { ok: false, reason: 'wilk stoi na owcy' };
  if (isTerminal(s)) {
    const w = winner(s);
    const why = s.wolf < 4 ? 'wilk już stoi na dolnym wierszu'
      : w === SHEEP ? 'wilk nie ma ruchu' : 'owce nie mają ruchu';
    return { ok: false, reason: `to pozycja końcowa (${why})`, terminal: true };
  }
  return { ok: true, reason: '' };
}

export class PositionEditor {
  constructor(hooks) {
    // hooks: { solver: () => Int8Array | null, play: (stan, strona) => void, playAI: (stan) => void,
    //   openTree: (stan) => void, close: () => void }
    this.hooks = hooks;
    this.state = initialState(7, 'wolf');
    this.tool = 'wolf';
    this.selSheep = -1;
    this.novelty = null;
    this.gen = null;
    this.pools = {};
    this.build();
  }

  build() {
    const el = document.createElement('div');
    el.id = 'editor';
    el.className = 'overlay hidden';
    el.innerHTML = `
      <div class="card ed-card">
        <div class="ed-left">
          <div class="ed-board"></div>
          <div class="ed-tools">
            <div class="seg"><span>stawiasz:</span>
              <button data-tool="wolf">🐺 wilka</button><button data-tool="sheep">🐑 owce</button></div>
            <div class="seg"><span>ruch ma:</span>
              <button data-turn="${WOLF}">wilk</button><button data-turn="${SHEEP}">owce</button></div>
          </div>
          <p class="ed-hint"></p>
        </div>
        <div class="ed-right">
          <h2>Własna pozycja</h2>
          <div class="ed-random">
            <button data-rand="wolf" title="losowe wolne pole dla wilka, owce zostają">🎲 Wilk losowo</button>
            <button data-rand="unreach" title="pozycja, do której nie da się dojść z żadnego standardowego startu">🎲 Nieosiągalna ze startów</button>
            <button data-rand="unseen" title="pozycja osiągalna, której sieć RL nie widziała w treningu">🎲 Niewidziana przez sieć RL</button>
          </div>
          <div class="ed-status"></div>
          <div class="ed-gen"></div>
          <div class="ed-actions">
            <button data-act="wolf" class="big">🐺 Graj wilkiem</button>
            <button data-act="sheep" class="big">🐑 Graj owcami</button>
            <button data-act="ai">🤖 AI kontra AI</button>
            <button data-act="tree">🌳 Otwórz w drzewie</button>
            <button data-act="link" title="adres strony z tą pozycją">🔗 Link</button>
          </div>
          <div class="ed-examples"></div>
          <button class="ed-close">Zamknij</button>
        </div>
      </div>`;
    document.body.appendChild(el);
    this.root = el;
    this.board = el.querySelector('.ed-board');
    this.cells = new Map();
    const label = (txt) => { const l = document.createElement('div'); l.className = 'coord'; l.textContent = txt; this.board.appendChild(l); };
    for (let r = 7; r >= 0; r--) {
      label(r + 1);
      for (let c = 0; c < 8; c++) {
        const cell = document.createElement('div');
        const sq = square(r, c);
        cell.className = `cell ${sq >= 0 ? 'dark' : 'light'}`;
        if (sq >= 0) {
          cell.dataset.sq = sq;
          cell.title = squareName(sq);
          cell.addEventListener('pointerdown', (e) => { e.preventDefault(); this.click(sq); });
          this.cells.set(sq, cell);
        }
        this.board.appendChild(cell);
      }
    }
    label('');
    for (const ch of 'abcdefgh') label(ch);
    el.querySelectorAll('[data-tool]').forEach((b) => b.addEventListener('click', () => { this.tool = b.dataset.tool; this.selSheep = -1; this.render(); }));
    el.querySelectorAll('[data-turn]').forEach((b) => b.addEventListener('click', () => this.set({ ...this.state, turn: Number(b.dataset.turn) })));
    el.querySelectorAll('[data-rand]').forEach((b) => b.addEventListener('click', () => this.random(b.dataset.rand)));
    el.querySelectorAll('[data-act]').forEach((b) => b.addEventListener('click', () => this.action(b.dataset.act)));
    el.querySelector('.ed-close').addEventListener('click', () => this.hooks.close());
  }

  async load() {
    if (this.novelty && this.gen) return;
    try {
      const r = await fetch('data/novelty.bin');
      if (r.ok) this.novelty = new Uint8Array(await r.arrayBuffer());
    } catch { this.novelty = null; }
    try {
      const r = await fetch('data/generalization.json');
      if (r.ok) this.gen = await r.json();
    } catch { this.gen = null; }
  }

  get active() { return !this.root.classList.contains('hidden'); }

  async open(state) {
    if (state) this.state = { ...state };
    this.selSheep = -1;
    this.root.classList.remove('hidden');
    this.render();
    await this.load();
    this.renderExamples();
    this.render();
  }

  close() { this.root.classList.add('hidden'); }

  set(s) {
    this.state = { sheep: s.sheep >>> 0, wolf: s.wolf, turn: s.turn };
    this.render();
  }

  click(sq) {
    const s = this.state;
    const isSheep = (s.sheep >>> sq) & 1;
    if (this.tool === 'wolf') {
      if (!isSheep) this.set({ ...s, wolf: sq });
      return;
    }
    if (sq === s.wolf) return;
    if (isSheep) { this.selSheep = this.selSheep === sq ? -1 : sq; this.render(); return; }
    if (this.selSheep >= 0) {
      const mask = ((s.sheep & ~(1 << this.selSheep)) | (1 << sq)) >>> 0;
      this.selSheep = -1;
      this.set({ ...s, sheep: mask });
    }
  }

  /** Lista indeksów spełniających warunek na bitach nowości (liczona raz, potem losowanie z listy). */
  pool(name) {
    if (this.pools[name]) return this.pools[name];
    const nv = this.novelty;
    const sol = this.hooks.solver();
    if (!nv || !sol) return [];
    const out = [];
    for (let i = 0; i < nv.length; i++) {
      const f = nv[i];
      if (!(f & LEGAL) || Math.abs(sol[i]) <= 1) continue; // |kod| = 1: pozycja końcowa
      if (name === 'unreach' && !(f & REACHABLE)) out.push(i);
      else if (name === 'unseen' && (f & REACHABLE) && !(f & SEEN_RL)) out.push(i);
    }
    this.pools[name] = out;
    return out;
  }

  random(kind) {
    if (kind === 'wolf') {
      const free = [];
      for (let sq = 4; sq < 32; sq++) {
        if ((this.state.sheep >>> sq) & 1) continue;
        const s = { ...this.state, wolf: sq };
        if (checkPosition(s).ok) free.push(sq);
      }
      if (free.length) this.set({ ...this.state, wolf: free[Math.floor(Math.random() * free.length)] });
      return;
    }
    const p = this.pool(kind);
    if (p.length) this.set(stateFromIndex(p[Math.floor(Math.random() * p.length)]));
  }

  action(act) {
    const chk = checkPosition(this.state);
    if (act === 'link') {
      const url = `${location.origin}${location.pathname}?pos=${encodePos(this.state)}`;
      history.replaceState(null, '', `?pos=${encodePos(this.state)}`);
      navigator.clipboard?.writeText(url).catch(() => {});
      this.root.querySelector('.ed-hint').textContent = `Link skopiowany: ${url}`;
      return;
    }
    if (!chk.ok) return;
    if (act === 'wolf') this.hooks.play(this.state, WOLF);
    else if (act === 'sheep') this.hooks.play(this.state, SHEEP);
    else if (act === 'ai') this.hooks.playAI(this.state);
    else if (act === 'tree') this.hooks.openTree(this.state);
  }

  /** Grupa pozycji w teście uogólniania dla sieci RL ('A' / 'B' / 'C') albo null. */
  group(idx) {
    if (!this.novelty) return null;
    const f = this.novelty[idx];
    if (!(f & REACHABLE)) return 'C';
    return f & SEEN_RL ? 'A' : 'B';
  }

  render() {
    const s = this.state;
    const sheep = new Set(sheepSquares(s.sheep));
    for (const [sq, cell] of this.cells) {
      let html = '';
      if (sheep.has(sq)) html = '<div class="piece sheep">🐑</div>';
      if (s.wolf === sq) html = '<div class="piece wolf">🐺</div>';
      cell.innerHTML = html;
      cell.classList.toggle('sel', sq === this.selSheep);
    }
    this.root.querySelectorAll('[data-tool]').forEach((b) => b.classList.toggle('on', b.dataset.tool === this.tool));
    this.root.querySelectorAll('[data-turn]').forEach((b) => b.classList.toggle('on', Number(b.dataset.turn) === s.turn));
    this.root.querySelector('.ed-hint').textContent = this.tool === 'wolf'
      ? 'Kliknij wolne ciemne pole, żeby postawić wilka.'
      : this.selSheep >= 0 ? `Owca z ${squareName(this.selSheep)}: kliknij wolne pole docelowe.` : 'Kliknij owcę, a potem wolne pole, żeby ją przestawić.';

    const chk = checkPosition(s);
    const st = [];
    const tag = (on, yes, no) => `<span class="tag ${on ? 'yes' : 'no'}">${on ? yes : no}</span>`;
    if (!chk.ok) {
      st.push(`<p class="bad">✖ Pozycja nie nadaje się do gry: ${chk.reason}.</p>`);
    } else {
      const idx = stateIndex(s);
      const sol = this.hooks.solver();
      const c = sol ? sol[idx] : 0;
      if (c !== 0) {
        const v = Math.sign(c);
        const d = Math.abs(c) - 1;
        const w = v > 0 ? s.turn : 1 - s.turn;
        st.push(`<p class="ok">✔ Pozycja legalna, ruch: <b>${SIDE_NAMES[s.turn]}</b> (${legalMoves(s).length} możliwych ruchów).</p>`);
        st.push(`<p>Przy idealnej grze obu stron <b>${w === WOLF ? 'wygrywa wilk' : 'wygrywają owce'}</b> w ${d} półruchach.</p>`);
      }
      if (this.novelty) {
        const f = this.novelty[idx];
        st.push(`<div class="tags">${tag(f & REACHABLE, 'osiągalna ze standardowych startów', 'nieosiągalna ze startów: nowa dla obu sieci')}
          ${tag(f & SEEN_RL, 'sieć RL widziała ją w treningu', 'sieć RL jej nie widziała')}
          ${tag(f & SEEN_SUP, 'w danych treningowych sieci nadzorowanej', 'poza danymi sieci nadzorowanej')}</div>`);
      }
    }
    this.root.querySelector('.ed-status').innerHTML = st.join('');
    this.root.querySelectorAll('[data-act]').forEach((b) => { if (b.dataset.act !== 'link') b.disabled = !chk.ok; });
    this.renderGen(chk.ok ? stateIndex(s) : -1, s.turn);
  }

  renderGen(idx, turn) {
    const box = this.root.querySelector('.ed-gen');
    if (idx < 0 || !this.gen || !this.novelty) { box.innerHTML = ''; return; }
    const g = this.group(idx);
    const side = turn === WOLF ? 'wolf' : 'sheep';
    const row = (net, depth) => this.gen.keep_win.find((r) => r.net === net && r.group === g && r.depth === depth);
    const pct = (r) => (r && r[`keep_${side}`] != null ? `${(100 * r[`keep_${side}`]).toFixed(1).replace('.', ',')}%` : '–');
    box.innerHTML = `<p class="ed-gen-title">Na pozycjach takich jak ta (${GROUP_NAMES[g]}, ${SIDE_NAMES[turn]} na ruchu i wygrywa)
      sieć utrzymuje wygraną w:</p>
      <table><tr><th></th><th>bez przeszukiwania</th><th>z przeszukiwaniem (3)</th></tr>
      <tr><td>sieć RL</td><td>${pct(row('rl', 1))}</td><td>${pct(row('rl', 3))}</td></tr>
      <tr><td>sieć nadzorowana</td><td>${pct(row('sup', 1))}</td><td>${pct(row('sup', 3))}</td></tr></table>`;
  }

  renderExamples() {
    const box = this.root.querySelector('.ed-examples');
    if (!this.gen || !this.gen.examples?.length) { box.innerHTML = ''; return; }
    box.innerHTML = '<p class="ed-gen-title">Przykłady na pokaz (owce na starcie, wilk w nowym miejscu):</p>' +
      this.gen.examples.map((e, i) => `<button data-ex="${i}" class="ex-${e.kind}">${e.kind === 'gubi' ? '⚠' : '✔'} ${e.label}</button>`).join('');
    box.querySelectorAll('[data-ex]').forEach((b) => b.addEventListener('click', () => {
      const e = this.gen.examples[Number(b.dataset.ex)];
      this.set({ sheep: e.sheep, wolf: e.wolf, turn: e.turn });
    }));
  }
}

