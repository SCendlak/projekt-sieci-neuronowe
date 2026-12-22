// Aplikacja prezentacyjna: gra człowieka z siecią i animacja sieci przy ruchu AI.

import {
  WOLF, SHEEP, SIDE_NAMES, coords, square, initialState, legalMoves, apply, winner, isTerminal,
  sheepSquares, stateIndex, moveName, squareName,
} from './game.js';
import { Net, netMoveScores, argmaxMove } from './net.js';
import { searchMoveScores } from './search.js';
import { runSelftest } from './selftest.js';
import { NetViz, fmt } from './viz.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const STAGE_MS = [0, 110, 280, 600, 1200]; // czas jednego etapu (4 etapy na ruch) dla poziomów szybkości

const app = {
  nets: {}, solver: null, viz: null, state: null, human: SHEEP, opponent: 'rl', phase: 'start',
  selected: null, lastMove: null, plies: 0, moments: [], history: [],
  anim: { paused: false, step: false, speed: 2, waiters: [] }, ideal: false, arch: false, lastEvaluated: null,
};

// --- dane ----------------------------------------------------------------------------

async function loadJSON(f) {
  const r = await fetch(`data/${f}`);
  if (!r.ok) throw new Error(`brak pliku data/${f}`);
  return r.json();
}

async function load() {
  const [rl, sup] = await Promise.all([loadJSON('model_rl.json'), loadJSON('model_sup.json')]);
  app.nets.rl = new Net(rl);
  app.nets.sup = new Net(sup);
  try {
    const r = await fetch('data/solver.bin');
    if (r.ok) app.solver = new Int8Array(await r.arrayBuffer());
  } catch { app.solver = null; }
  if (!app.solver) $('btn-ideal').classList.add('hidden');
}

function opponentInfo() {
  const net = app.nets[app.opponent];
  const depth = net.info.depth;
  const label = app.opponent === 'rl'
    ? `sieć RL${depth === 1 ? '' : ` + przeszukiwanie (${depth})`}`
    : `sieć nadzorowana + przeszukiwanie (${depth})`;
  return { net, depth, label };
}

/** Wynik idealnej gry z solvera: { v: ±1 dla strony na ruchu, d: półruchy do końca } albo null. */
function ideal(s) {
  if (!app.solver) return null;
  const c = app.solver[stateIndex(s)];
  return c === 0 ? null : { v: Math.sign(c), d: Math.abs(c) - 1 };
}

// --- plansza -------------------------------------------------------------------------

function buildBoard() {
  const board = $('board');
  board.innerHTML = '';
  for (let r = 7; r >= 0; r--) {
    const lab = document.createElement('div');
    lab.className = 'coord';
    lab.textContent = r + 1;
    board.appendChild(lab);
    for (let c = 0; c < 8; c++) {
      const el = document.createElement('div');
      const sq = square(r, c);
      el.className = `cell ${sq >= 0 ? 'dark' : 'light'}`;
      if (sq >= 0) {
        el.dataset.sq = sq;
        el.addEventListener('pointerdown', (e) => { e.preventDefault(); onSquare(sq); });
      }
      board.appendChild(el);
    }
  }
  board.appendChild(document.createElement('div'));
  for (const ch of 'abcdefgh') {
    const lab = document.createElement('div');
    lab.className = 'coord';
    lab.textContent = ch;
    board.appendChild(lab);
  }
}

function renderBoard(extra = {}) {
  const s = app.state;
  const sheep = new Set(s ? sheepSquares(s.sheep) : []);
  const targets = new Set(extra.targets || []);
  for (const el of document.querySelectorAll('.cell.dark')) {
    const sq = Number(el.dataset.sq);
    el.classList.toggle('sel', app.selected === sq);
    el.classList.toggle('target', targets.has(sq));
    el.classList.toggle('last', !!app.lastMove && app.lastMove.includes(sq));
    el.classList.toggle('chosen', !!extra.chosen && extra.chosen.includes(sq));
    let html = '';
    if (s && sheep.has(sq)) html = '<div class="piece sheep">🐑</div>';
    if (s && s.wolf === sq) html = '<div class="piece wolf">🐺</div>';
    el.innerHTML = html;
  }
  const info = $('turn-info');
  if (!s || app.phase === 'start') { info.textContent = ''; return; }
  const who = s.turn === app.human ? 'Twój ruch' : 'Ruch sieci';
  let txt = `${who} (${SIDE_NAMES[s.turn]}), półruch ${app.plies + 1}`;
  const id = app.ideal ? ideal(s) : null;
  if (id) txt += ` · idealnie: ${s.turn === WOLF ? (id.v > 0 ? 'wilk wygrywa' : 'wilk przegrywa') : (id.v > 0 ? 'owce wygrywają' : 'owce przegrywają')} w ${plies(id.d)}`;
  info.textContent = txt;
}

const caption = (html) => { $('caption').innerHTML = `<span>${html}</span>`; };
const pieceName = (s) => (s.turn === WOLF ? 'wilk' : 'owca');
const plies = (n) => `${n} ${n === 1 ? 'półruch' : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? 'półruchy' : 'półruchów'}`;
const winsVerb = (side) => (side === WOLF ? 'wygrywa wilk' : 'wygrywają owce');

// --- tura człowieka ------------------------------------------------------------------

function humanTargets() {
  if (app.selected === null) return [];
  return legalMoves(app.state).filter((m) => m[0] === app.selected).map((m) => m[1]);
}

function onSquare(sq) {
  if (app.phase !== 'human') return;
  const moves = legalMoves(app.state);
  if (app.selected !== null && moves.some((m) => m[0] === app.selected && m[1] === sq)) {
    humanMove([app.selected, sq]);
    return;
  }
  app.selected = moves.some((m) => m[0] === sq) ? sq : null;
  renderBoard({ targets: humanTargets() });
  if (app.selected !== null) caption(`Wybrano ${pieceName(app.state)} na <b>${squareName(sq)}</b>. Kliknij podświetlone pole.`);
}

function humanMove(m) {
  const before = ideal(app.state);
  const after = ideal(apply(app.state, m));
  if (before && after && before.v > 0 && after.v > 0) {
    app.moments.push({ ply: app.plies + 1, move: m, before: before.d, after: after.d });
  }
  doMove(m);
  if (!checkEnd()) aiTurn();
}

function doMove(m) {
  app.history.push({ state: app.state, move: m });
  app.state = apply(app.state, m);
  app.lastMove = m;
  app.selected = null;
  app.plies++;
  renderBoard();
}

// --- animacja ------------------------------------------------------------------------

function nextFrame() { return new Promise((r) => requestAnimationFrame(r)); }

async function tween(ms, f) {
  let elapsed = 0;
  let last = performance.now();
  for (;;) {
    const now = await nextFrame();
    if (!app.anim.paused) elapsed += now - last;
    last = now;
    const t = Math.min(1, elapsed / ms);
    f(t);
    if (t >= 1) return;
  }
}

function waitStep() {
  return new Promise((r) => app.anim.waiters.push(r));
}

/** Etapy k..4 animacji przebiegu sieci (0: wejście, 1–3: kolejne warstwy). */
async function playStages(label) {
  const ms = STAGE_MS[app.anim.speed];
  const names = ['wejście', 'warstwa 1 (128 × ReLU)', 'warstwa 2 (64 × ReLU)', 'wyjście (tanh)'];
  for (let k = 0; k < 4; k++) {
    if (app.anim.step) {
      caption(`${label} · <b>spacja</b>: ${names[k]}`);
      await waitStep();
      await tween(Math.max(ms, 250), (t) => app.viz.setProgress(k + t));
    } else if (ms === 0) {
      app.viz.setProgress(4);
      return;
    } else {
      await tween(ms, (t) => app.viz.setProgress(k + t));
    }
  }
}

// --- ruch AI -------------------------------------------------------------------------

function renderBars(scored, current = -1, chosen = -1) {
  const list = $('bars-list');
  list.innerHTML = '';
  scored.forEach((c, i) => {
    const row = document.createElement('div');
    row.className = `bar-row${i === current ? ' current' : ''}${i === chosen ? ' chosen' : ''}`;
    const shown = c.shown ?? null;
    let fill = '';
    if (shown !== null) {
      const v = Math.max(-1, Math.min(1, shown));
      const w = Math.abs(v) * 50;
      const left = v >= 0 ? 50 : 50 - w;
      fill = `<div class="bar-fill" style="left:${left}%;width:${w}%;background:${v >= 0 ? 'var(--pos)' : 'var(--neg)'}"></div>`;
    }
    row.innerHTML = `<div class="mv">${moveName(c.move)}</div><div class="bar-track">${fill}</div>` +
      `<div class="bar-val">${shown === null ? '' : fmt(shown)}</div>`;
    if (app.ideal && shown !== null) {
      const id = ideal(c.child);
      if (id) {
        const win = -id.v > 0;
        const d = document.createElement('div');
        d.className = `bar-ideal ${win ? 'win' : 'lose'}`;
        d.textContent = `idealnie: ${win ? 'wygrywa' : 'przegrywa'} w ${plies(id.d + 1)}`;
        row.appendChild(d);
      }
    }
    list.appendChild(row);
  });
}

async function aiTurn() {
  app.phase = 'ai';
  const { net, depth } = opponentInfo();
  const s = app.state;
  renderBoard();
  let scored;
  if (depth === 1) {
    scored = netMoveScores(net, s);
    app.lastEvaluated = scored.filter((c) => !c.terminal).length;
  } else {
    const r = searchMoveScores(net, s, depth);
    scored = r.scored;
    app.lastEvaluated = r.evaluated;
  }
  $('search-info').textContent = depth === 1
    ? `sieć oceniła ${app.lastEvaluated} pozycji (po jednej na ruch)`
    : `przeszukiwanie na ${depth} półruchy: sieć oceniła ${app.lastEvaluated} pozycji`;
  scored.forEach((c) => { c.shown = null; });
  renderBars(scored);
  const instant = app.anim.speed === 0 && !app.anim.step;
  for (let i = 0; i < scored.length && !instant; i++) {
    const c = scored[i];
    const label = `Sieć ocenia ruch ${i + 1} z ${scored.length}: ${pieceName(s)} <b>${moveName(c.move)}</b>`;
    caption(label + (depth > 1 ? ` · ocena po przeszukaniu ${depth} półruchów` : ''));
    renderBars(scored, i);
    renderBoard({ targets: [c.move[1]], chosen: null });
    if (c.terminal) {
      app.viz.clear();
      caption(`${label} · ten ruch kończy grę, ocena z reguł: <b>${fmt(c.score)}</b>`);
      await tween(STAGE_MS[app.anim.speed] * 2 || 300, () => {});
    } else {
      app.viz.setTrace(net, net.forwardTrace(Net.encode(c.child)));
      app.viz.setProgress(0);
      await playStages(label);
    }
    c.shown = c.score;
    renderBars(scored, i);
  }
  scored.forEach((c) => { c.shown = c.score; });
  const best = argmaxMove(scored);
  const m = scored[best];
  if (!m.terminal) {
    app.viz.setTrace(net, net.forwardTrace(Net.encode(m.child)));
    app.viz.setProgress(4);
  }
  renderBars(scored, -1, best);
  app.lastScored = scored;
  app.lastChosen = best;
  renderBoard({ chosen: m.move });
  caption(`Wybrany ruch: ${pieceName(s)} <b>${moveName(m.move)}</b>, ocena <b>${fmt(m.score)}</b>`);
  if (!instant) await tween(STAGE_MS[app.anim.speed] * 2, () => {});
  doMove(m.move);
  if (!checkEnd()) {
    app.phase = 'human';
    renderBoard();
    caption(`Twój ruch (${SIDE_NAMES[app.human]}). Kliknij swoją figurę, potem podświetlone pole.`);
  }
}

// --- koniec gry ----------------------------------------------------------------------

function checkEnd() {
  const w = winner(app.state);
  if (w === null) return false;
  app.phase = 'end';
  const reason = app.state.wolf < 4 ? 'wilk doszedł do dolnego wiersza'
    : w === SHEEP ? 'wilk nie ma ruchu' : 'owce nie mają ruchu';
  $('end-title').textContent = w === app.human ? 'Wygrałeś!' : 'Wygrała sieć';
  const verb = winsVerb(w);
  $('end-sub').textContent = `${verb[0].toUpperCase()}${verb.slice(1)}: ${reason}. Partia trwała ${plies(app.plies)}.`;
  const mom = $('end-moments');
  if (app.moments.length) {
    mom.innerHTML = '<p><b>Momenty decydujące</b> (ruchy, którymi oddałeś wygraną):</p><ul>' +
      app.moments.map((x) => `<li>półruch ${x.ply}: ${moveName(x.move)} (przed ruchem wygrana w ${plies(x.before)}, ` +
        `po ruchu przeciwnik wygrywa w ${plies(x.after)})</li>`).join('') + '</ul>';
  } else if (app.solver) {
    const first = app.history.find((h) => h.state.turn === app.human);
    const id = first ? ideal(first.state) : null;
    mom.innerHTML = id && id.v < 0
      ? '<p>Od Twojego pierwszego ruchu pozycja była przegrana przy idealnej grze przeciwnika.</p>'
      : '<p>Nie oddałeś ani razu wygranej pozycji.</p>';
  } else {
    mom.innerHTML = '';
  }
  caption(`Koniec gry: <b>${$('end-title').textContent}</b>`);
  renderBoard();
  setTimeout(() => $('end').classList.remove('hidden'), params.has('test') ? 0 : 700);
  return true;
}

// --- start ---------------------------------------------------------------------------

function startGame(side, opts = {}) {
  const col = Number(opts.col ?? $('opt-col').value);
  const first = opts.first ?? $('opt-first').value;
  app.opponent = opts.opponent ?? $('opt-opponent').value;
  app.human = side;
  app.state = initialState(col, first);
  app.plies = 0;
  app.lastMove = null;
  app.selected = null;
  app.moments = [];
  app.history = [];
  $('start').classList.add('hidden');
  $('end').classList.add('hidden');
  const { label } = opponentInfo();
  $('matchup').textContent = `Ty: ${SIDE_NAMES[side]} · AI: ${label}`;
  $('bars-list').innerHTML = '';
  $('search-info').textContent = '';
  app.lastScored = null;
  app.viz.clear();
  renderArch();
  renderBoard();
  if (app.state.turn === app.human) {
    app.phase = 'human';
    caption(`Twój ruch (${SIDE_NAMES[side]}). Kliknij swoją figurę, potem podświetlone pole.`);
  } else {
    aiTurn();
  }
}

function showStart() {
  app.phase = 'start';
  $('end').classList.add('hidden');
  $('start').classList.remove('hidden');
  caption('Wybierz stronę, żeby zacząć.');
}

// --- tryb architektury ---------------------------------------------------------------

function renderArch() {
  const net = app.nets[app.opponent] || app.nets.rl;
  const d = net.dense;
  const rows = d.map((l, k) => `<tr><td>${k === d.length - 1 ? 'wyjście' : `ukryta ${k + 1}`}</td><td class="n">${l.nOut}</td>` +
    `<td>${net.layers[2 * k + 1].type === 'relu' ? 'ReLU' : 'tanh'}</td><td class="n">${(l.nIn * l.nOut + l.nOut).toLocaleString('pl-PL')}</td></tr>`).join('');
  const depth = net.info.depth;
  const tree = depth > 1 ? `<p><b>Przeszukiwanie na ${depth} półruchy</b>: liście ocenia sieć, wartości zwijamy w górę
    (max po −wartości dziecka).${app.lastEvaluated ? ` Ostatnio sieć oceniła <b>${app.lastEvaluated}</b> pozycji.` : ''}</p>${treeSvg()}`
    : '<p>Sieć RL uczyła się wyłącznie, grając sama ze sobą (TD(λ)), bez żadnej wiedzy o idealnej grze.</p>';
  $('arch-panel').innerHTML = `<h3>Architektura sieci wartości (${app.opponent === 'rl' ? 'sieć RL' : 'sieć nadzorowana'})</h3>
    <div><table><tr><th>warstwa</th><th>rozmiar</th><th>aktywacja</th><th>parametry</th></tr>
    <tr><td>wejście</td><td class="n">65</td><td>32 owce + 32 wilk + 1 strona</td><td class="n">0</td></tr>${rows}
    <tr><th>razem</th><th></th><th></th><th class="n">${net.nParams.toLocaleString('pl-PL')}</th></tr></table></div>
    <div><p>Wyjście <b>V ∈ (−1, 1)</b> to ocena pozycji z perspektywy strony na ruchu. Wybór ruchu: dla każdego legalnego
    ruchu sieć ocenia pozycję po ruchu i wybiera ruch z największym <b>−V</b> (minus, bo po ruchu na ruchu jest przeciwnik).</p>${tree}</div>`;
}

function treeSvg() {
  const W = 460;
  const H = 118;
  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`;
  const lv = [[W / 2], [], [], []];
  for (let a = 0; a < 3; a++) lv[1].push(((a + 0.5) * W) / 3);
  for (let a = 0; a < 6; a++) lv[2].push(((a + 0.5) * W) / 6);
  for (let a = 0; a < 12; a++) lv[3].push(((a + 0.5) * W) / 12);
  const y = [12, 44, 76, 106];
  for (let l = 1; l < 4; l++) {
    lv[l].forEach((x, i) => {
      const p = lv[l - 1][Math.floor(i / (l === 1 ? 3 : 2))];
      s += `<line x1="${p}" y1="${y[l - 1]}" x2="${x}" y2="${y[l]}" stroke="#5c6b80" stroke-width="1.5"/>`;
    });
  }
  lv.forEach((xs, l) => xs.forEach((x) => {
    s += `<circle cx="${x}" cy="${y[l]}" r="${l === 3 ? 7 : 8}" fill="${l === 3 ? '#ffd43b' : l % 2 ? '#ff6b6b' : '#f8f9fa'}"/>`;
  }));
  s += '</svg>';
  return s;
}

function setArch(on) {
  app.arch = on;
  $('btn-arch').classList.toggle('on', on);
  $('arch-panel').classList.toggle('hidden', !on);
  $('bars').classList.toggle('hidden', on);
  renderArch();
  app.viz.setArchitecture(on);
}

// --- sterowanie ----------------------------------------------------------------------

function toggle(btn, key) {
  app.anim[key] = !app.anim[key];
  $(btn).classList.toggle('on', app.anim[key]);
}

function bindControls() {
  $('play-wolf').addEventListener('click', () => startGame(WOLF));
  $('play-sheep').addEventListener('click', () => startGame(SHEEP));
  $('again').addEventListener('click', showStart);
  $('btn-new').addEventListener('click', showStart);
  $('speed').addEventListener('change', (e) => { app.anim.speed = Number(e.target.value); });
  $('btn-pause').addEventListener('click', () => toggle('btn-pause', 'paused'));
  $('btn-step').addEventListener('click', () => toggle('btn-step', 'step'));
  $('btn-ideal').addEventListener('click', () => {
    app.ideal = !app.ideal;
    $('btn-ideal').classList.toggle('on', app.ideal);
    renderBoard();
    if (app.lastScored) renderBars(app.lastScored, -1, app.lastChosen);
  });
  $('btn-arch').addEventListener('click', () => setArch(!app.arch));
  $('btn-reset').addEventListener('click', () => app.viz.resetView());
  $('btn-full').addEventListener('click', fullscreen);
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT') return;
    const k = e.key.toLowerCase();
    if (k === ' ') {
      e.preventDefault();
      const w = app.anim.waiters.shift();
      if (w) w();
      else toggle('btn-pause', 'paused');
    } else if (k === 'f') fullscreen();
    else if (k === 'a') setArch(!app.arch);
    else if (k === 'p') toggle('btn-pause', 'paused');
    else if (k === 'k') toggle('btn-step', 'step');
    else if (k === 'i') $('btn-ideal').click();
    else if (k === 'r') app.viz.resetView();
    else if (k === 'n') showStart();
    else if (k === '+' || k === '=') setSpeed(app.anim.speed + 1);
    else if (k === '-') setSpeed(app.anim.speed - 1);
  });
}

function setSpeed(v) {
  app.anim.speed = Math.max(0, Math.min(4, v));
  $('speed').value = String(app.anim.speed);
}

function fullscreen() {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
  else document.exitFullscreen?.();
}

// --- start aplikacji -----------------------------------------------------------------

async function main() {
  buildBoard();
  await load();
  if (params.has('selftest')) {
    $('start').classList.add('hidden');
    $('selftest').classList.remove('hidden');
    const tv = await loadJSON('testvectors.json');
    const t0 = performance.now();
    const res = runSelftest(tv, app.nets.rl, app.nets.sup, app.solver);
    res.seconds = (performance.now() - t0) / 1000;
    $('selftest-out').textContent = `${res.ok ? 'OK' : 'BŁĄD'}\n${JSON.stringify(res, null, 1)}`;
    document.title = res.ok ? 'SELFTEST OK' : 'SELFTEST BŁĄD';
    window.__selftest = res;
    return;
  }
  app.viz = new NetViz($('viz'), $('labels'));
  bindControls();
  renderArch();
  $('loading').classList.add('hidden');
  if (params.has('test')) {
    window.__app = {
      start: (side, opts) => startGame(side, opts), click: onSquare, setSpeed, setArch, app,
      legal: () => legalMoves(app.state), fps: (ms) => app.viz.fps(ms), phase: () => app.phase,
      state: () => app.state, terminal: () => isTerminal(app.state), coords,
    };
  }
}

main();
