// Aplikacja prezentacyjna: gra człowieka z siecią albo AI kontra AI, animacja sieci przy ruchu AI
// i przewodnik krok po kroku po decyzji sieci.

import {
  WOLF, SHEEP, SIDE_NAMES, coords, square, initialState, legalMoves, apply, winner, isTerminal,
  sheepSquares, stateIndex, moveName, squareName, START_COLUMNS,
} from './game.js';
import { Net, netMoveScores, argmaxMove } from './net.js';
import { searchMoveScores } from './search.js';
import { runSelftest } from './selftest.js';
import { GraphView } from './graph.js';
import { TreeView } from './tree.js';
import { Tour } from './tour.js';
import { PositionEditor, decodePos } from './editor.js';
import { NetViz, fmt } from './viz.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const STAGE_MS = [0, 110, 280, 600, 1200]; // czas jednego etapu (4 etapy na ruch) dla poziomów szybkości
const DEMO_PAUSE_MS = params.has('test') ? 600 : 3500;

// gracze: człowiek, sieci (z animacją) i gracze bez sieci
const PLAYERS = {
  human: { label: 'człowiek' },
  rl: { label: 'sieć RL', net: 'rl' },
  sup: { label: 'sieć nadzorowana + przeszukiwanie', net: 'sup' },
  ideal: { label: 'gracz idealny', info: 'wybiera ruch z rozwiązania gry, bez sieci' },
  random: { label: 'gracz losowy', info: 'wybiera losowy legalny ruch, bez sieci' },
};

const app = {
  nets: {}, solver: null, facts: {}, viz: null, tour: null, state: null, phase: 'start', mode: 'human',
  players: { [WOLF]: 'rl', [SHEEP]: 'human' }, startCol: 7, first: 'wolf', gameId: 0, demo: false,
  stats: { [WOLF]: 0, [SHEEP]: 0 }, selected: null, lastMove: null, plies: 0, moments: [], history: [],
  anim: { paused: false, step: false, speed: 2, waiters: [] }, ideal: false, arch: false,
  lastEvaluated: null, lastScored: null, lastChosen: -1, lastDecision: null,
  seen: new Set(), // indeksy wszystkich pozycji z partii od otwarcia strony (widok grafu)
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
  try { app.facts = await loadJSON('facts.json'); } catch { app.facts = {}; }
  try {
    const r = await fetch('data/solver.bin');
    if (r.ok) app.solver = new Int8Array(await r.arrayBuffer());
  } catch { app.solver = null; }
  if (!app.solver) {
    $('btn-ideal').classList.add('hidden');
    for (const sel of [$('ai-wolf'), $('ai-sheep')]) sel.querySelector('option[value="ideal"]').remove();
  }
}

const netOf = (ptype) => app.nets[PLAYERS[ptype].net];
const depthOf = (ptype) => netOf(ptype).info.depth;
const playerLabel = (ptype) => {
  const p = PLAYERS[ptype];
  return p.net ? `${p.label}${depthOf(ptype) > 1 ? ` (${depthOf(ptype)} półruchy)` : ''}` : p.label;
};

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

/** Pauza i krok tylko kontekstowo: mały pasek przy scenie, gdy AI animuje ruch albo animacja stoi. */
function updateAnimBar() {
  const show = app.phase === 'ai' || app.anim.paused || app.anim.step;
  $('anim-bar').classList.toggle('hidden', !show);
}

function renderBoard(extra = {}) {
  updateAnimBar();
  const s = extra.state || app.state;
  const sheep = new Set(s ? sheepSquares(s.sheep) : []);
  const targets = new Set(extra.targets || []);
  const last = extra.state ? extra.last || null : app.lastMove;
  for (const el of document.querySelectorAll('.cell.dark')) {
    const sq = Number(el.dataset.sq);
    el.classList.toggle('sel', !extra.state && app.selected === sq);
    el.classList.toggle('target', targets.has(sq));
    el.classList.toggle('last', !!last && last.includes(sq));
    el.classList.toggle('chosen', !!extra.chosen && extra.chosen.includes(sq));
    let html = '';
    if (s && sheep.has(sq)) html = '<div class="piece sheep">🐑</div>';
    if (s && s.wolf === sq) html = '<div class="piece wolf">🐺</div>';
    el.innerHTML = html;
  }
  const info = $('turn-info');
  if (!s || app.phase === 'start') { info.textContent = ''; return; }
  const ptype = app.players[s.turn];
  const who = ptype === 'human' ? 'Twój ruch' : `Ruch: ${playerLabel(ptype)}`;
  let txt = `${who} (${SIDE_NAMES[s.turn]}), półruch ${app.plies + 1}`;
  const id = app.ideal ? ideal(s) : null;
  if (id) txt += ` · idealnie: ${s.turn === WOLF ? (id.v > 0 ? 'wilk wygrywa' : 'wilk przegrywa') : (id.v > 0 ? 'owce wygrywają' : 'owce przegrywają')} w ${plies(id.d)}`;
  info.textContent = txt;
}

const caption = (html) => { $('caption').innerHTML = `<span>${html}</span>`; };
const pieceName = (s) => (s.turn === WOLF ? 'wilk' : 'owca');
const sideGen = (side) => (side === WOLF ? 'wilka' : 'owiec');
const plies = (n) => `${n} ${n === 1 ? 'półruch' : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? 'półruchy' : 'półruchów'}`;
const winsVerb = (side) => (side === WOLF ? 'wygrywa wilk' : 'wygrywają owce');

// --- tura człowieka ------------------------------------------------------------------

function humanTargets() {
  if (app.selected === null) return [];
  return legalMoves(app.state).filter((m) => m[0] === app.selected).map((m) => m[1]);
}

function onSquare(sq) {
  if (app.phase !== 'human' || app.tour.active) return;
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
  runLoop(app.gameId);
}

function doMove(m) {
  app.history.push({ state: app.state, move: m });
  app.state = apply(app.state, m);
  app.seen.add(stateIndex(app.state));
  app.lastMove = m;
  app.selected = null;
  app.plies++;
  renderBoard();
}

// --- animacja ------------------------------------------------------------------------

function nextFrame() { return new Promise((r) => requestAnimationFrame(r)); }
const halted = () => app.anim.paused || (app.tour && app.tour.active) || (app.graph && app.graph.active)
  || (app.tree && app.tree.active);

async function waitWhile(cond, gameId) {
  while (cond() && gameId === app.gameId) await nextFrame();
}

/** Animacja przez ``ms``; wstrzymana przy pauzie i w przewodniku; przerywana przy nowej grze. */
async function tween(ms, f, gameId) {
  let elapsed = 0;
  let last = performance.now();
  for (;;) {
    const now = await nextFrame();
    if (gameId !== app.gameId) return false;
    if (!halted()) elapsed += now - last;
    last = now;
    const t = ms > 0 ? Math.min(1, elapsed / ms) : 1;
    f(t);
    if (t >= 1) return true;
  }
}

function waitStep() {
  return new Promise((r) => app.anim.waiters.push(r));
}

/** Etapy animacji przebiegu sieci (0: wejście, 1 do 3: kolejne warstwy). */
async function playStages(label, gameId) {
  const ms = STAGE_MS[app.anim.speed];
  const names = ['wejście', 'warstwa 1 (128 × ReLU)', 'warstwa 2 (64 × ReLU)', 'wyjście (tanh)'];
  for (let k = 0; k < 4; k++) {
    if (gameId !== app.gameId) return false;
    if (app.anim.step) {
      caption(`${label} · <b>spacja</b>: ${names[k]}`);
      await waitStep();
      if (!(await tween(Math.max(ms, 250), (t) => app.viz.setProgress(k + t), gameId))) return false;
    } else if (ms === 0) {
      app.viz.setProgress(4);
      return true;
    } else if (!(await tween(ms, (t) => app.viz.setProgress(k + t), gameId))) return false;
  }
  return true;
}

// --- oceny ruchów --------------------------------------------------------------------

function renderBars(scored, current = -1, chosen = -1, showIdeal = app.ideal) {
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
    if ((showIdeal && shown !== null) || c.forceIdeal) {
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

/** Decyzja sieci w pozycji ``s``: oceny wszystkich ruchów i indeks wybranego. */
function netDecision(ptype, s) {
  const net = netOf(ptype);
  const depth = depthOf(ptype);
  let scored;
  let evaluated;
  if (depth === 1) {
    scored = netMoveScores(net, s);
    evaluated = scored.filter((c) => !c.terminal).length;
  } else {
    ({ scored, evaluated } = searchMoveScores(net, s, depth));
  }
  return { ptype, net, depth, state: s, scored, evaluated, best: argmaxMove(scored) };
}

function idealChoice(s) {
  const moves = legalMoves(s).map((m) => {
    const c = app.solver[stateIndex(apply(s, m))];
    return { m, v: -Math.sign(c), d: Math.abs(c) };
  });
  const win = moves.filter((x) => x.v > 0);
  const longest = Math.max(...moves.map((x) => x.d));
  const pool = win.length ? win : moves.filter((x) => x.d === longest);
  return pool[Math.floor(Math.random() * pool.length)].m;
}

// --- ruch AI -------------------------------------------------------------------------

async function aiTurn(ptype, gameId) {
  app.phase = 'ai';
  const s = app.state;
  const who = `Ruch ${sideGen(s.turn)} (${playerLabel(ptype)})`;
  renderBoard();
  if (!PLAYERS[ptype].net) {
    // gracz idealny albo losowy: bez sieci i bez animacji
    const m = ptype === 'ideal' ? idealChoice(s) : legalMoves(s)[Math.floor(Math.random() * legalMoves(s).length)];
    const scored = legalMoves(s).map((mv) => ({ move: mv, child: apply(s, mv), shown: null, forceIdeal: ptype === 'ideal' }));
    const chosen = scored.findIndex((c) => c.move[0] === m[0] && c.move[1] === m[1]);
    $('search-info').textContent = `${PLAYERS[ptype].label}: ${PLAYERS[ptype].info}`;
    renderBars(scored, -1, chosen);
    app.viz.clear();
    caption(`${who}: ${PLAYERS[ptype].info}. Wybrany ruch: <b>${moveName(m)}</b>`);
    renderBoard({ chosen: m });
    if (STAGE_MS[app.anim.speed] && !(await tween(STAGE_MS[app.anim.speed] * 3, () => {}, gameId))) return;
    doMove(m);
    return;
  }
  const dec = netDecision(ptype, s);
  const { net, depth, scored } = dec;
  app.lastEvaluated = dec.evaluated;
  $('search-info').textContent = depth === 1
    ? `sieć oceniła ${dec.evaluated} pozycji (po jednej na ruch)`
    : `przeszukiwanie na ${depth} półruchy: sieć oceniła ${dec.evaluated} pozycji`;
  scored.forEach((c) => { c.shown = null; });
  renderBars(scored);
  const instant = app.anim.speed === 0 && !app.anim.step;
  for (let i = 0; i < scored.length && !instant; i++) {
    const c = scored[i];
    const label = `${who}: ocenia ruch ${i + 1} z ${scored.length}: ${pieceName(s)} <b>${moveName(c.move)}</b>`;
    caption(label + (depth > 1 ? ` · ocena po przeszukaniu ${depth} półruchów` : ''));
    renderBars(scored, i);
    renderBoard({ targets: [c.move[1]] });
    if (c.terminal) {
      app.viz.clear();
      caption(`${label} · ten ruch kończy grę, ocena z reguł: <b>${fmt(c.score)}</b>`);
      if (!(await tween(STAGE_MS[app.anim.speed] * 2 || 300, () => {}, gameId))) return;
    } else {
      app.viz.setTrace(net, net.forwardTrace(Net.encode(c.child)));
      app.viz.setProgress(0);
      if (!(await playStages(label, gameId))) return;
    }
    c.shown = c.score;
    renderBars(scored, i);
  }
  scored.forEach((c) => { c.shown = c.score; });
  const m = scored[dec.best];
  if (!m.terminal) {
    app.viz.setTrace(net, net.forwardTrace(Net.encode(m.child)));
    app.viz.setProgress(4);
  }
  renderBars(scored, -1, dec.best);
  app.lastScored = scored;
  app.lastChosen = dec.best;
  app.lastDecision = dec;
  renderBoard({ chosen: m.move });
  caption(`${who}: wybrany ruch ${pieceName(s)} <b>${moveName(m.move)}</b>, ocena <b>${fmt(m.score)}</b>`);
  if (!instant && !(await tween(STAGE_MS[app.anim.speed] * 2, () => {}, gameId))) return;
  doMove(m.move);
}

/** Pętla partii: ruchy AI po kolei, dopóki na ruchu nie jest człowiek albo gra się nie skończy. */
async function runLoop(gameId) {
  while (gameId === app.gameId && !checkEnd()) {
    const ptype = app.players[app.state.turn];
    if (ptype === 'human') {
      app.phase = 'human';
      renderBoard();
      caption(`Twój ruch (${SIDE_NAMES[app.state.turn]}). Kliknij swoją figurę, potem podświetlone pole.`);
      return;
    }
    await waitWhile(halted, gameId);
    if (gameId !== app.gameId) return;
    await aiTurn(ptype, gameId);
    await nextFrame();
  }
}

// --- koniec gry ----------------------------------------------------------------------

function checkEnd() {
  const w = winner(app.state);
  if (w === null) return false;
  if (app.phase === 'end') return true;
  app.phase = 'end';
  const reason = app.state.wolf < 4 ? 'wilk doszedł do dolnego wiersza'
    : w === SHEEP ? 'wilk nie ma ruchu' : 'owce nie mają ruchu';
  const verb = winsVerb(w);
  const mom = $('end-moments');
  if (app.mode === 'aivai') {
    app.stats[w]++;
    $('end-title').textContent = `${w === WOLF ? 'Wygrał wilk' : 'Wygrały owce'} (${playerLabel(app.players[w])})`;
    mom.innerHTML = `<p>Wynik od uruchomienia: wilk ${app.stats[WOLF]}, owce ${app.stats[SHEEP]}.</p>` +
      (app.demo ? '<p class="demo-next">Następna partia za chwilę… (D wyłącza demo)</p>' : '');
    updateMatchup();
  } else {
    $('end-title').textContent = app.players[w] === 'human' ? 'Wygrałeś!' : 'Wygrała sieć';
    if (app.moments.length) {
      mom.innerHTML = '<p><b>Momenty decydujące</b> (ruchy, którymi oddałeś wygraną):</p><ul>' +
        app.moments.map((x) => `<li>półruch ${x.ply}: ${moveName(x.move)} (przed ruchem wygrana w ${plies(x.before)}, ` +
          `po ruchu przeciwnik wygrywa w ${plies(x.after)})</li>`).join('') + '</ul>';
    } else if (app.solver) {
      const human = app.players[WOLF] === 'human' ? WOLF : SHEEP;
      const first = app.history.find((h) => h.state.turn === human);
      const id = first ? ideal(first.state) : null;
      mom.innerHTML = id && id.v < 0
        ? '<p>Od Twojego pierwszego ruchu pozycja była przegrana przy idealnej grze przeciwnika.</p>'
        : '<p>Nie oddałeś ani razu wygranej pozycji.</p>';
    } else mom.innerHTML = '';
  }
  $('end-sub').textContent = `${verb[0].toUpperCase()}${verb.slice(1)}: ${reason}. Partia trwała ${plies(app.plies)}.`;
  caption(`Koniec gry: <b>${$('end-title').textContent}</b>`);
  renderBoard();
  const gameId = app.gameId;
  setTimeout(() => { if (gameId === app.gameId) $('end').classList.remove('hidden'); }, params.has('test') ? 0 : 700);
  if (app.mode === 'aivai' && app.demo) demoNext(gameId);
  return true;
}

async function demoNext(gameId) {
  const t0 = performance.now();
  while (gameId === app.gameId && (performance.now() - t0 < DEMO_PAUSE_MS || halted())) await nextFrame();
  if (gameId !== app.gameId || !app.demo) return;
  const col = START_COLUMNS[Math.floor(Math.random() * START_COLUMNS.length)];
  startGame({ mode: 'aivai', wolf: app.players[WOLF], sheep: app.players[SHEEP], col, first: app.first });
}

// --- start ---------------------------------------------------------------------------

function updateMatchup() {
  const txt = app.mode === 'aivai'
    ? `AI kontra AI: wilk: ${playerLabel(app.players[WOLF])} · owce: ${playerLabel(app.players[SHEEP])}` +
      ` · wynik W ${app.stats[WOLF]} : O ${app.stats[SHEEP]}${app.demo ? ' · demo' : ''}`
    : `Ty: ${SIDE_NAMES[app.players[WOLF] === 'human' ? WOLF : SHEEP]} · AI: ${playerLabel(app.players[WOLF] === 'human' ? app.players[SHEEP] : app.players[WOLF])}`;
  $('matchup').textContent = txt;
}

/**
 * Nowa partia. opts: { mode: 'human' | 'aivai', side (dla człowieka), opponent, wolf, sheep, col, first,
 * state (pozycja startowa, np. z drzewa ruchów) }.
 */
function startGame(opts = {}) {
  app.gameId++;
  app.mode = opts.mode || 'human';
  app.startCol = Number(opts.col ?? $('opt-col').value);
  app.first = opts.first ?? $('opt-first').value;
  if (app.mode === 'aivai') {
    app.players = { [WOLF]: opts.wolf ?? $('ai-wolf').value, [SHEEP]: opts.sheep ?? $('ai-sheep').value };
  } else {
    const opp = opts.opponent ?? $('opt-opponent').value;
    app.players = opts.side === WOLF ? { [WOLF]: 'human', [SHEEP]: opp } : { [WOLF]: opp, [SHEEP]: 'human' };
  }
  app.startState = opts.state ?? null; // pozycja z edytora albo drzewa (powtórka partii zaczyna od niej)
  app.state = opts.state ?? initialState(app.startCol, app.first);
  app.seen.add(stateIndex(app.state));
  app.phase = 'play';
  app.plies = 0;
  app.lastMove = null;
  app.selected = null;
  app.moments = [];
  app.history = [];
  app.lastScored = null;
  $('start').classList.add('hidden');
  $('end').classList.add('hidden');
  $('bars-list').innerHTML = '';
  $('search-info').textContent = '';
  app.viz.clear();
  updateMatchup();
  renderArch();
  renderBoard();
  runLoop(app.gameId);
}

function showStart() {
  app.gameId++;
  app.phase = 'start';
  setDemo(false);
  $('end').classList.add('hidden');
  $('start').classList.remove('hidden');
  caption('Wybierz stronę albo tryb AI kontra AI.');
}

function setDemo(on) {
  app.demo = on;
  $('btn-demo').classList.toggle('on', on);
  updateMatchup();
}

function toggleDemo() {
  if (app.demo) { setDemo(false); return; }
  setDemo(true);
  if (app.mode !== 'aivai' || app.phase === 'start' || app.phase === 'end') {
    const col = START_COLUMNS[Math.floor(Math.random() * START_COLUMNS.length)];
    startGame({ mode: 'aivai', col });
  }
}

// --- statyczny widok architektury (Shift+A) ------------------------------------------

function currentNet() {
  const ai = [app.players[WOLF], app.players[SHEEP]].find((p) => PLAYERS[p].net);
  return ai || 'rl';
}

function renderArch() {
  const ptype = currentNet();
  const net = netOf(ptype);
  const d = net.dense;
  const rows = d.map((l, k) => `<tr><td>${k === d.length - 1 ? 'wyjście' : `ukryta ${k + 1}`}</td><td class="n">${l.nOut}</td>` +
    `<td>${net.layers[2 * k + 1].type === 'relu' ? 'ReLU' : 'tanh'}</td><td class="n">${(l.nIn * l.nOut + l.nOut).toLocaleString('pl-PL')}</td></tr>`).join('');
  const depth = net.info.depth;
  const tree = depth > 1 ? `<p><b>Przeszukiwanie na ${depth} półruchy</b>: liście ocenia sieć, wartości zwijamy w górę
    (max po −wartości dziecka).${app.lastEvaluated ? ` Ostatnio sieć oceniła <b>${app.lastEvaluated}</b> pozycji.` : ''}</p>${treeSvg()}`
    : '<p>Sieć RL uczyła się wyłącznie, grając sama ze sobą (TD(λ)), bez żadnej wiedzy o idealnej grze.</p>';
  $('arch-panel').innerHTML = `<h3>Architektura sieci wartości (${playerLabel(ptype)})</h3>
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
  return `${s}</svg>`;
}

function setArch(on) {
  app.arch = on;
  $('arch-panel').classList.toggle('hidden', !on);
  $('bars').classList.toggle('hidden', on);
  renderArch();
  app.viz.setArchitecture(on);
}

// --- przewodnik ----------------------------------------------------------------------

/** Decyzja do omówienia: ostatnia decyzja sieci albo decyzja dla bieżącej pozycji. */
function tourDecision() {
  if (app.lastDecision) return app.lastDecision;
  let s = app.state;
  if (!s || isTerminal(s)) s = app.history.length ? app.history[app.history.length - 1].state : initialState(7, 'wolf');
  const own = app.players[s.turn];
  return netDecision(PLAYERS[own]?.net ? own : currentNet(), s);
}

function tourData(dec) {
  const s = dec.state;
  const c = dec.scored[dec.best];
  const trace = dec.net.forwardTrace(Net.encode(c.child));
  app.viz.setTrace(dec.net, trace);
  const order = dec.scored.map((x, i) => i).sort((a, b) => dec.scored[b].score - dec.scored[a].score);
  const second = order.length > 1 ? dec.scored[order[1]] : null;
  const num = (x) => Math.round(x).toLocaleString('pl-PL').replace(/ /g, ' ');
  let idealInfo = null;
  if (app.solver) {
    const vals = dec.scored.map((x) => { const id = ideal(x.child); return id ? { v: -id.v, d: id.d + 1 } : null; });
    const ch = vals[dec.best];
    if (ch) {
      const nWinning = vals.filter((v) => v && v.v > 0).length;
      idealInfo = { verb: ch.v > 0 ? 'wygrywa' : 'przegrywa', plies: ch.d, nWinning,
        optimal: ch.v > 0 || nWinning === 0 };
    }
  }
  const dense = dec.net.dense;
  const childSide = c.child.turn;
  return {
    side: SIDE_NAMES[s.turn], sideGen: sideGen(s.turn), player: playerLabel(dec.ptype), oppSide: SIDE_NAMES[childSide],
    wolfSq: squareName(s.wolf), sheepSqs: sheepSquares(s.sheep).map(squareName).join(', '),
    nMoves: dec.scored.length, movesList: dec.scored.map((x) => moveName(x.move)).join(', '),
    chosen: moveName(c.move), chosenScore: fmt(c.score), second: second ? moveName(second.move) : null,
    secondScore: second ? fmt(second.score) : null, nSheepOn: sheepSquares(c.child.sheep).length,
    sideBit: childSide === SHEEP ? 1 : 0, sideAfter: SIDE_NAMES[childSide],
    h1Active: trace[1].filter((v) => v > 0).length, h2Active: trace[2].filter((v) => v > 0).length,
    p1: dense[0].nIn * dense[0].nOut + dense[0].nOut, p2: dense[1].nIn * dense[1].nOut + dense[1].nOut,
    p3: dense[2].nIn * dense[2].nOut + dense[2].nOut, pTotal: dec.net.nParams,
    e0: app.viz.edgeList[0].length, e1: app.viz.edgeList[1].length, e2: app.viz.edgeList[2].length,
    v: fmt(trace[3][0]), isSearch: dec.depth > 1, depth: dec.depth, evaluated: dec.evaluated,
    scoresList: order.map((i) => `${moveName(dec.scored[i].move)}: ${fmt(dec.scored[i].score)}`).join('; '),
    ideal: idealInfo, kind: dec.ptype, facts: app.facts, num, fmt, treeSvg: treeSvg(), trace,
  };
}

function openTour() {
  if (app.tour.active) { app.tour.close(); return; }
  if (app.arch) setArch(false);
  const dec = tourDecision();
  app.tourSaved = { viz: app.viz.snapshot(), caption: $('caption').innerHTML, dec };
  $('end').classList.add('hidden');
  $('start').classList.add('hidden');
  const data = tourData(dec);
  app.tourDec = dec;
  app.tourTrace = data.trace;
  caption('<b>Przewodnik</b>: spacja albo → dalej, ← wstecz, Esc wyjście.');
  app.tour.start(data);
  updateTabs();
}

function applyTourStep(step) {
  const dec = app.tourDec;
  const c = dec.scored[dec.best];
  const boardModes = {
    before: { state: dec.state },
    moves: { state: dec.state, targets: dec.scored.map((x) => x.move[1]) },
    child: { state: c.child, last: c.move },
    chosen: { state: dec.state, chosen: c.move },
    after: {},
  };
  renderBoard(boardModes[step.board] || {});
  const scored = dec.scored.map((x) => ({ ...x, shown: step.bars === 'none' ? null : x.score }));
  if (step.bars === 'none') $('bars-list').innerHTML = '';
  else renderBars(scored, -1, step.board === 'chosen' || step.board === 'after' ? dec.best : -1, step.bars === 'ideal');
  $('search-info').textContent = dec.depth === 1 ? `sieć oceniła ${dec.evaluated} pozycji`
    : `przeszukiwanie na ${dec.depth} półruchy: sieć oceniła ${dec.evaluated} pozycji`;
  app.viz.setTrace(dec.net, app.tourTrace);
  app.viz.setProgress(step.scene.progress);
  app.viz.setFocus(step.scene.focus);
}

function closeTour() {
  const sv = app.tourSaved;
  app.viz.restore(sv.viz);
  $('caption').innerHTML = sv.caption;
  renderBoard();
  if (app.lastScored) renderBars(app.lastScored, -1, app.lastChosen);
  else $('bars-list').innerHTML = '';
  if (app.phase === 'start') $('start').classList.remove('hidden');
  if (app.phase === 'end') $('end').classList.remove('hidden');
}

// --- graf gry -----------------------------------------------------------------------

function toggleGraph() {
  if (app.graph.active) { closeGraph(); return; }
  if (app.tour.active) app.tour.close();
  if (app.tree.active) closeTree();
  app.graph.open();
  updateTabs();
}

function closeGraph() {
  app.graph.close();
  app.graph.unload(); // 1,79 mln punktów nie zostaje w pamięci po zamknięciu widoku
  updateTabs();
}

// --- drzewo ruchów ------------------------------------------------------------------

function toggleTree() {
  if (app.tree.active) { closeTree(); return; }
  if (app.tour.active) app.tour.close();
  if (app.graph.active) closeGraph();
  app.tree.open().then(updateTabs);
  updateTabs();
}

function closeTree() {
  app.tree.close();
  updateTabs();
}

/** Strona, za którą gra sieć w bieżącej partii (domyślnie owce). */
function netSide() {
  if (app.mode === 'human' && app.phase !== 'start') return app.players[WOLF] === 'human' ? SHEEP : WOLF;
  if (app.players[SHEEP] === 'rl') return SHEEP;
  if (app.players[WOLF] === 'rl') return WOLF;
  return SHEEP;
}

// --- edytor pozycji -----------------------------------------------------------------

function openEditor(state) {
  if (app.tour.active) app.tour.close();
  if (app.tree.active) closeTree();
  if (app.graph.active) closeGraph();
  setDemo(false);
  app.gameId++; // zatrzymuje autogrę w tle
  $('start').classList.add('hidden');
  $('end').classList.add('hidden');
  app.editor.open(state ?? app.state ?? undefined);
  caption('Edytor pozycji: ustaw wilka i owce, sprawdź, czy sieć zna taką pozycję, i zagraj.');
}

function closeEditor() {
  app.editor.close();
  if (app.phase === 'start' || app.phase === 'end') showStart();
}

function openTreeAt(state) {
  app.editor.close();
  if (app.tour.active) app.tour.close();
  if (app.graph.active) closeGraph();
  app.phase = 'start'; // drzewo pokazuje pozycję z edytora, a nie ścieżkę ostatniej partii
  app.tree.open(state).then(updateTabs);
  updateTabs();
}

function playFrom(state, side) {
  closeTree();
  startGame({ mode: 'human', side, state });
}

// --- zakładki, menu, pomoc -----------------------------------------------------------

function updateTabs() {
  const tour = app.tour && app.tour.active;
  const tree = app.tree && app.tree.active;
  const graph = app.graph && app.graph.active;
  $('tab-game').classList.toggle('on', !tour && !tree && !graph);
  $('btn-arch').classList.toggle('on', !!tour);
  $('btn-tree').classList.toggle('on', !!tree);
  $('btn-graph').classList.toggle('on', !!graph);
}

/** Zakładka „Gra”: zamyka przewodnik, drzewo i graf. */
function showGame() {
  if (app.tour.active) app.tour.close();
  if (app.tree.active) closeTree();
  if (app.graph.active) closeGraph();
  updateTabs();
}

function toggleMenu(force) {
  const on = force ?? $('menu').classList.contains('hidden');
  $('menu').classList.toggle('hidden', !on);
  $('btn-menu').classList.toggle('on', on);
}

function toggleHelp(force) {
  const on = force ?? $('help').classList.contains('hidden');
  $('help').classList.toggle('hidden', !on);
  toggleMenu(false);
}

// --- sterowanie ----------------------------------------------------------------------

function toggle(btn, key) {
  app.anim[key] = !app.anim[key];
  $(btn).classList.toggle('on', app.anim[key]);
  updateAnimBar();
}

function bindControls() {
  $('play-wolf').addEventListener('click', () => startGame({ mode: 'human', side: WOLF }));
  $('play-sheep').addEventListener('click', () => startGame({ mode: 'human', side: SHEEP }));
  $('play-ai').addEventListener('click', () => { setDemo($('opt-demo').checked); startGame({ mode: 'aivai' }); });
  $('play-custom').addEventListener('click', () => openEditor(initialState(Number($('opt-col').value), $('opt-first').value)));
  $('again').addEventListener('click', () => (app.mode === 'aivai'
    ? startGame({ mode: 'aivai', wolf: app.players[WOLF], sheep: app.players[SHEEP], col: app.startCol, first: app.first,
      state: app.startState ?? undefined })
    : showStart()));
  $('btn-new').addEventListener('click', showStart);
  $('speed').addEventListener('change', (e) => { app.anim.speed = Number(e.target.value); });
  $('btn-pause').addEventListener('click', () => toggle('btn-pause', 'paused'));
  $('btn-step').addEventListener('click', () => toggle('btn-step', 'step'));
  $('btn-demo').addEventListener('click', toggleDemo);
  $('btn-ideal').addEventListener('click', () => {
    app.ideal = !app.ideal;
    $('btn-ideal').classList.toggle('on', app.ideal);
    renderBoard();
    if (app.lastScored) renderBars(app.lastScored, -1, app.lastChosen);
  });
  $('btn-arch').addEventListener('click', (e) => {
    if (e.shiftKey) { setArch(!app.arch); return; }
    if (app.tree.active) closeTree();
    if (app.graph.active) closeGraph();
    openTour();
  });
  $('tab-game').addEventListener('click', showGame);
  $('btn-tree').addEventListener('click', toggleTree);
  $('btn-graph').addEventListener('click', toggleGraph);
  $('btn-menu').addEventListener('click', () => toggleMenu());
  $('btn-archview').addEventListener('click', () => { showGame(); setArch(!app.arch); toggleMenu(false); });
  $('btn-reset').addEventListener('click', () => app.viz.resetView());
  $('btn-full').addEventListener('click', fullscreen);
  $('btn-help').addEventListener('click', () => toggleHelp(true));
  $('help-close').addEventListener('click', () => toggleHelp(false));
  document.addEventListener('pointerdown', (e) => {
    if (!$('menu').classList.contains('hidden') && !e.target.closest('#menu') && !e.target.closest('#btn-menu')) toggleMenu(false);
  });
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT' || (e.target.tagName === 'INPUT' && e.target.type !== 'checkbox')) return;
    const k = e.key.toLowerCase();
    if (e.key === '?') { toggleHelp(); return; }
    if (!$('help').classList.contains('hidden') || !$('menu').classList.contains('hidden')) {
      if (e.key === 'Escape') { toggleHelp(false); toggleMenu(false); }
      return;
    }
    if (app.editor.active) {
      if (e.key === 'Escape') closeEditor();
      else if (k === 'f') fullscreen();
      return;
    }
    if (app.tree.active) {
      if (k === 'f') fullscreen();
      else if (k === 'g') toggleGraph();
      else app.tree.key(e);
      return;
    }
    if (app.graph.active) {
      if (k === 'f') fullscreen();
      else if (k === 't') toggleTree();
      else app.graph.key(e);
      return;
    }
    if (app.tour.active) {
      if (k === ' ' || e.key === 'ArrowRight' || e.key === 'Enter') { e.preventDefault(); app.tour.next(); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); app.tour.prev(); }
      else if (e.key === 'Escape' || (k === 'a' && !e.shiftKey)) app.tour.close();
      else if (k === 'f') fullscreen();
      return;
    }
    if (k === ' ') {
      e.preventDefault();
      const w = app.anim.waiters.shift();
      if (w) w();
      else toggle('btn-pause', 'paused');
    } else if (k === 'f') fullscreen();
    else if (k === 'a' && e.shiftKey) setArch(!app.arch);
    else if (k === 'a') openTour();
    else if (k === 'd') toggleDemo();
    else if (k === 'g') toggleGraph();
    else if (k === 't') toggleTree();
    else if (k === 'p') toggle('btn-pause', 'paused');
    else if (k === 'k') toggle('btn-step', 'step');
    else if (k === 'i') $('btn-ideal').click();
    else if (k === 'r') app.viz.resetView();
    else if (k === 'n') showStart();
    else if (k === 'e') openEditor();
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
    let tree = null;
    try { const r = await fetch('data/tree.bin'); if (r.ok) tree = new Uint8Array(await r.arrayBuffer()); } catch { tree = null; }
    const res = runSelftest(tv, app.nets.rl, app.nets.sup, app.solver, tree);
    res.seconds = (performance.now() - t0) / 1000;
    $('selftest-out').textContent = `${res.ok ? 'OK' : 'BŁĄD'}\n${JSON.stringify(res, null, 1)}`;
    document.title = res.ok ? 'SELFTEST OK' : 'SELFTEST BŁĄD';
    window.__selftest = res;
    return;
  }
  app.viz = new NetViz($('viz'), $('labels'));
  app.tour = new Tour({ applyStep: applyTourStep, onClose: () => { closeTour(); updateTabs(); } });
  app.graph = new GraphView({
    solver: () => app.solver,
    gameStates: () => [...app.history.map((h) => h.state), app.state].filter(Boolean),
    sessionStates: () => app.seen,
    rlMove: (s) => { const sc = netMoveScores(app.nets.rl, s); return sc[argmaxMove(sc)].move; },
    close: closeGraph,
  });
  app.tree = new TreeView({
    solver: () => app.solver,
    rlMove: (s) => { const sc = netMoveScores(app.nets.rl, s); return sc[argmaxMove(sc)].move; },
    netScore: (s, m) => {
      const child = apply(s, m);
      if (isTerminal(child)) return winner(child) === s.turn ? 1 : -1;
      return -app.nets.rl.value(child);
    },
    gameStates: () => (app.phase === 'start' ? [] : [...app.history.map((h) => h.state), app.state].filter(Boolean)),
    netSide,
    playFrom,
    close: closeTree,
  });
  app.editor = new PositionEditor({
    solver: () => app.solver,
    play: (s, side) => { app.editor.close(); startGame({ mode: 'human', side, state: s }); },
    playAI: (s) => { app.editor.close(); setDemo(false); startGame({ mode: 'aivai', state: s }); },
    openTree: openTreeAt,
    close: closeEditor,
  });
  bindControls();
  renderArch();
  $('loading').classList.add('hidden');
  if (params.has('demo')) toggleDemo();
  if (params.has('pos')) {
    const s = decodePos(params.get('pos'));
    if (s) openEditor(s);
  }
  if (params.has('test')) {
    window.__app = {
      start: (side, opts = {}) => startGame({ mode: 'human', side, ...opts }),
      startAI: (opts = {}) => { setDemo(!!opts.demo); startGame({ mode: 'aivai', ...opts }); },
      click: onSquare, setSpeed, setArch, setDemo, app,
      legal: () => legalMoves(app.state), fps: (ms) => app.viz.fps(ms), phase: () => app.phase,
      state: () => app.state, terminal: () => isTerminal(app.state), coords, stats: () => ({ ...app.stats }),
      graph: {
        open: async () => { if (!app.graph.active) toggleGraph(); while (!app.graph.loaded) await nextFrame(); },
        view: () => app.graph, level: (l) => app.graph.setLevel(l), fps: (ms) => app.graph.fps(ms),
        zoom: (f) => app.graph.zoomAt((app.graph.W - 400) / 2, app.graph.H / 2, f),
        bench: (n) => app.graph.bench(n),
      },
      tree: {
        open: async () => { if (!app.tree.active) toggleTree(); while (!app.tree.loaded) await nextFrame(); },
        view: () => app.tree, fps: (ms) => app.tree.fps(ms),
      },
      menu: toggleMenu, help: toggleHelp, index: stateIndex,
      editor: { open: openEditor, view: () => app.editor, close: closeEditor },
      tour: { open: openTour, next: () => app.tour.next(), prev: () => app.tour.prev(), close: () => app.tour.close(),
        step: () => app.tour.i, count: () => app.tour.steps.length, active: () => app.tour.active },
    };
  }
}

main();
