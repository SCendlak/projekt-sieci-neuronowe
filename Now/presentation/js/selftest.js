// Test zgodności JS z Pythonem na wektorach z scripts/export_web.py.
// Używany przez stronę (?selftest) i przez presentation/selftest.mjs (node).

import { legalMoves, winner, isTerminal, stateIndex } from './game.js';
import { argmaxMove } from './net.js';
import { searchMoveScores } from './search.js';
import { stateFromIndex, parentsOf, positionType, solvedMoves } from './graph.js';
import { apply } from './game.js';

export const TOLERANCE = 1e-6;
export const TIE_TOLERANCE = 1e-9;

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

const N_STATES = 2301440;
const decodeLog = (q) => (q === 0 ? 0 : 10 ** ((q - 1) / 1000));

/**
 * ``treeBytes`` (opcjonalnie, presentation/data/tree.bin): sprawdza też ruch sieci RL zapisany w drzewie ruchów
 * (z Pythona) i spójność liczby partii: rodzic ≈ suma dzieci (kod log10 ma krok 0,23%, tolerancja 0,3%).
 */
export function runSelftest(tv, rl, sup, solverBytes = null, treeBytes = null) {
  const res = { vectors: tv.vectors.length, moves: 0, terminal: 0, rl_v: 0, sup_v: 0, rl_move: 0, sup_move: 0,
    solver: 0, unrank: 0, parents: 0, type: 0, ideal_move: 0, tree_rl: 0, tree_games: 0, tree_checked: 0, maxDiff: 0, failures: [] };
  const fail = (kind, v, extra) => {
    res[kind]++;
    if (res.failures.length < 10) res.failures.push({ kind, index: v.index, ...extra });
  };
  for (const v of tv.vectors) {
    const s = { sheep: v.sheep >>> 0, wolf: v.wolf, turn: v.turn };
    const moves = legalMoves(s);
    if (!same(stateFromIndex(v.index), s)) fail('unrank', v, {});
    for (const m of moves) {
      const back = parentsOf(apply(s, m)).map((p) => stateIndex(p));
      if (!back.includes(stateIndex(s))) fail('parents', v, { move: m });
    }
    if (!same(moves, v.moves)) fail('moves', v, { js: moves, py: v.moves });
    const w = winner(s);
    if (isTerminal(s) !== v.terminal || (w === null ? -1 : w) !== v.winner) fail('terminal', v, { js: w });
    for (const [net, key] of [[rl, 'rl_v'], [sup, 'sup_v']]) {
      const d = Math.abs(net.value(s) - v[key]);
      res.maxDiff = Math.max(res.maxDiff, d);
      if (!(d <= TOLERANCE)) fail(key, v, { diff: d });
    }
    if (!v.terminal) {
      for (const [net, depth, key] of [[rl, tv.rl_depth, 'rl_move'], [sup, tv.sup_depth, 'sup_move']]) {
        const { scored } = searchMoveScores(net, s, depth);
        const best = scored[argmaxMove(scored)];
        const py = scored.find((x) => same(x.move, v[key]));
        // remis: ruch z Pythona ma w JS ocenę równą najlepszej (z dokładnością do zaokrągleń)
        const tie = py && best.score - py.score <= TIE_TOLERANCE;
        if (!same(best.move, v[key]) && !tie) fail(key, v, { js: best.move, py: v[key] });
      }
    }
    if (solverBytes && solverBytes[stateIndex(s)] !== v.solver) fail('solver', v, { js: solverBytes[stateIndex(s)] });
    if (treeBytes && !v.terminal && solverBytes && solverBytes[stateIndex(s)] !== 0) {
      const i = stateIndex(s);
      const tot = new Uint16Array(treeBytes.buffer, treeBytes.byteOffset, N_STATES);
      const k = treeBytes[4 * N_STATES + i];
      if (tot[i] > 0) { // pozycja osiągalna
        res.tree_checked++;
        if (k === 255 || !same(moves[k], v.rl_move)) fail('tree_rl', v, { js: k === 255 ? null : moves[k], py: v.rl_move });
        const sum = moves.reduce((a, m) => a + decodeLog(tot[stateIndex(apply(s, m))]), 0);
        if (Math.abs(sum / decodeLog(tot[i]) - 1) > 3e-3) fail('tree_games', v, { parent: decodeLog(tot[i]), sum });
      }
    }
    if (solverBytes && v.type !== undefined) {
      const t = positionType(s, solverBytes);
      if (t !== v.type) fail('type', v, { js: t, py: v.type });
      if (!v.terminal) {
        const m = solvedMoves(s, solverBytes).ideal.m;
        if (!same(m, v.ideal_move)) fail('ideal_move', v, { js: m, py: v.ideal_move });
      }
    }
  }
  res.ok = ['moves', 'terminal', 'rl_v', 'sup_v', 'rl_move', 'sup_move', 'solver', 'unrank', 'parents', 'type', 'ideal_move',
    'tree_rl', 'tree_games']
    .every((k) => res[k] === 0);
  return res;
}
