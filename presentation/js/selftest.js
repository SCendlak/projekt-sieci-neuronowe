// Test zgodności JS z Pythonem na wektorach z scripts/export_web.py.
// Używany przez stronę (?selftest) i przez presentation/selftest.mjs (node).

import { legalMoves, winner, isTerminal, stateIndex } from './game.js';
import { argmaxMove } from './net.js';
import { searchMoveScores } from './search.js';

export const TOLERANCE = 1e-6;

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

export function runSelftest(tv, rl, sup, solverBytes = null) {
  const res = { vectors: tv.vectors.length, moves: 0, terminal: 0, rl_v: 0, sup_v: 0, rl_move: 0, sup_move: 0,
    solver: 0, maxDiff: 0, failures: [] };
  const fail = (kind, v, extra) => {
    res[kind]++;
    if (res.failures.length < 10) res.failures.push({ kind, index: v.index, ...extra });
  };
  for (const v of tv.vectors) {
    const s = { sheep: v.sheep >>> 0, wolf: v.wolf, turn: v.turn };
    const moves = legalMoves(s);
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
        const m = scored[argmaxMove(scored)].move;
        if (!same(m, v[key])) fail(key, v, { js: m, py: v[key] });
      }
    }
    if (solverBytes && solverBytes[stateIndex(s)] !== v.solver) fail('solver', v, { js: solverBytes[stateIndex(s)] });
  }
  res.ok = ['moves', 'terminal', 'rl_v', 'sup_v', 'rl_move', 'sup_move', 'solver'].every((k) => res[k] === 0);
  return res;
}
