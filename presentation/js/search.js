// Sieć + negamax na d półruchów (jak src/wilk/ws_search.py).
// Stan końcowy na głębokości l: wartość z reguł * (1 + 0,01 * (d - l)), żeby bliższa
// wygrana była lepsza; liście na głębokości d oceniane siecią.

import { legalMoves, apply, isTerminal, terminalValue, stateIndex } from './game.js';

export const TERMINAL_BONUS = 0.01;

export function searchMoveScores(net, s, depth) {
  const cache = new Map(); // ocena sieci dla powtarzających się liści
  let evaluated = 0;

  function negamax(u, k, level) {
    if (isTerminal(u)) return terminalValue(u) * (1 + TERMINAL_BONUS * (depth - level));
    if (k === 0) {
      const key = stateIndex(u);
      if (!cache.has(key)) {
        cache.set(key, net.value(u));
        evaluated++;
      }
      return cache.get(key);
    }
    let best = -Infinity;
    for (const m of legalMoves(u)) {
      const c = apply(u, m);
      const v = negamax(c, k - 1, level + 1);
      const score = c.turn === u.turn ? v : -v;
      if (score > best) best = score;
    }
    return best;
  }

  const scored = legalMoves(s).map((m) => {
    const child = apply(s, m);
    const v = negamax(child, depth - 1, 1);
    return { move: m, child, score: child.turn === s.turn ? v : -v, terminal: isTerminal(child) };
  });
  return { scored, evaluated };
}
