// Sieć wartości w przeglądarce: forward pass 65 → 128 (ReLU) → 64 (ReLU) → 1 (tanh),
// wagi z presentation/data/model_*.json (eksport scripts/export_web.py).

import { WOLF, SHEEP, legalMoves, apply, isTerminal, terminalValue, sheepSquares } from './game.js';

function decodeF64(b64) {
  const bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float64Array(bytes.buffer);
}

export class Net {
  constructor(json) {
    this.info = json;
    this.layers = json.layers.map((l) => (l.type === 'dense'
      ? { type: 'dense', nIn: l.in, nOut: l.out, W: decodeF64(l.W), b: decodeF64(l.b) }
      : { type: l.type }));
    this.dense = this.layers.filter((l) => l.type === 'dense');
    this.nParams = json.n_params;
  }

  /** Kodowanie 65 wejść: 32 owce, 32 one-hot wilka, strona (1 = owce). */
  static encode(s) {
    const x = new Float64Array(65);
    for (const sq of sheepSquares(s.sheep)) x[sq] = 1;
    x[32 + s.wolf] = 1;
    x[64] = s.turn === SHEEP ? 1 : 0;
    return x;
  }

  /** Forward; zwraca wartości po każdej warstwie (wejście, warstwy gęste i aktywacje). */
  forwardTrace(x) {
    const trace = [x];
    let a = x;
    for (const l of this.layers) {
      if (l.type === 'dense') {
        const out = new Float64Array(l.nOut);
        for (let j = 0; j < l.nOut; j++) out[j] = l.b[j];
        for (let i = 0; i < l.nIn; i++) {
          const ai = a[i];
          if (ai === 0) continue;
          const row = i * l.nOut;
          for (let j = 0; j < l.nOut; j++) out[j] += ai * l.W[row + j];
        }
        a = out;
      } else if (l.type === 'relu') {
        a = a.map((v) => (v > 0 ? v : 0));
        trace.push(a);
      } else if (l.type === 'tanh') {
        a = a.map(Math.tanh);
        trace.push(a);
      } else if (l.type === 'sigmoid') {
        a = a.map((v) => 1 / (1 + Math.exp(-v)));
        trace.push(a);
      }
    }
    return trace; // [wejście, po ReLU 1, po ReLU 2, wyjście]
  }

  value(s) {
    const t = this.forwardTrace(Net.encode(s));
    return t[t.length - 1][0];
  }
}

/**
 * Oceny ruchów z jednym krokiem przeszukiwania (jak ws_value.NetPlayer):
 * ocena ruchu = -V(dziecko), dziecko końcowe oceniane regułami.
 */
export function netMoveScores(net, s) {
  return legalMoves(s).map((m) => {
    const child = apply(s, m);
    const v = isTerminal(child) ? terminalValue(child) : net.value(child);
    return { move: m, child, score: child.turn === s.turn ? v : -v, terminal: isTerminal(child) };
  });
}

/** Pierwszy ruch o najwyższej ocenie (kolejność jak w Pythonie). */
export function argmaxMove(scored) {
  let best = 0;
  for (let i = 1; i < scored.length; i++) if (scored[i].score > scored[best].score) best = i;
  return best;
}

export { WOLF, SHEEP };
