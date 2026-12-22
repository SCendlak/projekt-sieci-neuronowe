// Reguły gry Wilk i owce, przepisane z src/wilk/wolfsheep.py i ws_value.children.
// Kolejność generowania ruchów jest taka sama jak w Pythonie, bo od niej zależy
// rozstrzyganie remisów ocen (wybierany jest pierwszy ruch o najwyższej ocenie).
//
// Pola: ciemne pola 0..31, numer = 4*wiersz + floor(kolumna/2), wiersz 0 na dole.
// Stan: { sheep: maska 32-bitowa (liczba bez znaku), wolf: pole, turn: 0 wilk / 1 owce }.

export const WOLF = 0;
export const SHEEP = 1;
export const SIDE_NAMES = ['wilk', 'owce'];
export const N_COMB = 35960;
export const START_COLUMNS = [1, 3, 5, 7];

export function coords(sq) {
  const row = sq >> 2;
  return [row, 2 * (sq & 3) + (row & 1)];
}

export function square(row, col) {
  if (row < 0 || row > 7 || col < 0 || col > 7 || (row + col) % 2) return -1;
  return 4 * row + (col >> 1);
}

function neighbours(sq, drows) {
  const [r, c] = coords(sq);
  const out = [];
  for (const dr of drows) for (const dc of [-1, 1]) {
    const s = square(r + dr, c + dc);
    if (s >= 0) out.push(s);
  }
  return out;
}

export const SHEEP_NB = Array.from({ length: 32 }, (_, s) => neighbours(s, [1]));
export const WOLF_NB = Array.from({ length: 32 }, (_, s) => neighbours(s, [1, -1]));

const bit = (mask, sq) => (mask >>> sq) & 1;

export function sheepSquares(mask) {
  const out = [];
  for (let i = 0; i < 32; i++) if (bit(mask, i)) out.push(i);
  return out;
}

export function initialState(wolfColumn = 7, first = 'wolf') {
  let sheep = 0;
  for (const c of [0, 2, 4, 6]) sheep |= 1 << square(0, c);
  return { sheep: sheep >>> 0, wolf: square(7, wolfColumn), turn: first === 'wolf' ? WOLF : SHEEP };
}

function rawMoves(s) {
  const occupied = (s.sheep | (1 << s.wolf)) >>> 0;
  const moves = [];
  if (s.turn === WOLF) {
    for (const t of WOLF_NB[s.wolf]) if (!bit(occupied, t)) moves.push([s.wolf, t]);
  } else {
    // owce rosnąco po polu, dla każdej najpierw ruch w lewo, potem w prawo (jak w Pythonie)
    for (const src of sheepSquares(s.sheep)) {
      for (const t of SHEEP_NB[src]) if (!bit(occupied, t)) moves.push([src, t]);
    }
  }
  return moves;
}

export function legalMoves(s) {
  if (s.wolf < 4) return [];
  return rawMoves(s);
}

/** Zwycięzca: WOLF, SHEEP albo null, gdy gra trwa. */
export function winner(s) {
  if (s.wolf < 4) return WOLF;
  if (rawMoves(s).length === 0) return 1 - s.turn;
  return null;
}

export const isTerminal = (s) => winner(s) !== null;

export function apply(s, [src, dst]) {
  if (s.turn === WOLF) return { sheep: s.sheep, wolf: dst, turn: SHEEP };
  return { sheep: ((s.sheep & ~(1 << src)) | (1 << dst)) >>> 0, wolf: s.wolf, turn: WOLF };
}

/** Wartość stanu końcowego z perspektywy strony na ruchu (+1 albo -1). */
export function terminalValue(s) {
  return winner(s) === s.turn ? 1 : -1;
}

// --- indeks stanu (kombinatoryczny system liczbowy), do danych z solvera ---

const BINOM = Array.from({ length: 32 }, (_, n) =>
  Array.from({ length: 5 }, (_, k) => {
    let r = 1;
    for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
    return k > n ? 0 : Math.round(r);
  }));

export function combIndex(mask) {
  return sheepSquares(mask).reduce((acc, p, i) => acc + BINOM[p][i + 1], 0);
}

export function stateIndex(s) {
  return (s.wolf * N_COMB + combIndex(s.sheep)) * 2 + s.turn;
}

export function squareName(sq) {
  const [r, c] = coords(sq);
  return 'abcdefgh'[c] + (r + 1);
}

export const moveName = (m) => `${squareName(m[0])}→${squareName(m[1])}`;
