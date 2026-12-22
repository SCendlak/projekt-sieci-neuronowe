"""Wilk i owce: reguły gry, reprezentacja bitowa i indeksowanie stanów.

Reguły
------
* Plansza 8×8, gra toczy się tylko na 32 ciemnych polach. Wiersz 0 to dół
  (strona owiec), wiersz 7 to góra. Pole ``(wiersz, kolumna)`` jest ciemne,
  gdy ``wiersz + kolumna`` jest parzyste, więc lewy dolny róg ``(0, 0)`` jest
  ciemny.
* Start: 4 owce na ciemnych polach wiersza 0 (kolumny 0, 2, 4, 6), wilk na
  jednym z ciemnych pól wiersza 7 (kolumny 1, 3, 5, 7). Domyślnie wilk stoi
  w rogu, w kolumnie 7, ale gra przyjmuje każde z czterech pól.
* Owca idzie o jedno pole po skosie do przodu (w stronę wiersza 7). Wilk idzie
  o jedno pole po skosie w dowolną stronę. Nie ma bić i nie wolno wejść na
  zajęte pole.
* Wilk wygrywa, gdy stanie na wierszu 0.
* Strona, która na swoim ruchu nie ma legalnego ruchu, przegrywa. Dla wilka
  to zwykły warunek wygranej owiec (wilk zablokowany). Dla owiec to ta sama
  ogólna reguła: owce bez ruchu przegrywają.
* Domyślnie zaczyna wilk; kto zaczyna, to parametr ``initial_state``.

Gra jest skończona: owce muszą ruszyć się w każdej swojej turze, a każdy ruch
owcy zwiększa sumę wierszy owiec o 1. Ta suma nie przekracza 4·7 = 28, więc
po najwyżej 28 ruchach owiec (57 półruchach) gra musi się skończyć.
Nie ma remisów.

Numeracja pól
-------------
Ciemne pola mają numery 0–31, wierszami od dołu, w każdym wierszu od lewej::

    numer = 4·wiersz + kolumna // 2
    wiersz = numer // 4,  kolumna = 2·(numer % 4) + (wiersz % 2)

W wierszach parzystych ciemne są kolumny 0, 2, 4, 6, w nieparzystych 1, 3, 5, 7.

Stan
----
``State(sheep, wolf, turn)``:

* ``sheep`` – 32-bitowa maska owiec: bit ``i`` ustawiony, gdy na polu ``i``
  stoi owca. Owce są nierozróżnialne, więc maska w pełni opisuje ich ustawienie;
* ``wolf`` – numer pola wilka (0–31);
* ``turn`` – strona na ruchu: ``WOLF = 0`` albo ``SHEEP = 1``.

Ruch to para ``(skąd, dokąd)`` numerów pól, dla obu stron.

Indeks stanu
------------
Każdy stan ma numer w tablicy rozwiązania::

    indeks = (wilk · C(32,4) + k(owce)) · 2 + strona

gdzie ``k(owce)`` to numer 4-elementowego zbioru pól owiec
w kombinatorycznym systemie liczbowym: dla pól
:math:`p_0 < p_1 < p_2 < p_3`

.. math::
    k = \\binom{p_0}{1} + \\binom{p_1}{2} + \\binom{p_2}{3} + \\binom{p_3}{4},

co jest bijekcją między zbiorami a liczbami 0 … C(32,4) − 1 = 35959.
Razem 32 · 35960 · 2 = 2 301 440 indeksów. Indeksy z wilkiem na polu owcy
odpowiadają pozycjom niemożliwym.
"""

from __future__ import annotations

from itertools import combinations
from math import comb
from typing import NamedTuple

import numpy as np

WOLF, SHEEP = 0, 1
SIDE_NAMES = {WOLF: "wilk", SHEEP: "owce"}
N_SQUARES = 32
N_SHEEP = 4
N_COMB = comb(N_SQUARES, N_SHEEP)  # 35960
N_STATES = N_SQUARES * N_COMB * 2  # 2 301 440
WOLF_START_COLUMNS = (1, 3, 5, 7)
DEFAULT_WOLF_START = 7

Move = tuple[int, int]


class State(NamedTuple):
    sheep: int
    wolf: int
    turn: int


# ---------------------------------------------------------------------------
# Pola i sąsiedzi
# ---------------------------------------------------------------------------


def square(row: int, col: int) -> int:
    """Numer ciemnego pola ``(wiersz, kolumna)``; ``ValueError`` dla jasnego lub spoza planszy."""
    if not (0 <= row < 8 and 0 <= col < 8) or (row + col) % 2:
        raise ValueError(f"({row}, {col}) nie jest ciemnym polem planszy")
    return 4 * row + col // 2


def coords(sq: int) -> tuple[int, int]:
    """``(wiersz, kolumna)`` pola o numerze ``sq``."""
    row = sq // 4
    return row, 2 * (sq % 4) + row % 2


def _neighbours(sq: int, drows: tuple[int, ...]) -> list[int]:
    row, col = coords(sq)
    out = []
    for dr in drows:
        for dc in (-1, 1):
            r, c = row + dr, col + dc
            if 0 <= r < 8 and 0 <= c < 8:
                out.append(square(r, c))
    return out


def _padded(lists: list[list[int]], width: int) -> np.ndarray:
    arr = np.full((len(lists), width), -1, dtype=np.int64)
    for i, lst in enumerate(lists):
        arr[i, : len(lst)] = lst
    return arr


#: Ruchy owcy z każdego pola: do 2 pól (w przód), dopełnione −1.
SHEEP_NB = _padded([_neighbours(s, (1,)) for s in range(N_SQUARES)], 2)
#: Ruchy wilka z każdego pola: do 4 pól, dopełnione −1.
WOLF_NB = _padded([_neighbours(s, (1, -1)) for s in range(N_SQUARES)], 4)
#: Wiersz każdego pola.
ROW = np.arange(N_SQUARES) // 4

START_SHEEP = sum(1 << square(0, c) for c in (0, 2, 4, 6))


# ---------------------------------------------------------------------------
# Reguły na pojedynczym stanie
# ---------------------------------------------------------------------------


def initial_state(wolf_start: int = DEFAULT_WOLF_START, first: str = "wolf") -> State:
    """Pozycja startowa.

    Args:
        wolf_start: kolumna wilka w wierszu 7: 1, 3, 5 albo 7.
        first: kto zaczyna, ``"wolf"`` albo ``"sheep"``.
    """
    if wolf_start not in WOLF_START_COLUMNS:
        raise ValueError(f"Wilk startuje z kolumny 1, 3, 5 albo 7, nie {wolf_start}")
    if first not in ("wolf", "sheep"):
        raise ValueError("first musi być 'wolf' albo 'sheep'")
    return State(START_SHEEP, square(7, wolf_start), WOLF if first == "wolf" else SHEEP)


def sheep_squares(mask: int) -> list[int]:
    """Numery pól owiec (rosnąco)."""
    return [i for i in range(N_SQUARES) if mask >> i & 1]


def _raw_moves(state: State) -> list[Move]:
    sheep, wolf, turn = state
    occupied = sheep | (1 << wolf)
    if turn == WOLF:
        return [(wolf, int(t)) for t in WOLF_NB[wolf] if t >= 0 and not occupied >> int(t) & 1]
    return [
        (s, int(t))
        for s in sheep_squares(sheep)
        for t in SHEEP_NB[s]
        if t >= 0 and not occupied >> int(t) & 1
    ]


def winner(state: State) -> int | None:
    """Zwycięzca (``WOLF`` albo ``SHEEP``) albo ``None``, gdy gra trwa.

    Wilk na wierszu 0 wygrywa; w przeciwnym razie strona na ruchu bez
    legalnego ruchu przegrywa.
    """
    if state.wolf < 4:  # wiersz 0
        return WOLF
    if not _raw_moves(state):
        return 1 - state.turn
    return None


def is_terminal(state: State) -> bool:
    return winner(state) is not None


def legal_moves(state: State) -> list[Move]:
    """Legalne ruchy ``(skąd, dokąd)``; pusta lista w stanie końcowym."""
    if state.wolf < 4:
        return []
    return _raw_moves(state)


def apply(state: State, move: Move) -> State:
    """Stan po ruchu strony na ruchu. Nie sprawdza legalności (patrz ``legal_moves``)."""
    src, dst = move
    if state.turn == WOLF:
        return State(state.sheep, dst, SHEEP)
    return State(state.sheep & ~(1 << src) | (1 << dst), state.wolf, WOLF)


def sheep_progress(mask: int) -> int:
    """Suma wierszy owiec, od 0 (start) do 28. Każdy ruch owcy zwiększa ją o 1."""
    return sum(s // 4 for s in sheep_squares(mask))


# ---------------------------------------------------------------------------
# Rysowanie
# ---------------------------------------------------------------------------

LIGHT, EMPTY_DARK, SHEEP_PIECE, WOLF_PIECE = -1, 0, 1, 2


def to_board(state: State) -> np.ndarray:
    """Plansza 8×8 do rysowania: ``board[wiersz, kolumna]``, wiersz 0 na dole.

    Wartości: ``-1`` pole jasne, ``0`` puste ciemne, ``1`` owca, ``2`` wilk.
    Przy ``imshow`` używaj ``origin="lower"``.
    """
    board = np.full((8, 8), LIGHT, dtype=np.int8)
    for sq in range(N_SQUARES):
        board[coords(sq)] = EMPTY_DARK
    for sq in sheep_squares(state.sheep):
        board[coords(sq)] = SHEEP_PIECE
    board[coords(state.wolf)] = WOLF_PIECE
    return board


def render(state: State) -> str:
    """Plansza jako tekst (wiersz 7 u góry): ``W`` wilk, ``o`` owca, ``.`` puste ciemne pole."""
    chars = {LIGHT: " ", EMPTY_DARK: ".", SHEEP_PIECE: "o", WOLF_PIECE: "W"}
    board = to_board(state)
    lines = [f"{r} " + " ".join(chars[int(v)] for v in board[r]) for r in range(7, -1, -1)]
    lines.append("  " + " ".join(str(c) for c in range(8)))
    lines.append(f"na ruchu: {SIDE_NAMES[state.turn]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Kombinatoryczny system liczbowy i indeks stanu
# ---------------------------------------------------------------------------

#: BINOM[n, k] = C(n, k) dla n < 32, k ≤ 4.
BINOM = np.array([[comb(n, k) for k in range(N_SHEEP + 1)] for n in range(N_SQUARES)], dtype=np.int64)


def comb_index_from_positions(pos: np.ndarray) -> np.ndarray:
    """Numery zbiorów dla tablicy pól ``(n, 4)`` posortowanych rosnąco w wierszach."""
    pos = np.asarray(pos, dtype=np.int64)
    return sum(BINOM[pos[..., i], i + 1] for i in range(N_SHEEP))


def _build_comb_tables() -> tuple[np.ndarray, np.ndarray]:
    pos = np.array(list(combinations(range(N_SQUARES), N_SHEEP)), dtype=np.int64)
    idx = comb_index_from_positions(pos)
    out = np.empty_like(pos)
    out[idx] = pos
    masks = (np.left_shift(np.int64(1), out)).sum(axis=1)
    return out, masks


#: COMB_POS[k] – posortowane pola owiec zbioru o numerze k, kształt (35960, 4).
#: COMB_MASK[k] – ta sama informacja jako maska bitowa.
COMB_POS, COMB_MASK = _build_comb_tables()
#: Suma wierszy owiec dla każdego zbioru (poziom postępu 0–28).
COMB_PROGRESS = (COMB_POS // 4).sum(axis=1)


def comb_index(mask: int) -> int:
    """Numer zbioru owiec opisanego maską."""
    pos = sheep_squares(mask)
    if len(pos) != N_SHEEP:
        raise ValueError("Maska musi mieć dokładnie 4 owce")
    return int(sum(BINOM[p, i + 1] for i, p in enumerate(pos)))


def state_index(state: State) -> int:
    """Indeks stanu w tablicach rozwiązania: ``(wilk · 35960 + k(owce)) · 2 + strona``."""
    return (state.wolf * N_COMB + comb_index(state.sheep)) * 2 + state.turn


def index_to_state(index: int) -> State:
    """Odwrotność ``state_index``."""
    index = int(index)
    turn = index % 2
    rest = index // 2
    wolf, k = divmod(rest, N_COMB)
    return State(int(COMB_MASK[k]), int(wolf), turn)


def is_possible(state: State) -> bool:
    """Czy pozycja jest możliwa (wilk nie stoi na polu owcy)."""
    return not state.sheep >> state.wolf & 1
