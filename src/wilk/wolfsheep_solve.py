"""Pełne rozwiązanie gry Wilk i owce (analiza wsteczna) i dostęp do niego.

Dla każdego z 2 301 440 indeksów stanu (patrz ``wolfsheep``) liczymy:

* ``value`` (int8) – wynik przy idealnej grze z perspektywy strony na ruchu:
  ``+1`` wygrywa, ``-1`` przegrywa, ``0`` oznacza pozycję niemożliwą
  (wilk na polu owcy). Remisów nie ma;
* ``depth`` (int16) – liczba półruchów do końca gry przy idealnej grze:
  zwycięzca kończy najszybciej, przegrany broni się najdłużej. Stan końcowy
  ma ``depth = 0``;
* ``reach`` (uint8) – maska bitowa startów, z których stan jest osiągalny.
  Bit ``b = i + 4·z``, gdzie ``i`` to numer kolumny startowej wilka
  w ``WOLF_START_COLUMNS`` (0–3), a ``z = 0``, gdy zaczyna wilk, ``z = 1``,
  gdy zaczynają owce. ``reach > 0`` znaczy: osiągalny z któregokolwiek startu.

Kolejność obliczeń
------------------
Niech :math:`P` będzie sumą wierszy owiec (0–28). Ruch owcy zwiększa
:math:`P` o 1, ruch wilka go nie zmienia. Zatem:

* dzieci stanu „owce na ruchu” na poziomie :math:`P` leżą na poziomie
  :math:`P + 1` (wilk na ruchu);
* dzieci stanu „wilk na ruchu” na poziomie :math:`P` to stany „owce na ruchu”
  na tym samym poziomie :math:`P`.

Przechodząc poziomy od 28 w dół i w każdym poziomie licząc najpierw stany
„owce na ruchu”, a potem „wilk na ruchu”, zawsze znamy już wartości dzieci.
To dowodzi też braku cykli. Wewnątrz poziomu wszystkie stany liczymy naraz,
operacjami na tablicach NumPy, bez rekursji.

Wartość i głębokość (negamax):

.. math::
    v(s) = \\max_{m} \\bigl(-v(s \\oplus m)\\bigr), \\qquad
    d(s) = \\begin{cases}
        1 + \\min\\{d(c) : v(c) = -1\\} & v(s) = +1 \\\\
        1 + \\max_c d(c) & v(s) = -1
    \\end{cases}

Osiągalność liczymy w przód, poziomami od 0 w górę, w odwrotnej kolejności
(w poziomie najpierw „wilk na ruchu”, potem „owce na ruchu”).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import wolfsheep as ws

#: Katalog wyników: zmienna środowiskowa ``WILK_DATA`` albo ``data/`` w katalogu projektu.
DATA_DIR = Path(os.environ.get("WILK_DATA", Path(__file__).resolve().parents[2] / "data"))
SOLUTION_PATH = DATA_DIR / "wo_solution.npz"

START_BITS = {
    (col, first): i + 4 * z for z, first in enumerate(("wolf", "sheep")) for i, col in enumerate(ws.WOLF_START_COLUMNS)
}

_W = np.arange(ws.N_SQUARES)


def _sheep_move_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dla każdego zbioru owiec 8 możliwych ruchów (4 owce × 2 kierunki).

    Returns:
        ``child`` – numer zbioru po ruchu albo −1 (poza planszą lub na inną owcę),
        ``src``, ``dst`` – pola ruchu. Kształt każdej tablicy: ``(35960, 8)``.
        Kolizji z wilkiem nie da się tu sprawdzić, bo zależy od jego pola.
    """
    pos = ws.COMB_POS
    n = len(pos)
    child = np.full((n, 8), -1, dtype=np.int64)
    src = np.zeros((n, 8), dtype=np.int64)
    dst = np.full((n, 8), -1, dtype=np.int64)
    for i in range(ws.N_SHEEP):
        for d in range(2):
            k = 2 * i + d
            t = ws.SHEEP_NB[pos[:, i], d]
            on_sheep = (pos == t[:, None]).any(axis=1)
            ok = (t >= 0) & ~on_sheep
            new = pos.copy()
            new[:, i] = np.where(ok, t, pos[:, i])
            new.sort(axis=1)
            child[:, k] = np.where(ok, ws.comb_index_from_positions(new), -1)
            src[:, k] = pos[:, i]
            dst[:, k] = np.where(ok, t, -1)
    return child, src, dst


SHEEP_CHILD, SHEEP_SRC, SHEEP_DST = _sheep_move_tables()


def _idx(wolf: np.ndarray, k: np.ndarray, turn: int) -> np.ndarray:
    return (wolf * ws.N_COMB + k) * 2 + turn


def _children(level_combs: np.ndarray, turn: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Indeksy stanów poziomu i ich dzieci.

    Returns:
        ``idx`` ``(m, 32)``, ``child`` ``(m, 32, r)``, ``valid`` ``(m, 32, r)``
        (czy ruch jest legalny) oraz ``possible`` ``(m, 32)``.
    """
    C = level_combs[:, None]
    W = _W[None, :]
    idx = _idx(W, C, turn)
    possible = ((ws.COMB_MASK[C] >> W) & 1) == 0
    if turn == ws.SHEEP:
        sc = SHEEP_CHILD[level_combs][:, None, :]
        sd = SHEEP_DST[level_combs][:, None, :]
        valid = (sc >= 0) & (sd != _W[None, :, None])
        child = _idx(_W[None, :, None], np.maximum(sc, 0), ws.WOLF)
    else:
        t = ws.WOLF_NB[None, :, :]  # (1, 32, 4)
        mask = ws.COMB_MASK[level_combs][:, None, None]
        valid = (t >= 0) & (((mask >> np.maximum(t, 0)) & 1) == 0)
        child = _idx(np.maximum(t, 0), level_combs[:, None, None], ws.SHEEP)
    valid &= possible[:, :, None]
    return idx, child, valid, possible


@dataclass
class Solution:
    """Tablice rozwiązania i metody dostępu dla pojedynczych stanów."""

    value: np.ndarray
    depth: np.ndarray
    reach: np.ndarray
    seconds: float = 0.0
    _cache: dict = field(default_factory=dict, repr=False)

    # --- pojedyncze stany ---------------------------------------------------

    def value_of(self, state: ws.State) -> int:
        return int(self.value[ws.state_index(state)])

    def depth_of(self, state: ws.State) -> int:
        return int(self.depth[ws.state_index(state)])

    def reachable(self, state: ws.State) -> bool:
        return bool(self.reach[ws.state_index(state)])

    def move_table(self, state: ws.State) -> list[tuple[ws.Move, int, int]]:
        """Dla każdego legalnego ruchu: ``(ruch, wartość dla gracza na ruchu, półruchy do końca)``.

        Wartość ruchu to :math:`-v(\\text{dziecko})`, a półruchy to
        :math:`1 + d(\\text{dziecko})`.
        """
        out = []
        for m in ws.legal_moves(state):
            i = ws.state_index(ws.apply(state, m))
            out.append((m, -int(self.value[i]), 1 + int(self.depth[i])))
        return out

    def best_moves(self, state: ws.State, fastest: bool = False) -> frozenset[ws.Move]:
        """Ruchy optymalne w stanie ``state``.

        ``fastest=False``: wszystkie ruchy zachowujące wynik (dla przegranej
        strony to wszystkie ruchy). ``fastest=True``: tylko te, które dodatkowo
        realizują ``depth``, czyli najszybciej wygrywające albo najdłużej
        broniące się.
        """
        table = self.move_table(state)
        if not table:
            return frozenset()
        v = max(val for _, val, _ in table)
        moves = [(m, d) for m, val, d in table if val == v]
        if fastest:
            target = min(d for _, d in moves) if v == 1 else max(d for _, d in moves)
            moves = [(m, d) for m, d in moves if d == target]
        return frozenset(m for m, _ in moves)

    def ideal_game(self, state: ws.State) -> list[ws.State]:
        """Idealna partia od ``state``: w każdym kroku pierwszy (najmniejszy) ruch z ``best_moves(fastest=True)``."""
        game = [state]
        while not ws.is_terminal(state):
            state = ws.apply(state, min(self.best_moves(state, fastest=True)))
            game.append(state)
        return game

    # --- zbiorcze -----------------------------------------------------------

    @property
    def possible(self) -> np.ndarray:
        return self.value != 0

    @property
    def reachable_mask(self) -> np.ndarray:
        return self.reach > 0

    @property
    def terminal_mask(self) -> np.ndarray:
        return (self.depth == 0) & self.possible

    def save(self, path: str | Path = SOLUTION_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, value=self.value, depth=self.depth, reach=self.reach)


def solve(verbose: bool = False) -> Solution:
    """Liczy całe rozwiązanie (analiza wsteczna + osiągalność)."""
    t0 = time.perf_counter()
    value = np.zeros(ws.N_STATES, dtype=np.int8)
    depth = np.zeros(ws.N_STATES, dtype=np.int16)
    max_level = int(ws.COMB_PROGRESS.max())
    levels = [np.flatnonzero(ws.COMB_PROGRESS == p) for p in range(max_level + 1)]
    wolf_row0 = (_W < 4)[None, :]

    # Analiza wsteczna: poziomy od góry, w poziomie najpierw owce, potem wilk.
    for p in range(max_level, -1, -1):
        for turn in (ws.SHEEP, ws.WOLF):
            idx, child, valid, possible = _children(levels[p], turn)
            cv = value[child].astype(np.int16)
            cd = depth[child].astype(np.int32)
            any_move = valid.any(axis=2)
            # wartość: max po legalnych ruchach z -v(dziecko); brak ruchu = -1
            v = np.where(valid, -cv, -2).max(axis=2)
            v = np.where(any_move, v, -1)
            # głębokość
            win_d = np.where(valid & (cv == -1), cd, np.iinfo(np.int32).max).min(axis=2)
            lose_d = np.where(valid, cd, -1).max(axis=2)
            d = np.where(v == 1, win_d + 1, lose_d + 1)
            d = np.where(any_move, d, 0)
            # wilk na wierszu 0 kończy grę wygraną wilka
            v = np.where(wolf_row0, 1 if turn == ws.WOLF else -1, v)
            d = np.where(wolf_row0, 0, d)
            v = np.where(possible, v, 0)
            d = np.where(possible, d, 0)
            value[idx] = v
            depth[idx] = d
    t_back = time.perf_counter() - t0
    if verbose:
        print(f"analiza wsteczna: {t_back:.1f} s")

    # Osiągalność: poziomy od dołu, w poziomie najpierw wilk, potem owce.
    reach = np.zeros(ws.N_STATES, dtype=np.uint8)
    for (col, first), bit in START_BITS.items():
        reach[ws.state_index(ws.initial_state(col, first))] |= np.uint8(1 << bit)
    for p in range(max_level + 1):
        for turn in (ws.WOLF, ws.SHEEP):
            idx, child, valid, _ = _children(levels[p], turn)
            r = reach[idx]
            expand = (r > 0) & (depth[idx] > 0)
            sel = valid & expand[:, :, None]
            np.bitwise_or.at(reach, child[sel], np.broadcast_to(r[:, :, None], sel.shape)[sel])
    if verbose:
        print(f"osiągalność: {time.perf_counter() - t0 - t_back:.1f} s")

    return Solution(value, depth, reach, seconds=time.perf_counter() - t0)


def load_solution(path: str | Path = SOLUTION_PATH, verbose: bool = False) -> Solution:
    """Wczytuje rozwiązanie z pliku; gdy pliku nie ma, liczy je i zapisuje."""
    path = Path(path)
    if path.exists():
        with np.load(path) as data:
            return Solution(data["value"], data["depth"], data["reach"])
    sol = solve(verbose=verbose)
    sol.save(path)
    return sol


_DEFAULT: Solution | None = None


def best_moves(state: ws.State, fastest: bool = False, solution: Solution | None = None) -> frozenset[ws.Move]:
    """Ruchy optymalne według rozwiązania (domyślnie wczytanego z ``data/wo_solution.npz``)."""
    global _DEFAULT
    if solution is None:
        if _DEFAULT is None:
            _DEFAULT = load_solution()
        solution = _DEFAULT
    return solution.best_moves(state, fastest=fastest)
