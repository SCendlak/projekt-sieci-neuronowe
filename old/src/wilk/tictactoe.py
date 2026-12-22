"""Kółko i krzyżyk 3×3: reguły gry, pełny minimax i kodowanie stanu dla sieci.

Reprezentacja stanu
-------------------
Stan to para ``(plansza, gracz)``:

* ``plansza`` – krotka 9 liczb w kolejności wierszami (indeksy 0–8)::

      0 | 1 | 2
      3 | 4 | 5
      6 | 7 | 8

  gdzie ``+1`` to X, ``-1`` to O, a ``0`` to puste pole;
* ``gracz`` – kto jest na ruchu: ``+1`` (X) albo ``-1`` (O). Zaczyna X.

Stan jest krotką, więc może być kluczem słownika (memoizacja minimaxu).

Wartości gry są zawsze liczone **z perspektywy gracza na ruchu**:
``+1`` – wygrywa przy optymalnej grze obu stron, ``0`` – remis,
``-1`` – przegrywa. Dzięki temu jedna funkcja wartości (i jedna sieć)
obsługuje oba kolory.
"""

from __future__ import annotations

import numpy as np

Board = tuple[int, ...]
State = tuple[Board, int]

X, O, EMPTY = 1, -1, 0
INITIAL: State = ((EMPTY,) * 9, X)

#: Wszystkie linie wygrywające: 3 wiersze, 3 kolumny, 2 przekątne.
LINES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)

SYMBOLS = {X: "X", O: "O", EMPTY: "."}


def winner(board: Board) -> int | None:
    """Wynik planszy.

    Returns:
        ``+1`` jeśli X ma trzy w linii, ``-1`` jeśli O, ``0`` przy remisie
        (plansza pełna, brak linii), ``None`` gdy gra trwa.
    """
    for a, b, c in LINES:
        s = board[a]
        if s != EMPTY and s == board[b] == board[c]:
            return s
    if EMPTY not in board:
        return 0
    return None


def is_terminal(state: State) -> bool:
    """Czy gra się skończyła (wygrana albo remis)."""
    return winner(state[0]) is not None


def legal_moves(state: State) -> list[int]:
    """Indeksy pustych pól; pusta lista w stanie końcowym."""
    board, _ = state
    if winner(board) is not None:
        return []
    return [i for i, s in enumerate(board) if s == EMPTY]


def apply(state: State, move: int) -> State:
    """Stan po postawieniu znaku gracza na ruchu na polu ``move``."""
    board, player = state
    if board[move] != EMPTY:
        raise ValueError(f"Pole {move} jest zajęte")
    new_board = board[:move] + (player,) + board[move + 1 :]
    return new_board, -player


def terminal_value(state: State) -> int:
    """Wartość stanu końcowego z perspektywy gracza na ruchu.

    Wygrać mógł tylko gracz, który właśnie wykonał ruch, więc gracz na
    ruchu ma ``-1`` (przegrał) albo ``0`` (remis).
    """
    w = winner(state[0])
    if w is None:
        raise ValueError("Stan nie jest końcowy")
    return 0 if w == 0 else (1 if w == state[1] else -1)


def solve() -> tuple[dict[State, int], dict[State, frozenset[int]]]:
    """Pełny minimax (w wersji negamax) z memoizacją po osiągalnych stanach.

    Dla stanu nieterminalnego :math:`s` z gracza na ruchu:

    .. math::
        V(s) = \\max_{m \\in \\text{ruchy}(s)} \\bigl(-V(s \\oplus m)\\bigr),

    bo wartość stanu po ruchu jest liczona z perspektywy przeciwnika.
    Dla stanu końcowego :math:`V(s)` wynika z reguł (``terminal_value``).

    Każdy osiągalny stan jest oceniany raz (memoizacja), więc koszt to
    liczba stanów razy liczba ruchów, a nie wielkość całego drzewa gry.

    Returns:
        ``(values, best_moves)``:

        * ``values`` – słownik stan -> wartość dla **wszystkich**
          osiągalnych stanów, łącznie z końcowymi i pustą planszą (5478);
        * ``best_moves`` – słownik stan -> zbiór ruchów optymalnych, tzn.
          osiągających :math:`V(s)`, dla stanów nieterminalnych.
    """
    values: dict[State, int] = {}
    best_moves: dict[State, frozenset[int]] = {}

    def negamax(state: State) -> int:
        if state in values:
            return values[state]
        if is_terminal(state):
            val = terminal_value(state)
        else:
            scores = {m: -negamax(apply(state, m)) for m in legal_moves(state)}
            val = max(scores.values())
            best_moves[state] = frozenset(m for m, s in scores.items() if s == val)
        values[state] = val
        return val

    negamax(INITIAL)
    return values, best_moves


def encode(state: State) -> np.ndarray:
    """Koduje stan jako wektor 27 wejść sieci, z perspektywy gracza na ruchu.

    Dla każdego z 9 pól (kolejno 0–8) trzy bity one-hot:
    ``[moje, przeciwnika, puste]``. „Moje” znaczy: znak gracza na ruchu.
    Wektor ma więc postać
    ``[m_0, p_0, e_0, m_1, p_1, e_1, …, m_8, p_8, e_8]``.

    Ta sama pozycja z zamienionymi X i O oraz zamienionym graczem na ruchu
    daje identyczny wektor, więc sieć nie musi uczyć się osobno gry X i O.
    """
    board, player = state
    b = np.asarray(board)
    return np.stack([b == player, b == -player, b == EMPTY], axis=1).astype(float).ravel()


def encode_many(states: list[State]) -> np.ndarray:
    """``encode`` dla listy stanów; wynik ma kształt ``(N, 27)``."""
    if not states:
        return np.zeros((0, 27))
    return np.stack([encode(s) for s in states])


def render(state: State) -> str:
    """Plansza jako tekst, np. do printów w notebooku."""
    board, player = state
    rows = [" ".join(SYMBOLS[board[3 * r + c]] for c in range(3)) for r in range(3)]
    return "\n".join(rows) + f"\nna ruchu: {SYMBOLS[player]}"
