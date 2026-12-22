"""Drzewo ruchów: liczba możliwych partii z każdej pozycji i wybór sieci RL.

Liczba partii z pozycji ``s`` to liczba różnych ciągów ruchów od ``s`` do końca
gry (ścieżek w drzewie gry). Graf jest acykliczny i każdy ruch przenosi grę o
jedną warstwę w prawo (``ws_graph.layer_of``), więc wystarcza programowanie
dynamiczne od ostatniej warstwy do pierwszej:

.. math::  N(s) = 1 \\text{ (koniec gry)}, \\qquad N(s) = \\sum_{c \\in \\text{dzieci}(s)} N(c),

i tak samo liczba partii wygranych przez owce (koniec gry liczy się jako 1,
gdy wygrały owce). Wartości dochodzą do ok. :math:`10^{33}`, dlatego liczymy
w ``float64`` i eksportujemy logarytm.

**Filtry** (widok drzewa w aplikacji): po stronie ``side`` zostają tylko ruchy
wybrane przez sieć RL (``"net"``) albo ruchy optymalne z
``Solution.best_moves(fastest=True)`` (``"ideal"``); przeciwnik gra wszystkimi
ruchami. Liczby partii w takim przyciętym drzewie liczy się tym samym
programowaniem dynamicznym.
"""

from __future__ import annotations

import numpy as np

from . import wolfsheep as ws
from . import ws_graph as g
from .wolfsheep_solve import Solution
from .ws_value import children, chosen_children

NO_MOVE = 255  # w tablicy wyboru sieci: pozycja końcowa albo nieosiągalna


def rl_move_index(sol: Solution, model, chunk: int = 200_000, idx: np.ndarray | None = None) -> np.ndarray:
    """Numer ruchu wybranego przez sieć (d = 1) w kolejności ``ws.legal_moves``; ``NO_MOVE`` poza grą.

    Kolejność kolumn ``ws_value.children`` po odrzuceniu nielegalnych to kolejność
    ``ws.legal_moves`` (sprawdza to test zgodności JS z Pythonem), więc numer ruchu
    to liczba legalnych kolumn przed kolumną wybranego dziecka. ``idx`` ogranicza
    obliczenie do podanych stanów nieterminalnych (np. w testach).
    """
    out = np.full(ws.N_STATES, NO_MOVE, dtype=np.uint8)
    if idx is None:
        idx = np.flatnonzero(sol.possible & ~sol.terminal_mask)
    for s in range(0, len(idx), chunk):
        part = idx[s : s + chunk]
        ch, valid, _, _ = children(part)
        chosen = chosen_children(model, part)
        col = np.argmax(valid & (ch == chosen[:, None]), axis=1)
        rank = np.cumsum(valid, axis=1) - 1
        out[part] = rank[np.arange(len(part)), col]
    return out


def _allowed(sol: Solution, nt: np.ndarray, ch, valid, src, dst, side: int | None, mode: str, rl) -> np.ndarray:
    """Maska ruchów w przyciętym drzewie (wszystkie ruchy poza stroną ``side``)."""
    if side is None or mode == "all":
        return valid
    mine = (nt % 2) == side
    out = valid.copy()
    if mode == "net":
        rank = np.cumsum(valid, axis=1) - 1
        pick = valid & (rank == rl[nt][:, None].astype(np.int64))
    elif mode == "ideal":
        pick = g.policy_optimal(sol)(nt, ch, valid, src, dst)
    else:
        raise ValueError(mode)
    out[mine] = pick[mine]
    return out


def game_counts(
    sol: Solution, side: int | None = None, mode: str = "all", rl: np.ndarray | None = None, min_layer: int = 0
):
    """Liczba partii ``N(s)`` i partii wygranych przez owce dla wszystkich legalnych stanów.

    Liczymy dla wszystkich legalnych pozycji, nie tylko osiągalnych ze startów, żeby
    drzewo ruchów działało także od pozycji ustawionych w edytorze. Dzieci pozycji
    osiągalnej są osiągalne, więc liczby dla pozycji osiągalnych się nie zmieniają.

    Args:
        side: strona przycinana filtrem (``ws.WOLF``/``ws.SHEEP``) albo ``None`` (pełne drzewo).
        mode: ``"all"``, ``"net"`` (wymaga ``rl`` z ``rl_move_index``) albo ``"ideal"``.
        min_layer: liczy tylko warstwy od tej w górę (szybciej, np. w testach); niższe zostają zerami.

    Returns:
        ``(total, sheep)``: tablice ``float64`` po wszystkich indeksach stanów (0 poza grą).
    """
    idx = np.flatnonzero(sol.possible)
    layer = g.layer_of(idx)
    order = np.argsort(layer, kind="stable")
    idx = idx[order]
    offsets = np.searchsorted(layer[order], np.arange(g.N_LAYERS + 1))
    win = g.winner_of(sol, idx)
    total = np.zeros(ws.N_STATES)
    sheep = np.zeros(ws.N_STATES)
    for li in range(g.N_LAYERS - 1, min_layer - 1, -1):
        a, b = offsets[li], offsets[li + 1]
        part = idx[a:b]
        term = sol.depth[part] == 0
        total[part[term]] = 1.0
        sheep[part[term]] = (win[a:b][term] == ws.SHEEP).astype(float)
        nt = part[~term]
        if not len(nt):
            continue
        ch, valid, src, dst = children(nt)
        ok = _allowed(sol, nt, ch, valid, src, dst, side, mode, rl)
        total[nt] = np.where(ok, total[ch], 0.0).sum(axis=1)
        sheep[nt] = np.where(ok, sheep[ch], 0.0).sum(axis=1)
    return total, sheep


def count_recursive(sol: Solution, state: ws.State, side=None, mode="all", rl=None, memo=None) -> tuple[int, int]:
    """To samo co ``game_counts`` dla jednej pozycji, rekurencyjnie i dokładnie (liczby całkowite); do testów."""
    memo = {} if memo is None else memo
    i = ws.state_index(state)
    if i in memo:
        return memo[i]
    if ws.is_terminal(state):
        res = (1, int(ws.winner(state) == ws.SHEEP))
    else:
        moves = ws.legal_moves(state)
        if side is not None and state.turn == side and mode == "net":
            moves = [moves[int(rl[i])]]
        elif side is not None and state.turn == side and mode == "ideal":
            best = sol.best_moves(state, fastest=True)
            moves = [m for m in moves if m in best]
        res = (0, 0)
        for m in moves:
            t, s = count_recursive(sol, ws.apply(state, m), side, mode, rl, memo)
            res = (res[0] + t, res[1] + s)
    memo[i] = res
    return res


def encode_log(x: np.ndarray) -> np.ndarray:
    """Kod ``uint16``: 0 dla zera, inaczej ``round(1000 · log10(x)) + 1`` (do ok. 10^65)."""
    out = np.zeros(len(x), dtype=np.uint16)
    pos = x > 0
    out[pos] = np.round(1000 * np.log10(x[pos])).astype(np.int64) + 1
    return out


def decode_log(q: np.ndarray) -> np.ndarray:
    return np.where(q == 0, 0.0, 10.0 ** ((q.astype(float) - 1) / 1000))
