"""Nowość pozycji i uogólnianie sieci poza rozkład treningowy.

Każdą legalną pozycję opisują cztery bity (``novelty_flags``):

* ``LEGAL``: pozycja legalna (wilk nie stoi na owcy),
* ``REACHABLE``: osiągalna z któregoś z 8 standardowych startów,
* ``SEEN_RL``: odwiedzona przez sieć RL w treningu (mapa ``visited`` z checkpointu TD,
  zapisana w eksporcie grafu ``presentation/data/graph_flags.bin``, bit 32),
* ``SEEN_SUP``: w zbiorze treningowym sieci nadzorowanej (``ws_value.load_split``).

Grupy pozycji w teście uogólniania (``groups``), osobno dla każdej sieci:

* ``A``: widziane w treningu tej sieci,
* ``B``: osiągalne ze startów, ale niewidziane w treningu,
* ``C``: nieosiągalne z żadnego startu. Takich pozycji nie widziała żadna sieć,
  bo trening (self-play i zbiór z solvera) obejmował tylko pozycje osiągalne.

Miara główna to, jak w zadaniu 5, **utrzymanie wygranej**: w pozycjach wygranych
dla strony na ruchu odsetek, w których ruch gracza zachowuje wygraną.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import wolfsheep as ws
from . import ws_graph as g
from . import ws_search as wsr
from . import ws_value as wv
from .wolfsheep_solve import Solution

LEGAL, REACHABLE, SEEN_RL, SEEN_SUP = 1, 2, 4, 8
GRAPH_SEEN_RL_BIT = 32
PRESENTATION_DATA = Path(__file__).resolve().parents[2] / "presentation" / "data"


def legal_mask(sol: Solution) -> np.ndarray:
    """Pozycje legalne: solver nadał im wartość (pozycje niemożliwe mają ``value = 0``)."""
    return sol.possible


def rl_seen_from_export(data_dir: Path = PRESENTATION_DATA) -> np.ndarray:
    """Maska stanów odwiedzonych przez sieć RL w treningu, odczytana z eksportu grafu."""
    idx = np.fromfile(data_dir / "graph_points.bin", dtype="<u4")
    flags = np.fromfile(data_dir / "graph_flags.bin", dtype=np.uint8)
    seen = np.zeros(ws.N_STATES, dtype=bool)
    seen[idx[(flags & GRAPH_SEEN_RL_BIT) > 0]] = True
    return seen


def sup_train_mask(sol: Solution) -> np.ndarray:
    train = np.zeros(ws.N_STATES, dtype=bool)
    train[wv.load_split(sol)["train"]] = True
    return train


def novelty_flags(sol: Solution, seen_rl: np.ndarray, seen_sup: np.ndarray) -> np.ndarray:
    """Bajt na indeks stanu z bitami ``LEGAL | REACHABLE | SEEN_RL | SEEN_SUP``."""
    out = np.zeros(ws.N_STATES, dtype=np.uint8)
    out |= legal_mask(sol).astype(np.uint8) * LEGAL
    out |= sol.reachable_mask.astype(np.uint8) * REACHABLE
    out |= seen_rl.astype(np.uint8) * SEEN_RL
    out |= seen_sup.astype(np.uint8) * SEEN_SUP
    return out


def won_positions(sol: Solution) -> np.ndarray:
    """Legalne, nieterminalne pozycje wygrane dla strony na ruchu."""
    return np.flatnonzero(legal_mask(sol) & ~sol.terminal_mask & (sol.value == 1))


def groups(sol: Solution, seen: np.ndarray) -> dict[str, np.ndarray]:
    """Grupy A/B/C (patrz opis modułu) wśród pozycji wygranych dla strony na ruchu."""
    won = won_positions(sol)
    reach = sol.reachable_mask[won]
    s = seen[won]
    return {"A": won[reach & s], "B": won[reach & ~s], "C": won[~reach]}


def chosen(model, idx: np.ndarray, depth: int) -> np.ndarray:
    """Stan po ruchu gracza sieć (+ przeszukiwanie na ``depth`` półruchów)."""
    if depth == 1:
        return wv.chosen_children(model, idx)
    return wsr.search_children(model, idx, depth)


def keep_win(sol: Solution, model, idx: np.ndarray, depth: int) -> dict:
    """Utrzymanie wygranej w pozycjach ``idx`` (wszystkie wygrane dla strony na ruchu).

    Zwraca odsetek i liczebność osobno dla wilka i owiec na ruchu oraz dla pozycji
    krytycznych (dokładnie jeden ruch wygrywający).
    """
    out: dict = {}
    if not len(idx):
        return out
    ch = chosen(model, idx, depth)
    kept = sol.value[ch] == -1  # dziecko przegrane dla przeciwnika = wygrana zachowana
    turn = idx % 2
    critical = g.position_types(sol, idx) == 4
    for side, name in ((ws.WOLF, "wolf"), (ws.SHEEP, "sheep")):
        for sub, mask in (("", turn == side), ("_critical", (turn == side) & critical)):
            n = int(mask.sum())
            out[f"keep_{name}{sub}"] = float(kept[mask].mean()) if n else None
            out[f"n_{name}{sub}"] = n
    return out


def sample(idx: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Losowa próbka (bez powtórzeń), posortowana; całość, gdy elementów jest mniej."""
    if len(idx) <= n:
        return idx
    return np.sort(rng.choice(idx, size=n, replace=False))


def custom_starts(sol: Solution) -> list[dict]:
    """Starty „owce na wierszu 1, wilk na dowolnym ciemnym polu wierszy 5 do 8”, obie strony na ruchu.

    Zwraca tylko pozycje legalne i nieterminalne, z wartością, osiągalnością i tym,
    czy to jeden z 8 standardowych startów.
    """
    std = {ws.state_index(s) for s in wv.all_starts()}
    sheep = ws.initial_state().sheep
    out = []
    for row in range(7, 3, -1):
        for col in range(8):
            if (row + col) % 2:
                continue
            sq = ws.square(row, col)
            for turn in (ws.WOLF, ws.SHEEP):
                s = ws.State(sheep, sq, turn)
                i = ws.state_index(s)
                if not sol.possible[i] or ws.is_terminal(s):
                    continue
                winner = turn if sol.value[i] == 1 else 1 - turn
                out.append(
                    {
                        "state": s,
                        "index": int(i),
                        "square": f"{'abcdefgh'[col]}{row + 1}",
                        "turn": "wilk" if turn == ws.WOLF else "owce",
                        "winner": "wilk" if winner == ws.WOLF else "owce",
                        "depth": int(sol.depth[i]),
                        "reachable": bool(sol.reachable_mask[i]),
                        "standard": i in std,
                    }
                )
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% przedział Wilsona dla proporcji k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def sheep_losses(player, sol: Solution, starts: list[ws.State], seed: int) -> dict:
    """Owce = ``player``, wilk = idealny losowy; liczba przegranych owiec z każdego startu po kolei."""
    wolf = wv.IdealPlayer(sol, rng=seed)
    losses, lost_starts = 0, []
    for i, s in enumerate(starts):
        w, _ = wv.play(wolf, player, s)
        if w != ws.SHEEP:
            losses += 1
            lost_starts.append(i)
    lo, hi = wilson(losses, len(starts))
    return {"games": len(starts), "losses": losses, "ci": [lo, hi], "lost_starts": lost_starts}
