"""Wszystko poza siecią: kodowanie stanu, dane z rozwiązania gry, ruchy wektorowo, gracze i partie.

Ten moduł nie zależy od PyTorcha. Kodowanie daje tablice NumPy, które
``wio.nets`` zamienia na tensory (``torch.from_numpy``).

Dwa kodowania stanu
-------------------
* **wektor 65 liczb** (sieć w pełni połączona, zajęcia 1 i 2):
  ``[32 bity owiec | 32 one-hot wilka | 1 bit strony na ruchu]``;
* **obraz 3 × 8 × 8** (sieć konwolucyjna, zajęcia 4): kanał 0 to owce,
  kanał 1 to wilk, kanał 2 jest cały równy 1, gdy na ruchu są owce.
  Jasne pola planszy są zawsze zerami.

Wartość pozycji jest liczona z perspektywy strony na ruchu, tak jak
w rozwiązaniu gry (``wio.solver``).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import wolfsheep as ws
from .solver import DATA_DIR, SHEEP_CHILD, SHEEP_DST, SHEEP_SRC, Solution

N_INPUTS = 65
MAX_DEPTH = 44
SPLIT_PATH = DATA_DIR / "split.npz"

Player = Callable[[ws.State], ws.Move]

# wiersz i kolumna każdego z 32 ciemnych pól (wiersz 0 to dół planszy, strona owiec)
SQ_ROW = np.array([ws.coords(s)[0] for s in range(ws.N_SQUARES)])
SQ_COL = np.array([ws.coords(s)[1] for s in range(ws.N_SQUARES)])


# ---------------------------------------------------------------------------
# Indeksy i kodowanie
# ---------------------------------------------------------------------------


def decode(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rozkłada indeksy stanów na ``(k_owiec, wilk, strona)``."""
    idx = np.asarray(idx, dtype=np.int64)
    turn = idx % 2
    rest = idx // 2
    return rest % ws.N_COMB, rest // ws.N_COMB, turn


def encode_indices(idx: np.ndarray) -> np.ndarray:
    """Kodowanie 65 wejść dla tablicy indeksów stanów; ``uint8`` o kształcie ``(n, 65)``."""
    k, wolf, turn = decode(idx)
    n = len(k)
    X = np.zeros((n, N_INPUTS), dtype=np.uint8)
    X[:, :32] = (ws.COMB_MASK[k][:, None] >> np.arange(32)) & 1
    X[np.arange(n), 32 + wolf] = 1
    X[:, 64] = turn
    return X


def encode(state: ws.State) -> np.ndarray:
    """Kodowanie 65 wejść jednego stanu (``float32``)."""
    return encode_indices(np.array([ws.state_index(state)]))[0].astype(np.float32)


def encode_planes(idx: np.ndarray) -> np.ndarray:
    """Kodowanie obrazowe ``(n, 3, 8, 8)`` (``uint8``): owce, wilk, strona na ruchu."""
    X65 = encode_indices(idx)
    n = len(X65)
    P = np.zeros((n, 3, 8, 8), dtype=np.uint8)
    P[:, 0, SQ_ROW, SQ_COL] = X65[:, :32]
    P[:, 1, SQ_ROW, SQ_COL] = X65[:, 32:64]
    P[:, 2] = X65[:, 64, None, None]
    return P


# ---------------------------------------------------------------------------
# Dane z rozwiązania gry
# ---------------------------------------------------------------------------


def dataset_indices(sol: Solution) -> np.ndarray:
    """Indeksy osiągalnych stanów nieterminalnych (rosnąco)."""
    return np.flatnonzero(sol.reachable_mask & ~sol.terminal_mask)


def make_split(
    sol: Solution, seed: int = 0, fractions: tuple[float, float, float] = (0.8, 0.1, 0.1)
) -> dict[str, np.ndarray]:
    """Losowy podział stanów na ``train``/``val``/``test`` (domyślnie 80/10/10)."""
    idx = dataset_indices(sol)
    perm = np.random.default_rng(seed).permutation(idx)
    n_tr = int(round(fractions[0] * len(idx)))
    n_va = int(round(fractions[1] * len(idx)))
    return {"train": perm[:n_tr], "val": perm[n_tr : n_tr + n_va], "test": perm[n_tr + n_va :]}


def load_split(sol: Solution, path: Path = SPLIT_PATH, seed: int = 0) -> dict[str, np.ndarray]:
    """Wczytuje podział z pliku albo tworzy go i zapisuje."""
    if path.exists():
        with np.load(path) as d:
            return {k: d[k] for k in ("train", "val", "test")}
    split = make_split(sol, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **split)
    return split


def winner_side(sol: Solution, idx: np.ndarray) -> np.ndarray:
    """Zwycięzca przy idealnej grze (``ws.WOLF``/``ws.SHEEP``) dla każdego stanu."""
    _, _, turn = decode(idx)
    return np.where(sol.value[idx] == 1, turn, 1 - turn)


def targets(sol: Solution, idx: np.ndarray, kind: str = "B") -> np.ndarray:
    """Cele regresji, kształt ``(n, 1)``, ``float32``.

    * ``"A"``: znak, :math:`t = v(s) \\in \\{-1, +1\\}`;
    * ``"B"``: znak i odległość, :math:`t = v(s)(1 - 0.5\\,d(s)/44)`; szybsza
      wygrana ma wyższą wartość, dłuższa obrona mniej ujemną.
    """
    v = sol.value[idx].astype(np.float32)
    if kind == "A":
        t = v
    elif kind == "B":
        t = v * (1.0 - 0.5 * sol.depth[idx].astype(np.float32) / MAX_DEPTH)
    else:
        raise ValueError(f"Nieznany cel {kind!r}")
    return t[:, None]


def labels(sol: Solution, idx: np.ndarray) -> np.ndarray:
    """Etykieta klasyfikacji: 1, gdy strona na ruchu wygrywa, 0 w przeciwnym razie."""
    return (sol.value[idx] == 1).astype(np.int64)


def decision_mask(sol: Solution) -> np.ndarray:
    """Pozycje decyzyjne dla owiec (maska po wszystkich indeksach stanów).

    Przechodzimy grę od 8 startów: owce w pozycjach wygranych wykonują tylko
    ruchy zachowujące wygraną, wilk wszystkie ruchy. Decyzyjne są wygrane
    pozycje owiec na ruchu z tej ścieżki oraz wszystkie ich dzieci (między
    dziećmi sieć wybiera ruch).
    """
    frontier = np.array([ws.state_index(s) for s in all_starts()], dtype=np.int64)
    seen = np.zeros(ws.N_STATES, dtype=bool)
    seen[frontier] = True
    decision = np.zeros(ws.N_STATES, dtype=bool)
    while len(frontier):
        child, valid, _, _ = children(frontier)
        sheep_win = (frontier % 2 == ws.SHEEP) & (sol.value[frontier] == 1)
        decision[frontier[sheep_win]] = True
        decision[child[valid & sheep_win[:, None]]] = True
        follow = valid & (~sheep_win[:, None] | (sol.value[child] == -1))
        nxt = np.unique(child[follow])
        nxt = nxt[~seen[nxt]]
        seen[nxt] = True
        frontier = nxt
    return decision


def path_weights(sol: Solution, idx: np.ndarray, factor: float = 30.0, mask: np.ndarray | None = None) -> np.ndarray:
    """Wagi przykładów: ``factor`` dla pozycji decyzyjnych, 1 dla pozostałych; średnia 1."""
    mask = decision_mask(sol) if mask is None else mask
    w = np.where(mask[idx], factor, 1.0)
    return (w / w.mean()).astype(np.float32)


def balanced_weights(sol: Solution, idx: np.ndarray) -> np.ndarray:
    """Wagi wyrównujące klasy „wygrywa wilk” i „wygrywają owce” (średnia 1)."""
    win = winner_side(sol, idx)
    counts = np.bincount(win, minlength=2).astype(float)
    return (len(idx) / (2.0 * counts[win])).astype(np.float32)


# ---------------------------------------------------------------------------
# Ruchy wektorowo
# ---------------------------------------------------------------------------


def children(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dzieci stanów według reguł: ``child``, ``valid``, ``src``, ``dst``, każde ``(n, 8)``.

    Stany z wilkiem na wierszu 0 (koniec gry) nie mają legalnych ruchów.
    """
    k, wolf, turn = decode(idx)
    n = len(k)
    child = np.zeros((n, 8), dtype=np.int64)
    valid = np.zeros((n, 8), dtype=bool)
    src = np.zeros((n, 8), dtype=np.int64)
    dst = np.zeros((n, 8), dtype=np.int64)

    sh = turn == ws.SHEEP
    if sh.any():
        kc, wc = k[sh], wolf[sh]
        sc, sd = SHEEP_CHILD[kc], SHEEP_DST[kc]
        valid[sh] = (sc >= 0) & (sd != wc[:, None])
        child[sh] = (wc[:, None] * ws.N_COMB + np.maximum(sc, 0)) * 2 + ws.WOLF
        src[sh], dst[sh] = SHEEP_SRC[kc], sd

    wo = ~sh
    if wo.any():
        kc, wc = k[wo], wolf[wo]
        t = ws.WOLF_NB[wc]
        mask = ws.COMB_MASK[kc][:, None]
        v4 = (t >= 0) & (((mask >> np.maximum(t, 0)) & 1) == 0)
        valid[wo, :4] = v4
        child[wo, :4] = (np.maximum(t, 0) * ws.N_COMB + kc[:, None]) * 2 + ws.SHEEP
        src[wo, :4] = wc[:, None]
        dst[wo, :4] = t

    valid &= (wolf >= 4)[:, None]
    return child, valid, src, dst


def rule_terminal(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Czy stan jest końcowy według reguł i jego wartość dla strony na ruchu (±1)."""
    _, wolf, turn = decode(idx)
    _, valid, _, _ = children(idx)
    wolf_home = wolf < 4
    term = wolf_home | ~valid.any(axis=1)
    val = np.where(wolf_home, np.where(turn == ws.WOLF, 1, -1), -1)
    return term, val


def random_keep_win(sol: Solution, idx: np.ndarray) -> dict[str, float]:
    """Utrzymanie wygranej przez gracza losowego (wartość oczekiwana, bez losowania)."""
    idx = np.asarray(idx, dtype=np.int64)
    _, _, turn = decode(idx)
    child, valid, _, _ = children(idx)
    frac = (valid & (sol.value[child] == -1)).sum(axis=1) / valid.sum(axis=1)
    win = sol.value[idx] == 1
    return {name: float(frac[win & (turn == side)].mean()) for side, name in ((ws.WOLF, "wolf"), (ws.SHEEP, "sheep"))}


# ---------------------------------------------------------------------------
# Gracze bez sieci i partie
# ---------------------------------------------------------------------------


class IdealPlayer:
    """Gracz idealny według rozwiązania gry.

    ``rng=None``: deterministyczny (najszybsza wygrana albo najdłuższa obrona,
    przy remisie najmniejszy ruch). Z ``rng``: w pozycji wygranej losowy ruch
    spośród zachowujących wygraną, w przegranej losowy spośród najdłuższych obron.
    """

    def __init__(self, sol: Solution, rng: np.random.Generator | int | None = None) -> None:
        self.sol = sol
        self.rng = None if rng is None else np.random.default_rng(rng)

    def __call__(self, state: ws.State) -> ws.Move:
        if self.rng is None:
            return min(self.sol.best_moves(state, fastest=True))
        winning = self.sol.value_of(state) == 1
        moves = sorted(self.sol.best_moves(state, fastest=not winning))
        return moves[self.rng.integers(len(moves))]


class RandomPlayer:
    """Gracz losowy (punkt odniesienia)."""

    def __init__(self, rng: np.random.Generator | int | None = None) -> None:
        self.rng = np.random.default_rng(rng)

    def __call__(self, state: ws.State) -> ws.Move:
        moves = ws.legal_moves(state)
        return moves[self.rng.integers(len(moves))]


class NoisyPlayer:
    """Z prawdopodobieństwem ``eps`` ruch losowy, w przeciwnym razie ruch gracza ``base``."""

    def __init__(self, base: Player, eps: float, rng: np.random.Generator | int | None = None) -> None:
        self.base = base
        self.eps = eps
        self.rng = np.random.default_rng(rng)

    def __call__(self, state: ws.State) -> ws.Move:
        if self.eps > 0 and self.rng.random() < self.eps:
            moves = ws.legal_moves(state)
            return moves[self.rng.integers(len(moves))]
        return self.base(state)


def play(wolf: Player, sheep: Player, start: ws.State) -> tuple[int, list[ws.State]]:
    """Rozgrywa partię; zwraca zwycięzcę i listę stanów."""
    state, game = start, [start]
    while not ws.is_terminal(state):
        player = wolf if state.turn == ws.WOLF else sheep
        state = ws.apply(state, player(state))
        game.append(state)
    return ws.winner(state), game


def all_starts() -> list[ws.State]:
    """8 startów: 4 kolumny wilka × kto zaczyna."""
    return [ws.initial_state(c, f) for f in ("wolf", "sheep") for c in ws.WOLF_START_COLUMNS]


def match(wolf: Player, sheep: Player, n_games: int) -> dict:
    """``n_games`` partii rozłożonych równo na 8 startów: wygrane owiec i średnia długość."""
    starts = all_starts()
    sheep_wins, lengths = 0, []
    for g in range(n_games):
        w, game = play(wolf, sheep, starts[g % len(starts)])
        sheep_wins += w == ws.SHEEP
        lengths.append(len(game) - 1)
    return {
        "games": n_games,
        "sheep_wins": int(sheep_wins),
        "wolf_wins": int(n_games - sheep_wins),
        "mean_length": float(np.mean(lengths)),
    }


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% przedział Wilsona dla odsetka ``k / n``."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)
