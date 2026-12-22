"""Sieć wartości dla kółka i krzyżyka: dane, trening, wybór ruchu i ocena.

Schemat, który potem przeniesiemy na wilka i owce:

1. idealne rozwiązanie gry (``tictactoe.solve``) daje wartość każdego stanu;
2. sieć :math:`V_\\theta(s)` uczy się tych wartości nadzorowanie (MSE);
3. ruch wybieramy jednym krokiem przeszukiwania z oceną sieci:

   .. math::
       m^* = \\arg\\max_{m} \\bigl(-\\hat{V}(s \\oplus m)\\bigr), \\qquad
       \\hat{V}(s') = \\begin{cases}
           \\text{wartość z reguł gry} & s' \\text{ końcowy} \\\\
           V_\\theta(s') & \\text{w przeciwnym razie}
       \\end{cases}

   Minus bierze się stąd, że :math:`V(s')` jest liczona z perspektywy
   przeciwnika, który jest na ruchu w :math:`s'`;
4. jakość mierzymy względem idealnej gry.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable

import numpy as np

from . import tictactoe as ttt
from .nn import MSE, Adam, Dense, ReLU, Sequential, Tanh, fit

Player = Callable[[ttt.State], int]


# ---------------------------------------------------------------------------
# Dane i model
# ---------------------------------------------------------------------------


def make_dataset(values: dict[ttt.State, int]) -> tuple[list[ttt.State], np.ndarray, np.ndarray]:
    """Wszystkie osiągalne stany nieterminalne z wartościami minimax.

    Returns:
        ``(states, X, y)``: lista stanów, ``X`` o kształcie ``(N, 27)``
        (``tictactoe.encode``), ``y`` o kształcie ``(N, 1)`` z wartościami
        w ``{-1, 0, 1}``.
    """
    states = [s for s in values if not ttt.is_terminal(s)]
    X = ttt.encode_many(states)
    y = np.array([[values[s]] for s in states], dtype=float)
    return states, X, y


def build_model(rng: np.random.Generator | int | None = None) -> Sequential:
    """Sieć 27 → 64 (ReLU) → 32 (ReLU) → 1 (tanh).

    Wyjście tanh mieści się w :math:`(-1, 1)`, tak jak wartości gry.
    Warstwy przed ReLU mają inicjalizację He, ostatnia (przed tanh) Xaviera.
    """
    rng = np.random.default_rng(rng)
    return Sequential(
        [
            Dense(27, 64, init="he", rng=rng),
            ReLU(),
            Dense(64, 32, init="he", rng=rng),
            ReLU(),
            Dense(32, 1, init="xavier", rng=rng),
            Tanh(),
        ]
    )


def split(n: int, val_fraction: float = 0.2, seed: int | None = 0) -> tuple[np.ndarray, np.ndarray]:
    """Losowy podział indeksów ``0..n-1`` na treningowe i walidacyjne."""
    order = np.random.default_rng(seed).permutation(n)
    n_val = int(round(n * val_fraction))
    return order[n_val:], order[:n_val]


def train(
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 300,
    batch_size: int = 64,
    lr: float = 0.002,
    seed: int = 0,
    verbose: int = 0,
) -> tuple[Sequential, list[dict], float]:
    """Trenuje nową sieć wartości (MSE, Adam).

    Returns:
        ``(model, history, seconds)``: model, historia z ``nn.fit`` i czas
        treningu w sekundach.
    """
    model = build_model(seed)
    t0 = time.perf_counter()
    history = fit(
        model,
        X,
        y,
        MSE(),
        Adam(lr=lr),
        epochs=epochs,
        batch_size=batch_size,
        X_val=X_val,
        y_val=y_val,
        seed=seed + 1,
        verbose=verbose,
    )
    return model, history, time.perf_counter() - t0


def round_values(pred: np.ndarray) -> np.ndarray:
    """Zaokrągla przewidywania do najbliższej wartości z ``{-1, 0, 1}``."""
    return np.clip(np.rint(pred), -1, 1)


def value_accuracy(model: Sequential, X: np.ndarray, y: np.ndarray) -> float:
    """Odsetek stanów, w których zaokrąglona ocena sieci (−1/0/+1) równa się wartości minimax."""
    return float(np.mean(round_values(model.predict(X)) == y))


# ---------------------------------------------------------------------------
# Gracze
# ---------------------------------------------------------------------------


class NetPlayer:
    """Gracz wybierający ruch przez sieć wartości (jeden krok przeszukiwania).

    Ocena ruchu :math:`m` w stanie :math:`s` to :math:`-\\hat{V}(s \\oplus m)`
    (patrz opis modułu). Stany końcowe ocenia się regułami, nie siecią.
    Przy remisie ocen wybierany jest ruch o najmniejszym indeksie, więc gracz
    jest deterministyczny. Oceny są zapamiętywane w ``cache``.
    """

    def __init__(self, model: Sequential) -> None:
        self.model = model
        self.cache: dict[ttt.State, dict[int, float]] = {}

    def move_scores(self, state: ttt.State) -> dict[int, float]:
        """Słownik ruch -> ocena :math:`-\\hat{V}(s \\oplus m)` z perspektywy gracza na ruchu."""
        if state in self.cache:
            return self.cache[state]
        scores: dict[int, float] = {}
        pending: list[tuple[int, ttt.State]] = []
        for m in ttt.legal_moves(state):
            child = ttt.apply(state, m)
            if ttt.is_terminal(child):
                scores[m] = -float(ttt.terminal_value(child))
            else:
                pending.append((m, child))
        if pending:
            v = self.model.predict(ttt.encode_many([c for _, c in pending]))[:, 0]
            for (m, _), val in zip(pending, v, strict=True):
                scores[m] = -float(val)
        scores = dict(sorted(scores.items()))
        self.cache[state] = scores
        return scores

    def __call__(self, state: ttt.State) -> int:
        scores = self.move_scores(state)
        return max(scores, key=scores.get)


def random_player(rng: np.random.Generator | int | None = None) -> Player:
    """Gracz wybierający jednostajnie losowy legalny ruch."""
    rng = np.random.default_rng(rng)

    def choose(state: ttt.State) -> int:
        moves = ttt.legal_moves(state)
        return moves[rng.integers(len(moves))]

    return choose


def minimax_player(best_moves: dict[ttt.State, frozenset[int]], rng: np.random.Generator | int | None = None) -> Player:
    """Idealny gracz: losowy ruch spośród optymalnych."""
    rng = np.random.default_rng(rng)

    def choose(state: ttt.State) -> int:
        moves = sorted(best_moves[state])
        return moves[rng.integers(len(moves))]

    return choose


# ---------------------------------------------------------------------------
# Ocena
# ---------------------------------------------------------------------------


def optimal_move_rate(player: Player, best_moves: dict[ttt.State, frozenset[int]]) -> float:
    """Odsetek stanów nieterminalnych, w których ruch gracza jest optymalny."""
    hits = sum(player(s) in best for s, best in best_moves.items())
    return hits / len(best_moves)


def random_optimal_rate(best_moves: dict[ttt.State, frozenset[int]]) -> float:
    """Dokładna wartość oczekiwana ``optimal_move_rate`` dla gracza losowego.

    W stanie :math:`s` losowy ruch jest optymalny z prawdopodobieństwem
    :math:`|\\text{opt}(s)| / |\\text{ruchy}(s)|`; uśredniamy po stanach.
    """
    return float(np.mean([len(b) / len(ttt.legal_moves(s)) for s, b in best_moves.items()]))


def play(x_player: Player, o_player: Player, start: ttt.State = ttt.INITIAL) -> int:
    """Rozgrywa partię; zwraca zwycięzcę (``+1`` X, ``-1`` O, ``0`` remis)."""
    state = start
    while not ttt.is_terminal(state):
        player = x_player if state[1] == ttt.X else o_player
        state = ttt.apply(state, player(state))
    return ttt.winner(state[0])


def match(player: Player, opponent: Player, n_games: int, player_side: int) -> Counter:
    """``n_games`` partii, ``player`` gra jako ``player_side``.

    Returns:
        Licznik z kluczami ``"wygrane"``, ``"remisy"``, ``"przegrane"``
        z perspektywy ``player``.
    """
    result: Counter = Counter({"wygrane": 0, "remisy": 0, "przegrane": 0})
    for _ in range(n_games):
        if player_side == ttt.X:
            w = play(player, opponent)
        else:
            w = play(opponent, player)
        result[_outcome(w, player_side)] += 1
    return result


def _outcome(w: int, side: int) -> str:
    return "remisy" if w == 0 else ("wygrane" if w == side else "przegrane")


def vs_minimax_all_lines(
    player: Player,
    best_moves: dict[ttt.State, frozenset[int]],
    player_side: int,
    start: ttt.State = ttt.INITIAL,
) -> Counter:
    """Gra deterministycznego ``player`` przeciw minimaxowi we wszystkich wariantach.

    W węzłach minimaxu rozgałęziamy się po **każdym** ruchu optymalnym,
    więc liczymy wszystkie partie, jakie idealny przeciwnik może zagrać
    przeciwko temu graczowi. Wynik: licznik partii (liści) z perspektywy
    ``player``.
    """
    result: Counter = Counter({"wygrane": 0, "remisy": 0, "przegrane": 0})

    def walk(state: ttt.State) -> None:
        if ttt.is_terminal(state):
            result[_outcome(ttt.winner(state[0]), player_side)] += 1
            return
        if state[1] == player_side:
            walk(ttt.apply(state, player(state)))
        else:
            for m in sorted(best_moves[state]):
                walk(ttt.apply(state, m))

    walk(start)
    return result


def vs_minimax_all_starts(player: Player, best_moves: dict[ttt.State, frozenset[int]]) -> dict[str, Counter]:
    """Wszystkie warianty startu przeciw minimaxowi.

    * ``"jako X, własny 1. ruch"`` – gracz otwiera sam;
    * ``"jako X, wymuszone otwarcie"`` – każde z 9 otwarć narzucone,
      dalej gra gracz (sumarycznie po otwarciach);
    * ``"jako O"`` – minimax otwiera każdym optymalnym ruchem (wszystkie 9
      są optymalne), dalej wszystkie odpowiedzi optymalne.
    """
    forced: Counter = Counter({"wygrane": 0, "remisy": 0, "przegrane": 0})
    for m in range(9):
        # update(), nie +=, bo += usuwa klucze z zerową liczbą
        forced.update(vs_minimax_all_lines(player, best_moves, ttt.X, start=ttt.apply(ttt.INITIAL, m)))
    return {
        "jako X, własny 1. ruch": vs_minimax_all_lines(player, best_moves, ttt.X),
        "jako X, wymuszone otwarcie": forced,
        "jako O": vs_minimax_all_lines(player, best_moves, ttt.O),
    }


def evaluate(
    player: Player,
    best_moves: dict[ttt.State, frozenset[int]],
    n_games: int = 1000,
    seed: int = 0,
) -> list[dict]:
    """Pełna ocena gracza; wiersze tabeli wyników (lista słowników).

    Mecze z losowym i z minimaxem (losowym spośród optymalnych) używają
    generatorów z ``seed``. Dla gracza deterministycznego warto dodatkowo
    wywołać ``vs_minimax_all_starts`` (pełne wyliczenie wariantów).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for opp_name, make_opp in [
        ("losowy", lambda: random_player(rng)),
        ("minimax", lambda: minimax_player(best_moves, rng)),
    ]:
        for side, side_name in [(ttt.X, "X"), (ttt.O, "O")]:
            c = match(player, make_opp(), n_games, side)
            rows.append({"przeciwnik": opp_name, "gra jako": side_name, "partie": n_games, **c})
    return rows
