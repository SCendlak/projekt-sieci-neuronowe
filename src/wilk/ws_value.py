"""Sieć wartości dla Wilka i owiec uczona nadzorowanie na idealnym rozwiązaniu.

Kodowanie stanu (65 wejść)
--------------------------
``[32 bity owiec | 32 one-hot wilka | 1 bit strony na ruchu]``:

* ``x[n] = 1``, gdy na polu ``n`` stoi owca (``n = 0..31``);
* ``x[32 + n] = 1``, gdy wilk stoi na polu ``n``;
* ``x[64] = 1``, gdy na ruchu są owce, ``0`` gdy wilk.

Inaczej niż w kółku i krzyżyku strony nie są symetryczne (inne figury,
inne ruchy), więc nie ma kanonicznej perspektywy: bit strony mówi sieci,
z czyjej perspektywy ma ocenić pozycję.

Cele uczenia
------------
Wartość jest liczona z perspektywy strony na ruchu (jak w rozwiązaniu).

* **A, „znak”**: :math:`t = v(s) \\in \\{-1, +1\\}`;
* **B, „znak + odległość”**: :math:`t = v(s)\\,\\bigl(1 - 0.5\\, d(s)/44\\bigr)`,
  gdzie :math:`d(s)` to liczba półruchów do końca przy idealnej grze
  (44 to największe :math:`d` w grze). Wygrana za 1 półruch daje
  :math:`t \\approx 0.99`, a za 44 półruchy :math:`t = 0.5`; dla przegranej
  odwrotnie. Przy wyborze ruchu zwycięzca woli więc szybszy koniec,
  a przegrany dłuższą obronę.

Wybór ruchu
-----------
Jak w kółku i krzyżyku: ruch :math:`m` maksymalizujący
:math:`-\\hat{V}(s \\oplus m)`, gdzie dla stanu końcowego :math:`\\hat{V}`
wynika z reguł (wygrana/przegrana strony na ruchu, :math:`\\pm 1`), a dla
pozostałych to wyjście sieci. Minus wynika ze zmiany strony na ruchu; gdyby
dziecko miało tę samą stronę na ruchu co rodzic (w tej grze się nie zdarza),
ocena byłaby brana bez minusa.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import wolfsheep as ws
from .nn import Dense, ReLU, Sequential, Tanh, predict_batched
from .wolfsheep_solve import DATA_DIR, SHEEP_CHILD, SHEEP_DST, SHEEP_SRC, Solution

N_INPUTS = 65
MAX_DEPTH = 44
SPLIT_PATH = DATA_DIR / "ws_split.npz"
MODEL_PATH = DATA_DIR / "ws_value.npz"

Player = Callable[[ws.State], ws.Move]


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
    """Kodowanie 65 wejść dla tablicy indeksów stanów; wynik ``uint8`` o kształcie ``(n, 65)``.

    Bez pętli po stanach: bity owiec to przesunięcia maski, wilk to one-hot.
    """
    k, wolf, turn = decode(idx)
    n = len(k)
    X = np.zeros((n, N_INPUTS), dtype=np.uint8)
    X[:, :32] = (ws.COMB_MASK[k][:, None] >> np.arange(32)) & 1
    X[np.arange(n), 32 + wolf] = 1
    X[:, 64] = turn
    return X


def encode(state: ws.State) -> np.ndarray:
    """Kodowanie jednego stanu jako wektor float o 65 elementach."""
    x = np.zeros(N_INPUTS)
    for sq in ws.sheep_squares(state.sheep):
        x[sq] = 1.0
    x[32 + state.wolf] = 1.0
    x[64] = float(state.turn)
    return x


def encode_many(states: list[ws.State]) -> np.ndarray:
    """``encode_indices`` dla listy stanów."""
    return encode_indices(np.array([ws.state_index(s) for s in states], dtype=np.int64))


# ---------------------------------------------------------------------------
# Dane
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


def targets(sol: Solution, idx: np.ndarray, kind: str) -> np.ndarray:
    """Cele uczenia: ``"A"`` (znak) albo ``"B"`` (znak + odległość). Kształt ``(n, 1)``."""
    v = sol.value[idx].astype(float)
    if kind == "A":
        t = v
    elif kind == "B":
        t = v * (1.0 - 0.5 * sol.depth[idx] / MAX_DEPTH)
    else:
        raise ValueError(f"Nieznany cel {kind!r}")
    return t[:, None]


def decision_mask(sol: Solution) -> np.ndarray:
    """Pozycje decyzyjne dla owiec: maska bitowa po wszystkich indeksach stanów.

    Przechodzimy grę od 8 startów, przy czym owce w pozycjach wygranych
    wykonują tylko ruchy zachowujące wygraną, a wilk wszystkie ruchy. To są
    pozycje, które owce spotykają, grając poprawnie przeciw dowolnemu wilkowi.
    Za decyzyjne uznajemy wygrane pozycje owiec na ruchu z tej ścieżki **oraz
    wszystkie ich dzieci**, bo to między dziećmi sieć wybiera ruch
    (:math:`\\arg\\max -\\hat{V}(\\text{dziecko})`), więc to ich oceny muszą być
    dobrze uporządkowane.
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


def path_weights(sol: Solution, idx: np.ndarray, factor: float = 10.0, mask: np.ndarray | None = None) -> np.ndarray:
    """Wagi ``factor`` dla pozycji decyzyjnych (``decision_mask``), 1 dla pozostałych; średnia 1."""
    mask = decision_mask(sol) if mask is None else mask
    w = np.where(mask[idx], factor, 1.0)
    return w / w.mean()


def sample_weights(sol: Solution, idx: np.ndarray, mode: str, factor: float = 10.0) -> np.ndarray | None:
    """Wagi według trybu: ``"none"`` (brak), ``"bal"`` (klasy), ``"path"`` (pozycje decyzyjne)."""
    if mode == "none":
        return None
    if mode == "bal":
        return balanced_weights(sol, idx)
    if mode == "path":
        return path_weights(sol, idx, factor)
    raise ValueError(f"Nieznany tryb wag {mode!r}")


def balanced_weights(sol: Solution, idx: np.ndarray) -> np.ndarray:
    """Wagi wyrównujące klasy „wygrywa wilk” i „wygrywają owce”.

    :math:`w = N / (2 N_c)` dla przykładu z klasy :math:`c`, więc każda klasa
    ma łączną wagę :math:`N/2`, a średnia waga wynosi 1.
    """
    win = winner_side(sol, idx)
    counts = np.bincount(win, minlength=2).astype(float)
    return len(idx) / (2.0 * counts[win])


def build_model(hidden: tuple[int, ...] = (128, 64), seed: int | None = 0) -> Sequential:
    """Sieć 65 → 128 (ReLU) → 64 (ReLU) → 1 (tanh); rozmiary warstw ukrytych w ``hidden``."""
    rng = np.random.default_rng(seed)
    layers = []
    d = N_INPUTS
    for h in hidden:
        layers += [Dense(d, h, init="he", rng=rng), ReLU()]
        d = h
    layers += [Dense(d, 1, init="xavier", rng=rng), Tanh()]
    return Sequential(layers)


# ---------------------------------------------------------------------------
# Ruchy wektorowo
# ---------------------------------------------------------------------------


def children(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dzieci stanów według reguł, wektorowo.

    Returns:
        ``child``, ``valid``, ``src``, ``dst`` o kształcie ``(n, 8)``:
        indeks dziecka, czy ruch jest legalny, pole skąd i dokąd. Stany
        z wilkiem na wierszu 0 (koniec gry) nie mają legalnych ruchów.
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


def move_scores(model: Sequential, idx: np.ndarray, chunk: int = 20000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oceny ruchów przez sieć: :math:`-\\hat{V}(\\text{dziecko})` (patrz opis modułu).

    Returns:
        ``scores`` ``(n, 8)`` z ``-inf`` dla ruchów nielegalnych, ``child`` i ``valid``.
    """
    idx = np.asarray(idx, dtype=np.int64)
    all_scores, all_child, all_valid = [], [], []
    for s in range(0, len(idx), chunk):
        part = idx[s : s + chunk]
        child, valid, _, _ = children(part)
        flat = child[valid]
        term, tval = rule_terminal(flat)
        v = tval.astype(float)
        if (~term).any():
            v[~term] = predict_batched(model, encode_indices(flat[~term]))[:, 0]
        same_side = (flat % 2) == np.repeat(part % 2, valid.sum(axis=1))
        sc = np.full(child.shape, -np.inf)
        sc[valid] = np.where(same_side, v, -v)
        all_scores.append(sc)
        all_child.append(child)
        all_valid.append(valid)
    return np.concatenate(all_scores), np.concatenate(all_child), np.concatenate(all_valid)


def chosen_children(model: Sequential, idx: np.ndarray) -> np.ndarray:
    """Indeks stanu po ruchu wybranym przez sieć (argmax, przy remisie pierwszy ruch)."""
    scores, child, _ = move_scores(model, idx)
    return child[np.arange(len(idx)), scores.argmax(axis=1)]


# ---------------------------------------------------------------------------
# Miary jakości na zbiorze pozycji
# ---------------------------------------------------------------------------


def position_metrics(model: Sequential, sol: Solution, idx: np.ndarray, decision: np.ndarray | None = None) -> dict:
    """Miary dla zbioru pozycji (np. test).

    * ``sign_acc_*`` – zgodność znaku :math:`\\hat{V}(s)` z :math:`v(s)`:
      ogólnie, osobno dla strony na ruchu (``wolf_to_move``/``sheep_to_move``)
      i według prawdziwego zwycięzcy (``winner_wolf``/``winner_sheep``),
      oraz ``balanced`` – średnia z dwóch ostatnich;
    * ``keep_win_wolf``/``keep_win_sheep`` – w pozycjach wygranych dla strony
      na ruchu odsetek, w których ruch sieci zachowuje wygraną;
    * ``extra_depth_win`` – o ile półruchów dłużej niż idealnie wygrywa sieć
      (średnio, w pozycjach z zachowaną wygraną);
      ``lost_depth_lose`` – o ile krócej niż idealnie się broni (w pozycjach przegranych);
    * ``keep_win_sheep_decision`` – jak ``keep_win_sheep``, ale tylko w pozycjach
      decyzyjnych (gdy podano maskę ``decision``, patrz ``decision_mask``);
    * ``n_*`` – liczebności.
    """
    idx = np.asarray(idx, dtype=np.int64)
    _, _, turn = decode(idx)
    v = sol.value[idx]
    d = sol.depth[idx].astype(int)
    win = winner_side(sol, idx)
    pred = predict_batched(model, encode_indices(idx))[:, 0]
    ok = np.sign(pred) == v

    ch = chosen_children(model, idx)
    child_val = -sol.value[ch]  # wartość ruchu z perspektywy strony na ruchu
    child_d = 1 + sol.depth[ch].astype(int)
    winning = v == 1
    kept = winning & (child_val == 1)

    out = {
        "sign_acc": float(ok.mean()),
        "sign_acc_wolf_to_move": float(ok[turn == ws.WOLF].mean()),
        "sign_acc_sheep_to_move": float(ok[turn == ws.SHEEP].mean()),
        "sign_acc_winner_wolf": float(ok[win == ws.WOLF].mean()),
        "sign_acc_winner_sheep": float(ok[win == ws.SHEEP].mean()),
    }
    out["sign_acc_balanced"] = (out["sign_acc_winner_wolf"] + out["sign_acc_winner_sheep"]) / 2
    for side, name in ((ws.WOLF, "wolf"), (ws.SHEEP, "sheep")):
        m = winning & (turn == side)
        out[f"keep_win_{name}"] = float(kept[m].mean())
        out[f"n_win_{name}"] = int(m.sum())
    if decision is not None:
        m = winning & (turn == ws.SHEEP) & decision[idx]
        out["keep_win_sheep_decision"] = float(kept[m].mean())
        out["n_win_sheep_decision"] = int(m.sum())
    out["extra_depth_win"] = float((child_d - d)[kept].mean())
    lose = ~winning
    out["lost_depth_lose"] = float((d - child_d)[lose].mean())
    out["n"] = int(len(idx))
    return out


def random_position_metrics(sol: Solution, idx: np.ndarray, decision: np.ndarray | None = None) -> dict:
    """Wartości oczekiwane tych samych miar dla gracza losowego (dokładnie, bez losowania).

    Utrzymanie wygranej: średnia z (liczba ruchów wygrywających / liczba ruchów).
    Dokładność znaku: gracz losowy nie ocenia pozycji, przyjmujemy 50%.
    """
    idx = np.asarray(idx, dtype=np.int64)
    _, _, turn = decode(idx)
    v = sol.value[idx]
    child, valid, _, _ = children(idx)
    good = valid & (sol.value[child] == -1)
    frac = good.sum(axis=1) / valid.sum(axis=1)
    out = {
        k: 0.5
        for k in (
            "sign_acc",
            "sign_acc_wolf_to_move",
            "sign_acc_sheep_to_move",
            "sign_acc_winner_wolf",
            "sign_acc_winner_sheep",
            "sign_acc_balanced",
        )
    }
    for side, name in ((ws.WOLF, "wolf"), (ws.SHEEP, "sheep")):
        m = (v == 1) & (turn == side)
        out[f"keep_win_{name}"] = float(frac[m].mean())
        out[f"n_win_{name}"] = int(m.sum())
    if decision is not None:
        m = (v == 1) & (turn == ws.SHEEP) & decision[idx]
        out["keep_win_sheep_decision"] = float(frac[m].mean())
    return out


# ---------------------------------------------------------------------------
# Gracze i partie
# ---------------------------------------------------------------------------


class NetPlayer:
    """Gracz wybierający ruch przez sieć wartości (jeden krok przeszukiwania)."""

    def __init__(self, model: Sequential) -> None:
        self.model = model
        self.cache: dict[int, dict[ws.Move, float]] = {}

    def move_scores(self, state: ws.State) -> dict[ws.Move, float]:
        """Słownik ruch -> ocena :math:`-\\hat{V}(s \\oplus m)`."""
        i = ws.state_index(state)
        if i not in self.cache:
            scores, _, valid = move_scores(self.model, np.array([i]))
            _, _, src, dst = children(np.array([i]))
            self.cache[i] = {(int(src[0, j]), int(dst[0, j])): float(scores[0, j]) for j in np.flatnonzero(valid[0])}
        return self.cache[i]

    def value(self, state: ws.State) -> float:
        """Ocena sieci samej pozycji, z perspektywy strony na ruchu."""
        return float(self.model.predict(encode(state))[0])

    def __call__(self, state: ws.State) -> ws.Move:
        scores = self.move_scores(state)
        return max(scores, key=scores.get)


class IdealPlayer:
    """Gracz idealny według rozwiązania.

    ``rng=None``: deterministyczny, najmniejszy ruch z ``best_moves(fastest=True)``
    (najszybsza wygrana albo najdłuższa obrona). Z ``rng``: w pozycji wygranej
    losowy ruch spośród zachowujących wygraną, w przegranej losowy spośród
    najdłużej broniących się.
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
    """``n_games`` partii rozłożonych równo na 8 startów; liczba wygranych owiec i średnia długość."""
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
