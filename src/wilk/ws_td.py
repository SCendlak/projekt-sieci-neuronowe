"""Uczenie ze wzmocnieniem: self-play i TD(λ) w wersji offline (forward view).

Zasada główna
-------------
Sieć uczy się **wyłącznie z wyników partii, które rozgrywa sama ze sobą**.
Rozwiązanie gry (solver) nie jest tu używane do wyboru ruchów, celów ani wag;
służy tylko jako sędzia przy ocenie (``scripts/train_td.py``). To odróżnia ten
etap od uczenia nadzorowanego z notebooka 04.

Self-play
---------
Jedna sieć gra obiema stronami. Ruch wybieramy jak ``ws_value.NetPlayer``
(argmax po :math:`-\\hat{V}(s \\oplus m)`, stany końcowe z reguł), z eksploracją
ε-zachłanną: z prawdopodobieństwem ε ruch losowy. Start: losowa kolumna wilka
i losowa strona zaczynająca. Wiele partii toczy się równolegle: w każdym kroku
wszystkie aktywne partie oceniają swoje ruchy jedną paczką sieci.

λ-zwrot z negamaxem
-------------------
Wartości są liczone z perspektywy strony na ruchu, a strona zmienia się co
półruch, więc przy przejściu do następnego stanu zmieniamy znak. Dla partii
:math:`s_0, \\dots, s_T` (:math:`s_T` końcowy, :math:`r_T = \\pm 1` z reguł,
z perspektywy strony na ruchu w :math:`s_T`):

.. math::
    G_T = \\hat{V}(s_T) = r_T, \\qquad
    G_t = \\gamma \\Bigl[(1 - \\lambda)\\bigl(-\\hat{V}(s_{t+1})\\bigr)
          + \\lambda \\bigl(-G_{t+1}\\bigr)\\Bigr].

Dla :math:`\\lambda = 0` to cel TD(0): :math:`\\gamma(-\\hat{V}(s_{t+1}))`;
dla :math:`\\lambda = 1` to wynik partii (Monte Carlo):
:math:`G_t = \\pm \\gamma^{T-t}`. Czynnik :math:`\\gamma < 1` sprawia, że szybsza
wygrana ma większą wartość (odpowiednik celu B z uczenia nadzorowanego).

Wersja offline (forward view) daje w sumie te same aktualizacje co TD(λ) ze
śladami uprawnień (backward view) w wersji offline, w której wagi zmienia się
dopiero po partii. Wybraliśmy ją, bo cele liczymy raz po partii i uczymy sieć
paczkami przez Adama z bufora powtórek (tak jak w ``nn.fit``), a odwracanie
znaku przy zmianie strony zapisuje się w jednej linijce.

Ruchy eksploracyjne (ucinanie jak w Watkins Q(λ))
-------------------------------------------------
Chcemy nauczyć się wartości gry **zachłannej**, bo tak sieć gra przy ocenie.
Gdy w stanie :math:`s_k` wykonano ruch losowy, dalsza część partii nie mówi nic
o grze zachłannej z :math:`s_k`. Dlatego w trybie ``cut=True`` zamiast
:math:`G_k` z trajektorii bierzemy jednokrokowe oszacowanie gry zachłannej:
:math:`G_k = \\gamma \\max_m \\bigl(-\\hat{V}(s_k \\oplus m)\\bigr)` (ocena z chwili
gry), a wcześniejsze stany korzystają z tego :math:`G_k`. Bez ucinania losowe
błędy owiec (losowy ruch owiec przegrywa średnio w co drugiej wygranej
pozycji) uczyłyby sieć, że wygrane pozycje owiec są przegrane.

Bufor powtórek
--------------
Pary (stan, :math:`G`) z ostatnich partii trafiają do bufora cyklicznego
(domyślnie 200 tys. stanów); po każdej paczce partii robimy kilka kroków Adama
na losowych paczkach z bufora. Cele w buforze nie są przeliczane, więc z czasem
się starzeją; bufor ograniczony do ostatnich partii trzyma to w ryzach.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import wolfsheep as ws
from .nn import MSE, Adam, Sequential, predict_batched
from .ws_value import build_model, encode_indices, move_scores, rule_terminal

# ---------------------------------------------------------------------------
# λ-zwroty
# ---------------------------------------------------------------------------


def lambda_returns(
    values: np.ndarray,
    terminal_value: float,
    lam: float,
    gamma: float = 1.0,
    explore: np.ndarray | None = None,
    greedy: np.ndarray | None = None,
) -> np.ndarray:
    """λ-zwroty dla jednej partii z odwróceniem znaku co półruch.

    Args:
        values: :math:`\\hat{V}(s_t)` dla stanów nieterminalnych :math:`t = 0..T-1`.
        terminal_value: :math:`r_T` z reguł, z perspektywy strony na ruchu w :math:`s_T`.
        lam: :math:`\\lambda \\in [0, 1]`.
        gamma: współczynnik dyskontowania :math:`\\gamma`.
        explore: czy ruch wykonany w :math:`s_t` był losowy (długość ``T``); ``None`` = bez ucinania.
        greedy: :math:`\\max_m(-\\hat{V}(s_t \\oplus m))` z chwili gry (wymagane z ``explore``).

    Returns:
        :math:`G_t` dla :math:`t = 0..T-1`.
    """
    values = np.asarray(values, dtype=float)
    T = len(values)
    G = np.empty(T)
    g_next = v_next = float(terminal_value)
    for t in range(T - 1, -1, -1):
        g = gamma * ((1.0 - lam) * (-v_next) + lam * (-g_next))
        if explore is not None and explore[t]:
            g = gamma * greedy[t]
        G[t] = g
        g_next, v_next = g, values[t]
    return G


# ---------------------------------------------------------------------------
# Self-play
# ---------------------------------------------------------------------------


@dataclass
class Game:
    states: np.ndarray  # indeksy s_0..s_T (s_T końcowy)
    explore: np.ndarray  # czy ruch w s_t był losowy, t = 0..T-1
    greedy: np.ndarray  # max_m -V(s_t ⊕ m) z chwili gry
    terminal_value: int  # r_T z perspektywy strony na ruchu w s_T
    winner: int


def random_starts(n: int, rng: np.random.Generator) -> np.ndarray:
    """Indeksy losowych startów: kolumna wilka i strona zaczynająca losowane jednostajnie."""
    cols = rng.choice(ws.WOLF_START_COLUMNS, size=n)
    first = rng.integers(0, 2, size=n)
    starts = [ws.initial_state(int(c), "wolf" if f == 0 else "sheep") for c, f in zip(cols, first, strict=True)]
    return np.array([ws.state_index(s) for s in starts], dtype=np.int64)


def self_play(
    model: Sequential, n_games: int, eps: float, rng: np.random.Generator, starts: np.ndarray | None = None
) -> list[Game]:
    """Rozgrywa ``n_games`` partii równolegle; sieć gra obiema stronami, eksploracja ε-zachłanna."""
    cur = random_starts(n_games, rng) if starts is None else np.asarray(starts, dtype=np.int64).copy()
    traj = [[int(s)] for s in cur]
    expl = [[] for _ in range(n_games)]
    greedy = [[] for _ in range(n_games)]
    active = np.arange(n_games)
    while len(active):
        idx = cur[active]
        scores, child, valid = move_scores(model, idx)
        g_j = scores.argmax(axis=1)
        g_val = scores[np.arange(len(idx)), g_j]
        is_rand = rng.random(len(idx)) < eps
        r_j = np.where(valid, rng.random(valid.shape), -1.0).argmax(axis=1)
        j = np.where(is_rand, r_j, g_j)
        nxt = child[np.arange(len(idx)), j]
        for k, gi in enumerate(active):
            traj[gi].append(int(nxt[k]))
            expl[gi].append(bool(is_rand[k]))
            greedy[gi].append(float(g_val[k]))
        cur[active] = nxt
        term, _ = rule_terminal(nxt)
        active = active[~term]
    games = []
    last = np.array([t[-1] for t in traj])
    _, tval = rule_terminal(last)
    for gi in range(n_games):
        s_T = traj[gi][-1]
        r_T = int(tval[gi])
        turn = s_T % 2
        games.append(
            Game(
                np.array(traj[gi], dtype=np.int64),
                np.array(expl[gi]),
                np.array(greedy[gi]),
                r_T,
                turn if r_T == 1 else 1 - turn,
            )
        )
    return games


def game_targets(
    model: Sequential, games: list[Game], lam: float, gamma: float, cut: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Stany nieterminalne wszystkich partii i ich λ-zwroty (jedna paczka sieci na wszystkie stany)."""
    all_states = np.concatenate([g.states[:-1] for g in games])
    values = predict_batched(model, encode_indices(all_states))[:, 0]
    out, pos = [], 0
    for g in games:
        T = len(g.states) - 1
        out.append(
            lambda_returns(
                values[pos : pos + T],
                g.terminal_value,
                lam,
                gamma,
                g.explore if cut else None,
                g.greedy if cut else None,
            )
        )
        pos += T
    return all_states, np.concatenate(out)


# ---------------------------------------------------------------------------
# Trener z buforem powtórek i checkpointami
# ---------------------------------------------------------------------------


@dataclass
class TDConfig:
    lam: float = 0.7
    gamma: float = 0.98
    cut: bool = True
    eps_start: float = 0.2
    eps_end: float = 0.02
    total_games: int = 200_000
    games_per_iter: int = 256
    steps_per_iter: int = 32
    batch_size: int = 256
    lr: float = 1e-3
    buffer_size: int = 200_000
    seed: int = 0
    hidden: tuple[int, ...] = (128, 64)


@dataclass
class TDTrainer:
    """Stan treningu TD(λ): sieć, Adam, bufor, licznik partii, odwiedzone stany."""

    cfg: TDConfig
    model: Sequential = None
    opt: Adam = None
    rng: np.random.Generator = None
    buf_idx: np.ndarray = None
    buf_g: np.ndarray = None
    buf_n: int = 0
    buf_pos: int = 0
    games: int = 0
    steps: int = 0
    states_seen: int = 0
    seconds: float = 0.0
    visited: np.ndarray = None
    stats: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = build_model(self.cfg.hidden, seed=self.cfg.seed)
        if self.opt is None:
            self.opt = Adam(lr=self.cfg.lr)
        if self.rng is None:
            self.rng = np.random.default_rng(self.cfg.seed + 1)
        if self.buf_idx is None:
            self.buf_idx = np.zeros(self.cfg.buffer_size, dtype=np.int64)
            self.buf_g = np.zeros(self.cfg.buffer_size)
        if self.visited is None:
            self.visited = np.zeros(ws.N_STATES, dtype=bool)
        self._loss = MSE()

    def epsilon(self) -> float:
        """ε malejące liniowo od ``eps_start`` do ``eps_end`` w trakcie ``total_games`` partii."""
        frac = min(1.0, self.games / max(1, self.cfg.total_games))
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def _push(self, idx: np.ndarray, g: np.ndarray) -> None:
        n, size = len(idx), self.cfg.buffer_size
        pos = (self.buf_pos + np.arange(n)) % size
        self.buf_idx[pos], self.buf_g[pos] = idx, g
        self.buf_pos = int((self.buf_pos + n) % size)
        self.buf_n = int(min(size, self.buf_n + n))

    def iteration(self) -> dict:
        """Jedna paczka partii self-play + ``steps_per_iter`` kroków Adama na buforze."""
        t0 = time.perf_counter()
        n = min(self.cfg.games_per_iter, self.cfg.total_games - self.games)
        games = self_play(self.model, n, self.epsilon(), self.rng)
        t_play = time.perf_counter() - t0
        idx, g = game_targets(self.model, games, self.cfg.lam, self.cfg.gamma, self.cfg.cut)
        self._push(idx, g)
        self.visited[idx] = True
        self.games += n
        self.states_seen += len(idx)
        t1 = time.perf_counter()
        loss = 0.0
        for _ in range(self.cfg.steps_per_iter):
            b = self.rng.integers(0, self.buf_n, size=self.cfg.batch_size)
            xb = encode_indices(self.buf_idx[b]).astype(float)
            yb = self.buf_g[b][:, None]
            pred = self.model.forward(xb)
            loss += self._loss.value(pred, yb)
            self.model.backward(self._loss.grad(pred, yb))
            self.opt.step(self.model)
        self.steps += self.cfg.steps_per_iter
        dt = time.perf_counter() - t0
        self.seconds += dt
        sheep_wins = sum(gm.winner == ws.SHEEP for gm in games)
        return {
            "games": self.games,
            "play_s": t_play,
            "train_s": time.perf_counter() - t1,
            "loss": loss / self.cfg.steps_per_iter,
            "sheep_win_rate_selfplay": sheep_wins / n,
            "mean_len": float(np.mean([len(gm.states) - 1 for gm in games])),
        }

    # --- checkpointy --------------------------------------------------------

    def save(self, path: str | Path) -> None:
        arrays = {f"param/{k}": v for k, v in self.model.params().items()}
        for name, st in self.opt.state.items():
            for k, v in st.items():
                arrays[f"adam/{name}/{k}"] = v
        arrays["buf_idx"], arrays["buf_g"] = self.buf_idx, self.buf_g
        arrays["visited"] = np.packbits(self.visited)
        meta = {
            "cfg": {**self.cfg.__dict__, "hidden": list(self.cfg.hidden)},
            "adam_t": self.opt.t,
            "buf_n": self.buf_n,
            "buf_pos": self.buf_pos,
            "games": self.games,
            "steps": self.steps,
            "states_seen": self.states_seen,
            "seconds": self.seconds,
            "rng": self.rng.bit_generator.state,
            "model_config": self.model.config(),
        }
        arrays["meta"] = np.array(json.dumps(meta))
        tmp = Path(str(path) + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> TDTrainer:
        with np.load(path) as d:
            meta = json.loads(str(d["meta"]))
            cfgd = meta["cfg"]
            cfgd["hidden"] = tuple(cfgd["hidden"])
            cfg = TDConfig(**cfgd)
            model = Sequential.from_config(meta["model_config"])
            for k, p in model.params().items():
                p[...] = d[f"param/{k}"]
            opt = Adam(lr=cfg.lr)
            opt.t = meta["adam_t"]
            for key in d.files:
                if key.startswith("adam/"):
                    _, name, k = key.split("/")
                    opt.state.setdefault(name, {})[k] = d[key].copy()
            rng = np.random.default_rng()
            rng.bit_generator.state = meta["rng"]
            visited = np.unpackbits(d["visited"])[: ws.N_STATES].astype(bool)
            tr = cls(
                cfg,
                model=model,
                opt=opt,
                rng=rng,
                buf_idx=d["buf_idx"].copy(),
                buf_g=d["buf_g"].copy(),
                buf_n=meta["buf_n"],
                buf_pos=meta["buf_pos"],
                games=meta["games"],
                steps=meta["steps"],
                states_seen=meta["states_seen"],
                seconds=meta["seconds"],
                visited=visited,
            )
        return tr
