"""Uczenie ze wzmocnieniem: self-play i TD(λ) w wersji offline (forward view), w PyTorchu.

Sieć uczy się wyłącznie z wyników partii, które rozgrywa sama ze sobą.
Rozwiązanie gry nie jest używane do wyboru ruchów, celów ani wag; służy tylko
jako sędzia przy ocenie.

λ-zwrot z negamaxem
-------------------
Wartości są liczone z perspektywy strony na ruchu, więc przy przejściu do
następnego stanu zmieniamy znak. Dla partii :math:`s_0, \\dots, s_T`
(:math:`r_T = \\pm 1` z reguł, z perspektywy strony na ruchu w :math:`s_T`):

.. math::
    G_T = r_T, \\qquad
    G_t = \\gamma \\Bigl[(1 - \\lambda)\\bigl(-\\hat{V}(s_{t+1})\\bigr)
          + \\lambda \\bigl(-G_{t+1}\\bigr)\\Bigr].

:math:`\\lambda = 0` to TD(0), :math:`\\lambda = 1` to wynik partii (Monte Carlo).

Ruch eksploracyjny ucina zwrot: zamiast dalszej części partii bierzemy
jednokrokową ocenę gry zachłannej :math:`\\gamma \\max_m(-\\hat{V}(s_k \\oplus m))`,
bo chcemy wartości gry zachłannej, a losowy błąd nie mówi o niej nic.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from . import game, nets
from . import wolfsheep as ws


def lambda_returns(
    values: np.ndarray,
    terminal_value: float,
    lam: float,
    gamma: float = 1.0,
    explore: np.ndarray | None = None,
    greedy: np.ndarray | None = None,
) -> np.ndarray:
    """λ-zwroty jednej partii; ``values`` to :math:`\\hat{V}(s_t)` dla :math:`t = 0..T-1`."""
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


def random_starts(n: int, rng: np.random.Generator) -> np.ndarray:
    """Indeksy losowych startów: kolumna wilka i strona zaczynająca losowane jednostajnie."""
    starts = np.array([ws.state_index(s) for s in game.all_starts()], dtype=np.int64)
    return starts[rng.integers(0, len(starts), size=n)]


@dataclass
class Game:
    states: np.ndarray  # s_0..s_T
    explore: np.ndarray  # czy ruch w s_t był losowy
    greedy: np.ndarray  # max_m -V(s_t ⊕ m) z chwili gry
    terminal_value: int  # r_T
    winner: int


def self_play(model: nn.Module, n_games: int, eps: float, rng: np.random.Generator, starts=None) -> list[Game]:
    """``n_games`` partii równolegle; sieć gra obiema stronami, eksploracja ε-zachłanna."""
    cur = random_starts(n_games, rng) if starts is None else np.asarray(starts, dtype=np.int64).copy()
    traj = [[int(s)] for s in cur]
    expl: list[list[bool]] = [[] for _ in range(n_games)]
    greedy: list[list[float]] = [[] for _ in range(n_games)]
    active = np.arange(n_games)
    while len(active):
        idx = cur[active]
        scores, child, valid = nets.move_scores(model, idx)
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
        term, _ = game.rule_terminal(nxt)
        active = active[~term]
    last = np.array([t[-1] for t in traj])
    _, tval = game.rule_terminal(last)
    out = []
    for gi in range(n_games):
        r_T = int(tval[gi])
        turn = traj[gi][-1] % 2
        out.append(
            Game(
                np.array(traj[gi], dtype=np.int64),
                np.array(expl[gi], dtype=bool),
                np.array(greedy[gi]),
                r_T,
                turn if r_T == 1 else 1 - turn,
            )
        )
    return out


def game_targets(model: nn.Module, games: list[Game], lam: float, gamma: float, cut: bool = True):
    """Stany nieterminalne partii i ich λ-zwroty."""
    all_states = np.concatenate([g.states[:-1] for g in games])
    values = nets.predict_indices(model, all_states)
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
    return all_states, np.concatenate(out).astype(np.float32)


@dataclass
class TDConfig:
    lam: float = 0.7
    gamma: float = 0.98
    cut: bool = True
    eps_start: float = 0.2
    eps_end: float = 0.02
    total_games: int = 100_000
    games_per_iter: int = 256
    steps_per_iter: int = 32
    batch_size: int = 256
    lr: float = 1e-3
    buffer_size: int = 200_000
    seed: int = 0
    hidden: tuple[int, ...] = (128, 64)


class TDTrainer:
    """Trening TD(λ): sieć ``ValueMLP``, Adam, bufor powtórek, licznik partii, odwiedzone stany."""

    def __init__(self, cfg: TDConfig, device: str | torch.device = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        nets.set_seed(cfg.seed)
        self.model = nets.ValueMLP(cfg.hidden).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.rng = np.random.default_rng(cfg.seed + 1)
        self.buf_idx = np.zeros(cfg.buffer_size, dtype=np.int64)
        self.buf_g = np.zeros(cfg.buffer_size, dtype=np.float32)
        self.buf_n = self.buf_pos = 0
        self.games = self.steps = self.states_seen = 0
        self.seconds = 0.0
        self.visited = np.zeros(ws.N_STATES, dtype=bool)

    def epsilon(self) -> float:
        """ε malejące liniowo od ``eps_start`` do ``eps_end``."""
        frac = min(1.0, self.games / max(1, self.cfg.total_games))
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def _push(self, idx: np.ndarray, g: np.ndarray) -> None:
        size = self.cfg.buffer_size
        pos = (self.buf_pos + np.arange(len(idx))) % size
        self.buf_idx[pos], self.buf_g[pos] = idx, g
        self.buf_pos = int((self.buf_pos + len(idx)) % size)
        self.buf_n = int(min(size, self.buf_n + len(idx)))

    def iteration(self) -> dict:
        """Paczka partii self-play i ``steps_per_iter`` kroków Adama na buforze."""
        t0 = time.perf_counter()
        n = min(self.cfg.games_per_iter, self.cfg.total_games - self.games)
        games = self_play(self.model, n, self.epsilon(), self.rng)
        idx, g = game_targets(self.model, games, self.cfg.lam, self.cfg.gamma, self.cfg.cut)
        self._push(idx, g)
        self.visited[idx] = True
        self.games += n
        self.states_seen += len(idx)
        self.model.train()
        loss_sum = 0.0
        for _ in range(self.cfg.steps_per_iter):
            b = self.rng.integers(0, self.buf_n, size=self.cfg.batch_size)
            xb = torch.from_numpy(game.encode_indices(self.buf_idx[b])).to(self.device, torch.float32)
            yb = torch.from_numpy(self.buf_g[b]).to(self.device)[:, None]
            loss = nn.functional.mse_loss(self.model(xb), yb)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            loss_sum += loss.item()
        self.model.eval()
        self.steps += self.cfg.steps_per_iter
        self.seconds += time.perf_counter() - t0
        return {
            "games": self.games,
            "loss": loss_sum / self.cfg.steps_per_iter,
            "sheep_win_rate_selfplay": sum(gm.winner == ws.SHEEP for gm in games) / n,
            "mean_len": float(np.mean([len(gm.states) - 1 for gm in games])),
            "seconds": self.seconds,
        }

    def run(self, eval_every: int = 0, evaluate=None, max_seconds: float | None = None, verbose: bool = False):
        """Trenuje do ``total_games``; co ``eval_every`` partii woła ``evaluate(model)`` i zapisuje wynik."""
        history = []
        next_eval = eval_every
        while self.games < self.cfg.total_games:
            rec = self.iteration()
            if eval_every and evaluate is not None and (self.games >= next_eval or self.games >= self.cfg.total_games):
                rec.update(evaluate(self.model))
                rec["visited"] = int(self.visited.sum())
                next_eval += eval_every
                history.append(rec)
                if verbose:
                    print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
            if max_seconds is not None and self.seconds > max_seconds:
                break
        return history

    def config_dict(self) -> dict:
        d = asdict(self.cfg)
        d["hidden"] = list(self.cfg.hidden)
        return d
