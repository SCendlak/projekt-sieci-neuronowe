"""Przebiegi TD(λ) self-play do notebooka 06 (długie obliczenia poza notebookiem).

    uv run python scripts/td_runs.py run --lam 0.7 --seed 0
    uv run python scripts/td_runs.py grid --workers 3        # λ × ziarna, po kilka procesów naraz
    uv run python scripts/td_runs.py final                   # test i partie dla wybranego λ

Każdy przebieg zapisuje krzywą uczenia (``data/td/td_lam{λ}_s{ziarno}.json``)
i wagi (``.pt``). Wybór λ odbywa się tylko na zbiorze walidacyjnym i partiach
z jednym ziarnem wilka; test i 1000 partii z innym ziarnem liczy ``final``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np
import torch

from wio import game, nets, td
from wio import wolfsheep as ws
from wio.solver import DATA_DIR, load_solution

OUT = DATA_DIR / "td"
LAMS = (0.0, 0.4, 0.7, 0.9, 1.0)
SEEDS = (0, 1, 2)
VAL_SUB = 20_000
WOLF_SEED_SELECT = 1
WOLF_SEED_FINAL = 2025


def tag(lam: float, seed: int) -> str:
    return f"td_lam{lam:g}_s{seed}"


class Judge:
    """Sędzia: miary na pozycjach walidacyjnych i partie z idealnym wilkiem (solver tylko tu)."""

    def __init__(self) -> None:
        self.sol = load_solution()
        self.split = game.load_split(self.sol)
        self.decision = game.decision_mask(self.sol)
        rng = np.random.default_rng(0)
        self.val_sub = rng.choice(self.split["val"], size=VAL_SUB, replace=False)

    def positions(self, model, idx) -> dict:
        m = nets.position_metrics(model, self.sol, idx, self.decision)
        keys = ("sign_acc", "sign_acc_balanced", "keep_win_sheep", "keep_win_wolf", "keep_win_sheep_decision")
        return {k: m[k] for k in keys}

    def games(self, model, n: int, wolf_seed: int) -> dict:
        r = game.match(game.IdealPlayer(self.sol, rng=wolf_seed), nets.NetPlayer(model), n)
        return {"sheep_losses": r["wolf_wins"], "n_games": n}

    def coverage(self, visited: np.ndarray) -> dict:
        reach = self.sol.reachable_mask & ~self.sol.terminal_mask
        dec_sheep = self.decision & (np.arange(ws.N_STATES) % 2 == ws.SHEEP)
        return {
            "visited": int(visited.sum()),
            "coverage_reachable": float(visited[reach].mean()),
            "coverage_decision_sheep": float(visited[dec_sheep].mean()),
        }


def run(lam: float, seed: int, games: int, eval_every: int, threads: int) -> None:
    torch.set_num_threads(threads)
    OUT.mkdir(parents=True, exist_ok=True)
    name = tag(lam, seed)
    judge = Judge()
    cfg = td.TDConfig(lam=lam, seed=seed, total_games=games, steps_per_iter=64)
    tr = td.TDTrainer(cfg)
    t_eval = 0.0

    def evaluate(model) -> dict:
        nonlocal t_eval
        t0 = time.perf_counter()
        r = {"epsilon": tr.epsilon(), "states_seen": tr.states_seen}
        r.update({f"val_{k}": v for k, v in judge.positions(model, judge.val_sub).items()})
        r.update(judge.games(model, 100, WOLF_SEED_SELECT))
        r.update(judge.coverage(tr.visited))
        t_eval += time.perf_counter() - t0
        return r

    curve = [{"games": 0, "seconds": 0.0, **evaluate(tr.model)}]
    curve += tr.run(eval_every=eval_every, evaluate=evaluate, verbose=True)
    final = {f"val_{k}": v for k, v in judge.positions(tr.model, judge.split["val"]).items()}
    final.update(judge.games(tr.model, 400, WOLF_SEED_SELECT))
    nets.save_model(tr.model, OUT / f"{name}.pt")
    np.save(OUT / f"{name}_visited.npy", np.packbits(tr.visited))
    (OUT / f"{name}.json").write_text(
        json.dumps(
            {
                "cfg": tr.config_dict(),
                "curve": curve,
                "final_val": final,
                "train_seconds": tr.seconds,
                "eval_seconds": t_eval,
            },
            indent=1,
        )
    )
    print(f"[{name}] gotowe: {final}", flush=True)


def grid(workers: int, games: int, eval_every: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(lam, s) for s in SEEDS for lam in LAMS if not (OUT / f"{tag(lam, s)}.json").exists()]
    running: list[subprocess.Popen] = []
    while jobs or running:
        running = [p for p in running if p.poll() is None]
        while jobs and len(running) < workers:
            lam, s = jobs.pop(0)
            log = open(OUT / f"{tag(lam, s)}.log", "w")  # noqa: SIM115
            cmd = [sys.executable, __file__, "run", "--lam", str(lam), "--seed", str(s), "--games", str(games)]
            cmd += ["--eval-every", str(eval_every), "--threads", "1"]
            running.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
            print(f"start {tag(lam, s)}", flush=True)
        time.sleep(5)
    print("siatka gotowa", flush=True)


def new_starts() -> list[ws.State]:
    """Starty spoza standardowych: owce na starcie, wilk na dowolnym ciemnym polu wierszy 4 do 7, obie strony."""
    std = set(ws.state_index(s) for s in game.all_starts())
    out = []
    for first in ("wolf", "sheep"):
        for sq in range(ws.N_SQUARES):
            r, _ = ws.coords(sq)
            if r < 4 or (1 << sq) & ws.START_SHEEP:
                continue
            s = ws.State(ws.START_SHEEP, sq, ws.WOLF if first == "wolf" else ws.SHEEP)
            if ws.state_index(s) not in std:
                out.append(s)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--lam", type=float, required=True)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--games", type=int, default=1_500_000)
    r.add_argument("--eval-every", type=int, default=100_000)
    r.add_argument("--threads", type=int, default=2)
    g = sub.add_parser("grid")
    g.add_argument("--workers", type=int, default=3)
    g.add_argument("--games", type=int, default=1_500_000)
    g.add_argument("--eval-every", type=int, default=100_000)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.lam, a.seed, a.games, a.eval_every, a.threads)
    else:
        grid(a.workers, a.games, a.eval_every)
