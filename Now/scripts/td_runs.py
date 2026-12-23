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


def sheep_winning(sol, s: ws.State) -> bool:
    v = sol.value_of(s)
    return (v == 1) == (s.turn == ws.SHEEP)


def match_starts(sol, sheep_player, starts: list[ws.State], per_start: int, wolf_seed: int) -> dict:
    wolf = game.IdealPlayer(sol, rng=wolf_seed)
    losses = []
    for s in starts:
        lost = sum(game.play(wolf, sheep_player, s)[0] == ws.WOLF for _ in range(per_start))
        losses.append(int(lost))
    return {"losses": int(sum(losses)), "games": per_start * len(starts), "per_start": losses}


def final(per_start: int, n_sel: int = 400, n_fin: int = 1000) -> None:
    """Wybór λ i ziarna na walidacji, potem test, partie z innym ziarnem wilka, przeszukiwanie, nowe starty."""
    from wio import search

    t0 = time.perf_counter()
    judge = Judge()
    sol = judge.sol
    runs = {}
    for lam in LAMS:
        for s in SEEDS:
            p = OUT / f"{tag(lam, s)}.json"
            if p.exists():
                runs[tag(lam, s)] = {"lam": lam, "seed": s, **json.loads(p.read_text())}

    # 1) wybór λ na walidacji: przegrane partie i utrzymanie wygranej owiec w pozycjach decyzyjnych
    by_lam = {}
    for lam in LAMS:
        rs = [r for r in runs.values() if r["lam"] == lam]
        if not rs:
            continue
        dec = np.array([r["final_val"]["val_keep_win_sheep_decision"] for r in rs])
        allw = np.array([r["final_val"]["val_keep_win_sheep"] for r in rs])
        loss = np.array([r["final_val"]["sheep_losses"] for r in rs])
        by_lam[f"{lam:g}"] = {
            "lam": lam,
            "seeds": [r["seed"] for r in rs],
            "keep_win_sheep_decision": dec.tolist(),
            "keep_win_sheep": allw.tolist(),
            "sheep_losses_400": loss.tolist(),
            "mean_decision": float(dec.mean()),
            "std_decision": float(dec.std(ddof=1)) if len(dec) > 1 else 0.0,
            "mean_losses": float(loss.mean()),
        }
    # najpierw partie (cel gry), przy remisie ocena pozycji decyzyjnych
    best_lam = max(by_lam.values(), key=lambda d: (-d["mean_losses"], d["mean_decision"]))["lam"]
    cand = [r for r in runs.values() if r["lam"] == best_lam]
    best_run = max(cand, key=lambda r: (-r["final_val"]["sheep_losses"], r["final_val"]["val_keep_win_sheep_decision"]))
    rl_name = tag(best_lam, best_run["seed"])
    print(f"wybrane λ = {best_lam}, ziarno {best_run['seed']}", flush=True)
    rl = nets.load_model(OUT / f"{rl_name}.pt")
    nets.save_model(rl, DATA_DIR / "td_rl.pt")
    sup_file = "value_mlp_03.pt" if (DATA_DIR / "value_mlp_03.pt").exists() else "value_mlp.pt"
    sup = nets.load_model(DATA_DIR / sup_file)

    # 2) test: pozycje (raz, na końcu)
    test = {
        "rl": nets.position_metrics(rl, sol, judge.split["test"], judge.decision),
        "supervised": nets.position_metrics(sup, sol, judge.split["test"], judge.decision),
    }
    # 3) wszystkie ziarna wybranego λ: 1000 partii z innym ziarnem wilka (rozrzut między ziarnami)
    seeds_final = {}
    for r in cand:
        m = nets.load_model(OUT / f"{tag(best_lam, r['seed'])}.pt")
        seeds_final[str(r["seed"])] = judge.games(m, n_fin, WOLF_SEED_FINAL)["sheep_losses"]
    print("ziarna:", seeds_final, flush=True)

    # 4) przeszukiwanie: wybór gracza na partiach z ziarnem wyboru, wynik z ziarnem finalnym
    models = {"rl": rl, "supervised": sup}
    depth_select, depth_final = {}, {}
    for kind, m in models.items():
        for d in (1, 2, 3):
            pl = lambda m=m, d=d: search.SearchPlayer(m, d)  # noqa: E731
            sel = game.match(game.IdealPlayer(sol, rng=WOLF_SEED_SELECT), pl(), n_sel)["wolf_wins"]
            fin = game.match(game.IdealPlayer(sol, rng=WOLF_SEED_FINAL), pl(), n_fin)["wolf_wins"]
            depth_select[f"{kind}_d{d}"] = sel
            lo, hi = game.wilson(fin, n_fin)
            depth_final[f"{kind}_d{d}"] = {"losses": fin, "games": n_fin, "wilson": [lo, hi]}
            print(kind, d, sel, fin, flush=True)
    win_key = min(depth_select, key=lambda k: (depth_select[k], int(k[-1]), k != "rl_d" + k[-1]))
    winner = {"kind": win_key.rsplit("_d", 1)[0], "depth": int(win_key[-1])}

    def best_depth(kind: str) -> int:
        return min((1, 2, 3), key=lambda d: (depth_select[f"{kind}_d{d}"], d))

    # 5) nowe starty (poza rozkładem treningowym)
    starts = [s for s in new_starts() if sheep_winning(sol, s)]
    novel = {}
    for kind, m in models.items():
        for d in (1, 3):
            novel[f"{kind}_d{d}"] = match_starts(sol, search.SearchPlayer(m, d), starts, per_start, WOLF_SEED_FINAL)
            print("nowe starty", kind, d, novel[f"{kind}_d{d}"]["losses"], flush=True)
    rl_visited = np.unpackbits(np.load(OUT / f"{rl_name}_visited.npy"))[: ws.N_STATES].astype(bool)

    out = {
        "lams": list(LAMS),
        "seeds": list(SEEDS),
        "selection_rule": "najmniej przegranych w 400 partiach walidacyjnych, remis: wyższe keep_win_sheep_decision",
        "by_lam": by_lam,
        "chosen": {"lam": best_lam, "seed": best_run["seed"], "run": rl_name},
        "supervised_file": sup_file,
        "curves": {k: r["curve"] for k, r in runs.items()},
        "final_val": {k: r["final_val"] for k, r in runs.items()},
        "train_seconds": {k: r["train_seconds"] for k, r in runs.items()},
        "test": test,
        "seeds_final_1000": seeds_final,
        "depth_select_400": depth_select,
        "depth_final_1000": depth_final,
        "winner": winner,
        "new_starts": {
            "n_starts": len(starts),
            "per_start": per_start,
            "starts": [ws.state_index(s) for s in starts],
            "results": novel,
            "rl_visited_starts": int(sum(rl_visited[ws.state_index(s)] for s in starts)),
        },
        "wolf_seed_select": WOLF_SEED_SELECT,
        "wolf_seed_final": WOLF_SEED_FINAL,
        "seconds": time.perf_counter() - t0,
    }
    (DATA_DIR / "06_rl.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    fp = {
        "supervised": {"file": sup_file, "depth": best_depth("supervised")},
        "rl": {"file": "td_rl.pt", "lam": best_lam, "seed": best_run["seed"], "depth": best_depth("rl")},
        "winner": winner,
    }
    (DATA_DIR / "final_player.json").write_text(json.dumps(fp, indent=1, ensure_ascii=False), encoding="utf-8")
    print("gotowe", winner, round(out["seconds"]), "s", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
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
    f = sub.add_parser("final")
    f.add_argument("--per-start", type=int, default=100)
    f.add_argument("--n-sel", type=int, default=400)
    f.add_argument("--n-fin", type=int, default=1000)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.lam, a.seed, a.games, a.eval_every, a.threads)
    elif a.cmd == "grid":
        grid(a.workers, a.games, a.eval_every)
    else:
        final(a.per_start, a.n_sel, a.n_fin)
