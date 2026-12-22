"""Zadanie 6: trening TD(λ) przez self-play, ocena z solverem jako sędzią.

Jeden przebieg (wznawia się sam z checkpointu ``data/td_<tag>.npz``)::

    uv run python scripts/train_td.py run --lam 0.7 --tag lam0.7
    uv run python scripts/train_td.py run --lam 0.7 --no-cut --tag lam0.7_nocut
    uv run python scripts/train_td.py run --lam 0.7 --tag q --quick     # test dymny

Zestawienie końcowe (po przebiegach)::

    uv run python scripts/train_td.py summary --tags lam0,lam0.7,lam1,lam0.7_nocut

Dodatkowa weryfikacja wybranych przebiegów (10 000 partii owiec przy d = 1,
pełna ocena przy d = 3), dopisywana do ``data/ws_td.json`` pod kluczem ``verify``::

    uv run python scripts/train_td.py verify --tags lam0,lam0.7

Solver jest używany wyłącznie w funkcjach ``evaluate*`` (sędzia). Trening
(``wilk.ws_td``) nie ma do niego dostępu.

Wyniki: krzywe uczenia w ``data/ws_td_<tag>.json``, zestawienie
w ``data/ws_td.json``, log w ``data/td_<tag>.log``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from wilk import wolfsheep as ws
from wilk import ws_search as wsr
from wilk import ws_td as td
from wilk import ws_value as wv
from wilk.nn import Sequential
from wilk.wolfsheep_solve import DATA_DIR, load_solution

EPS = (0.05, 0.1, 0.3)


# ---------------------------------------------------------------------------
# Ocena (sędzia)
# ---------------------------------------------------------------------------


class Judge:
    def __init__(self) -> None:
        self.sol = load_solution()
        self.split = wv.load_split(self.sol)
        self.decision = wv.decision_mask(self.sol)
        self.sets = {}
        for part in ("test", "val"):
            idx = self.split[part]
            turn, v = idx % 2, self.sol.value[idx]
            sheep = idx[(turn == ws.SHEEP) & (v == 1)]
            wolf = idx[(turn == ws.WOLF) & (v == 1)]
            wolf = np.random.default_rng(0).choice(wolf, size=min(10_000, len(wolf)), replace=False)
            self.sets[part] = (sheep, wolf)
        self.dec_sheep = np.flatnonzero(self.decision & (np.arange(ws.N_STATES) % 2 == ws.SHEEP))

    def keep_win(self, model, depth=1, part="test") -> dict:
        sheep, wolf = self.sets[part]
        ks = self.sol.value[wsr.search_children(model, sheep, depth)] == -1
        kw = self.sol.value[wsr.search_children(model, wolf, depth)] == -1
        dec = self.decision[sheep]
        return {
            "keep_win_sheep": float(ks.mean()),
            "keep_win_wolf": float(kw.mean()),
            "keep_win_sheep_decision": float(ks[dec].mean()),
        }

    def games(self, make_player, n_sheep: int, n_wolf: int) -> dict:
        out = {
            "sheep_vs_det": wv.match(wv.IdealPlayer(self.sol), make_player(), 8)["sheep_wins"],
            "sheep_vs_ideal": wv.match(wv.IdealPlayer(self.sol, rng=1), make_player(), n_sheep)["sheep_wins"],
            "n_sheep": n_sheep,
            "n_wolf": n_wolf,
        }
        for j, e in enumerate(EPS):
            sheep = wv.NoisyPlayer(wv.IdealPlayer(self.sol, rng=200 + j), e, rng=300 + j)
            out[f"wolf_vs_eps_{e}"] = wv.match(make_player(), sheep, n_wolf)["wolf_wins"]
        return out

    def coverage(self, visited: np.ndarray) -> dict:
        return {
            "coverage_decision": float(visited[self.decision].mean()),
            "coverage_decision_sheep": float(visited[self.dec_sheep].mean()),
            "visited_states": int(visited.sum()),
        }

    def full(self, model, depth=1, n_sheep=1000, n_wolf=1000) -> dict:
        r = self.keep_win(model, depth)
        r.update(self.games(lambda: wsr.SearchPlayer(model, depth), n_sheep, n_wolf))
        return r


# ---------------------------------------------------------------------------
# Przebieg
# ---------------------------------------------------------------------------


def run(args) -> None:
    tag = args.tag
    ckpt = DATA_DIR / f"td_{tag}.npz"
    curve_path = DATA_DIR / f"ws_td_{tag}.json"
    cfg = td.TDConfig(
        lam=args.lam,
        cut=args.cut,
        total_games=args.games,
        games_per_iter=args.games_per_iter,
        steps_per_iter=args.steps_per_iter,
        gamma=args.gamma,
        seed=args.seed,
    )
    if args.quick:
        cfg.total_games, cfg.games_per_iter, cfg.steps_per_iter = 2048, 128, 16
        args.eval_every, args.curve_games = 1024, 16
    if ckpt.exists():
        tr = td.TDTrainer.load(ckpt)
        curve = json.loads(curve_path.read_text())["curve"] if curve_path.exists() else []
        print(f"wznowiono {tag}: {tr.games} partii", flush=True)
    else:
        tr, curve = td.TDTrainer(cfg), []
    judge = Judge()
    t_eval = 0.0

    def evaluate():
        nonlocal t_eval
        t0 = time.perf_counter()
        r = {
            "games": tr.games,
            "steps": tr.steps,
            "train_seconds": tr.seconds,
            "epsilon": tr.epsilon(),
            "states_seen": tr.states_seen,
        }
        r.update(judge.keep_win(tr.model))
        r.update(judge.games(lambda: wv.NetPlayer(tr.model), args.curve_games, args.curve_games))
        r.update(judge.coverage(tr.visited))
        t_eval += time.perf_counter() - t0
        curve.append(r)
        print(
            f"[{tag}] partie {tr.games:>8}  ε {r['epsilon']:.3f}  utrzym. owce {r['keep_win_sheep']:.4f} "
            f"wilk {r['keep_win_wolf']:.4f}  owce vs idealny {r['sheep_vs_ideal']}/{args.curve_games} "
            f"det {r['sheep_vs_det']}/8  "
            f"pokrycie decyz. {r['coverage_decision']:.3f}  ({tr.seconds:.0f} s treningu)",
            flush=True,
        )

    if not curve:
        evaluate()
    next_eval = (tr.games // args.eval_every + 1) * args.eval_every
    recent = []
    while tr.games < cfg.total_games:
        info = tr.iteration()
        recent.append(info)
        if tr.games >= next_eval or tr.games >= cfg.total_games:
            evaluate()
            curve[-1]["selfplay"] = {
                k: float(np.mean([i[k] for i in recent]))
                for k in ("loss", "sheep_win_rate_selfplay", "mean_len", "play_s", "train_s")
            }
            curve[-1]["games_per_s"] = sum(args.games_per_iter for _ in recent) / sum(
                i["play_s"] + i["train_s"] for i in recent
            )
            recent = []
            next_eval += args.eval_every
            tr.save(ckpt)
            tr.model.save(DATA_DIR / f"td_{tag}_model.npz")
            curve_path.write_text(
                json.dumps(
                    {
                        "tag": tag,
                        "cfg": {**cfg.__dict__, "hidden": list(cfg.hidden)},
                        "eval_seconds": t_eval,
                        "curve": curve,
                    },
                    indent=1,
                )
            )
    print(f"[{tag}] koniec: {tr.games} partii, {tr.seconds:.0f} s treningu, {t_eval:.0f} s oceny", flush=True)


# ---------------------------------------------------------------------------
# Zestawienie
# ---------------------------------------------------------------------------


def summary(args) -> None:
    judge = Judge()
    out = {"runs": {}}
    tags = args.tags.split(",")
    for tag in tags:
        c = json.loads((DATA_DIR / f"ws_td_{tag}.json").read_text())
        model = Sequential.from_file(DATA_DIR / f"td_{tag}_model.npz")
        last = c["curve"][-1]
        val = judge.keep_win(model, 1, part="val")
        out["runs"][tag] = {"cfg": c["cfg"], "final_curve_point": last, "val": val, "eval_seconds": c["eval_seconds"]}
        print(f"[summary] {tag}: val owce {val['keep_win_sheep']:.4f} wilk {val['keep_win_wolf']:.4f}", flush=True)
    # najlepszy λ: na walidacji (utrzymanie wygranej owiec, potem wilka), tylko przebiegi z ucinaniem
    cand = [t for t in tags if out["runs"][t]["cfg"]["cut"]] or tags
    best = max(cand, key=lambda t: (out["runs"][t]["val"]["keep_win_sheep"], out["runs"][t]["val"]["keep_win_wolf"]))
    out["best"] = best
    print(f"[summary] najlepszy: {best}", flush=True)

    # pełna ocena końcowa wszystkich przebiegów przy d = 1 (1000 partii)
    for tag in tags:
        model = Sequential.from_file(DATA_DIR / f"td_{tag}_model.npz")
        out["runs"][tag]["final_d1"] = judge.full(model, 1, args.games, args.games)
        print(f"[summary] {tag} d=1: {out['runs'][tag]['final_d1']}", flush=True)
        (DATA_DIR / "ws_td.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    # najlepszy RL z przeszukiwaniem
    best_model = Sequential.from_file(DATA_DIR / f"td_{best}_model.npz")
    out["best_search"] = []
    for d in args.depths:
        t0 = time.perf_counter()
        r = judge.full(best_model, d, args.games, args.games)
        r["depth"] = d
        r["seconds"] = time.perf_counter() - t0
        out["best_search"].append(r)
        print(
            f"[summary] {best} d={d}: owce {r['keep_win_sheep']:.4f} wilk {r['keep_win_wolf']:.4f} "
            f"vs idealny {r['sheep_vs_ideal']}/{r['n_sheep']} det {r['sheep_vs_det']}/8",
            flush=True,
        )
        (DATA_DIR / "ws_td.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    # porównanie końcowe: losowy, nadzorowane, RL; d = 1 i d = 3
    sup = json.loads((DATA_DIR / "ws_supervised.json").read_text())
    n_sup = sup["split"]["train"]
    best_run = out["runs"][best]["final_curve_point"]
    contenders = [
        ("losowy", None, None, 0, 0),
        ("nadzorowany B_none", DATA_DIR / "ws_value_B_none.npz", sup["variants"]["B_none"]["seconds"], n_sup, None),
        (
            "nadzorowany B_path_ft (finalny)",
            wv.MODEL_PATH,
            sup["variants"]["B_path"]["seconds"]
            + json.loads((DATA_DIR / "ws_search.json").read_text())["tune"]["variants"]["B_path_ft"]["seconds"],
            n_sup,
            None,
        ),
        (
            f"RL TD(λ) {best}",
            DATA_DIR / f"td_{best}_model.npz",
            best_run["train_seconds"],
            best_run["states_seen"],
            best_run["games"],
        ),
    ]
    rows = []
    for name, path, secs, n_examples, n_games in contenders:
        for d in (1, 3):
            if path is None:
                rnd = wv.random_position_metrics(judge.sol, judge.split["test"], judge.decision)
                g = judge.games(lambda: wv.RandomPlayer(5), args.games, args.games)
                r = {"keep_win_sheep": rnd["keep_win_sheep"], "keep_win_wolf": rnd["keep_win_wolf"], **g}
                if d == 3:
                    continue
            else:
                r = judge.full(Sequential.from_file(path), d, args.games, args.games)
            r.update(
                {"model": name, "depth": d, "train_seconds": secs, "examples": n_examples, "selfplay_games": n_games}
            )
            rows.append(r)
            print(
                f"[summary] {name} d={d}: owce {r['keep_win_sheep']:.4f} "
                f"vs idealny {r['sheep_vs_ideal']}/{r['n_sheep']}",
                flush=True,
            )
            out["comparison"] = rows
            (DATA_DIR / "ws_td.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    # przykładowa partia: najlepszy RL (d = 1) jako owce przeciw idealnemu deterministycznemu wilkowi
    w, game = wv.play(wv.IdealPlayer(judge.sol), wv.NetPlayer(best_model), ws.initial_state())
    out["example_game"] = {"winner": int(w), "states": [ws.state_index(s) for s in game]}
    (DATA_DIR / "ws_td.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


def verify(args) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from verify_search import wilson

    judge = Judge()
    out = json.loads((DATA_DIR / "ws_td.json").read_text())
    rows = []
    for tag in args.tags.split(","):
        model = Sequential.from_file(DATA_DIR / f"td_{tag}_model.npz")
        t0 = time.perf_counter()
        r = wv.match(wv.IdealPlayer(judge.sol, rng=2024), wv.NetPlayer(model), args.games)
        lo, hi = wilson(r["wolf_wins"], args.games)
        row = {
            "tag": tag,
            "games": args.games,
            "losses_d1": r["wolf_wins"],
            "ci95_d1": [lo, hi],
            "seconds_d1": time.perf_counter() - t0,
            "full_d3": judge.full(model, 3, args.full_games, args.full_games),
        }
        rows.append(row)
        print(
            f"[verify] {tag}: d=1 przegrane {row['losses_d1']}/{args.games} CI [{100 * lo:.3f}%, {100 * hi:.3f}%]; "
            f"d=3 owce {row['full_d3']['keep_win_sheep']:.4f} "
            f"vs idealny {row['full_d3']['sheep_vs_ideal']}/{row['full_d3']['n_sheep']} "
            f"det {row['full_d3']['sheep_vs_det']}/8",
            flush=True,
        )
    out["verify"] = rows
    (DATA_DIR / "ws_td.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--lam", type=float, required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--no-cut", dest="cut", action="store_false")
    r.add_argument("--games", type=int, default=1_500_000)
    r.add_argument("--games-per-iter", type=int, default=256)
    r.add_argument("--steps-per-iter", type=int, default=64)
    r.add_argument("--gamma", type=float, default=0.98)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--eval-every", type=int, default=100_000)
    r.add_argument("--curve-games", type=int, default=200)
    r.add_argument("--quick", action="store_true")
    s = sub.add_parser("summary")
    s.add_argument("--tags", required=True)
    s.add_argument("--games", type=int, default=1000)
    s.add_argument("--depths", type=lambda x: [int(d) for d in x.split(",")], default=[1, 2, 3, 4, 6])
    v = sub.add_parser("verify")
    v.add_argument("--tags", required=True)
    v.add_argument("--games", type=int, default=10_000)
    v.add_argument("--full-games", type=int, default=1000)
    args = ap.parse_args()
    {"run": run, "summary": summary, "verify": verify}[args.cmd](args)


if __name__ == "__main__":
    main()
