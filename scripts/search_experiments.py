"""Zadanie 5b: dostrojenie wag sieci i sieć + płytkie przeszukiwanie.

Uruchomienie (z katalogu projektu, po ``scripts/train_supervised.py``)::

    uv run python scripts/search_experiments.py               # tune, search, errors
    uv run python scripts/search_experiments.py --stages search

Etapy:

* ``tune`` – B_path z mnożnikiem ×30 oraz dotrenowanie finalnego B_path
  (lr 1e-4, 50 000 kroków). Miary przy d = 1 i mecze. Jeśli któryś wariant
  ma wyższe utrzymanie wygranej owiec na WALIDACJI niż obecny model finalny,
  staje się nowym modelem finalnym (``data/ws_value.npz``);
* ``search`` – model finalny i słabszy B_none z przeszukiwaniem na
  d ∈ {1, 2, 3, 4, 6}: miary na teście, mecze, czas ruchu;
* ``errors`` – jeśli model finalny przy d = 4 nie wygrywa wszystkich partii
  z idealnym wilkiem, zapisuje pozycje, w których się myli.

Wyniki: ``data/ws_search.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter

import numpy as np

from wilk import wolfsheep as ws
from wilk import ws_search as wsr
from wilk import ws_value as wv
from wilk.nn import MSE, Adam, Sequential, fit_steps
from wilk.wolfsheep_solve import DATA_DIR, load_solution

RESULTS = DATA_DIR / "ws_search.json"
DEPTHS = (1, 2, 3, 4, 6)
EPS = (0.05, 0.1, 0.3)


def save(res: dict) -> None:
    RESULTS.write_text(json.dumps(res, indent=1, ensure_ascii=False))


class TimedPlayer:
    """Opakowanie gracza mierzące łączny czas i liczbę wywołań."""

    def __init__(self, player):
        self.player, self.seconds, self.calls = player, 0.0, 0

    def __call__(self, state):
        t0 = time.perf_counter()
        m = self.player(state)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        return m


def matches(sol, make_player, games: int) -> dict:
    """Owce = gracz przeciw idealnemu wilkowi (det. i losowy) oraz wilk = gracz przeciw owcom z pomyłkami."""
    out = {}
    out["sheep_vs_det"] = wv.match(wv.IdealPlayer(sol), make_player(), 8)["sheep_wins"]
    p = TimedPlayer(make_player())
    out["sheep_vs_ideal"] = wv.match(wv.IdealPlayer(sol, rng=1), p, games)["sheep_wins"]
    out["games"] = games
    for j, e in enumerate(EPS):
        sheep = wv.NoisyPlayer(wv.IdealPlayer(sol, rng=200 + j), e, rng=300 + j)
        out[f"wolf_vs_eps_{e}"] = wv.match(make_player(), sheep, games)["wolf_wins"]
    out["ms_per_call_with_cache"] = 1000 * p.seconds / max(p.calls, 1)
    return out


def keep_win(sol, model, idx, depth) -> float:
    ch = wsr.search_children(model, idx, depth)
    return float(np.mean(sol.value[ch] == -1))


def test_sets(sol, split, n_wolf=10_000):
    test = split["test"]
    turn, v = test % 2, sol.value[test]
    sheep = test[(turn == ws.SHEEP) & (v == 1)]
    wolf_all = test[(turn == ws.WOLF) & (v == 1)]
    wolf = np.random.default_rng(0).choice(wolf_all, size=min(n_wolf, len(wolf_all)), replace=False)
    return sheep, wolf


# ---------------------------------------------------------------------------


def stage_tune(sol, split, res, cfg):
    sup = json.loads((DATA_DIR / "ws_supervised.json").read_text())
    base_cfg = sup["config"]
    decision = wv.decision_mask(sol)
    tr, va = split["train"], split["val"]
    sub = va[: base_cfg["val_subset"]]
    X, y = wv.encode_indices(tr), wv.targets(sol, tr, "B")
    Xs, ys = wv.encode_indices(sub), wv.targets(sol, sub, "B")
    current = sup["final"]["name"]
    rows = {
        current: {
            "source": "zadanie 5",
            "val": sup["variants"][current]["val"],
            "test": sup["variants"][current]["test"],
            "path": f"ws_value_{current}.npz",  # nazwa pliku w DATA_DIR (bez ścieżki bezwzględnej)
        }
    }

    def run(name, model, factor, lr, steps):
        w = wv.path_weights(sol, tr, factor, decision)
        wsub = wv.path_weights(sol, sub, factor, decision)
        t0 = time.perf_counter()
        hist = fit_steps(
            model,
            X,
            y,
            MSE(),
            Adam(lr=lr),
            steps=steps,
            batch_size=base_cfg["batch"],
            X_val=Xs,
            y_val=ys,
            eval_every=base_cfg["eval_every"],
            patience=base_cfg["patience"],
            seed=11,
            sample_weight=w,
            val_sample_weight=wsub,
        )
        secs = time.perf_counter() - t0
        path = DATA_DIR / f"ws_value_{name}.npz"
        model.save(path)
        rows[name] = {
            "source": "zadanie 5b",
            "seconds": secs,
            "steps_done": hist[-1]["step"],
            "best_step": hist[-1]["best_step"],
            "factor": factor,
            "lr": lr,
            "path": path.name,
            "val": wv.position_metrics(model, sol, va, decision),
            "test": wv.position_metrics(model, sol, split["test"], decision),
        }
        print(f"[tune] {name}: {secs:.0f} s, val owce {rows[name]['val']['keep_win_sheep']:.5f}", flush=True)

    run("B_path30", wv.build_model(seed=0), 30.0, base_cfg["lr"], cfg["steps"] or base_cfg["steps"])
    run(
        "B_path_ft",
        Sequential.from_file(DATA_DIR / f"ws_value_{current}.npz"),
        base_cfg["path_factor"],
        1e-4,
        cfg["ft_steps"],
    )

    for name, r in rows.items():
        model = Sequential.from_file(DATA_DIR / r["path"])
        r["matches"] = matches(sol, lambda model=model: wv.NetPlayer(model), cfg["games"])
        mt = r["matches"]
        print(
            f"[tune] {name}: owce vs idealny {mt['sheep_vs_ideal']}/{cfg['games']}, det {mt['sheep_vs_det']}/8",
            flush=True,
        )

    best = max(rows, key=lambda n: (rows[n]["val"]["keep_win_sheep"], rows[n]["val"]["keep_win_wolf"]))
    if best != current:
        shutil.copy(DATA_DIR / rows[best]["path"], wv.MODEL_PATH)
    res["tune"] = {
        "variants": rows,
        "previous_final": current,
        "final": best,
        "rule": "max keep_win_sheep na walidacji, przy remisie keep_win_wolf",
    }
    print(f"[tune] model finalny: {best}", flush=True)


def stage_search(sol, split, res, cfg):
    final = (
        res.get("tune", {}).get("final") or json.loads((DATA_DIR / "ws_supervised.json").read_text())["final"]["name"]
    )
    models = {f"{final} (finalny)": wv.MODEL_PATH, "B_none (słabszy)": DATA_DIR / "ws_value_B_none.npz"}
    sheep_idx, wolf_idx = test_sets(sol, split)
    timing_roots = np.random.default_rng(1).choice(split["test"], size=300, replace=False)
    out = []
    for label, path in models.items():
        model = Sequential.from_file(path)
        for d in cfg["depths"]:
            t0 = time.perf_counter()
            row = {"model": label, "depth": d}
            row["keep_win_sheep"] = keep_win(sol, model, sheep_idx, d)
            row["keep_win_wolf"] = keep_win(sol, model, wolf_idx, d)
            row["n_sheep"], row["n_wolf"] = int(len(sheep_idx)), int(len(wolf_idx))
            # czas ruchu bez pamięci podręcznej: pojedyncze korzenie
            t1 = time.perf_counter()
            for i in timing_roots:
                wsr.search_scores(model, np.array([i]), d)
            row["ms_per_move"] = 1000 * (time.perf_counter() - t1) / len(timing_roots)
            row.update(matches(sol, lambda model=model, d=d: wsr.SearchPlayer(model, d), cfg["games"]))
            row["seconds"] = time.perf_counter() - t0
            out.append(row)
            print(
                f"[search] {label} d={d}: owce {row['keep_win_sheep']:.5f} wilk {row['keep_win_wolf']:.5f} "
                f"| owce vs idealny {row['sheep_vs_ideal']}/{row['games']} det {row['sheep_vs_det']}/8 "
                f"| wilk vs ε {[row[f'wolf_vs_eps_{e}'] for e in EPS]} | {row['ms_per_move']:.1f} ms/ruch "
                f"| {row['seconds']:.0f} s",
                flush=True,
            )
            res["search"] = out
            save(res)
    fin = [r for r in out if r["model"].endswith("(finalny)")]
    perfect = [r["depth"] for r in fin if r["sheep_vs_ideal"] == r["games"] and r["sheep_vs_det"] == 8]
    res["default_depth"] = min(perfect) if perfect else None
    print(f"[search] najmniejsze d z kompletem wygranych: {res['default_depth']}", flush=True)


def stage_errors(sol, res, cfg, depth=4):
    depth = min(depth, max(cfg["depths"]))
    model = Sequential.from_file(wv.MODEL_PATH)
    player = wsr.SearchPlayer(model, depth)
    wolf = wv.IdealPlayer(sol, rng=1)
    starts = wv.all_starts()
    first = Counter()
    for g in range(cfg["games"]):
        s = starts[g % 8]
        while not ws.is_terminal(s):
            if s.turn == ws.SHEEP:
                m = player(s)
                if sol.value_of(s) == 1 and sol.value_of(ws.apply(s, m)) == 1:
                    first[ws.state_index(s)] += 1
                    break
            else:
                m = wolf(s)
            s = ws.apply(s, m)
    ex = []
    for i, c in first.most_common(3):
        s = ws.index_to_state(i)
        sc = player.move_scores(s)
        ex.append(
            {
                "index": int(i),
                "games": c,
                "depth": sol.depth_of(s),
                "net_move": list(player(s)),
                "moves": [{"move": list(m), "search": sc[m], "value": v, "plies": d} for m, v, d in sol.move_table(s)],
            }
        )
    res["errors_d4"] = {"lost_games": int(sum(first.values())), "positions": len(first), "examples": ex}
    print(f"[errors] d={depth}: przegrane {sum(first.values())}, różnych pozycji {len(first)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="tune,search,errors")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="mały budżet; nadpisuje wyniki w data/")
    args = ap.parse_args()
    cfg = {"games": args.games, "ft_steps": 50_000, "depths": list(DEPTHS), "steps": None}
    if args.quick:
        cfg.update(games=24, ft_steps=300, depths=[1, 2, 3], steps=600)
    sol = load_solution()
    split = wv.load_split(sol)
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    res["config"] = cfg
    for stage in args.stages.split(","):
        t0 = time.perf_counter()
        {
            "tune": lambda: stage_tune(sol, split, res, cfg),
            "search": lambda: stage_search(sol, split, res, cfg),
            "errors": lambda: stage_errors(sol, res, cfg),
        }[stage]()
        res.setdefault("stage_seconds", {})[stage] = time.perf_counter() - t0
        save(res)
        print(f"== etap {stage}: {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
