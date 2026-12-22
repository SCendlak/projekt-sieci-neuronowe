"""Wybór finalnego gracza na partiach (zadanie 7).

Protokół, przyjęty po zadaniach 5, 5b i 6 (tam trzy razy miara pozycyjna na
walidacji wskazała gorszego gracza):

1. **Wybór (ziarno A).** Każdy kandydat (model × głębokość przeszukiwania d)
   gra owcami ``--games`` partii z idealnym losowym wilkiem. Kryterium: najmniej
   przegranych owiec; przy remisie mniejsze d; potem więcej wygranych jako
   wilk przeciw owcom z ε = 0,05 (1000 partii).
2. **Raport (ziarno B).** Świeże partie z innym ziarnem: ``--games`` partii
   owiec z idealnym losowym wilkiem (95% przedział Wilsona dla przegranych),
   8 partii z deterministycznym idealnym wilkiem, wilk przeciw owcom
   z ε ∈ {0,05; 0,1; 0,3}.

Wybieramy osobno zwycięzcę ogólnego, najlepszego gracza nadzorowanego i
najlepszego RL. Wynik: ``data/ws_final.json`` (tabele A i B) oraz
``data/final_player.json`` (gracze do widgetu).

    uv run python scripts/select_player.py [--games 10000] [--quick]
"""

from __future__ import annotations

import argparse
import json
import time

from verify_search import wilson
from wilk import ws_search as wsr
from wilk import ws_value as wv
from wilk.nn import Sequential
from wilk.wolfsheep_solve import DATA_DIR, load_solution

SEED_A, SEED_B = 7001, 8002
CANDIDATES = [
    ("B_none", "nadzorowany", "ws_value_B_none.npz"),
    ("B_path30", "nadzorowany", "ws_value_B_path30.npz"),
    ("B_path_ft", "nadzorowany", "ws_value_B_path_ft.npz"),
    ("RL λ=0", "RL", "td_lam0_model.npz"),
    ("RL λ=0.7", "RL", "td_lam0.7_model.npz"),
    ("RL λ=1", "RL", "td_lam1_model.npz"),
]
DEPTHS = (1, 3)
EPS = (0.05, 0.1, 0.3)


def wolf_vs_eps(sol, player_factory, eps: float, games: int, seed: int) -> int:
    sheep = wv.NoisyPlayer(wv.IdealPlayer(sol, rng=seed), eps, rng=seed + 1)
    return wv.match(player_factory(), sheep, games)["wolf_wins"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--wolf-games", type=int, default=1000)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.games, args.wolf_games = 200, 100
    sol = load_solution()

    def factory(fname, d):
        model = Sequential.from_file(DATA_DIR / fname)
        return lambda: wsr.SearchPlayer(model, d)

    # --- etap A: wybór --------------------------------------------------------
    table_a = []
    for name, kind, fname in CANDIDATES:
        for d in DEPTHS:
            t0 = time.perf_counter()
            make = factory(fname, d)
            r = wv.match(wv.IdealPlayer(sol, rng=SEED_A), make(), args.games)
            row = {
                "name": name,
                "kind": kind,
                "file": fname,
                "depth": d,
                "games": args.games,
                "losses": r["wolf_wins"],
                "wolf_vs_eps_0.05": wolf_vs_eps(sol, make, 0.05, args.wolf_games, SEED_A + 10),
                "wolf_games": args.wolf_games,
                "seconds": time.perf_counter() - t0,
            }
            table_a.append(row)
            print(
                f"[A] {name:<10} d={d}: przegrane owiec {row['losses']}/{args.games}, "
                f"wilk vs ε=0,05 {row['wolf_vs_eps_0.05']}/{args.wolf_games} ({row['seconds']:.0f} s)",
                flush=True,
            )

    def key(r):
        return (r["losses"], r["depth"], -r["wolf_vs_eps_0.05"])

    winner = min(table_a, key=key)
    best_sup = min((r for r in table_a if r["kind"] == "nadzorowany"), key=key)
    best_rl = min((r for r in table_a if r["kind"] == "RL"), key=key)
    chosen = {"zwycięzca": winner, "najlepszy nadzorowany": best_sup, "najlepszy RL": best_rl}

    # --- etap B: raport na świeżych partiach -----------------------------------
    table_b = []
    done = {}
    for role, r in chosen.items():
        k = (r["file"], r["depth"])
        if k not in done:
            t0 = time.perf_counter()
            make = factory(r["file"], r["depth"])
            m = wv.match(wv.IdealPlayer(sol, rng=SEED_B), make(), args.games)
            lo, hi = wilson(m["wolf_wins"], args.games)
            b = {
                "name": r["name"],
                "kind": r["kind"],
                "file": r["file"],
                "depth": r["depth"],
                "games": args.games,
                "losses": m["wolf_wins"],
                "ci95": [lo, hi],
                "sheep_vs_det": wv.match(wv.IdealPlayer(sol), make(), 8)["sheep_wins"],
                "wolf_games": args.wolf_games,
            }
            for j, e in enumerate(EPS):
                b[f"wolf_vs_eps_{e}"] = wolf_vs_eps(sol, make, e, args.wolf_games, SEED_B + 10 * (j + 1))
            b["seconds"] = time.perf_counter() - t0
            done[k] = b
            print(
                f"[B] {r['name']:<10} d={r['depth']}: przegrane {b['losses']}/{args.games} "
                f"CI [{100 * lo:.3f}%, {100 * hi:.3f}%], det {b['sheep_vs_det']}/8, wilk vs ε "
                f"{[b[f'wolf_vs_eps_{e}'] for e in EPS]}",
                flush=True,
            )
        table_b.append({"role": role, **done[k]})

    out = {
        "protocol": __doc__.split("Wybieramy")[0].strip(),
        "seed_a": SEED_A,
        "seed_b": SEED_B,
        "table_a": table_a,
        "table_b": table_b,
    }
    (DATA_DIR / "ws_final.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    final = {
        role: {"name": r["name"], "kind": r["kind"], "file": r["file"], "depth": r["depth"]}
        for role, r in chosen.items()
    }
    (DATA_DIR / "final_player.json").write_text(json.dumps(final, indent=1, ensure_ascii=False))
    print(json.dumps(final, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
