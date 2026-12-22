"""Rozrzut wyników TD(λ) między ziarnami (zadanie 8, A1).

Dla λ = 0 i λ = 0,7 po trzy przebiegi (ziarno 0 z zadania 6 oraz ziarna 1 i 2):
miary jak w zadaniu 6 (``train_td.Judge.full`` przy d = 1) oraz przegrane owiec
w 10 000 partii z idealnym losowym wilkiem na ziarnie B z ``select_player.py``,
przy d = 1 i d = 3. Wynik: ``data/ws_td_seeds.json`` (wartości dla każdego
ziarna oraz średnia, minimum i maksimum).

Przebiegi trenuje ``train_td.py run --lam ... --seed ... --tag lam<λ>_s<ziarno>``.

    uv run python scripts/seeds_td.py
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from select_player import SEED_B
from train_td import Judge
from verify_search import wilson
from wilk import ws_search as wsr
from wilk import ws_value as wv
from wilk.nn import Sequential
from wilk.wolfsheep_solve import DATA_DIR

RUNS = {"0": ["lam0", "lam0_s1", "lam0_s2"], "0.7": ["lam0.7", "lam0.7_s1", "lam0.7_s2"]}
KEYS = [
    "keep_win_sheep",
    "keep_win_wolf",
    "keep_win_sheep_decision",
    "sheep_vs_det",
    "sheep_vs_ideal",
    "wolf_vs_eps_0.05",
    "wolf_vs_eps_0.1",
    "wolf_vs_eps_0.3",
    "losses_d1",
    "losses_d3",
    "coverage_decision",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--full-games", type=int, default=1000)
    args = ap.parse_args()
    judge = Judge()
    out = {"seed_b": SEED_B, "games": args.games, "runs": {}, "summary": {}}
    for lam, tags in RUNS.items():
        rows = []
        for tag in tags:
            t0 = time.perf_counter()
            model = Sequential.from_file(DATA_DIR / f"td_{tag}_model.npz")
            curve = json.loads((DATA_DIR / f"ws_td_{tag}.json").read_text())
            r = judge.full(model, 1, args.full_games, args.full_games)
            r["coverage_decision"] = curve["curve"][-1]["coverage_decision"]
            r["train_seconds"] = curve["curve"][-1]["train_seconds"]
            r["seed"] = curve["cfg"]["seed"]
            for d in (1, 3):
                m = wv.match(wv.IdealPlayer(judge.sol, rng=SEED_B), wsr.SearchPlayer(model, d), args.games)
                r[f"losses_d{d}"] = m["wolf_wins"]
                r[f"ci95_d{d}"] = list(wilson(m["wolf_wins"], args.games))
            r["tag"] = tag
            r["seconds"] = time.perf_counter() - t0
            rows.append(r)
            out["runs"][tag] = r
            print(
                f"[{tag}] ziarno {r['seed']}: owce {r['keep_win_sheep']:.4f}, det {r['sheep_vs_det']}/8, "
                f"idealny {r['sheep_vs_ideal']}/{r['n_sheep']}, przegrane d=1 {r['losses_d1']}, d=3 {r['losses_d3']} "
                f"({r['seconds']:.0f} s)",
                flush=True,
            )
        out["summary"][lam] = {
            k: {
                "mean": float(np.mean([x[k] for x in rows])),
                "min": float(min(x[k] for x in rows)),
                "max": float(max(x[k] for x in rows)),
            }
            for k in KEYS
        }
        (DATA_DIR / "ws_td_seeds.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for lam, s in out["summary"].items():
        print(
            f"λ={lam}: przegrane d=1 średnio {s['losses_d1']['mean']:.1f} (od {s['losses_d1']['min']:.0f} "
            f"do {s['losses_d1']['max']:.0f}), d=3 średnio {s['losses_d3']['mean']:.1f}"
        )


if __name__ == "__main__":
    main()
