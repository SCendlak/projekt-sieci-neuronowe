"""Weryfikacja wyników przeszukiwania na 10 000 partii (zadanie 6, punkt 0).

Owce = sieć z przeszukiwaniem, wilk = idealny losowy (spośród ruchów optymalnych).
Dla każdej konfiguracji: liczba przegranych owiec i 95% przedział Wilsona dla
odsetka przegranych. Wynik: ``data/ws_verify.json``.

    uv run python scripts/verify_search.py [--games 10000]
"""

from __future__ import annotations

import argparse
import json
import math
import time

from wilk import ws_search as wsr
from wilk import ws_value as wv
from wilk.nn import Sequential
from wilk.wolfsheep_solve import DATA_DIR, load_solution

CONFIGS = [
    ("B_path_ft (finalny)", "ws_value.npz", 3),
    ("B_path30", "ws_value_B_path30.npz", 3),
    ("B_none", "ws_value_B_none.npz", 3),
    ("B_none", "ws_value_B_none.npz", 6),
]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% przedział Wilsona dla proporcji k/n."""
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10_000)
    args = ap.parse_args()
    sol = load_solution()
    rows = []
    for name, fname, depth in CONFIGS:
        model = Sequential.from_file(DATA_DIR / fname)
        t0 = time.perf_counter()
        r = wv.match(wv.IdealPlayer(sol, rng=2024), wsr.SearchPlayer(model, depth), args.games)
        lo, hi = wilson(r["wolf_wins"], args.games)
        row = {
            "model": name,
            "file": fname,
            "depth": depth,
            "games": args.games,
            "losses": r["wolf_wins"],
            "loss_rate": r["wolf_wins"] / args.games,
            "ci95": [lo, hi],
            "seconds": time.perf_counter() - t0,
        }
        rows.append(row)
        print(
            f"{name} d={depth}: przegrane {row['losses']}/{args.games}, 95% CI [{100 * lo:.3f}%, {100 * hi:.3f}%], "
            f"{row['seconds']:.0f} s",
            flush=True,
        )
        (DATA_DIR / "ws_verify.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
