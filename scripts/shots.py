"""Zrzuty ekranu ze sprawdzeń w przeglądarce.

Wszystkie zrzuty trafiają do ``presentation/screenshots/_all/`` (poza repozytorium,
``.gitignore``), a kilka najważniejszych jest kopiowanych do ``presentation/screenshots/``,
które jest w repozytorium. Wyniki JSON sprawdzeń zostają w ``presentation/screenshots/``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "presentation" / "screenshots"
SHOTS = RESULTS / "_all"
KEEP = [
    "01_start.png",
    "02_animacja.png",
    "tour_rl_01.png",
    "tour_rl_04.png",
    "tour_rl_08.png",
    "menu.png",
    "tree_start.png",
    "tree_siec.png",
    "tree_blad.png",
    "graph_A_przeglad.png",
    "graph_C_siec.png",
    "editor.png",
    "tree_editor.png",
]


def prepare() -> None:
    SHOTS.mkdir(parents=True, exist_ok=True)


def keep() -> list[str]:
    """Kopiuje najważniejsze zrzuty z ``_all/`` do katalogu w repozytorium; zwraca skopiowane nazwy."""
    done = []
    for name in KEEP:
        src = SHOTS / name
        if src.exists():
            shutil.copy2(src, RESULTS / name)
            done.append(name)
    return done
