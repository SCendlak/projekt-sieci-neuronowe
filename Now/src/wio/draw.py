"""Rysowanie planszy Wilka i owiec w matplotlib."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from . import wolfsheep as ws

LIGHT_SQ = "#f3ede2"
DARK_SQ = "#b9a68c"
INK = "#191919"
WOLF_COLOR = "#257de0"  # kolor kategorii „wilk” na wykresach
SHEEP_COLOR = "#f47230"  # kolor kategorii „owce” na wykresach


def draw_board(
    ax: plt.Axes,
    state: ws.State,
    title: str | None = None,
    numbers: bool = False,
    move: ws.Move | None = None,
    marks: list[int] | None = None,
    pieces: bool = True,
) -> None:
    """Rysuje pozycję; wiersz 0 na dole.

    Args:
        ax: osie matplotlib.
        state: pozycja.
        title: tytuł nad planszą.
        numbers: wypisuje numery ciemnych pól 0–31.
        move: ostatni ruch ``(skąd, dokąd)``, rysowany strzałką.
        marks: pola zaznaczone przerywanym okręgiem (np. możliwe starty wilka).
        pieces: ``False`` rysuje pustą planszę (np. do pokazania numeracji pól).
    """
    for r in range(8):
        for c in range(8):
            ax.add_patch(Rectangle((c, r), 1, 1, color=DARK_SQ if (r + c) % 2 == 0 else LIGHT_SQ, lw=0))
    if numbers:
        for sq in range(ws.N_SQUARES):
            r, c = ws.coords(sq)
            ax.text(
                c + 0.5,
                r + 0.5,
                str(sq),
                fontsize=11 if not pieces else 7,
                color=INK,
                alpha=0.8,
                ha="center" if not pieces else "left",
                va="center" if not pieces else "bottom",
            )
    for sq in marks or []:
        r, c = ws.coords(sq)
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.36, fill=False, ec=INK, lw=1.2, ls="--"))
    if pieces:
        for sq in ws.sheep_squares(state.sheep):
            r, c = ws.coords(sq)
            ax.add_patch(Circle((c + 0.5, r + 0.5), 0.36, fc="white", ec=INK, lw=1.5))
        r, c = ws.coords(state.wolf)
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.38, fc=INK, ec=INK, lw=1.5))
        ax.text(c + 0.5, r + 0.5, "W", color="white", ha="center", va="center", fontsize=11, weight="bold")
    if move is not None:
        (r0, c0), (r1, c1) = ws.coords(move[0]), ws.coords(move[1])
        ax.add_patch(
            FancyArrowPatch(
                (c0 + 0.5, r0 + 0.5),
                (c1 + 0.5, r1 + 0.5),
                arrowstyle="-|>",
                mutation_scale=12,
                color="#c0392b",
                lw=2,
                shrinkA=2,
                shrinkB=13,
            )
        )
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.set_xticks([i + 0.5 for i in range(8)], [str(i) for i in range(8)], fontsize=7)
    ax.set_yticks([i + 0.5 for i in range(8)], [str(i) for i in range(8)], fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_color(INK)
    if title:
        ax.set_title(title, fontsize=10)


def find_move(before: ws.State, after: ws.State) -> ws.Move:
    """Ruch, który prowadzi z ``before`` do ``after``."""
    for m in ws.legal_moves(before):
        if ws.apply(before, m) == after:
            return m
    raise ValueError("Stany nie są połączone jednym ruchem")
