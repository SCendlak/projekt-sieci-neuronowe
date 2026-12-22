"""Grywalna partia kółko i krzyżyk: człowiek przeciw AI, w ipywidgets.

Użycie w notebooku::

    from wilk.ttt_widget import TicTacToeGame
    TicTacToeGame(ai_player).widget   # ostatnia linia komórki

``ai_player`` to dowolna funkcja ``stan -> ruch`` (np. ``ttt_value.NetPlayer``).
"""

from __future__ import annotations

from collections.abc import Callable

import ipywidgets as w

from . import tictactoe as ttt


class TicTacToeGame:
    """Siatka 3×3 przycisków, wybór strony (X/O), „Nowa gra” i komunikat o wyniku.

    Człowiek klika pole; po jego ruchu od razu odpowiada AI. Gdy człowiek
    gra O, AI (jako X) wykonuje pierwszy ruch zaraz po rozpoczęciu gry.
    Metody ``new_game`` i ``click`` można wywoływać też z kodu (np. w testach).
    """

    def __init__(self, ai_player: Callable[[ttt.State], int], human_side: int = ttt.X) -> None:
        self.ai = ai_player
        self.cells = [
            w.Button(description="", layout=w.Layout(width="64px", height="64px"))
            for _ in range(9)
        ]
        for i, b in enumerate(self.cells):
            b.style.font_weight = "bold"
            b.on_click(lambda _b, i=i: self.click(i))
        self.side = w.ToggleButtons(options=[("Gram X (zaczynam)", ttt.X), ("Gram O", ttt.O)], value=human_side)
        self.side.observe(lambda _change: self.new_game(), names="value")
        self.new_button = w.Button(description="Nowa gra", button_style="primary")
        self.new_button.on_click(lambda _b: self.new_game())
        self.status = w.HTML()
        grid = w.GridBox(self.cells, layout=w.Layout(grid_template_columns="repeat(3, 68px)"))
        self.widget = w.VBox([w.HBox([self.side, self.new_button]), grid, self.status])
        self.new_game()

    @property
    def human(self) -> int:
        return self.side.value

    def new_game(self) -> None:
        """Czyści planszę; jeśli człowiek gra O, AI wykonuje pierwszy ruch."""
        self.state: ttt.State = ttt.INITIAL
        if self.state[1] != self.human:
            self.state = ttt.apply(self.state, self.ai(self.state))
        self._refresh()

    def click(self, i: int) -> None:
        """Ruch człowieka na pole ``i``, a po nim odpowiedź AI."""
        if ttt.is_terminal(self.state) or self.state[1] != self.human or self.state[0][i] != ttt.EMPTY:
            return
        self.state = ttt.apply(self.state, i)
        if not ttt.is_terminal(self.state):
            self.state = ttt.apply(self.state, self.ai(self.state))
        self._refresh()

    def result(self) -> str | None:
        """Komunikat o wyniku albo ``None``, gdy gra trwa."""
        win = ttt.winner(self.state[0])
        if win is None:
            return None
        if win == 0:
            return "Remis."
        return "Wygrałeś!" if win == self.human else "Wygrała sieć."

    def _refresh(self) -> None:
        board, player = self.state
        over = ttt.is_terminal(self.state)
        for b, s in zip(self.cells, board):
            b.description = "" if s == ttt.EMPTY else ttt.SYMBOLS[s]
            b.disabled = over or s != ttt.EMPTY
            b.button_style = {ttt.X: "info", ttt.O: "warning"}.get(s, "")
        msg = self.result()
        self.status.value = f"<b>{msg}</b> Kliknij „Nowa gra”." if msg else f"Twój ruch ({ttt.SYMBOLS[player]})."
