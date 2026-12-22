"""Grywalna partia Wilka i owiec w ipywidgets: człowiek przeciw AI.

Użycie w notebooku::

    from wilk.ws_widget import WolfSheepGame
    WolfSheepGame(sol, model).widget      # ostatnia linia komórki

Plansza to 64 przyciski, wiersz 0 na dole. Ruch: kliknij swoją figurę, potem
podświetlone pole docelowe. Pola opisujemy jak w szachach: kolumny a–h
(0–7), wiersze 1–8 (0–7), np. ``a1`` to pole (0, 0).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import ipywidgets as w

from . import wolfsheep as ws
from .nn import Sequential
from .wolfsheep_solve import DATA_DIR, Solution
from .ws_search import SearchPlayer
from .ws_value import IdealPlayer, NetPlayer, RandomPlayer

DARK = "#b9a68c"
LIGHT = "#f3ede2"
SELECTED = "#f4d03f"
TARGET = "#7dcea0"
LAST = "#d8c7a8"
PIECES = {ws.WOLF: "🐺", ws.SHEEP: "🐑"}


def square_name(sq: int) -> str:
    r, c = ws.coords(sq)
    return f"{'abcdefgh'[c]}{r + 1}"


def move_name(m: ws.Move) -> str:
    return f"{square_name(m[0])}→{square_name(m[1])}"


class WolfSheepGame:
    """Plansza, ustawienia partii, ocena ruchów i lista błędów człowieka.

    Args:
        sol: rozwiązanie gry (do idealnego przeciwnika i do prawdziwych ocen).
        model: sieć wartości (przeciwnik „sieć” i ocena sieci); może być ``None``.
        human: strona człowieka, ``ws.SHEEP`` albo ``ws.WOLF``.
        wolf_start: kolumna startowa wilka (1, 3, 5, 7).
        first: ``"wolf"`` albo ``"sheep"``.
        opponent: ``"idealny"``, ``"sieć"`` albo ``"losowy"``.
        depth: głębokość przeszukiwania sieci w półruchach (1 = sama sieć).
        rl_model: sieć uczona przez self-play (przeciwnik „sieć RL”); może być ``None``.
        seed: ziarno dla przeciwnika losowego.
    """

    def __init__(
        self,
        sol: Solution,
        model: Sequential | None = None,
        human: int = ws.SHEEP,
        wolf_start: int = ws.DEFAULT_WOLF_START,
        first: str = "wolf",
        opponent: str = "idealny",
        depth: int = 1,
        seed: int | None = None,
        rl_model: Sequential | None = None,
    ) -> None:
        self.sol = sol
        self.model = model
        self.net = NetPlayer(model) if model is not None else None
        self.seed = seed
        self.rl_model = rl_model
        opponents = (
            ["idealny"] + (["sieć"] if self.net else []) + (["sieć RL"] if rl_model is not None else []) + ["losowy"]
        )

        self.side = w.ToggleButtons(options=[("Gram owcami", ws.SHEEP), ("Gram wilkiem", ws.WOLF)], value=human)
        self.start_col = w.Dropdown(
            options=[(f"wilk startuje z {square_name(ws.square(7, c))}", c) for c in ws.WOLF_START_COLUMNS],
            value=wolf_start,
            layout=w.Layout(width="190px"),
        )
        self.first = w.ToggleButtons(options=[("Zaczyna wilk", "wolf"), ("Zaczynają owce", "sheep")], value=first)
        self.opponent = w.Dropdown(
            options=[(f"przeciwnik: {o}", o) for o in opponents], value=opponent, layout=w.Layout(width="190px")
        )
        self.depth = w.Dropdown(
            options=[(f"przeszukiwanie: {d}", d) for d in (1, 2, 3, 4, 6)],
            value=depth,
            layout=w.Layout(width="160px"),
            disabled=model is None and rl_model is None,
        )
        self.show_eval = w.Checkbox(value=False, description="Pokaż ocenę", indent=False)
        self.new_button = w.Button(description="Nowa gra", button_style="primary")
        self.status = w.HTML()
        self.eval_box = w.HTML()

        self.cells: dict[int, w.Button] = {}
        rows = []
        for r in range(7, -1, -1):
            row = [w.HTML(f"<div style='width:16px;text-align:center;line-height:44px'>{r + 1}</div>")]
            for c in range(8):
                b = w.Button(layout=w.Layout(width="44px", height="44px", padding="0", margin="0"))
                b.style.font_size = "22px"
                if (r + c) % 2:
                    b.disabled = True
                    b.style.button_color = LIGHT
                else:
                    sq = ws.square(r, c)
                    self.cells[sq] = b
                    b.on_click(lambda _b, sq=sq: self.click(sq))
                row.append(b)
            rows.append(w.HBox(row, layout=w.Layout(grid_gap="0")))
        rows.append(
            w.HBox(
                [w.HTML("<div style='width:16px'></div>")]
                + [w.HTML(f"<div style='width:44px;text-align:center'>{ch}</div>") for ch in "abcdefgh"]
            )
        )
        board = w.VBox(rows, layout=w.Layout(grid_gap="0"))

        for ctrl in (self.side, self.start_col, self.first, self.opponent, self.depth):
            ctrl.observe(lambda _c: self.new_game(), names="value")
        self.show_eval.observe(lambda _c: self._refresh(), names="value")
        self.new_button.on_click(lambda _b: self.new_game())

        settings = w.VBox(
            [
                w.HBox([self.side, self.first]),
                w.HBox([self.start_col, self.opponent, self.depth, self.show_eval, self.new_button]),
            ]
        )
        self.widget = w.VBox(
            [
                settings,
                w.HBox(
                    [board, w.VBox([self.status, self.eval_box], layout=w.Layout(margin="0 0 0 16px", width="380px"))]
                ),
            ]
        )
        self.new_game()

    @classmethod
    def from_final(cls, sol: Solution, human: int = ws.WOLF, data_dir: Path = DATA_DIR, **kwargs) -> WolfSheepGame:
        """Gra z finalnym graczem z ``data/final_player.json`` (``scripts/select_player.py``) jako przeciwnikiem.

        Wczytuje najlepszą sieć nadzorowaną (przeciwnik „sieć”) i najlepszą RL („sieć RL”),
        a jako domyślnego przeciwnika i głębokość przeszukiwania ustawia zwycięzcę wyboru.
        """
        players = json.loads((Path(data_dir) / "final_player.json").read_text())
        winner = players["zwycięzca"]

        def load(role: str) -> Sequential | None:
            entry = players.get(role)
            path = Path(data_dir) / entry["file"] if entry else None
            return Sequential.from_file(path) if path and path.exists() else None

        model, rl_model = load("najlepszy nadzorowany"), load("najlepszy RL")
        opponent = "sieć RL" if winner["kind"] == "RL" and rl_model is not None else "sieć"
        kwargs.setdefault("opponent", opponent)
        kwargs.setdefault("depth", winner["depth"])
        return cls(sol, model, human=human, rl_model=rl_model, **kwargs)

    # --- logika partii ------------------------------------------------------

    @property
    def human(self) -> int:
        return self.side.value

    def _ai(self):
        o = self.opponent.value
        if o == "sieć":
            return self._search
        if o == "sieć RL":
            return self._rl
        if o == "losowy":
            return self._random
        return self._ideal

    def new_game(self) -> None:
        self.state = ws.initial_state(self.start_col.value, self.first.value)
        self.selected: int | None = None
        self.last_move: ws.Move | None = None
        self.mistakes: list[tuple[int, ws.State, ws.Move]] = []
        self.ply = 0
        self._random = RandomPlayer(self.seed)
        self._ideal = IdealPlayer(self.sol, rng=self.seed)
        self._search = SearchPlayer(self.model, self.depth.value) if self.model is not None else None
        self._rl = SearchPlayer(self.rl_model, self.depth.value) if self.rl_model is not None else None
        self._ai_moves()
        self._refresh()

    def _ai_moves(self) -> None:
        while not ws.is_terminal(self.state) and self.state.turn != self.human:
            m = self._ai()(self.state)
            self._do(m)

    def _do(self, m: ws.Move) -> None:
        self.state = ws.apply(self.state, m)
        self.last_move = m
        self.ply += 1

    def legal_from(self, sq: int) -> list[ws.Move]:
        return [m for m in ws.legal_moves(self.state) if m[0] == sq]

    def click(self, sq: int) -> None:
        """Kliknięcie pola ``sq``: wybór figury albo ruch na wybrane pole."""
        if ws.is_terminal(self.state) or self.state.turn != self.human:
            return
        if self.selected is not None and (self.selected, sq) in ws.legal_moves(self.state):
            self._human_move((self.selected, sq))
            return
        self.selected = sq if self.legal_from(sq) else None
        self._refresh()

    def _human_move(self, m: ws.Move) -> None:
        before = self.state
        if self.sol.value_of(before) == 1 and self.sol.value_of(ws.apply(before, m)) == 1:
            self.mistakes.append((self.ply, before, m))
        self.selected = None
        self._do(m)
        self._ai_moves()
        self._refresh()

    def result(self) -> str | None:
        win = ws.winner(self.state)
        if win is None:
            return None
        return "Wygrałeś!" if win == self.human else "Przegrałeś."

    # --- wyświetlanie -------------------------------------------------------

    def _refresh(self) -> None:
        targets = {m[1] for m in self.legal_from(self.selected)} if self.selected is not None else set()
        sheep = set(ws.sheep_squares(self.state.sheep))
        over = ws.is_terminal(self.state)
        for sq, b in self.cells.items():
            b.description = PIECES[ws.SHEEP] if sq in sheep else PIECES[ws.WOLF] if sq == self.state.wolf else ""
            color = DARK
            if self.last_move and sq in self.last_move:
                color = LAST
            if sq == self.selected:
                color = SELECTED
            elif sq in targets:
                color = TARGET
            b.style.button_color = color
            b.disabled = over
        self._status()
        self._eval()

    def _status(self) -> None:
        msg = self.result()
        last = f"Ostatni ruch: {move_name(self.last_move)}. " if self.last_move else ""
        if msg:
            self.status.value = f"<b>{msg}</b> {last}<br>Kliknij „Nowa gra”."
        else:
            who = "Twój ruch" if self.state.turn == self.human else "Ruch przeciwnika"
            hint = " Kliknij figurę, potem pole docelowe." if self.selected is None else " Wybierz pole docelowe."
            self.status.value = f"{last}<br><b>{who}</b> ({ws.SIDE_NAMES[self.state.turn]}).{hint}"

    def _eval(self) -> None:
        if not self.show_eval.value:
            self.eval_box.value = ""
            return
        parts = []
        if not ws.is_terminal(self.state) and self.state.turn == self.human:
            v, d = self.sol.value_of(self.state), self.sol.depth_of(self.state)
            head = f"Pozycja: {'wygrana' if v == 1 else 'przegrana'} przy idealnej grze ({d} półruchów do końca)"
            if self.net:
                head += f", ocena sieci {self.net.value(self.state):+.2f}"
            rows = []
            net_scores = self._search.move_scores(self.state) if self._search else {}
            for m, val, plies in sorted(
                self.sol.move_table(self.state), key=lambda t: (-t[1], t[2] if t[1] == 1 else -t[2])
            ):
                true = f"{'wygrywa' if val == 1 else 'przegrywa'} w {plies}"
                net = f"{net_scores[m]:+.2f}" if m in net_scores else "–"
                style = " style='color:#b03a2e'" if val == -1 and v == 1 else ""
                rows.append(f"<tr{style}><td>{move_name(m)}</td><td>{net}</td><td>{true}</td></tr>")
            parts.append(
                f"<p>{head}</p><table><tr><th>ruch</th><th>sieć (d={self.depth.value})</th><th>solver</th></tr>"
                f"{''.join(rows)}</table>"
                "<p style='font-size:90%'>Na czerwono ruchy, które oddają wygraną.</p>"
            )
        if ws.is_terminal(self.state):
            if self.mistakes:
                items = "".join(f"<li>półruch {p + 1}: {move_name(m)}</li>" for p, _, m in self.mistakes)
                parts.append(f"<p><b>Twoje błędy</b> (ruchy, które oddały wygraną):</p><ul>{items}</ul>")
            else:
                parts.append("<p>Nie oddałeś żadnej wygranej pozycji.</p>")
        self.eval_box.value = "".join(parts) if parts else html.escape("")
