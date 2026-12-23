"""Sieci wartości w PyTorchu i wszystko, co z sieci korzysta: ocena ruchów, miary, gracz.

Sieć ocenia pozycję liczbą z przedziału (-1, 1) z perspektywy strony na ruchu.
Ruch wybieramy jednym krokiem przeszukiwania (negamax): ruch :math:`m`
maksymalizujący :math:`-\\hat{V}(s \\oplus m)`. Pozycje końcowe ocenia reguła gry,
nie sieć.

Każdy model ma atrybut ``input_kind``: ``"flat"`` (wektor 65 liczb) albo
``"planes"`` (obraz 3 × 8 × 8), więc kod oceny działa dla obu rodzajów sieci.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import game
from . import wolfsheep as ws
from .solver import Solution


def get_device(prefer: str = "auto") -> torch.device:
    """Urządzenie obliczeń: ``cuda``, potem ``mps`` (Apple), potem ``cpu``."""
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Ziarno losowości dla PyTorcha i NumPy (te same wagi początkowe i kolejność batchy)."""
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Modele
# ---------------------------------------------------------------------------


class ValueMLP(nn.Module):
    """Sieć w pełni połączona: 65 → 128 → 64 → 1, ReLU w warstwach ukrytych, tanh na wyjściu.

    ``dropout > 0`` dodaje ``nn.Dropout`` po każdej warstwie ukrytej (zajęcia 3).
    """

    input_kind = "flat"

    def __init__(self, hidden: tuple[int, ...] = (128, 64), dropout: float = 0.0) -> None:
        super().__init__()
        self.config = {"hidden": list(hidden), "dropout": dropout}
        layers: list[nn.Module] = []
        d = game.N_INPUTS
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers += [nn.Linear(d, 1), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ValueCNN(nn.Module):
    """Sieć konwolucyjna na planszy 3 × 8 × 8 (zajęcia 4).

    Dwie konwolucje 3 × 3 z paddingiem 1 (mapa cech zostaje 8 × 8), konwolucja
    1 × 1 zmniejszająca liczbę kanałów, potem warstwy w pełni połączone.
    """

    input_kind = "planes"

    def __init__(self, channels: int = 32, squeeze: int = 4, hidden: int = 64) -> None:
        super().__init__()
        self.config = {"channels": channels, "squeeze": squeeze, "hidden": hidden}
        self.features = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, squeeze, kernel_size=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(squeeze * 64, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class ValueEnsemble(nn.Module):
    """Średnia ocen kilku sieci ``ValueMLP`` (ensembling, zajęcia 3).

    Członkowie mają tę samą architekturę i różne wagi (np. inne ziarna). Średnia
    z :math:`k` ocen o podobnym błędzie i niezależnym szumie ma mniejszą wariancję
    niż pojedyncza ocena.
    """

    input_kind = "flat"

    def __init__(self, n: int = 3, hidden: tuple[int, ...] = (128, 64), dropout: float = 0.0) -> None:
        super().__init__()
        self.config = {"n": n, "hidden": list(hidden), "dropout": dropout}
        self.members = nn.ModuleList(ValueMLP(hidden, dropout) for _ in range(n))

    @classmethod
    def from_models(cls, models: list[ValueMLP]) -> ValueEnsemble:
        """Ensemble z gotowych (wytrenowanych) sieci o tej samej architekturze."""
        cfg = models[0].config
        ens = cls(len(models), tuple(cfg["hidden"]), cfg["dropout"])
        for dst, src in zip(ens.members, models, strict=True):
            dst.load_state_dict(src.state_dict())
        return ens.to(next(models[0].parameters()).device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(x) for m in self.members]).mean(dim=0)


MODELS = {"ValueMLP": ValueMLP, "ValueCNN": ValueCNN, "ValueEnsemble": ValueEnsemble}


def n_params(model: nn.Module) -> int:
    """Liczba uczonych parametrów."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(model: nn.Module, path: str | Path) -> None:
    """Zapisuje klasę, konfigurację i wagi modelu (``torch.save``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"class": type(model).__name__, "config": model.config, "state": model.state_dict()}, path)


def load_model(path: str | Path, device: torch.device | str = "cpu") -> nn.Module:
    """Wczytuje model zapisany przez ``save_model`` (w trybie ``eval``)."""
    d = torch.load(path, map_location=device, weights_only=True)
    model = MODELS[d["class"]](**d["config"])
    model.load_state_dict(d["state"])
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Wejścia i predykcja
# ---------------------------------------------------------------------------


def encode_for(model: nn.Module, idx: np.ndarray) -> np.ndarray:
    """Kodowanie stanów odpowiednie dla modelu (``uint8``)."""
    return game.encode_planes(idx) if model.input_kind == "planes" else game.encode_indices(idx)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, batch_size: int = 65536) -> np.ndarray:
    """Wyjście sieci dla tablicy wejść (w trybie ``eval``); wynik NumPy ``(n,)``."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    out = []
    for s in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[s : s + batch_size])).to(device, torch.float32)
        out.append(model(xb).squeeze(1).float().cpu().numpy())
    model.train(was_training)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def predict_indices(model: nn.Module, idx: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """Ocena sieci dla indeksów stanów (kodowanie po kawałku, żeby oszczędzać pamięć)."""
    idx = np.asarray(idx, dtype=np.int64)
    parts = [predict(model, encode_for(model, idx[s : s + chunk])) for s in range(0, len(idx), chunk)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


# ---------------------------------------------------------------------------
# Wybór ruchu i miary
# ---------------------------------------------------------------------------


def move_scores(model: nn.Module, idx: np.ndarray, chunk: int = 20000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oceny ruchów :math:`-\\hat{V}(\\text{dziecko})`: ``scores`` (``-inf`` dla nielegalnych), ``child``, ``valid``."""
    idx = np.asarray(idx, dtype=np.int64)
    all_scores, all_child, all_valid = [], [], []
    for s in range(0, len(idx), chunk):
        part = idx[s : s + chunk]
        child, valid, _, _ = game.children(part)
        flat = child[valid]
        term, tval = game.rule_terminal(flat)
        v = tval.astype(np.float64)
        if (~term).any():
            v[~term] = predict_indices(model, flat[~term])
        sc = np.full(child.shape, -np.inf)
        sc[valid] = -v
        all_scores.append(sc)
        all_child.append(child)
        all_valid.append(valid)
    return np.concatenate(all_scores), np.concatenate(all_child), np.concatenate(all_valid)


def chosen_children(model: nn.Module, idx: np.ndarray) -> np.ndarray:
    """Indeks stanu po ruchu wybranym przez sieć (argmax; przy remisie pierwszy ruch)."""
    scores, child, _ = move_scores(model, idx)
    return child[np.arange(len(idx)), scores.argmax(axis=1)]


def position_metrics(model: nn.Module, sol: Solution, idx: np.ndarray, decision: np.ndarray | None = None) -> dict:
    """Miary na zbiorze pozycji (np. testowym).

    * ``sign_acc`` i warianty: zgodność znaku :math:`\\hat{V}(s)` z wynikiem gry,
      ogólnie, według strony na ruchu i według zwycięzcy; ``sign_acc_balanced`` to
      średnia z dwóch klas zwycięzcy (zbalansowana dokładność);
    * ``keep_win_wolf`` / ``keep_win_sheep``: w pozycjach wygranych odsetek,
      w których ruch sieci zachowuje wygraną (główna miara gry);
    * ``keep_win_sheep_decision``: to samo na pozycjach decyzyjnych (gdy podano maskę).
    """
    idx = np.asarray(idx, dtype=np.int64)
    _, _, turn = game.decode(idx)
    v = sol.value[idx]
    win = game.winner_side(sol, idx)
    pred = predict_indices(model, idx)
    ok = np.sign(pred) == v

    ch = chosen_children(model, idx)
    winning = v == 1
    kept = winning & (sol.value[ch] == -1)

    out = {
        "sign_acc": float(ok.mean()),
        "sign_acc_wolf_to_move": float(ok[turn == ws.WOLF].mean()),
        "sign_acc_sheep_to_move": float(ok[turn == ws.SHEEP].mean()),
        "sign_acc_winner_wolf": float(ok[win == ws.WOLF].mean()),
        "sign_acc_winner_sheep": float(ok[win == ws.SHEEP].mean()),
    }
    out["sign_acc_balanced"] = (out["sign_acc_winner_wolf"] + out["sign_acc_winner_sheep"]) / 2
    for side, name in ((ws.WOLF, "wolf"), (ws.SHEEP, "sheep")):
        m = winning & (turn == side)
        out[f"keep_win_{name}"] = float(kept[m].mean())
        out[f"n_win_{name}"] = int(m.sum())
    if decision is not None:
        m = winning & (turn == ws.SHEEP) & decision[idx]
        out["keep_win_sheep_decision"] = float(kept[m].mean())
        out["n_win_sheep_decision"] = int(m.sum())
    out["n"] = int(len(idx))
    return out


class NetPlayer:
    """Gracz wybierający ruch siecią wartości (jeden krok przeszukiwania)."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.cache: dict[int, dict[ws.Move, float]] = {}

    def move_scores(self, state: ws.State) -> dict[ws.Move, float]:
        """Słownik ruch → ocena :math:`-\\hat{V}(s \\oplus m)`."""
        i = ws.state_index(state)
        if i not in self.cache:
            scores, _, valid = move_scores(self.model, np.array([i]))
            _, _, src, dst = game.children(np.array([i]))
            self.cache[i] = {(int(src[0, j]), int(dst[0, j])): float(scores[0, j]) for j in np.flatnonzero(valid[0])}
        return self.cache[i]

    def value(self, state: ws.State) -> float:
        """Ocena sieci samej pozycji, z perspektywy strony na ruchu."""
        return float(predict_indices(self.model, np.array([ws.state_index(state)]))[0])

    def __call__(self, state: ws.State) -> ws.Move:
        scores = self.move_scores(state)
        return max(scores, key=scores.get)
