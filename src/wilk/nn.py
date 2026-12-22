"""Minimalna biblioteka sieci neuronowych napisana od zera w NumPy.

Konwencje używane w całym module:

* Dane wejściowe mają kształt ``(N, d)``, gdzie ``N`` to liczba przykładów
  w paczce (batch), a ``d`` to liczba cech. Każdy wiersz to jeden przykład.
* ``forward(x)`` liczy wyjście warstwy i zapamiętuje wartości potrzebne
  do propagacji wstecznej.
* ``backward(grad)`` dostaje gradient straty względem wyjścia warstwy,
  :math:`\\partial L / \\partial y`, i zwraca gradient względem wejścia,
  :math:`\\partial L / \\partial x`. Warstwy z parametrami zapisują przy tym
  gradienty parametrów w słowniku ``grads``.
* Funkcje straty uśredniają po przykładach, więc ich gradient zawiera
  już czynnik :math:`1/N`. Warstwy sumują gradienty po paczce i nie dzielą
  ich drugi raz.
* Losowość pochodzi wyłącznie z obiektów ``numpy.random.Generator``
  (``np.random.default_rng``). Globalny ``np.random.seed`` nie jest używany.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

__all__ = [
    "Layer",
    "Dense",
    "ReLU",
    "Tanh",
    "Sigmoid",
    "Loss",
    "MSE",
    "BinaryCrossEntropy",
    "Optimizer",
    "SGD",
    "Adam",
    "Sequential",
    "fit",
    "fit_steps",
    "predict_batched",
    "gradient_check",
]


def _make_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    """Zwraca generator liczb losowych.

    Przyjmuje gotowy ``np.random.Generator``, ziarno (``int``) albo ``None``
    (wtedy generator jest inicjalizowany entropią systemu).
    """
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


# ---------------------------------------------------------------------------
# Warstwy
# ---------------------------------------------------------------------------


class Layer:
    """Klasa bazowa warstwy.

    Atrybuty:
        params: słownik parametrów uczonych (nazwa -> tablica).
        grads: słownik gradientów o tych samych kluczach i kształtach co
            ``params``. Wypełniany przez ``backward``.
    """

    def __init__(self) -> None:
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def backward(self, grad: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def config(self) -> dict:
        """Opis architektury warstwy (bez wag), zapisywany razem z modelem."""
        return {"type": type(self).__name__}

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class Dense(Layer):
    """Warstwa w pełni połączona (afiniczna).

    Forward, dla wejścia :math:`X \\in \\mathbb{R}^{N \\times d_{in}}`:

    .. math::
        Y = X W + b, \\qquad W \\in \\mathbb{R}^{d_{in} \\times d_{out}},
        \\; b \\in \\mathbb{R}^{d_{out}}

    Backward, gdzie :math:`G = \\partial L / \\partial Y`:

    .. math::
        \\frac{\\partial L}{\\partial W} = X^\\top G, \\qquad
        \\frac{\\partial L}{\\partial b} = \\sum_{n=1}^{N} G_{n,:}, \\qquad
        \\frac{\\partial L}{\\partial X} = G W^\\top

    Inicjalizacja wag (bias zawsze zerowy):

    * ``"he"`` (dla ReLU): :math:`W_{ij} \\sim \\mathcal{N}(0, 2/d_{in})`.
      Zachowuje wariancję aktywacji, bo ReLU zeruje średnio połowę wejść.
    * ``"xavier"`` (dla tanh i sigmoidy, Glorot):
      :math:`W_{ij} \\sim \\mathcal{N}(0, 2/(d_{in}+d_{out}))`.
      Równoważy wariancję sygnału w przód i gradientu wstecz.

    Args:
        in_features: liczba wejść :math:`d_{in}`.
        out_features: liczba wyjść :math:`d_{out}`.
        init: ``"he"`` albo ``"xavier"``.
        rng: generator, ziarno albo ``None``.
    """

    INITS = ("he", "xavier")

    def __init__(
        self,
        in_features: int,
        out_features: int,
        init: str = "he",
        rng: np.random.Generator | int | None = None,
    ) -> None:
        super().__init__()
        if init not in self.INITS:
            raise ValueError(f"Nieznana inicjalizacja {init!r}, dostępne: {self.INITS}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.init = init
        rng = _make_rng(rng)

        if init == "he":
            std = np.sqrt(2.0 / self.in_features)
        else:
            std = np.sqrt(2.0 / (self.in_features + self.out_features))

        self.params["W"] = rng.normal(0.0, std, size=(self.in_features, self.out_features))
        self.params["b"] = np.zeros(self.out_features)
        self.grads["W"] = np.zeros_like(self.params["W"])
        self.grads["b"] = np.zeros_like(self.params["b"])
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """:math:`Y = XW + b`. Zapamiętuje :math:`X` do obliczenia :math:`\\partial L/\\partial W`."""
        self._x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Zapisuje :math:`X^\\top G` i :math:`\\sum_n G_n`, zwraca :math:`G W^\\top`."""
        if self._x is None:
            raise RuntimeError("backward() wywołane przed forward()")
        self.grads["W"] = self._x.T @ grad
        self.grads["b"] = grad.sum(axis=0)
        return grad @ self.params["W"].T

    def config(self) -> dict:
        return {
            "type": "Dense",
            "in_features": self.in_features,
            "out_features": self.out_features,
            "init": self.init,
        }

    def __repr__(self) -> str:
        return f"Dense({self.in_features} -> {self.out_features}, init={self.init!r})"


class ReLU(Layer):
    """Funkcja aktywacji ReLU, stosowana element po elemencie.

    .. math::
        y = \\max(0, x), \\qquad
        \\frac{\\partial y}{\\partial x} =
        \\begin{cases} 1 & x > 0 \\\\ 0 & x \\le 0 \\end{cases}

    W punkcie :math:`x = 0` pochodna nie istnieje; przyjmujemy 0.
    """

    def __init__(self) -> None:
        super().__init__()
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return np.where(self._mask, x, 0.0)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """:math:`\\partial L/\\partial x = G \\odot \\mathbb{1}[x > 0]`."""
        return grad * self._mask


class Tanh(Layer):
    """Tangens hiperboliczny, stosowany element po elemencie.

    .. math::
        y = \\tanh(x) = \\frac{e^{x} - e^{-x}}{e^{x} + e^{-x}}, \\qquad
        \\frac{\\partial y}{\\partial x} = 1 - y^2

    Pochodna jest liczona z zapamiętanego wyjścia :math:`y`.
    """

    def __init__(self) -> None:
        super().__init__()
        self._y: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._y = np.tanh(x)
        return self._y

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """:math:`\\partial L/\\partial x = G \\odot (1 - y^2)`."""
        return grad * (1.0 - self._y**2)


class Sigmoid(Layer):
    """Funkcja logistyczna (sigmoida), stosowana element po elemencie.

    .. math::
        y = \\sigma(x) = \\frac{1}{1 + e^{-x}}, \\qquad
        \\frac{\\partial y}{\\partial x} = y\\,(1 - y)

    Dla stabilności liczymy osobno dla :math:`x \\ge 0`
    (:math:`1/(1+e^{-x})`) i :math:`x < 0` (:math:`e^{x}/(1+e^{x})`),
    tak żeby argument ``exp`` nigdy nie był dodatni i nie było przepełnienia.
    """

    def __init__(self) -> None:
        super().__init__()
        self._y: np.ndarray | None = None

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        e = np.exp(-np.abs(x))  # zawsze w (0, 1]
        return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._y = self._sigmoid(x)
        return self._y

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """:math:`\\partial L/\\partial x = G \\odot y(1 - y)`."""
        return grad * self._y * (1.0 - self._y)


_LAYER_TYPES: dict[str, type[Layer]] = {
    "Dense": Dense,
    "ReLU": ReLU,
    "Tanh": Tanh,
    "Sigmoid": Sigmoid,
}


# ---------------------------------------------------------------------------
# Funkcje straty
# ---------------------------------------------------------------------------


class Loss:
    """Klasa bazowa funkcji straty.

    ``value(y_pred, y_true, sample_weight=None)`` zwraca skalar,
    ``grad(...)`` zwraca :math:`\\partial L / \\partial \\hat{y}` o kształcie
    ``y_pred``. Podklasy definiują tylko stratę elementarną
    :math:`\\ell(\\hat{y}_i, y_i)` (``_elem``) i jej pochodną (``_elem_grad``).

    Wagi próbek. Dla wag :math:`w_n \\ge 0` (po jednej na przykład, czyli wiersz)
    strata to średnia ważona po wszystkich :math:`M` elementach:

    .. math::
        L = \\frac{1}{M} \\sum_{i=1}^{M} w_{n(i)}\\, \\ell(\\hat{y}_i, y_i), \\qquad
        \\frac{\\partial L}{\\partial \\hat{y}_i} = \\frac{w_{n(i)}}{M}\\,
            \\frac{\\partial \\ell}{\\partial \\hat{y}_i}

    gdzie :math:`n(i)` to przykład, do którego należy element :math:`i`.
    Dzielimy przez :math:`M`, a nie przez :math:`\\sum w`, więc wagi o średniej 1
    zachowują skalę straty i współczynnik uczenia. Wagi równe 1 dają dokładnie
    stratę bez wag.
    """

    def _elem(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _elem_grad(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def _weights(sample_weight: np.ndarray | None, y_pred: np.ndarray) -> np.ndarray | float:
        if sample_weight is None:
            return 1.0
        w = np.asarray(sample_weight, dtype=float).reshape(len(y_pred), *([1] * (y_pred.ndim - 1)))
        return w

    def value(self, y_pred: np.ndarray, y_true: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
        w = self._weights(sample_weight, y_pred)
        return float(np.mean(w * self._elem(y_pred, y_true)))

    def grad(self, y_pred: np.ndarray, y_true: np.ndarray, sample_weight: np.ndarray | None = None) -> np.ndarray:
        w = self._weights(sample_weight, y_pred)
        return w * self._elem_grad(y_pred, y_true) / y_pred.size

    def __call__(self, y_pred: np.ndarray, y_true: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
        return self.value(y_pred, y_true, sample_weight)


class MSE(Loss):
    """Błąd średniokwadratowy, uśredniony po wszystkich :math:`M` elementach.

    Dla :math:`M = N \\cdot k` elementów (``N`` przykładów, ``k`` wyjść):

    .. math::
        L = \\frac{1}{M} \\sum_{i=1}^{M} (\\hat{y}_i - y_i)^2, \\qquad
        \\frac{\\partial L}{\\partial \\hat{y}_i} = \\frac{2}{M} (\\hat{y}_i - y_i)

    Z wagami próbek patrz ``Loss``.
    """

    def _elem(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        return (y_pred - y_true) ** 2

    def _elem_grad(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        return 2.0 * (y_pred - y_true)


class BinaryCrossEntropy(Loss):
    """Binarna entropia krzyżowa dla wyjść :math:`\\hat{y} \\in (0, 1)`.

    Uśredniona po wszystkich :math:`M` elementach:

    .. math::
        L = -\\frac{1}{M} \\sum_{i=1}^{M}
            \\left[ y_i \\ln \\hat{y}_i + (1 - y_i) \\ln (1 - \\hat{y}_i) \\right]

    .. math::
        \\frac{\\partial L}{\\partial \\hat{y}_i} =
            \\frac{1}{M} \\cdot \\frac{\\hat{y}_i - y_i}{\\hat{y}_i (1 - \\hat{y}_i)}

    Stabilność numeryczna: przed logarytmem i dzieleniem :math:`\\hat{y}`
    jest obcinane do :math:`[\\varepsilon, 1 - \\varepsilon]`, więc
    :math:`\\ln 0` ani dzielenie przez zero nie wystąpią. Po złożeniu
    z sigmoidą gradient względem logitu :math:`z` upraszcza się do
    :math:`(\\hat{y} - y)/M`, czyli jest ograniczony.

    Z wagami próbek patrz ``Loss``.

    Args:
        eps: margines obcięcia :math:`\\varepsilon`.
    """

    def __init__(self, eps: float = 1e-12) -> None:
        self.eps = eps

    def _clip(self, y_pred: np.ndarray) -> np.ndarray:
        return np.clip(y_pred, self.eps, 1.0 - self.eps)

    def _elem(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        p = self._clip(y_pred)
        return -(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))

    def _elem_grad(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        p = self._clip(y_pred)
        return (p - y_true) / (p * (1.0 - p))


# ---------------------------------------------------------------------------
# Optymalizatory
# ---------------------------------------------------------------------------


class Optimizer:
    """Klasa bazowa optymalizatora.

    ``step(model)`` aktualizuje w miejscu wszystkie parametry zwracane przez
    ``model.params()``, korzystając z gradientów z ``model.grads()``
    (po wcześniejszym ``model.backward``). Stan (momentum, momenty Adama)
    jest trzymany osobno dla każdego parametru, pod jego nazwą.
    """

    def __init__(self, lr: float) -> None:
        self.lr = lr
        self.state: dict[str, dict[str, np.ndarray]] = {}

    def step(self, model: Sequential) -> None:
        grads = model.grads()
        for name, p in model.params().items():
            self._update(name, p, grads[name])

    def _update(self, name: str, p: np.ndarray, g: np.ndarray) -> None:  # pragma: no cover
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastyczny spadek gradientu z momentum (wersja „ciężkiej kuli”).

    Dla parametru :math:`\\theta` z gradientem :math:`g_t`:

    .. math::
        v_t = \\mu\\, v_{t-1} - \\eta\\, g_t, \\qquad
        \\theta_t = \\theta_{t-1} + v_t, \\qquad v_0 = 0

    Dla :math:`\\mu = 0` jest to zwykły SGD: :math:`\\theta_t = \\theta_{t-1} - \\eta g_t`.

    Args:
        lr: współczynnik uczenia :math:`\\eta`.
        momentum: współczynnik :math:`\\mu \\in [0, 1)`.
    """

    def __init__(self, lr: float = 0.01, momentum: float = 0.0) -> None:
        super().__init__(lr)
        self.momentum = momentum

    def _update(self, name: str, p: np.ndarray, g: np.ndarray) -> None:
        if self.momentum == 0.0:
            p -= self.lr * g
            return
        st = self.state.setdefault(name, {"v": np.zeros_like(p)})
        st["v"] = self.momentum * st["v"] - self.lr * g
        p += st["v"]


class Adam(Optimizer):
    """Optymalizator Adam (Kingma, Ba 2014).

    Dla parametru :math:`\\theta` z gradientem :math:`g_t`, krok :math:`t = 1, 2, \\dots`:

    .. math::
        m_t = \\beta_1 m_{t-1} + (1 - \\beta_1)\\, g_t, \\qquad
        v_t = \\beta_2 v_{t-1} + (1 - \\beta_2)\\, g_t^2

    .. math::
        \\hat{m}_t = \\frac{m_t}{1 - \\beta_1^t}, \\qquad
        \\hat{v}_t = \\frac{v_t}{1 - \\beta_2^t}, \\qquad
        \\theta_t = \\theta_{t-1} - \\eta \\frac{\\hat{m}_t}{\\sqrt{\\hat{v}_t} + \\varepsilon}

    :math:`m` i :math:`v` to średnie kroczące pierwszego i drugiego momentu
    gradientu; dzielenie przez :math:`1 - \\beta^t` usuwa obciążenie w stronę
    zera z początkowych kroków (bo :math:`m_0 = v_0 = 0`).

    Args:
        lr: współczynnik uczenia :math:`\\eta`.
        beta1, beta2: współczynniki zaniku momentów.
        eps: stała chroniąca przed dzieleniem przez zero.
    """

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

    def step(self, model: Sequential) -> None:
        self.t += 1
        super().step(model)

    def _update(self, name: str, p: np.ndarray, g: np.ndarray) -> None:
        st = self.state.setdefault(name, {"m": np.zeros_like(p), "v": np.zeros_like(p)})
        st["m"] = self.beta1 * st["m"] + (1.0 - self.beta1) * g
        st["v"] = self.beta2 * st["v"] + (1.0 - self.beta2) * g * g
        m_hat = st["m"] / (1.0 - self.beta1**self.t)
        v_hat = st["v"] / (1.0 - self.beta2**self.t)
        p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class Sequential:
    """Sieć jako złożenie warstw :math:`f = f_K \\circ \\dots \\circ f_1`.

    Forward przepuszcza dane przez warstwy po kolei:
    :math:`a_0 = X,\\; a_k = f_k(a_{k-1}),\\; \\hat{y} = a_K`.

    Backward stosuje regułę łańcuchową w odwrotnej kolejności:
    :math:`\\delta_K = \\partial L/\\partial \\hat{y}`,
    :math:`\\delta_{k-1} = f_k'(\\delta_k)`, gdzie :math:`f_k'` to
    ``backward`` warstwy :math:`k`.

    Parametry mają nazwy ``"<indeks warstwy>.<nazwa>"``, np. ``"0.W"``,
    ``"2.b"``. Tych nazw używają optymalizatory i plik ``.npz``.
    """

    def __init__(self, layers: list[Layer]) -> None:
        self.layers = list(layers)

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Propaguje :math:`\\partial L/\\partial \\hat{y}` wstecz; zwraca :math:`\\partial L/\\partial X`."""
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Wyjście sieci dla ``x``. Pojedynczy wektor ``(d,)`` jest traktowany jak paczka ``(1, d)``."""
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            return self.forward(x[None, :])[0]
        return self.forward(x)

    __call__ = predict

    def params(self) -> dict[str, np.ndarray]:
        """Słownik nazwa -> tablica parametru (te same obiekty, nie kopie)."""
        return {f"{i}.{k}": v for i, layer in enumerate(self.layers) for k, v in layer.params.items()}

    def grads(self) -> dict[str, np.ndarray]:
        """Słownik nazwa -> gradient, w tej samej kolejności co ``params()``."""
        return {f"{i}.{k}": v for i, layer in enumerate(self.layers) for k, v in layer.grads.items()}

    def n_params(self) -> int:
        """Łączna liczba skalarnych parametrów."""
        return sum(p.size for p in self.params().values())

    def config(self) -> list[dict]:
        """Opis architektury, z którego ``Sequential.from_config`` odtworzy sieć."""
        return [layer.config() for layer in self.layers]

    @classmethod
    def from_config(cls, config: list[dict]) -> Sequential:
        layers = []
        for c in config:
            c = dict(c)
            layer_cls = _LAYER_TYPES[c.pop("type")]
            layers.append(layer_cls(**c))
        return cls(layers)

    def save(self, path: str | Path) -> None:
        """Zapisuje wagi i architekturę do pliku ``.npz``.

        Wagi trafiają pod nazwami z ``params()``, architektura jako JSON
        pod kluczem ``__config__``.
        """
        arrays = dict(self.params())
        arrays["__config__"] = np.array(json.dumps(self.config()))
        np.savez(path, **arrays)

    def load(self, path: str | Path) -> Sequential:
        """Wczytuje wagi z pliku ``.npz`` do tej sieci (w miejscu).

        Architektura w pliku musi się zgadzać z bieżącą, inaczej ``ValueError``.
        Zwraca ``self``.
        """
        with np.load(path) as data:
            if "__config__" in data and json.loads(str(data["__config__"])) != self.config():
                raise ValueError("Architektura w pliku różni się od architektury modelu")
            for name, p in self.params().items():
                if name not in data:
                    raise ValueError(f"Brak parametru {name!r} w pliku")
                if data[name].shape != p.shape:
                    raise ValueError(f"Parametr {name!r}: kształt {data[name].shape}, oczekiwano {p.shape}")
                p[...] = data[name]
        return self

    @classmethod
    def from_file(cls, path: str | Path) -> Sequential:
        """Tworzy sieć na podstawie architektury zapisanej w pliku i wczytuje wagi."""
        with np.load(path) as data:
            config = json.loads(str(data["__config__"]))
        return cls.from_config(config).load(path)

    def __repr__(self) -> str:
        inner = ",\n  ".join(repr(layer) for layer in self.layers)
        return f"Sequential(\n  {inner}\n)  # liczba parametrów: {self.n_params()}"


# ---------------------------------------------------------------------------
# Trening i weryfikacja
# ---------------------------------------------------------------------------


def _as_2d_float(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[:, None] if a.ndim == 1 else a


def predict_batched(model: Sequential, X: np.ndarray, batch_size: int = 65536) -> np.ndarray:
    """``model.predict`` po kawałkach; ``X`` może być np. ``uint8`` (zamiana na float w kawałku)."""
    out = [model.forward(np.asarray(X[i : i + batch_size], dtype=float)) for i in range(0, len(X), batch_size)]
    return np.concatenate(out) if out else np.zeros((0, 1))


def fit(
    model: Sequential,
    X: np.ndarray,
    y: np.ndarray,
    loss: Loss,
    optimizer: Optimizer,
    epochs: int,
    batch_size: int = 32,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    seed: int | np.random.Generator | None = None,
    verbose: int = 0,
    sample_weight: np.ndarray | None = None,
) -> list[dict]:
    """Trenuje model metodą mini-batch.

    W każdej epoce przykłady są tasowane (generatorem z ``seed``), dzielone
    na paczki po ``batch_size``, a dla każdej paczki wykonywane jest:
    forward, :math:`\\partial L/\\partial \\hat{y}`, backward, krok
    optymalizatora.

    ``X`` może mieć dowolny typ liczbowy (np. ``uint8`` dla kodowania
    binarnego); na float zamieniana jest dopiero każda paczka, więc duży zbiór
    nie musi mieścić się w pamięci jako float64.

    Args:
        model: trenowana sieć (modyfikowana w miejscu).
        X, y: dane treningowe, kształty ``(N, d_in)`` i ``(N, d_out)``.
        loss: funkcja straty.
        optimizer: optymalizator.
        epochs: liczba epok.
        batch_size: rozmiar paczki; ostatnia paczka może być mniejsza.
        X_val, y_val: opcjonalny zbiór walidacyjny (strata bez wag).
        seed: ziarno albo generator do tasowania.
        verbose: co ile epok wypisywać postęp (0 = nie wypisuj).
        sample_weight: opcjonalne wagi przykładów, kształt ``(N,)`` (patrz ``Loss``).

    Returns:
        Historia: lista słowników, po jednym na epokę, z kluczami
        ``epoch`` (od 1), ``loss`` (średnia strata treningowa ważona
        rozmiarem paczek), ``time`` (sekundy od startu) i, jeśli podano
        zbiór walidacyjny, ``val_loss``.
    """
    X = np.asarray(X)
    y = _as_2d_float(y)
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if X_val is not None:
        y_val = _as_2d_float(y_val)

    rng = _make_rng(seed)
    n = len(X)
    history: list[dict] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            xb, yb = np.asarray(X[idx], dtype=float), y[idx]
            wb = None if w is None else w[idx]
            y_pred = model.forward(xb)
            total += loss.value(y_pred, yb, wb) * len(idx)
            model.backward(loss.grad(y_pred, yb, wb))
            optimizer.step(model)

        record = {"epoch": epoch, "loss": total / n}
        if X_val is not None:
            record["val_loss"] = loss.value(predict_batched(model, X_val), y_val)
        record["time"] = time.perf_counter() - t0
        history.append(record)

        if verbose and (epoch % verbose == 0 or epoch == epochs):
            msg = f"epoka {epoch:>5}  loss {record['loss']:.6f}"
            if "val_loss" in record:
                msg += f"  val_loss {record['val_loss']:.6f}"
            print(msg)

    return history


def fit_steps(
    model: Sequential,
    X: np.ndarray,
    y: np.ndarray,
    loss: Loss,
    optimizer: Optimizer,
    steps: int,
    batch_size: int = 256,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    eval_every: int = 1000,
    patience: int | None = None,
    seed: int | np.random.Generator | None = None,
    sample_weight: np.ndarray | None = None,
    val_sample_weight: np.ndarray | None = None,
    verbose: bool = False,
) -> list[dict]:
    """Trening o zadanej liczbie kroków optymalizatora, z opcjonalnym early stopping.

    Przydaje się, gdy porównujemy zbiory treningowe różnej wielkości: każdy
    model dostaje ten sam budżet ``steps`` kroków (paczek), niezależnie od
    tego, ile to epok. Przykłady są tasowane na początku każdej epoki.

    Co ``eval_every`` kroków liczona jest strata walidacyjna (z wagami
    ``val_sample_weight``, jeśli podano). Jeśli podano ``patience``, trening
    kończy się po ``patience`` kolejnych ocenach bez poprawy, a parametry
    modelu są przywracane do stanu z najlepszą stratą walidacyjną.

    Returns:
        Historia: lista słowników po każdej ocenie, z kluczami ``step``,
        ``epoch`` (ułamkowa), ``loss`` (średnia strata treningowa od
        poprzedniej oceny), ``val_loss`` (jeśli jest walidacja), ``time``.
        Ostatni wpis ma dodatkowo ``best_step`` przy aktywnej walidacji.
    """
    X = np.asarray(X)
    y = _as_2d_float(y)
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if X_val is not None:
        y_val = _as_2d_float(y_val)

    rng = _make_rng(seed)
    n = len(X)
    history: list[dict] = []
    t0 = time.perf_counter()
    best_val, best_step, best_params, bad = np.inf, 0, None, 0
    order, pos = rng.permutation(n), 0
    run_loss, run_n = 0.0, 0

    for step in range(1, steps + 1):
        if pos >= n:
            order, pos = rng.permutation(n), 0
        idx = order[pos : pos + batch_size]
        pos += batch_size
        xb, yb = np.asarray(X[idx], dtype=float), y[idx]
        wb = None if w is None else w[idx]
        y_pred = model.forward(xb)
        run_loss += loss.value(y_pred, yb, wb) * len(idx)
        run_n += len(idx)
        model.backward(loss.grad(y_pred, yb, wb))
        optimizer.step(model)

        if step % eval_every == 0 or step == steps:
            record = {"step": step, "epoch": step * batch_size / n, "loss": run_loss / run_n}
            run_loss, run_n = 0.0, 0
            stop = False
            if X_val is not None:
                val = loss.value(predict_batched(model, X_val), y_val, val_sample_weight)
                record["val_loss"] = val
                if val < best_val:
                    best_val, best_step, bad = val, step, 0
                    best_params = {k: v.copy() for k, v in model.params().items()}
                else:
                    bad += 1
                    stop = patience is not None and bad >= patience
            record["time"] = time.perf_counter() - t0
            history.append(record)
            if verbose:
                msg = f"krok {step:>7}  epoka {record['epoch']:8.2f}  loss {record['loss']:.5f}"
                if "val_loss" in record:
                    msg += f"  val_loss {record['val_loss']:.5f}"
                print(msg, flush=True)
            if stop:
                break

    if best_params is not None and patience is not None:
        for k, p in model.params().items():
            p[...] = best_params[k]
    if X_val is not None and history:
        history[-1]["best_step"] = best_step
    return history


def gradient_check(
    model: Sequential,
    X: np.ndarray,
    y: np.ndarray,
    loss: Loss,
    eps: float = 1e-5,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """Porównuje gradient z backpropagation z gradientem numerycznym.

    Dla każdego skalarnego parametru :math:`\\theta_i` gradient numeryczny
    to różnica centralna:

    .. math::
        \\tilde{g}_i = \\frac{L(\\theta + \\varepsilon e_i) - L(\\theta - \\varepsilon e_i)}{2\\varepsilon}

    (błąd :math:`O(\\varepsilon^2)`), a błąd względny:

    .. math::
        r_i = \\frac{|g_i - \\tilde{g}_i|}{\\max(|g_i| + |\\tilde{g}_i|,\\; 10^{-12})}

    Mianownik z dolnym ograniczeniem sprawia, że gdy oba gradienty są
    dokładnie zerowe (np. martwy neuron ReLU), błąd wynosi 0, a nie 0/0.

    Parametry są przywracane do oryginalnych wartości.

    Returns:
        Słownik nazwa parametru -> maksymalny :math:`r_i` po jego elementach.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    y_pred = model.forward(X)
    model.backward(loss.grad(y_pred, y, sample_weight))
    analytic = {k: g.copy() for k, g in model.grads().items()}

    result: dict[str, float] = {}
    for name, p in model.params().items():
        numeric = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            orig = p[i]
            p[i] = orig + eps
            l_plus = loss.value(model.forward(X), y, sample_weight)
            p[i] = orig - eps
            l_minus = loss.value(model.forward(X), y, sample_weight)
            p[i] = orig
            numeric[i] = (l_plus - l_minus) / (2.0 * eps)
        a = analytic[name]
        denom = np.maximum(np.abs(a) + np.abs(numeric), 1e-12)
        result[name] = float(np.max(np.abs(a - numeric) / denom))
    return result
