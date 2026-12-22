"""Testy biblioteki wilk.nn: gradient check, XOR, zapis i odczyt."""

import numpy as np
import pytest

from wilk.nn import (
    MSE,
    SGD,
    Adam,
    BinaryCrossEntropy,
    Dense,
    ReLU,
    Sequential,
    Sigmoid,
    Tanh,
    fit,
    gradient_check,
)

XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_Y = np.array([[0], [1], [1], [0]], dtype=float)


def make_net_3_5_4_1(seed: int = 0) -> Sequential:
    """Sieć 3 -> 5 (tanh) -> 4 (relu) -> 1 (sigmoid)."""
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Dense(3, 5, init="xavier", rng=rng),
            Tanh(),
            Dense(5, 4, init="he", rng=rng),
            ReLU(),
            Dense(4, 1, init="xavier", rng=rng),
            Sigmoid(),
        ]
    )


def make_xor_net(seed: int = 0) -> Sequential:
    """Sieć 2 -> 8 (tanh) -> 1 (sigmoid)."""
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Dense(2, 8, init="xavier", rng=rng),
            Tanh(),
            Dense(8, 1, init="xavier", rng=rng),
            Sigmoid(),
        ]
    )


@pytest.mark.parametrize("loss", [BinaryCrossEntropy(), MSE()], ids=["bce", "mse"])
def test_gradient_check(loss):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(16, 3))
    y = (rng.random((16, 1)) > 0.5).astype(float)
    model = make_net_3_5_4_1(seed=1)
    # Parametry muszą wrócić do oryginalnych wartości po sprawdzeniu.
    before = {k: v.copy() for k, v in model.params().items()}

    errors = gradient_check(model, X, y, loss)

    assert set(errors) == set(model.params())
    for name, err in errors.items():
        assert err < 1e-6, f"{name}: błąd względny {err:.2e}"
    for k, v in model.params().items():
        np.testing.assert_array_equal(v, before[k])


def test_xor_adam():
    model = make_xor_net(seed=0)
    history = fit(model, XOR_X, XOR_Y, BinaryCrossEntropy(), Adam(lr=0.05), epochs=500, batch_size=4, seed=0)
    pred = (model.predict(XOR_X) > 0.5).astype(float)
    assert np.array_equal(pred, XOR_Y)
    assert history[-1]["loss"] < history[0]["loss"]
    assert len(history) == 500


def test_xor_sgd_momentum():
    model = make_xor_net(seed=0)
    fit(model, XOR_X, XOR_Y, BinaryCrossEntropy(), SGD(lr=0.5, momentum=0.9), epochs=1000, batch_size=4, seed=0)
    pred = (model.predict(XOR_X) > 0.5).astype(float)
    assert np.array_equal(pred, XOR_Y)


def test_fit_history_with_validation():
    model = make_xor_net(seed=0)
    history = fit(model, XOR_X, XOR_Y, MSE(), SGD(lr=0.1), epochs=3, batch_size=2, X_val=XOR_X, y_val=XOR_Y, seed=0)
    assert [h["epoch"] for h in history] == [1, 2, 3]
    assert all({"loss", "val_loss", "time"} <= h.keys() for h in history)


def test_fit_is_deterministic():
    runs = []
    for _ in range(2):
        model = make_xor_net(seed=3)
        fit(model, XOR_X, XOR_Y, BinaryCrossEntropy(), Adam(lr=0.01), epochs=20, batch_size=2, seed=7)
        runs.append(model.predict(XOR_X))
    np.testing.assert_array_equal(runs[0], runs[1])


def test_save_load_identical_predictions(tmp_path):
    model = make_net_3_5_4_1(seed=5)
    X = np.random.default_rng(0).normal(size=(10, 3))
    path = tmp_path / "model.npz"
    model.save(path)

    other = make_net_3_5_4_1(seed=99)
    assert not np.array_equal(other.predict(X), model.predict(X))
    other.load(path)
    np.testing.assert_array_equal(other.predict(X), model.predict(X))

    restored = Sequential.from_file(path)
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))


def test_load_rejects_wrong_architecture(tmp_path):
    path = tmp_path / "model.npz"
    make_xor_net().save(path)
    with pytest.raises(ValueError):
        make_net_3_5_4_1().load(path)


def test_sigmoid_and_bce_are_stable():
    s = Sigmoid().forward(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(s, [0.0, 0.5, 1.0])
    loss = BinaryCrossEntropy()
    y_pred = np.array([[0.0], [1.0]])
    y_true = np.array([[1.0], [0.0]])
    assert np.isfinite(loss.value(y_pred, y_true))
    assert np.all(np.isfinite(loss.grad(y_pred, y_true)))


# --- wagi próbek i fit_steps ----------------------------------------------


@pytest.mark.parametrize("loss", [BinaryCrossEntropy(), MSE()], ids=["bce", "mse"])
def test_sample_weight_ones_equal_unweighted(loss):
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, size=(10, 2))
    t = (rng.random((10, 2)) > 0.5).astype(float)
    ones = np.ones(10)
    assert loss.value(p, t, ones) == pytest.approx(loss.value(p, t))
    np.testing.assert_allclose(loss.grad(p, t, ones), loss.grad(p, t))
    w = np.zeros(10)
    w[3] = 10.0
    assert loss.value(p, t, w) == pytest.approx(10.0 * loss.value(p[3:4], t[3:4]) / 10)


@pytest.mark.parametrize("loss", [BinaryCrossEntropy(), MSE()], ids=["bce", "mse"])
def test_gradient_check_with_sample_weight(loss):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(12, 3))
    y = (rng.random((12, 1)) > 0.5).astype(float)
    w = rng.uniform(0.1, 5.0, size=12)
    errors = gradient_check(make_net_3_5_4_1(seed=2), X, y, loss, sample_weight=w)
    assert max(errors.values()) < 1e-6


def test_fit_accepts_uint8_and_weights():
    model = make_xor_net(seed=0)
    X = XOR_X.astype(np.uint8)
    hist = fit(
        model,
        X,
        XOR_Y,
        BinaryCrossEntropy(),
        Adam(lr=0.05),
        epochs=300,
        batch_size=4,
        seed=0,
        sample_weight=np.array([1.0, 2.0, 2.0, 1.0]),
    )
    assert np.array_equal((model.predict(XOR_X) > 0.5).astype(float), XOR_Y)
    assert hist[-1]["loss"] < hist[0]["loss"]


def test_fit_steps_early_stopping_restores_best():
    from wilk.nn import fit_steps

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = rng.normal(size=(40, 1))  # szum: walidacja szybko przestanie się poprawiać
    X_val, y_val = rng.normal(size=(40, 3)), rng.normal(size=(40, 1))
    model = make_net_3_5_4_1(seed=0)
    model.layers[-1] = Tanh()
    hist = fit_steps(
        model,
        X,
        y,
        MSE(),
        Adam(lr=0.05),
        steps=2000,
        batch_size=8,
        X_val=X_val,
        y_val=y_val,
        eval_every=20,
        patience=5,
        seed=0,
    )
    assert len(hist) < 100  # zatrzymał się wcześniej
    best = min(h["val_loss"] for h in hist)
    assert hist[-1]["best_step"] == next(h["step"] for h in hist if h["val_loss"] == best)
    assert MSE().value(model.predict(X_val), y_val) == pytest.approx(best)
