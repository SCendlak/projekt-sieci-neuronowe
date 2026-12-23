import numpy as np
import pytest
import torch

from wio import game, nets, train
from wio import wolfsheep as ws
from wio.solver import load_solution


@pytest.fixture(scope="module")
def sol():
    return load_solution()


def test_solution_counts(sol):
    assert int(sol.reachable_mask.sum()) == 1_788_326
    assert sol.value_of(ws.initial_state()) == -1  # zaczyna wilk i przegrywa


def test_planes_match_flat():
    idx = np.random.default_rng(0).integers(0, ws.N_STATES, 500)
    flat, planes = game.encode_indices(idx), game.encode_planes(idx)
    assert planes.shape == (500, 3, 8, 8)
    assert (planes[:, 0].sum(axis=(1, 2)) == flat[:, :32].sum(axis=1)).all()
    assert (planes[:, 1].sum(axis=(1, 2)) == 1).all()
    assert (planes[:, 2, 0, 0] == flat[:, 64]).all()
    light = (np.add.outer(np.arange(8), np.arange(8)) % 2) == 1
    assert planes[:, :2, light].sum() == 0


def test_models_shapes():
    x = torch.zeros(5, 65)
    assert nets.ValueMLP()(x).shape == (5, 1)
    assert nets.ValueCNN()(torch.zeros(5, 3, 8, 8)).shape == (5, 1)
    assert nets.n_params(nets.ValueMLP()) == 65 * 128 + 128 + 128 * 64 + 64 + 65


def test_train_and_save(tmp_path, sol):
    nets.set_seed(0)
    idx = game.dataset_indices(sol)[:4000]
    data = train.make_dataset(game.encode_indices(idx), game.targets(sol, idx))
    model = nets.ValueMLP()
    hist = train.train(model, data, data, epochs=4, patience=2, verbose=False)
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    nets.save_model(model, tmp_path / "m.pt")
    again = nets.load_model(tmp_path / "m.pt")
    X = game.encode_indices(idx[:50])
    np.testing.assert_allclose(nets.predict(model, X), nets.predict(again, X), atol=1e-6)


def test_moves_and_metrics(sol):
    model = nets.ValueMLP().eval()
    idx = game.dataset_indices(sol)[::5000]
    scores, child, valid = nets.move_scores(model, idx)
    assert (np.isfinite(scores) == valid).all()
    m = nets.position_metrics(model, sol, idx)
    assert 0 <= m["keep_win_sheep"] <= 1 and m["n"] == len(idx)
    player = nets.NetPlayer(model)
    assert player(ws.initial_state()) in ws.legal_moves(ws.initial_state())


def test_ideal_beats_random(sol):
    r = game.match(game.RandomPlayer(0), game.IdealPlayer(sol, 1), 16)
    assert r["sheep_wins"] == 16


def test_lr_plateau_lowers_lr(sol):
    nets.set_seed(0)
    idx = game.dataset_indices(sol)[:2000]
    data = train.make_dataset(game.encode_indices(idx), game.targets(sol, idx))
    model = nets.ValueMLP()
    # bardzo duży krok: strata walidacyjna nie poprawia się, więc harmonogram musi zmniejszyć lr
    hist = train.train(model, data, data, epochs=6, lr=0.5, lr_plateau=(0.1, 0), verbose=False)
    assert hist[0]["lr"] == 0.5 and min(h["lr"] for h in hist) < 0.5


def test_ensemble_is_mean_and_saves(tmp_path):
    nets.set_seed(0)
    members = [nets.ValueMLP() for _ in range(3)]
    ens = nets.ValueEnsemble.from_models(members)
    x = torch.rand(7, 65)
    expected = torch.stack([m(x) for m in members]).mean(dim=0)
    torch.testing.assert_close(ens(x), expected)
    nets.save_model(ens, tmp_path / "e.pt")
    again = nets.load_model(tmp_path / "e.pt")
    torch.testing.assert_close(again(x), expected)


def test_bce_loss_trains_autoencoder(sol):
    nets.set_seed(0)
    X = game.encode_indices(game.dataset_indices(sol)[:3000])
    data = train.make_dataset(X, X.astype(np.float32))
    ae = torch.nn.Sequential(torch.nn.Linear(65, 16), torch.nn.ReLU(), torch.nn.Linear(16, 65))
    hist = train.train(ae, data, data, loss="bce", epochs=5, lr=3e-3, verbose=False)
    assert hist[-1]["val_loss"] < hist[0]["val_loss"]
