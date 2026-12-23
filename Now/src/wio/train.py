"""Pętla treningowa w stylu zajęć 2: ``Dataset`` i ``DataLoader``, epoki, walidacja, early stopping.

Dane trzymamy jako tensory ``uint8`` (wejścia to bity), a na ``float32``
zamieniamy dopiero każdy batch, żeby 1,4 mln pozycji mieściło się w pamięci.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

LOSSES: dict[str, Callable[[], nn.Module]] = {
    "mse": lambda: nn.MSELoss(reduction="none"),
    "mae": lambda: nn.L1Loss(reduction="none"),
    "huber": lambda: nn.HuberLoss(reduction="none", delta=0.5),
    # entropia krzyżowa dla wyjść bez sigmoidy (logity), np. odtwarzanie bitów w autoenkoderze
    "bce": lambda: nn.BCEWithLogitsLoss(reduction="none"),
}

OPTIMIZERS: dict[str, Callable[..., torch.optim.Optimizer]] = {
    "sgd": lambda p, lr, **kw: torch.optim.SGD(p, lr=lr, **kw),
    "momentum": lambda p, lr, **kw: torch.optim.SGD(p, lr=lr, momentum=kw.pop("momentum", 0.9), **kw),
    "adam": lambda p, lr, **kw: torch.optim.Adam(p, lr=lr, **kw),
}


def make_dataset(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> TensorDataset:
    """``TensorDataset`` z wejść, celów i (opcjonalnie) wag przykładów."""
    tensors = [torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))]
    if w is not None:
        tensors.append(torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)))
    return TensorDataset(*tensors)


def _batch_loss(model, batch, loss_fn, device) -> torch.Tensor:
    xb = batch[0].to(device, torch.float32)
    yb = batch[1].to(device)
    per_example = loss_fn(model(xb), yb).mean(dim=1)
    if len(batch) > 2:
        return (per_example * batch[2].to(device)).mean()
    return per_example.mean()


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader: DataLoader, loss: str = "mse") -> float:
    """Średnia strata na zbiorze (bez gradientu, w trybie ``eval``)."""
    device = next(model.parameters()).device
    loss_fn = LOSSES[loss]()
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        total += _batch_loss(model, batch, loss_fn, device).item() * len(batch[0])
        n += len(batch[0])
    return total / max(n, 1)


def train(
    model: nn.Module,
    train_data: TensorDataset,
    val_data: TensorDataset | None = None,
    *,
    loss: str = "mse",
    optimizer: str = "adam",
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    batch_size: int = 256,
    epochs: int = 10,
    patience: int | None = None,
    seed: int = 0,
    max_seconds: float | None = None,
    lr_plateau: tuple[float, int] | None = None,
    verbose: bool = True,
    **opt_kwargs,
) -> list[dict]:
    """Trening przez ``epochs`` epok; zwraca historię strat.

    Args:
        patience: early stopping. Gdy strata walidacyjna nie poprawi się przez
            ``patience`` epok, trening się kończy, a model wraca do wag
            z najlepszej epoki.
        weight_decay: regularyzacja L2 (kara za duże wagi, zajęcia 3).
        max_seconds: limit czasu (po przekroczeniu kończy po bieżącej epoce).
        lr_plateau: harmonogram kroku ``(czynnik, cierpliwość)``: gdy strata walidacyjna
            nie poprawi się przez ``cierpliwość`` epok, lr mnoży się przez ``czynnik``
            (``ReduceLROnPlateau``). Wymaga ``val_data``. Historia zapisuje ``lr`` każdej epoki.
    """
    device = next(model.parameters()).device
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_data, batch_size=8192) if val_data is not None else None
    loss_fn = LOSSES[loss]()
    opt = OPTIMIZERS[optimizer](model.parameters(), lr, weight_decay=weight_decay, **opt_kwargs)
    sched = None
    if lr_plateau is not None:
        if val_loader is None:
            raise ValueError("lr_plateau wymaga danych walidacyjnych")
        factor, sched_patience = lr_plateau
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=factor, patience=sched_patience)

    history: list[dict] = []
    best, best_state, since_best = float("inf"), None, 0
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for batch in train_loader:
            opt.zero_grad()
            batch_loss = _batch_loss(model, batch, loss_fn, device)
            batch_loss.backward()
            opt.step()
            total += batch_loss.item() * len(batch[0])
            n += len(batch[0])
        rec = {"epoch": epoch, "train_loss": total / n, "seconds": time.perf_counter() - t0}
        rec["lr"] = opt.param_groups[0]["lr"]
        if val_loader is not None:
            rec["val_loss"] = evaluate_loss(model, val_loader, loss)
            if sched is not None:
                sched.step(rec["val_loss"])
        history.append(rec)
        if verbose:
            val = f"  val {rec['val_loss']:.5f}" if "val_loss" in rec else ""
            print(f"epoka {epoch:3d}  train {rec['train_loss']:.5f}{val}  ({rec['seconds']:.0f} s)")

        if val_loader is not None and patience is not None:
            if rec["val_loss"] < best:
                best, best_state, since_best = rec["val_loss"], copy.deepcopy(model.state_dict()), 0
            else:
                since_best += 1
                if since_best >= patience:
                    if verbose:
                        print(f"early stopping: brak poprawy przez {patience} epok, wracam do epoki {epoch - patience}")
                    break
        if max_seconds is not None and rec["seconds"] > max_seconds:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return history
