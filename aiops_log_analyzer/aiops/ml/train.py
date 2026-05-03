"""
Training loop with a progress callback so the GUI updates epoch/loss live.

EDUCATIONAL NOTE — what each step in the loop is doing
------------------------------------------------------
For every mini-batch x:
  1) FORWARD      x_hat = model(x)              # current best reconstruction
  2) LOSS         L = mean((x - x_hat) ** 2)    # how wrong we are, per feature
  3) BACKWARD     loss.backward()               # autograd writes dL/dtheta everywhere
  4) STEP         optimizer.step()              # Adam nudges parameters down the gradient
  5) ZERO GRAD    optimizer.zero_grad()         # clear before the next batch (PyTorch accumulates)

Adam adapts the learning rate per parameter from past gradients (1st & 2nd moments),
which is why it converges faster than vanilla SGD on small problems like this.
"""
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .model import Autoencoder
from ..config import (SEED, HIDDEN_DIM, BOTTLENECK_DIM, EPOCHS, BATCH_SIZE, LEARNING_RATE)


@dataclass
class TrainResult:
    model: Autoencoder
    losses: list[float]            # one float per epoch
    baseline_errors: np.ndarray    # per-window reconstruction error on baseline


def train_autoencoder(
    X: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
    stop_flag: Optional[Callable[[], bool]] = None,
) -> TrainResult:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    n, d = X.shape
    model = Autoencoder(d, HIDDEN_DIM, BOTTLENECK_DIM)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(X))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    epoch_losses: list[float] = []
    for epoch in range(1, epochs + 1):
        if stop_flag and stop_flag():
            break
        model.train()
        running = 0.0
        for (xb,) in dl:
            optim.zero_grad()
            x_hat = model(xb)
            loss = loss_fn(x_hat, xb)
            loss.backward()
            optim.step()
            running += loss.item() * xb.size(0)
        avg = running / n
        epoch_losses.append(avg)
        if progress_cb:
            progress_cb(epoch, epochs, avg)

    # Per-row reconstruction error on the baseline -> drives the threshold
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(X)
        recon = model(x)
        per_row = ((x - recon) ** 2).mean(dim=1).numpy()
    return TrainResult(model=model, losses=epoch_losses, baseline_errors=per_row)
