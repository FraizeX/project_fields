"""
Inference + threshold selection.

EDUCATIONAL NOTE
----------------
Threshold = mean(baseline_errors) + k * std(baseline_errors).
This is a 'k-sigma' rule: under a roughly normal error distribution,
about 99.7% of baseline windows fall below mean + 3*sigma. Anything beyond
that is suspicious. Larger k -> fewer flags (higher precision, lower recall).
"""
from dataclasses import dataclass
import numpy as np
import torch
from .model import Autoencoder


def reconstruction_errors(model: Autoencoder, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(X)
        recon = model(x)
        return ((x - recon) ** 2).mean(dim=1).numpy()


@dataclass
class Threshold:
    mean: float
    std: float
    k: float

    @property
    def value(self) -> float:
        return self.mean + self.k * self.std


def threshold_from_baseline(baseline_errors: np.ndarray, k: float = 3.0) -> Threshold:
    return Threshold(float(baseline_errors.mean()), float(baseline_errors.std()), k)


def flag_anomalies(errors: np.ndarray, threshold: Threshold) -> np.ndarray:
    return errors > threshold.value
