"""
Persist a finished training run to the database and to disk.

Writes:
  * one TrainingSession row (paths, sizes, timings, masking flag),
  * N TrainingEpoch rows (per-epoch loss — drives loss-curve replay),
  * one ModelSnapshot row (hyperparameters + threshold + on-disk paths),
  * the torch state_dict to data/models/session_<id>.pt,
  * a pickle bundle (Drain miner + TF-IDF vectorizer + baseline_errors + tids)
    to data/models/session_<id>.pkl so the entire baseline survives a restart.

This service is invoked from TrainingView once the worker thread is finished;
the in-memory cache used by the dashboard stays untouched.
"""
import pickle
import torch
from .runs import save_trained_baseline
from ..config import (MODELS_DIR, HIDDEN_DIM, BOTTLENECK_DIM,
                      BATCH_SIZE, LEARNING_RATE, THRESHOLD_K)
from ..db.session import session
from ..db.models import TrainingSession, TrainingEpoch, ModelSnapshot, _utcnow
from ..ml.score import threshold_from_baseline


def persist_training_run(user_id: int, path: str, bundle: dict,
                         masking_enabled: bool = True,
                         duration_sec: float = 0.0) -> int:
    """Write a TrainingSession + epochs + snapshot. Returns session_id."""
    result = bundle["result"]
    losses = list(result.losses)
    n_windows, n_features = bundle["X"].shape
    miner = bundle["miner"]
    th = threshold_from_baseline(result.baseline_errors, k=THRESHOLD_K)

    with session() as s:
        ts = TrainingSession(
            user_id=user_id,
            baseline_path=path,
            window_size=bundle.get("window_size", 50),
            epochs_planned=len(losses),
            epochs_completed=len(losses),
            final_loss=float(losses[-1]) if losses else None,
            duration_sec=float(duration_sec),
            n_windows=int(n_windows),
            n_features=int(n_features),
            n_templates=len(miner.templates),
            masking_enabled=masking_enabled,
            created_at=_utcnow(),
        )
        s.add(ts); s.flush()

        for i, loss in enumerate(losses, start=1):
            s.add(TrainingEpoch(session_id=ts.id, epoch=i, loss=float(loss)))

        weights_path = MODELS_DIR / f"session_{ts.id}.pt"
        torch.save(result.model.state_dict(), weights_path)

        # Persist non-torch artefacts so the bundle is fully reconstructable
        # without re-training: Drain tree + TF-IDF vocabulary + baseline errors
        # (needed for the threshold) + the baseline tid stream (used by the
        # Dashboard's "what changed" comparison).
        bundle_path = MODELS_DIR / f"session_{ts.id}.pkl"
        with open(bundle_path, "wb") as fh:
            pickle.dump({
                "miner": miner,
                "vec": bundle["vec"],
                "baseline_errors": result.baseline_errors,
                "tids": bundle.get("tids", []),
                "window_size": bundle.get("window_size", 50),
                "losses": losses,
            }, fh, protocol=pickle.HIGHEST_PROTOCOL)

        s.add(ModelSnapshot(
            session_id=ts.id,
            input_dim=int(n_features),
            hidden_dim=HIDDEN_DIM,
            bottleneck_dim=BOTTLENECK_DIM,
            learning_rate=LEARNING_RATE,
            batch_size=BATCH_SIZE,
            threshold_k=THRESHOLD_K,
            baseline_err_mean=float(th.mean),
            baseline_err_std=float(th.std),
            threshold_value=float(th.value),
            weights_path=str(weights_path),
            bundle_path=str(bundle_path),
        ))
        s.commit()
        s.refresh(ts)
        sid = ts.id

    save_trained_baseline(user_id, path, {**bundle, "training_session_id": sid})
    return sid
