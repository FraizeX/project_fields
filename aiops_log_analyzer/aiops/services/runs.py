"""
Orchestrator: training+inference+persistence. Bridges GUI <-> core/ml/db.

Baseline persistence
--------------------
A finished training run leaves three artefacts:
  * data/aiops.db: TrainingSession + ModelSnapshot rows (paths + hyperparams)
  * data/models/session_<id>.pt:  torch state_dict
  * data/models/session_<id>.pkl: Drain tree + TF-IDF vocab + baseline_errors + tids

On login `load_latest_baseline_for(user_id)` rehydrates the most recent
TrainingSession into the in-memory cache, so the user does not have to retrain.
"""
import re
import json
import pickle
import hashlib
from collections import Counter
from pathlib import Path
import torch
from ..core.parsing import parse_file
from ..core.masking import Masker
from ..core.templating import DrainMiner
from ..core.features import TemplateVectorizer, windows_by_count
from ..ml.model import Autoencoder
from ..ml.train import TrainResult
from ..ml.score import reconstruction_errors, threshold_from_baseline, flag_anomalies
from ..db.session import session
from ..db.models import (UploadedFile, AnalysisRun, LogCluster, AnomalyResult,
                         UserProfile, TrainingSession, TrainingEpoch, ModelSnapshot)
from sqlalchemy import select, desc

_BASELINE_CACHE: dict[int, dict] = {}
_LAST_CLUSTERS: list[dict] = []
BLOCK_RE = re.compile(r"blk_-?\d+")


# ---------- uploads ---------------------------------------------------------
def _sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def register_uploaded_file(user_id: int, path: str) -> int:
    p = Path(path)
    line_count = sum(1 for _ in open(p, encoding="utf-8", errors="replace"))
    digest = _sha256_of(p)
    with session() as s:
        f = UploadedFile(user_id=user_id, path=str(p),
                         sha256=digest,
                         size_bytes=p.stat().st_size, line_count=line_count)
        s.add(f); s.commit(); s.refresh(f)
        return f.id


# ---------- baseline cache --------------------------------------------------
def save_trained_baseline(user_id: int, path: str, bundle: dict) -> None:
    _BASELINE_CACHE[user_id] = {"path": path, **bundle}


def latest_baseline_for(user_id: int) -> dict | None:
    """Return the in-memory baseline; if absent, try to rehydrate from DB."""
    cached = _BASELINE_CACHE.get(user_id)
    if cached is not None:
        return cached
    return load_latest_baseline_for(user_id)


def load_latest_baseline_for(user_id: int) -> dict | None:
    """Rehydrate the most recent TrainingSession for a user from disk + DB.

    Returns the same bundle shape as save_trained_baseline() so the Dashboard
    can keep using it transparently. Returns None if the user has no training
    sessions yet, or the on-disk artefacts have been deleted.
    """
    with session() as s:
        ts = s.scalar(
            select(TrainingSession)
            .where(TrainingSession.user_id == user_id)
            .order_by(desc(TrainingSession.created_at))
        )
        if ts is None:
            return None
        snap = s.scalar(
            select(ModelSnapshot).where(ModelSnapshot.session_id == ts.id)
        )
        if snap is None or not snap.weights_path or not snap.bundle_path:
            return None
        weights_path = Path(snap.weights_path)
        bundle_path = Path(snap.bundle_path)
        if not weights_path.exists() or not bundle_path.exists():
            return None

        # Per-epoch losses live in their own table — read in order.
        losses = [
            row.loss for row in s.execute(
                select(TrainingEpoch)
                .where(TrainingEpoch.session_id == ts.id)
                .order_by(TrainingEpoch.epoch)
            ).scalars()
        ]
        baseline_path = ts.baseline_path
        window_size = ts.window_size or 50
        masking_enabled = bool(ts.masking_enabled)
        ts_id = ts.id

    # Reconstruct the autoencoder with the stored hyperparameters.
    model = Autoencoder(snap.input_dim, snap.hidden_dim, snap.bottleneck_dim)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()

    with open(bundle_path, "rb") as fh:
        artefacts = pickle.load(fh)

    result = TrainResult(
        model=model,
        losses=list(losses),
        baseline_errors=artefacts["baseline_errors"],
    )
    bundle = {
        "path": baseline_path,
        "result": result,
        "miner": artefacts["miner"],
        "vec": artefacts["vec"],
        "X": artefacts["baseline_errors"],   # not used by run_target_analysis; shape only
        "tids": artefacts.get("tids", []),
        "window_size": window_size,
        "masking_enabled": masking_enabled,
        "training_session_id": ts_id,
    }
    _BASELINE_CACHE[user_id] = bundle
    return bundle


def baseline_summary_for(user_id: int) -> dict | None:
    """Cheap one-row summary of the user's latest baseline (no model load)."""
    with session() as s:
        ts = s.scalar(
            select(TrainingSession)
            .where(TrainingSession.user_id == user_id)
            .order_by(desc(TrainingSession.created_at))
        )
        if ts is None:
            return None
        return {
            "session_id": ts.id,
            "baseline_path": ts.baseline_path,
            "n_templates": ts.n_templates,
            "n_windows": ts.n_windows,
            "epochs_completed": ts.epochs_completed,
            "final_loss": ts.final_loss,
            "created_at": ts.created_at,
        }


def list_runs_for(user_id: int, limit: int = 100) -> list[dict]:
    """Recent analysis runs for the run-history view."""
    with session() as s:
        rows = s.execute(
            select(AnalysisRun)
            .where(AnalysisRun.user_id == user_id)
            .order_by(desc(AnalysisRun.created_at))
            .limit(limit)
        ).scalars().all()
        out = []
        for r in rows:
            n_total = len(r.anomalies)
            n_flagged = sum(1 for a in r.anomalies if a.is_anomaly)
            out.append({
                "id": r.id,
                "baseline_path": r.baseline_path,
                "target_path": r.target_path,
                "threshold_k": r.threshold_k,
                "threshold_value": r.threshold_value,
                "precision": r.precision,
                "recall": r.recall,
                "f1": r.f1,
                "n_total": n_total,
                "n_flagged": n_flagged,
                "created_at": r.created_at,
            })
        return out


def load_run_detail(run_id: int) -> dict | None:
    """Replay a stored analysis run as the same dict the Dashboard renders."""
    with session() as s:
        run = s.get(AnalysisRun, run_id)
        if run is None:
            return None
        rows = []
        for a in sorted(run.anomalies, key=lambda x: x.window_index or 0):
            rows.append({
                "window": a.window_index,
                "score": a.score,
                "is_anomaly": bool(a.is_anomaly),
                "onset": a.onset or "",
                "top_template": "",
            })
        clusters = list(run.clusters)
        new_templates = sum(1 for c in clusters if (c.count_baseline or 0) == 0)
        if clusters:
            top = max(clusters, key=lambda c: (c.count_target or 0) - (c.count_baseline or 0))
            top_spike = top.pattern or "—"
        else:
            top_spike = "—"
        n_flagged = sum(1 for a in run.anomalies if a.is_anomaly)
        metrics = None
        if run.precision is not None:
            metrics = {"precision": run.precision, "recall": run.recall, "f1": run.f1}
        return {
            "rows": rows,
            "metrics": metrics,
            "changes": {
                "new_templates": new_templates,
                "top_spike": top_spike,
                "anomaly_count": n_flagged,
                "total_windows": len(run.anomalies),
            },
            "meta": {
                "id": run.id,
                "baseline_path": run.baseline_path,
                "target_path": run.target_path,
                "created_at": run.created_at,
            },
        }


# ---------- target analysis -------------------------------------------------
def run_target_analysis(user_id: int, baseline: dict, target_path: str,
                        k: float = 3.0) -> dict:
    miner: DrainMiner = baseline["miner"]
    vec: TemplateVectorizer = baseline["vec"]
    model = baseline["result"].model
    baseline_errors = baseline["result"].baseline_errors
    final_loss = baseline["result"].losses[-1] if baseline["result"].losses else 0.0
    window_size = baseline.get("window_size", 50)

    # Pull masking pref from the user's profile, fall back to True.
    mask_enabled = True
    with session() as s:
        prof = s.scalar(select(UserProfile).where(UserProfile.user_id == user_id))
        if prof is not None:
            mask_enabled = bool(prof.mask_default)
    masker = Masker(enabled=mask_enabled)
    target_records: list = []
    target_tids: list[int] = []
    counts_target: Counter = Counter()
    first_seen_target: dict[int, str] = {}

    for r in parse_file(target_path):
        if not r.is_parsed:
            continue
        tid = miner.add(masker.mask(r.message))   # online: target may add new templates
        target_records.append(r)
        target_tids.append(tid)
        counts_target[tid] += 1
        first_seen_target.setdefault(tid, r.timestamp or "")

    if len(target_tids) < window_size:
        raise ValueError("Target file too short for the chosen window size.")

    target_windows = windows_by_count(target_tids, window_size)
    Xt = vec.transform(target_windows)
    errors = reconstruction_errors(model, Xt)
    th = threshold_from_baseline(baseline_errors, k=k)
    flags = flag_anomalies(errors, th)

    counts_baseline: Counter = Counter()
    for tid in baseline.get("tids", []):
        counts_baseline[tid] += 1

    rows = []
    for wi, win in enumerate(target_windows):
        first_idx = wi * window_size
        onset = target_records[first_idx].timestamp if first_idx < len(target_records) else ""
        top_tid = Counter(win).most_common(1)[0][0]
        rows.append({
            "window": wi,
            "score": float(errors[wi]),
            "is_anomaly": bool(flags[wi]),
            "onset": onset,
            "top_template": miner.templates[top_tid].text,
        })

    new_templates = sum(1 for tid in counts_target if counts_baseline.get(tid, 0) == 0)
    deltas = sorted(((tid, counts_target[tid] - counts_baseline.get(tid, 0))
                     for tid in counts_target), key=lambda x: x[1], reverse=True)
    top_spike = miner.templates[deltas[0][0]].text if deltas else "—"

    metrics = _maybe_evaluate_hdfs(target_path, target_records, errors, th, window_size)

    # ---- persist ----
    with session() as s:
        run = AnalysisRun(
            user_id=user_id,
            training_session_id=baseline.get("training_session_id"),
            baseline_path=baseline["path"], target_path=target_path,
            threshold_k=k, threshold_value=th.value,
            precision=metrics["precision"] if metrics else None,
            recall=metrics["recall"] if metrics else None,
            f1=metrics["f1"] if metrics else None,
            final_loss=float(final_loss),
        )
        s.add(run); s.flush()

        cluster_payload: list[dict] = []
        for t in miner.templates:
            cb = counts_baseline.get(t.template_id, 0)
            ct = counts_target.get(t.template_id, 0)
            s.add(LogCluster(
                run_id=run.id, template_id=t.template_id, pattern=t.text,
                count_baseline=cb, count_target=ct,
                first_seen=first_seen_target.get(t.template_id, ""),
                examples_json=json.dumps(t.examples[:3]),
            ))
            cluster_payload.append({
                "template_id": t.template_id, "count": ct + cb, "text": t.text,
                "first_seen": first_seen_target.get(t.template_id, ""),
                "examples": t.examples[:3],
            })

        for r_ in rows:
            s.add(AnomalyResult(
                run_id=run.id, window_index=r_["window"], score=r_["score"],
                is_anomaly=r_["is_anomaly"], onset=r_["onset"],
                top_template_id=None,
            ))
        s.commit()

    global _LAST_CLUSTERS
    _LAST_CLUSTERS = cluster_payload

    return {
        "rows": rows,
        "metrics": metrics,
        "changes": {
            "new_templates": new_templates,
            "top_spike": top_spike,
            "anomaly_count": int(flags.sum()),
            "total_windows": len(target_windows),
        },
    }


def latest_clusters_for_user(user_id: int | None = None) -> list[dict]:
    return list(_LAST_CLUSTERS)


# ---------- HDFS evaluation hook -------------------------------------------
def _maybe_evaluate_hdfs(target_path, target_records, errors, th, window_size):
    """If `anomaly_label.csv` is next to the target file, score against it."""
    label_path = Path(target_path).parent / "anomaly_label.csv"
    if not label_path.exists():
        return None
    from ..ml.evaluate import load_hdfs_labels, evaluate_blocks
    truth = load_hdfs_labels(str(label_path))
    pred: dict[str, bool] = {}
    for wi in range(len(errors)):
        first = wi * window_size
        last = min(first + window_size, len(target_records))
        is_anom = bool(errors[wi] > th.value)
        for r in target_records[first:last]:
            m = BLOCK_RE.search(r.raw)
            if not m:
                continue
            block = m.group(0)
            # block is anomalous if ANY of its windows is flagged
            pred[block] = pred.get(block, False) or is_anom
    s = evaluate_blocks(pred, truth)
    return {"precision": s.precision, "recall": s.recall, "f1": s.f1,
            "tp": s.tp, "fp": s.fp, "fn": s.fn, "tn": s.tn}
