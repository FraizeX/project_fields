"""
SQLAlchemy ORM models for the local SQLite store.

Tables:
  users              -> credentials (1:1 user_profiles)
  user_profiles      -> per-user defaults (masking, severity, window length)
  user_sessions      -> login / logout audit
  uploaded_files     -> raw file metadata
  training_sessions  -> one row per autoencoder training run
  training_epochs    -> per-epoch loss for a training session (loss curve)
  model_snapshots    -> hyperparameters + threshold + on-disk weights path
  analysis_runs      -> one row per train+score session
  log_clusters       -> templates discovered during a run (snapshot)
  anomaly_results    -> per-window scores for a run
"""
from datetime import datetime, timezone
from sqlalchemy import (Column, Integer, String, Boolean, DateTime, ForeignKey,
                        Float, Text)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def _utcnow() -> datetime:
    # Python 3.12 deprecates datetime.utcnow(); store naive UTC for SQLite compat.
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(64), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=_utcnow)
    profile = relationship("UserProfile", uselist=False, back_populates="user",
                           cascade="all, delete-orphan")


class UserProfile(Base):
    __tablename__ = "user_profiles"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), unique=True, nullable=False)
    role = Column(String(64), default="")
    mask_default = Column(Boolean, default=True)
    severity_filter = Column(String(255), default="INFO,WARN,ERROR")
    baseline_window = Column(Integer, default=50)
    user = relationship("User", back_populates="profile")


class UploadedFile(Base):
    __tablename__ = "uploaded_files"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    path = Column(String(1024), nullable=False)
    sha256 = Column(String(64))
    size_bytes = Column(Integer)
    line_count = Column(Integer)
    uploaded_at = Column(DateTime, default=_utcnow)


class UserSession(Base):
    """Login / logout audit. Written by services.auth on login() and on close."""
    __tablename__ = "user_sessions"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    login_at = Column(DateTime, default=_utcnow)
    logout_at = Column(DateTime, nullable=True)


class TrainingSession(Base):
    """One autoencoder training pass. Linked to per-epoch losses + snapshot."""
    __tablename__ = "training_sessions"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    baseline_path = Column(String(1024))
    window_size = Column(Integer)
    epochs_planned = Column(Integer)
    epochs_completed = Column(Integer)
    final_loss = Column(Float)
    duration_sec = Column(Float)
    n_windows = Column(Integer)
    n_features = Column(Integer)
    n_templates = Column(Integer)
    masking_enabled = Column(Boolean, default=True)
    created_at = Column(DateTime, default=_utcnow)
    epochs = relationship("TrainingEpoch", back_populates="session",
                          cascade="all, delete-orphan")
    snapshot = relationship("ModelSnapshot", uselist=False, back_populates="session",
                            cascade="all, delete-orphan")


class TrainingEpoch(Base):
    """Per-epoch average loss — drives the loss-curve replay UI."""
    __tablename__ = "training_epochs"
    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("training_sessions.id"), nullable=False)
    epoch = Column(Integer, nullable=False)
    loss = Column(Float, nullable=False)
    session = relationship("TrainingSession", back_populates="epochs")


class ModelSnapshot(Base):
    """Hyperparameters + threshold + path to torch state_dict on disk."""
    __tablename__ = "model_snapshots"
    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("training_sessions.id"),
                        unique=True, nullable=False)
    input_dim = Column(Integer)
    hidden_dim = Column(Integer)
    bottleneck_dim = Column(Integer)
    learning_rate = Column(Float)
    batch_size = Column(Integer)
    threshold_k = Column(Float)
    baseline_err_mean = Column(Float)
    baseline_err_std = Column(Float)
    threshold_value = Column(Float)
    weights_path = Column(String(1024))      # torch state_dict on disk
    bundle_path = Column(String(1024))       # pickle: miner + vec + baseline_errors + tids
    created_at = Column(DateTime, default=_utcnow)
    session = relationship("TrainingSession", back_populates="snapshot")


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    training_session_id = Column(Integer, ForeignKey("training_sessions.id"),
                                 nullable=True)
    baseline_path = Column(String(1024))
    target_path = Column(String(1024))
    threshold_k = Column(Float)
    threshold_value = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1 = Column(Float)
    final_loss = Column(Float)
    created_at = Column(DateTime, default=_utcnow)
    clusters = relationship("LogCluster", back_populates="run", cascade="all, delete-orphan")
    anomalies = relationship("AnomalyResult", back_populates="run", cascade="all, delete-orphan")
    training_session = relationship("TrainingSession")


class LogCluster(Base):
    __tablename__ = "log_clusters"
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("analysis_runs.id"), nullable=False)
    template_id = Column(Integer, nullable=False)
    pattern = Column(Text)
    count_baseline = Column(Integer, default=0)
    count_target = Column(Integer, default=0)
    first_seen = Column(String(64))
    last_seen = Column(String(64))
    examples_json = Column(Text)
    run = relationship("AnalysisRun", back_populates="clusters")


class AnomalyResult(Base):
    __tablename__ = "anomaly_results"
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("analysis_runs.id"), nullable=False)
    window_index = Column(Integer)
    score = Column(Float)
    is_anomaly = Column(Boolean)
    onset = Column(String(64))
    top_template_id = Column(Integer)
    run = relationship("AnalysisRun", back_populates="anomalies")
