"""Project-wide constants and paths. Single source of tunables."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
MODELS_DIR = DATA_DIR / "models"
TEMPLATES_DIR = DATA_DIR / "templates"
DB_PATH = DATA_DIR / "aiops.db"

for d in (UPLOADS_DIR, MODELS_DIR, TEMPLATES_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- ML hyperparameters -----------------------------------------------------
SEED = 42
HIDDEN_DIM = 64
BOTTLENECK_DIM = 16
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
THRESHOLD_K = 3.0           # anomaly cutoff = mean(baseline_err) + K * std

# --- Drain template-miner ---------------------------------------------------
DRAIN_DEPTH = 4
DRAIN_SIM_TH = 0.5

# --- Loghub HDFS_v1 line regex ---------------------------------------------
# Example: "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block ..."
HDFS_LINE_RE = (
    r"^(?P<ts>\d{6}\s\d{6})\s+(?P<pid>\d+)\s+"
    r"(?P<level>\w+)\s+(?P<source>[^:\s]+):\s+(?P<msg>.*)$"
)
