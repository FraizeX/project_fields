"""
Precision / Recall / F1 against HDFS_v1 ground-truth (anomaly_label.csv).

EDUCATIONAL NOTE
----------------
Why F1 (not accuracy)? HDFS is highly imbalanced (~3% anomalies).
A model that predicts "normal" for everything would score ~97% accuracy
while catching zero real failures. F1 = 2PR/(P+R) is the harmonic mean of
precision and recall — it punishes ignoring either.
"""
from dataclasses import dataclass
from typing import Dict
import csv


@dataclass
class Scores:
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def load_hdfs_labels(csv_path: str) -> Dict[str, bool]:
    """anomaly_label.csv has columns: BlockId,Label  with Label in {Normal,Anomaly}."""
    out: Dict[str, bool] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            out[row["BlockId"]] = (row["Label"].strip().lower() == "anomaly")
    return out


def evaluate_blocks(predicted: Dict[str, bool], truth: Dict[str, bool]) -> Scores:
    """Both dicts: block_id -> bool. Score over the intersection of keys."""
    common = set(predicted) & set(truth)
    tp = fp = fn = tn = 0
    for k in common:
        p, t = predicted[k], truth[k]
        if p and t:        tp += 1
        elif p and not t:  fp += 1
        elif not p and t:  fn += 1
        else:              tn += 1
    return Scores(tp, fp, fn, tn)
