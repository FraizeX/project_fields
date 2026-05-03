"""CSV / JSON exporters for analysis-run results."""
import csv
import json
from pathlib import Path


def export_anomalies(run: dict, path: str, fmt: str) -> None:
    rows = run["rows"]
    if fmt == "json":
        Path(path).write_text(json.dumps({
            "rows": rows, "changes": run["changes"], "metrics": run["metrics"]
        }, indent=2), encoding="utf-8")
    elif fmt == "csv":
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["window", "score", "is_anomaly",
                                              "onset", "top_template"])
            w.writeheader()
            for r in rows:
                w.writerow(r)
    else:
        raise ValueError(f"Unknown format: {fmt}")
