from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QLabel, QFileDialog, QTableWidget, QTableWidgetItem,
                             QMessageBox, QDoubleSpinBox)
from ...services.runs import latest_baseline_for, run_target_analysis
from ...services.export import export_anomalies


class DashboardView(QWidget):
    def __init__(self, user_id_provider):
        super().__init__()
        self.uid = user_id_provider
        self._target_path: str | None = None
        self._last_run: dict | None = None

        pick = QPushButton("Choose target file")
        pick.clicked.connect(self._pick)
        self.path_label = QLabel("(no target)")

        self.k = QDoubleSpinBox()
        self.k.setRange(1.0, 6.0)
        self.k.setSingleStep(0.5)
        self.k.setValue(3.0)

        run_b = QPushButton("Run analysis")
        run_b.clicked.connect(self._run)
        self.csv_b = QPushButton("Export CSV")
        self.csv_b.clicked.connect(lambda: self._export("csv"))
        self.json_b = QPushButton("Export JSON")
        self.json_b.clicked.connect(lambda: self._export("json"))

        self.metrics = QLabel("Metrics: —")
        self.changes = QLabel("What changed: —")

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Window", "Score", "Anomaly?", "Onset", "Top template"])

        controls = QHBoxLayout()
        controls.addWidget(pick)
        controls.addWidget(self.path_label)
        controls.addStretch(1)
        controls.addWidget(QLabel("Threshold k:"))
        controls.addWidget(self.k)
        controls.addWidget(run_b)
        controls.addWidget(self.csv_b)
        controls.addWidget(self.json_b)

        v = QVBoxLayout()
        v.addWidget(QLabel("<h2>Dashboard — Baseline vs Target</h2>"))
        v.addLayout(controls)
        v.addWidget(self.metrics)
        v.addWidget(self.changes)
        v.addWidget(self.table, 1)
        self.setLayout(v)

    def _pick(self):
        path, _ = QFileDialog.getOpenFileName(self, "Target log", "", "Logs (*.log *.txt *.csv)")
        if path:
            self._target_path = path
            self.path_label.setText(path)

    def _run(self):
        try:
            base = latest_baseline_for(self.uid())
            if base is None:
                QMessageBox.information(self, "No baseline", "Train a baseline model first.")
                return
            if not self._target_path:
                QMessageBox.information(self, "Pick target", "Choose a target file first.")
                return
            self._last_run = run_target_analysis(self.uid(), base, self._target_path,
                                                 k=self.k.value())
            self._render(self._last_run)
        except Exception as e:
            QMessageBox.warning(self, "Run failed", str(e))

    def show_stored_run(self, run: dict) -> None:
        """Render a previously-saved run pulled from the run-history view."""
        self._last_run = run
        meta = run.get("meta", {})
        if meta.get("target_path"):
            self._target_path = meta["target_path"]
            self.path_label.setText(f"(history) {meta['target_path']}")
        self._render(run)

    def _render(self, run: dict):
        m = run["metrics"]
        if m:
            self.metrics.setText(
                f"Precision: {m['precision']:.3f}   Recall: {m['recall']:.3f}   F1: {m['f1']:.3f}")
        else:
            self.metrics.setText("Metrics: (no ground-truth labels found next to target)")
        c = run["changes"]
        self.changes.setText(
            f"New templates: {c['new_templates']}   |   Top spike: {c['top_spike']}   |   "
            f"Anomalies: {c['anomaly_count']}/{c['total_windows']}")
        rows = run["rows"]
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, val in enumerate([r["window"], f"{r['score']:.4f}",
                                     "YES" if r["is_anomaly"] else "no",
                                     r["onset"] or "", r["top_template"]]):
                self.table.setItem(i, j, QTableWidgetItem(str(val)))

    def _export(self, fmt: str):
        if not self._last_run:
            QMessageBox.information(self, "Nothing to export", "Run an analysis first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, f"Export {fmt.upper()}", f"anomalies.{fmt}")
        if not path:
            return
        export_anomalies(self._last_run, path, fmt)
        QMessageBox.information(self, "Exported", f"Wrote {path}")
