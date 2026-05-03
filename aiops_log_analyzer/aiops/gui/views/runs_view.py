"""
Run history view.

Reads `analysis_runs` rows for the logged-in user and shows them in a table,
sorted newest-first. Double-clicking a row hands the stored run back to the
Dashboard view, which renders it without re-running the model.
"""
from pathlib import Path
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QLabel, QTableWidget, QTableWidgetItem,
                             QHeaderView, QMessageBox)
from ...services.runs import list_runs_for, load_run_detail


COLS = ["#", "Created", "Target", "k", "P", "R", "F1", "Anomalies"]


class RunsView(QWidget):
    def __init__(self, user_id_provider, on_open):
        super().__init__()
        self.uid = user_id_provider
        self.on_open = on_open

        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        open_b = QPushButton("Open selected")
        open_b.clicked.connect(self._open_selected)

        self.status = QLabel("—")
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(self.table.SelectionBehavior.SelectRows)
        self.table.doubleClicked.connect(self._open_selected)
        self._row_ids: list[int] = []

        controls = QHBoxLayout()
        controls.addWidget(refresh)
        controls.addWidget(open_b)
        controls.addStretch(1)
        controls.addWidget(self.status)

        v = QVBoxLayout()
        v.addWidget(QLabel("<h2>Run history</h2>"))
        v.addLayout(controls)
        v.addWidget(self.table, 1)
        self.setLayout(v)

    def showEvent(self, event):
        self.refresh()
        super().showEvent(event)

    def refresh(self) -> None:
        self.table.setRowCount(0)
        self._row_ids.clear()
        uid = self.uid()
        if uid is None:
            self.status.setText("Not logged in.")
            return
        rows = list_runs_for(uid)
        self.status.setText(f"{len(rows)} runs")
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            self._row_ids.append(r["id"])
            target_name = Path(r.get("target_path") or "").name or "(unknown)"
            f1 = r.get("f1")
            p = r.get("precision")
            rec = r.get("recall")
            fmt = lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else "—"
            cells = [
                str(r["id"]),
                str(r.get("created_at") or "")[:19],
                target_name,
                f"{r.get('threshold_k') or 0:.1f}",
                fmt(p), fmt(rec), fmt(f1),
                f"{r.get('n_flagged', 0)}/{r.get('n_total', 0)}",
            ]
            for j, val in enumerate(cells):
                self.table.setItem(i, j, QTableWidgetItem(val))

    def _open_selected(self) -> None:
        idx = self.table.currentRow()
        if idx < 0 or idx >= len(self._row_ids):
            QMessageBox.information(self, "Pick a run", "Select a row first.")
            return
        run = load_run_detail(self._row_ids[idx])
        if run is None:
            QMessageBox.warning(self, "Missing", "That run could not be loaded.")
            return
        self.on_open(run)
