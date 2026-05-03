from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QListWidget,
                             QTextEdit, QLabel, QPushButton)
from ...services.runs import latest_clusters_for_user


class ClusterView(QWidget):
    def __init__(self):
        super().__init__()
        self.list = QListWidget()
        self.list.itemClicked.connect(self._show)
        self.detail = QTextEdit()
        self.detail.setReadOnly(True)
        self._clusters: list[dict] = []

        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)

        body = QHBoxLayout()
        body.addWidget(self.list, 2)
        body.addWidget(self.detail, 3)
        v = QVBoxLayout()
        v.addWidget(QLabel("<h2>Clusters / templates</h2>"))
        v.addWidget(refresh)
        v.addLayout(body)
        self.setLayout(v)
        self.refresh()

    def refresh(self):
        self.list.clear()
        self._clusters = latest_clusters_for_user() or []
        for c in self._clusters:
            self.list.addItem(f"#{c['template_id']}  ({c['count']})  {c['text'][:80]}")

    def _show(self, item):
        idx = self.list.row(item)
        if 0 <= idx < len(self._clusters):
            c = self._clusters[idx]
            self.detail.setPlainText(
                f"Template #{c['template_id']}\n"
                f"Total count: {c['count']}\n"
                f"First seen: {c.get('first_seen', '—')}\n\n"
                f"Pattern:\n  {c['text']}\n\n"
                f"Examples:\n" + "\n".join(f"  - {e}" for e in c.get('examples', []))
            )
