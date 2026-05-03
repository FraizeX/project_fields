"""Color-coded breakdown of a single log line — the educational widget."""
from PyQt6.QtWidgets import QWidget, QGridLayout, QLabel
from PyQt6.QtGui import QFont

COLORS = {"Timestamp": "#2D9CDB", "Level": "#27AE60",
          "Source": "#9B51E0", "Message": "#EB5757"}


class LogAnatomyWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setHorizontalSpacing(20)

    def show_record(self, fields: list[tuple[str, str]]) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for r, (name, value) in enumerate(fields):
            n = QLabel(name)
            n.setFont(QFont("", weight=QFont.Weight.Bold))
            n.setStyleSheet(f"color: {COLORS.get(name, '#333')};")
            self.grid.addWidget(n, r, 0)
            self.grid.addWidget(QLabel(value), r, 1)
