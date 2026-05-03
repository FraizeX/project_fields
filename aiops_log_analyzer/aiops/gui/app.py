"""QApplication entry point. `python -m aiops` lands here."""
import sys
from PyQt6.QtWidgets import QApplication
from .main_window import MainWindow
from ..db.session import init_db


def run() -> None:
    init_db()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    run()
