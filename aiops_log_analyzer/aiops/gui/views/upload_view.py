from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QLabel, QFileDialog, QListWidget, QMessageBox)
from ...core.parsing import parse_file, anatomy_of
from ...services.runs import register_uploaded_file
from ..widgets.log_anatomy import LogAnatomyWidget


class UploadView(QWidget):
    def __init__(self, user_id_provider):
        super().__init__()
        self.uid = user_id_provider
        self._records: list = []

        upload_b = QPushButton("Upload .log / .txt / .csv")
        upload_b.clicked.connect(self._pick)

        self.path_label = QLabel("(no file)")
        self.lines = QListWidget()
        self.lines.itemClicked.connect(self._show_anatomy)
        self.anatomy = LogAnatomyWidget()

        right = QVBoxLayout()
        right.addWidget(QLabel("<h3>Log anatomy (click a line)</h3>"))
        right.addWidget(self.anatomy)
        right.addStretch(1)
        rw = QWidget()
        rw.setLayout(right)

        body = QHBoxLayout()
        body.addWidget(self.lines, 2)
        body.addWidget(rw, 3)

        v = QVBoxLayout()
        v.addWidget(QLabel("<h2>Upload & inspect</h2>"))
        v.addWidget(upload_b)
        v.addWidget(self.path_label)
        v.addLayout(body, 1)
        self.setLayout(v)

    def _pick(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a log file", "",
                                              "Logs (*.log *.txt *.csv);;All files (*)")
        if not path:
            return
        try:
            register_uploaded_file(self.uid(), path)
            self._records = list(parse_file(path))
            self.path_label.setText(path)
            self.lines.clear()
            for r in self._records[:300]:    # cap preview for snappy UI
                self.lines.addItem(f"{r.line_no:>5}: {r.raw.strip()[:120]}")
        except Exception as e:
            QMessageBox.warning(self, "Upload failed", str(e))

    def _show_anatomy(self, item):
        idx = self.lines.row(item)
        if 0 <= idx < len(self._records):
            self.anatomy.show_record(anatomy_of(self._records[idx]))
