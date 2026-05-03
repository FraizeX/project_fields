"""
Training tab. The actual training runs in a QThread so the GUI stays responsive.
"""
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QLabel, QFileDialog, QProgressBar, QSpinBox, QMessageBox)
from PyQt6.QtCore import QThread, pyqtSignal

import time
from ...core.parsing import parse_file
from ...core.masking import Masker
from ...core.templating import DrainMiner
from ...core.features import TemplateVectorizer, windows_by_count
from ...ml.train import train_autoencoder
from ...services.training import persist_training_run
from ...services.profile import get_profile
from ..widgets.loss_chart import LossChart


class TrainWorker(QThread):
    progress = pyqtSignal(int, int, float)   # epoch, total, loss
    finished_ok = pyqtSignal(object)         # bundle of trained components
    failed = pyqtSignal(str)

    def __init__(self, path: str, window_size: int, epochs: int, mask: bool):
        super().__init__()
        self.path = path
        self.window = window_size
        self.epochs = epochs
        self.mask = mask
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            t0 = time.time()
            masker = Masker(enabled=self.mask)
            miner = DrainMiner()
            tids = []
            for r in parse_file(self.path):
                if not r.is_parsed:
                    continue
                tids.append(miner.add(masker.mask(r.message)))
            windows = windows_by_count(tids, self.window)
            if not windows:
                raise ValueError("Not enough lines to form a window.")
            vec = TemplateVectorizer()
            X = vec.fit_transform(windows)
            result = train_autoencoder(
                X, epochs=self.epochs,
                progress_cb=lambda e, t, l: self.progress.emit(e, t, l),
                stop_flag=lambda: self._stop,
            )
            self.finished_ok.emit({
                "result": result, "miner": miner, "vec": vec, "X": X,
                "tids": tids, "window_size": self.window,
                "masking_enabled": self.mask,
                "duration_sec": time.time() - t0,
            })
        except Exception as e:
            self.failed.emit(str(e))


class TrainingView(QWidget):
    def __init__(self, user_id_provider):
        super().__init__()
        self.uid = user_id_provider
        self.worker: TrainWorker | None = None
        self._losses: list[float] = []
        self._path: str | None = None

        self.path_label = QLabel("(no baseline file)")
        pick = QPushButton("Choose baseline file")
        pick.clicked.connect(self._pick)

        self.window = QSpinBox()
        self.window.setRange(10, 5000)
        self.window.setValue(50)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 200)
        self.epochs.setValue(30)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.epoch_lbl = QLabel("Epoch: -")
        self.loss_lbl = QLabel("Loss: -")
        self.chart = LossChart()

        self.start = QPushButton("Start training")
        self.start.clicked.connect(self._start)
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(self._stop_clicked)
        self.stop.setEnabled(False)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Window:"))
        controls.addWidget(self.window)
        controls.addWidget(QLabel("Epochs:"))
        controls.addWidget(self.epochs)
        controls.addStretch(1)
        controls.addWidget(self.start)
        controls.addWidget(self.stop)

        v = QVBoxLayout()
        v.addWidget(QLabel("<h2>Train baseline autoencoder</h2>"))
        v.addWidget(pick)
        v.addWidget(self.path_label)
        v.addLayout(controls)
        v.addWidget(self.bar)
        row = QHBoxLayout()
        row.addWidget(self.epoch_lbl)
        row.addWidget(self.loss_lbl)
        row.addStretch(1)
        v.addLayout(row)
        v.addWidget(self.chart, 1)
        self.setLayout(v)

    def showEvent(self, event):
        # Apply the user's saved baseline_window default each time the tab is shown.
        uid = self.uid()
        if uid is not None:
            try:
                self.window.setValue(get_profile(uid).baseline_window or 50)
            except Exception:
                pass
        super().showEvent(event)

    def _pick(self):
        path, _ = QFileDialog.getOpenFileName(self, "Baseline log", "", "Logs (*.log *.txt *.csv)")
        if path:
            self._path = path
            self.path_label.setText(path)

    def _start(self):
        if not self._path:
            QMessageBox.information(self, "Pick a file", "Choose a baseline file first.")
            return
        self._losses = []
        self.bar.setValue(0)
        self.start.setEnabled(False)
        self.stop.setEnabled(True)
        # Pull masking default from the user's profile (DB) instead of hard-coding True.
        mask = True
        uid = self.uid()
        if uid is not None:
            try:
                mask = bool(get_profile(uid).mask_default)
            except Exception:
                mask = True
        self.worker = TrainWorker(self._path, self.window.value(), self.epochs.value(), mask)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _stop_clicked(self):
        if self.worker:
            self.worker.stop()

    def _on_progress(self, epoch, total, loss):
        self._losses.append(loss)
        self.bar.setValue(int(100 * epoch / total))
        self.epoch_lbl.setText(f"Epoch: {epoch}/{total}")
        self.loss_lbl.setText(f"Loss: {loss:.6f}")
        self.chart.update_losses(self._losses)

    def _on_done(self, bundle):
        self.start.setEnabled(True)
        self.stop.setEnabled(False)
        sid = persist_training_run(
            self.uid(), self._path, bundle,
            masking_enabled=bundle.get("masking_enabled", True),
            duration_sec=bundle.get("duration_sec", 0.0),
        )
        QMessageBox.information(self, "Done",
            f"Trained on {self._path}.\nFinal loss: {self._losses[-1]:.6f}\n"
            f"Saved as training session #{sid}.")

    def _on_failed(self, msg):
        self.start.setEnabled(True)
        self.stop.setEnabled(False)
        QMessageBox.warning(self, "Training failed", msg)
