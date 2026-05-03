"""Sidebar + QStackedWidget shell. The login view gates the other views."""
from PyQt6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
                             QPushButton, QStackedWidget, QLabel)
from .views.login_view import LoginView
from .views.profile_view import ProfileView
from .views.upload_view import UploadView
from .views.training_view import TrainingView
from .views.dashboard_view import DashboardView
from .views.cluster_view import ClusterView
from .views.runs_view import RunsView
from ..services.auth import close_session
from ..services.runs import load_latest_baseline_for, baseline_summary_for


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AIOps Log Analysis Assistant")
        self.resize(1200, 760)
        self.current_user_id: int | None = None
        self.current_session_id: int | None = None

        self.stack = QStackedWidget()
        self.login = LoginView(on_login=self._after_login)
        self.profile = ProfileView(self._user_id)
        self.upload = UploadView(self._user_id)
        self.training = TrainingView(self._user_id)
        self.dashboard = DashboardView(self._user_id)
        self.cluster = ClusterView()
        self.runs = RunsView(self._user_id, on_open=self._open_run)
        for v in (self.login, self.profile, self.upload,
                  self.training, self.dashboard, self.cluster, self.runs):
            self.stack.addWidget(v)

        side = QVBoxLayout()
        side.addWidget(QLabel("<b>AIOps Assistant</b>"))
        self.baseline_lbl = QLabel("Baseline: —")
        self.baseline_lbl.setWordWrap(True)
        self.baseline_lbl.setStyleSheet("color: #555; font-size: 11px;")
        side.addWidget(self.baseline_lbl)
        for name, view in [("Profile", self.profile), ("Upload", self.upload),
                           ("Train",   self.training), ("Dashboard", self.dashboard),
                           ("Clusters", self.cluster), ("History", self.runs)]:
            b = QPushButton(name)
            b.clicked.connect(lambda _checked, v=view: self.stack.setCurrentWidget(v))
            side.addWidget(b)
        side.addStretch(1)
        logout = QPushButton("Log out")
        logout.clicked.connect(self._logout)
        side.addWidget(logout)

        self._side = QWidget()
        self._side.setLayout(side)
        self._side.setFixedWidth(180)
        root = QHBoxLayout()
        root.addWidget(self._side)
        root.addWidget(self.stack, 1)
        wrap = QWidget()
        wrap.setLayout(root)
        self.setCentralWidget(wrap)

        self.stack.setCurrentWidget(self.login)
        self._side.setEnabled(False)

    def _user_id(self) -> int | None:
        return self.current_user_id

    def _after_login(self, user_id: int, session_id: int | None = None) -> None:
        self.current_user_id = user_id
        self.current_session_id = session_id
        self._side.setEnabled(True)
        # Auto-rehydrate the user's most recent baseline so they don't need to
        # retrain after a restart. Failures here are non-fatal — the user can
        # always retrain by hand from the Train tab.
        try:
            load_latest_baseline_for(user_id)
        except Exception:
            pass
        self._refresh_baseline_label()
        self.runs.refresh()
        self.stack.setCurrentWidget(self.profile)
        self.profile.refresh()

    def _refresh_baseline_label(self) -> None:
        uid = self.current_user_id
        if uid is None:
            self.baseline_lbl.setText("Baseline: —")
            return
        summary = baseline_summary_for(uid)
        if summary is None:
            self.baseline_lbl.setText("Baseline: not trained yet")
            return
        from pathlib import Path
        name = Path(summary["baseline_path"] or "").name or "(unnamed)"
        loss = summary["final_loss"]
        loss_s = f"{loss:.4f}" if loss is not None else "—"
        self.baseline_lbl.setText(
            f"Baseline: {name}\nsession #{summary['session_id']}, "
            f"loss={loss_s}, templates={summary['n_templates']}"
        )

    def _open_run(self, run: dict) -> None:
        """Run-history -> Dashboard handoff: show the stored run."""
        self.dashboard.show_stored_run(run)
        self.stack.setCurrentWidget(self.dashboard)

    def _logout(self) -> None:
        close_session(self.current_session_id)
        self.current_user_id = None
        self.current_session_id = None
        self.baseline_lbl.setText("Baseline: —")
        self._side.setEnabled(False)
        self.stack.setCurrentWidget(self.login)

    def closeEvent(self, event):
        close_session(self.current_session_id)
        super().closeEvent(event)
