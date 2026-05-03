from PyQt6.QtWidgets import (QWidget, QFormLayout, QCheckBox, QLineEdit, QSpinBox,
                             QPushButton, QLabel, QVBoxLayout, QMessageBox)
from ...services.profile import get_profile, update_profile


class ProfileView(QWidget):
    def __init__(self, user_id_provider):
        super().__init__()
        self.uid = user_id_provider

        self.role = QLineEdit()
        self.mask = QCheckBox("Mask sensitive fields by default")
        self.severity = QLineEdit()
        self.severity.setPlaceholderText("INFO,WARN,ERROR")
        self.window = QSpinBox()
        self.window.setRange(10, 5000)
        self.window.setValue(50)

        save = QPushButton("Save")
        save.clicked.connect(self._save)

        form = QFormLayout()
        form.addRow("Role:", self.role)
        form.addRow(self.mask)
        form.addRow("Severity filter:", self.severity)
        form.addRow("Baseline window length:", self.window)

        v = QVBoxLayout()
        v.addWidget(QLabel("<h2>Your profile</h2>"))
        v.addLayout(form)
        v.addWidget(save)
        v.addStretch(1)
        self.setLayout(v)

    def refresh(self):
        if self.uid() is None:
            return
        p = get_profile(self.uid())
        self.role.setText(p.role or "")
        self.mask.setChecked(p.mask_default)
        self.severity.setText(p.severity_filter or "")
        self.window.setValue(p.baseline_window or 50)

    def _save(self):
        try:
            update_profile(self.uid(),
                           role=self.role.text(),
                           mask_default=self.mask.isChecked(),
                           severity_filter=self.severity.text(),
                           baseline_window=self.window.value())
            QMessageBox.information(self, "Saved", "Profile updated.")
        except Exception as e:
            QMessageBox.warning(self, "Save failed", str(e))
