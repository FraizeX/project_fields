from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLineEdit,
                             QPushButton, QLabel, QMessageBox)
from ...services.auth import login, register


class LoginView(QWidget):
    def __init__(self, on_login):
        super().__init__()
        self.on_login = on_login

        self.user = QLineEdit()
        self.user.setPlaceholderText("username")
        self.pw = QLineEdit()
        self.pw.setPlaceholderText("password")
        self.pw.setEchoMode(QLineEdit.EchoMode.Password)

        login_b = QPushButton("Log in")
        login_b.clicked.connect(self._login)
        reg_b = QPushButton("Sign up")
        reg_b.clicked.connect(self._register)

        row = QHBoxLayout()
        row.addWidget(login_b)
        row.addWidget(reg_b)
        v = QVBoxLayout()
        v.addStretch(1)
        v.addWidget(QLabel("<h2>Welcome — log in or sign up</h2>"))
        v.addWidget(self.user)
        v.addWidget(self.pw)
        v.addLayout(row)
        v.addStretch(2)
        self.setLayout(v)

    def _login(self):
        try:
            uid, sid = login(self.user.text().strip(), self.pw.text())
            self.on_login(uid, sid)
        except Exception as e:
            QMessageBox.warning(self, "Login failed", str(e))

    def _register(self):
        try:
            uid = register(self.user.text().strip(), self.pw.text())
            QMessageBox.information(self, "Welcome",
                                    "Account created. You are now logged in.")
            uid2, sid = login(self.user.text().strip(), self.pw.text())
            self.on_login(uid2, sid)
        except Exception as e:
            QMessageBox.warning(self, "Sign-up failed", str(e))
