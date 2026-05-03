"""Local sign-up / log-in with bcrypt password hashing.

Login also opens a UserSession row for audit; close_session() closes it.
"""
import bcrypt
from sqlalchemy import select
from ..db.session import session
from ..db.models import User, UserProfile, UserSession, _utcnow


def _hash(pw: str) -> str:
    return bcrypt.hashpw(pw.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def _check(pw: str, h: str) -> bool:
    return bcrypt.checkpw(pw.encode("utf-8"), h.encode("utf-8"))


def register(username: str, password: str) -> int:
    if not username or not password:
        raise ValueError("Username and password are required.")
    with session() as s:
        if s.scalar(select(User).where(User.username == username)):
            raise ValueError("Username already exists.")
        u = User(username=username, password_hash=_hash(password))
        u.profile = UserProfile()
        s.add(u); s.commit(); s.refresh(u)
        return u.id


def login(username: str, password: str) -> tuple[int, int]:
    """Returns (user_id, session_id) — caller stashes session_id for close_session."""
    with session() as s:
        u = s.scalar(select(User).where(User.username == username))
        if not u or not _check(password, u.password_hash):
            raise ValueError("Invalid credentials.")
        sess = UserSession(user_id=u.id)
        s.add(sess); s.commit(); s.refresh(sess)
        return u.id, sess.id


def close_session(session_id: int) -> None:
    """Stamp logout_at on a previously opened UserSession."""
    if not session_id:
        return
    with session() as s:
        row = s.get(UserSession, session_id)
        if row and row.logout_at is None:
            row.logout_at = _utcnow()
            s.commit()
