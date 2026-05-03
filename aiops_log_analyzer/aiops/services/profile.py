"""CRUD for UserProfile."""
from sqlalchemy import select
from ..db.session import session
from ..db.models import UserProfile


def get_profile(user_id: int) -> UserProfile:
    with session() as s:
        p = s.scalar(select(UserProfile).where(UserProfile.user_id == user_id))
        if p is None:
            p = UserProfile(user_id=user_id); s.add(p); s.commit(); s.refresh(p)
        return p


def update_profile(user_id: int, **fields) -> None:
    with session() as s:
        p = s.scalar(select(UserProfile).where(UserProfile.user_id == user_id))
        if p is None:
            p = UserProfile(user_id=user_id); s.add(p)
        for k, v in fields.items():
            setattr(p, k, v)
        s.commit()
