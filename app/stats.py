"""Counters, bumped when the event happens (never recomputed from chat history, which gets deleted after 6 months)."""
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models import StatDaily, UserDay
from app.privacy import user_hash


def bump(db: Session, metric: str, n: int = 1) -> None:
    stmt = insert(StatDaily).values(day=func.current_date(), metric=metric, count=n)
    db.execute(stmt.on_conflict_do_update(index_elements=["day", "metric"], set_={"count": StatDaily.count + n}))


def count_question(db: Session, user_id: str) -> None:
    stmt = insert(UserDay).values(day=func.current_date(), user_hash=user_hash(user_id), questions=1)
    db.execute(stmt.on_conflict_do_update(index_elements=["day", "user_hash"],
                                          set_={"questions": UserDay.questions + 1}))


def questions_today(db: Session, user_id: str) -> int:
    return db.scalar(select(UserDay.questions).where(UserDay.day == func.current_date(),
                                                     UserDay.user_hash == user_hash(user_id))) or 0
