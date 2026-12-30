"""Tests run against the dev database. Each test removes its own rows; the statistics counters are restored here."""
import pytest
from sqlalchemy import delete, select

from app.db import SessionLocal
from app.models import StatDaily


@pytest.fixture(scope="session", autouse=True)
def restore_stats():
    with SessionLocal() as db:
        before = [(r.day, r.metric, r.count) for r in db.scalars(select(StatDaily))]
    yield
    with SessionLocal() as db:
        db.execute(delete(StatDaily))
        db.add_all([StatDaily(day=d, metric=m, count=c) for d, m, c in before])
        db.commit()
