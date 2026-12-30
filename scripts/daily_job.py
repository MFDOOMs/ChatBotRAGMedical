"""Retention job (FR-32, UC-17). Schedule it once a day (Cloud Scheduler, cron, or Windows Task Scheduler).

Usage: .venv/Scripts/python -m scripts.daily_job

- Conversations are deleted 6 months after their last message, with their messages, citations, traces, ratings.
- Reports are separate copies (FR-28) and survive that while under review. A report marked "selesai" is
  deleted once it is 6 months old itself, so the reported text does not outlive the history it came from.
Statistics are unaffected: they are counters written at event time. Prints counts only, never content."""
from datetime import datetime, timezone

from sqlalchemy import delete

from app.chat import RETENTION
from app.db import SessionLocal
from app.models import Conversation, Report


def run(now: datetime | None = None) -> tuple[int, int]:
    cutoff = (now or datetime.now(timezone.utc)) - RETENTION
    with SessionLocal() as db:
        conversations = db.execute(delete(Conversation).where(Conversation.last_message_at < cutoff)).rowcount
        reports = db.execute(delete(Report).where(Report.status == "selesai", Report.created_at < cutoff)).rowcount
        db.commit()
    return conversations, reports


if __name__ == "__main__":
    print("deleted conversations: %d, closed reports: %d" % run())
