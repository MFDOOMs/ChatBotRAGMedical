"""Admin Chatbot: report review (FR-28), canned messages (D-12), statistics (FR-29)."""
import json
from datetime import date, datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, literal_column, select
from sqlalchemy.orm import Session

from app import guardrails as g
from app.auth import User, require_admin
from app.db import get_db
from app.models import CannedMessage, Report, StatDaily, UserDay

router = APIRouter(prefix="/admin", tags=["admin: reports, texts, statistics"])


# ---------- reports ----------
# Admins reach chat content only through these rows: a masked copy without any user id (NFR-04, FR-28).

def _report_out(r: Report, detail: bool = False) -> dict:
    out = {"id": r.id, "message_id": r.message_id, "category": r.category, "status": r.status,
           "reviewer": r.reviewer, "created_at": r.created_at, "resolved_at": r.resolved_at}
    if detail:
        out.update(note=r.note, messages=json.loads(r.snapshot))
    return out


@router.get("/reports")
def list_reports(status: Literal["baru", "ditinjau", "selesai"] | None = None,
                 admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    q = select(Report).order_by(Report.id.desc())
    return [_report_out(r) for r in db.scalars(q.where(Report.status == status) if status else q)]


def _report(db: Session, report_id: int) -> Report:
    report = db.get(Report, report_id)
    if report is None:
        raise HTTPException(404, "Laporan tidak ditemukan")
    return report


@router.get("/reports/{report_id}")
def get_report(report_id: int, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    return _report_out(_report(db, report_id), detail=True)


class StatusIn(BaseModel):
    status: Literal["baru", "ditinjau", "selesai"]


@router.post("/reports/{report_id}/status")
def set_report_status(report_id: int, body: StatusIn,
                      admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    report = _report(db, report_id)
    report.status, report.reviewer = body.status, admin.id
    report.resolved_at = datetime.now(timezone.utc) if body.status == "selesai" else None
    db.commit()
    return _report_out(report)


# ---------- canned messages ----------

class CannedIn(BaseModel):
    kind: Literal[tuple(g.DEFAULTS)]
    text: str = Field(min_length=1)


@router.get("/canned-messages")
def list_canned(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    return [{"kind": kind, "text": text, "version": version}
            for kind in g.DEFAULTS for text, version in [g.canned(db, kind)]]


@router.post("/canned-messages", status_code=201)
def publish_canned(body: CannedIn, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """New version of a text. A new disclaimer or privacy version makes every user accept again (FR-03)."""
    version = g.canned(db, body.kind)[1] + 1
    db.add(CannedMessage(kind=body.kind, text=body.text.strip(), version=version, created_by=admin.id))
    db.commit()
    return {"kind": body.kind, "version": version}


# ---------- statistics ----------

@router.get("/stats")
def stats(start: date, end: date, group: Literal["day", "week", "month"] = "day",
          admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """Aggregate numbers only, per day, week, or month."""
    unit = literal_column(f"'{group}'")  # inlined, not bound: GROUP BY must see the same expression as SELECT
    period = func.date_trunc(unit, StatDaily.day)
    rows: dict[date, dict] = {}
    for p, metric, n in db.execute(select(period, StatDaily.metric, func.sum(StatDaily.count))
                                   .where(StatDaily.day.between(start, end)).group_by(period, StatDaily.metric)):
        rows.setdefault(p.date(), {})[metric] = n
    uperiod = func.date_trunc(unit, UserDay.day)
    users = {p.date(): n for p, n in db.execute(
        select(uperiod, func.count(func.distinct(UserDay.user_hash)))
        .where(UserDay.day.between(start, end)).group_by(uperiod))}
    out = []
    for p in sorted(rows.keys() | users.keys()):
        m = rows.get(p, {})
        questions = m.get("questions", 0)
        refused = m.get("type:off_topic", 0) + m.get("type:no_reference", 0)
        out.append({
            "period": p, "users": users.get(p, 0), "questions": questions,
            "refused_pct": round(100 * refused / questions, 1) if questions else 0.0,
            "reports": m.get("reports", 0),
            "helpful": m.get("rating:helpful", 0), "unhelpful": m.get("rating:unhelpful", 0),
            "by_type": {k[5:]: v for k, v in m.items() if k.startswith("type:")},
        })
    return out
