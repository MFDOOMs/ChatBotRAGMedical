"""User side of consent (FR-03, FR-17), ratings and reports (FR-20)."""
import json
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app import guardrails as g
from app.answer_provider import MODES
from app.auth import User, current_user
from app.chat import _own
from app.db import get_db
from app.models import Message, Rating, Report, UserProfile
from app.privacy import mask
from app.stats import bump

router = APIRouter(tags=["consent and feedback"])


class ConsentIn(BaseModel):
    disclaimer_version: int
    privacy_version: int


@router.get("/consent")
def get_consent(user: User = Depends(current_user), db: Session = Depends(get_db)):
    (d_text, d_ver), (p_text, p_ver) = g.canned(db, "disclaimer"), g.canned(db, "privacy")
    return {"disclaimer": {"text": d_text, "version": d_ver}, "privacy": {"text": p_text, "version": p_ver},
            "accepted": g.consent_accepted(db, user.id), "language_mode": g.language_mode(db, user.id)}


@router.post("/consent", status_code=204)
def accept_consent(body: ConsentIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    # The client echoes the versions it showed, so nobody "accepts" a text that changed in the meantime.
    if (body.disclaimer_version, body.privacy_version) != (g.canned(db, "disclaimer")[1], g.canned(db, "privacy")[1]):
        raise HTTPException(409, "Disclaimer atau kebijakan privasi telah diperbarui. Muat ulang halaman.")
    db.merge(UserProfile(user_id=user.id, disclaimer_version=body.disclaimer_version,
                         privacy_version=body.privacy_version, accepted_at=datetime.now(timezone.utc)))
    db.commit()


class ModeIn(BaseModel):
    mode: Literal[MODES]


@router.put("/language-mode", status_code=204)
def set_language_mode(body: ModeIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """FR-22: lay or technical explanations. Stored in the D-02 profile, which exists once consent is given."""
    profile = db.get(UserProfile, user.id)
    if profile is None:
        raise HTTPException(403, "Setujui disclaimer dan kebijakan privasi terlebih dahulu.")
    profile.language_mode = body.mode
    db.commit()


def _bot_message(db: Session, conversation_id: int, message_id: int, user: User) -> Message:
    conv = _own(db, conversation_id, user)
    msg = next((m for m in conv.messages if m.id == message_id and m.sender == "bot"), None)
    if msg is None:
        raise HTTPException(404, "Pesan tidak ditemukan")
    return msg


class RatingIn(BaseModel):
    helpful: bool


@router.put("/conversations/{conversation_id}/messages/{message_id}/rating", status_code=204)
def rate_message(conversation_id: int, message_id: int, body: RatingIn,
                 user: User = Depends(current_user), db: Session = Depends(get_db)):
    msg = _bot_message(db, conversation_id, message_id, user)
    name = {True: "rating:helpful", False: "rating:unhelpful"}
    if msg.rating is None:
        msg.rating = Rating(helpful=body.helpful)
        bump(db, name[body.helpful])
    elif msg.rating.helpful != body.helpful:
        msg.rating.helpful = body.helpful
        bump(db, name[body.helpful])
        bump(db, name[not body.helpful], -1)
    db.commit()


class ReportIn(BaseModel):
    message_id: int
    from_message_id: int | None = None  # range sent along; defaults to just the reported message
    to_message_id: int | None = None
    category: Literal["jawaban_salah", "sitasi_tidak_sesuai", "berpotensi_berbahaya", "lainnya"]
    note: str | None = Field(None, max_length=500)
    consent: bool  # FR-20: the user agreed that this range goes to Admin Chatbot


@router.post("/conversations/{conversation_id}/reports", status_code=201)
def report_message(conversation_id: int, body: ReportIn,
                   user: User = Depends(current_user), db: Session = Depends(get_db)):
    if not body.consent:
        raise HTTPException(400, "Laporan hanya dikirim setelah Anda menyetujui pemberitahuan.")
    reported = _bot_message(db, conversation_id, body.message_id, user)
    # The reported message is always included, whatever range was sent.
    lo = min(reported.id if body.from_message_id is None else body.from_message_id, reported.id)
    hi = max(reported.id if body.to_message_id is None else body.to_message_id, reported.id)
    snapshot = []
    for m in reported.conversation.messages:
        if not lo <= m.id <= hi:
            continue
        item = {"id": m.id, "sender": m.sender, "content": mask(m.content), "response_type": m.response_type,
                "created_at": m.created_at.isoformat(),
                "citations": [{"number": c.number, "paper_id": c.paper_id, "title": c.paper.title,
                               "page_number": c.page_number, "quote": c.quote} for c in m.citations]}
        if m.id == reported.id and m.trace:  # NFR-11: trace data only for the reported answer
            item["trace"] = {"paper_ids": m.trace.paper_ids, "model": m.trace.model,
                             "prompt_version": m.trace.prompt_version, "created_at": m.trace.created_at.isoformat()}
        snapshot.append(item)
    report = Report(message_id=reported.id, category=body.category, note=mask(body.note) if body.note else None,
                    snapshot=json.dumps(snapshot, ensure_ascii=False))
    db.add(report)
    bump(db, "reports")
    db.commit()
    return {"id": report.id}
