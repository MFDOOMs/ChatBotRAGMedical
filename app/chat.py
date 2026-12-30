"""Conversations and answering: FR-04 to FR-16, FR-18, FR-19, NFR-04 (owner-only), NFR-11 (trace)."""
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app import guardrails as g
from app.answer_provider import AnswerProvider, AnswerResult, get_provider
from app.auth import User, current_user
from app.config import settings
from app.db import get_db
from app.models import AnswerTrace, Citation, Conversation, Message, Paper, PaperPage
from app.pdf_text import page_png
from app.privacy import mask
from app.stats import bump, count_question, questions_today

log = logging.getLogger(__name__)
router = APIRouter(prefix="/conversations", tags=["chat"])

MAX_QUESTIONS = 20  # K-05, FR-08
RETENTION = timedelta(days=180)  # FR-32; enforced by scripts.daily_job
HISTORY_MESSAGES = 12  # FR-07: last 6 turns go to the model as context


# ---------- schemas ----------

class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)  # FR-04
    # FR-11: optional device location, used only to pick the nearest branch for the emergency card. Never stored.
    lat: float | None = Field(None, ge=-90, le=90)
    lon: float | None = Field(None, ge=-180, le=180)


class CitationOut(BaseModel):
    number: int
    paper_id: int
    title: str
    authors: str
    year: int
    journal: str
    doi: str | None
    page_number: int | None
    quote: str | None


class MessageOut(BaseModel):
    id: int
    sender: str
    content: str
    response_type: str | None
    created_at: datetime
    citations: list[CitationOut]
    emergency_contacts: dict | None
    rating: bool | None  # FR-20: True = membantu, False = tidak membantu


class ConversationSummary(BaseModel):
    id: int
    title: str
    question_count: int
    created_at: datetime
    last_message_at: datetime
    deletion_date: datetime
    limit_reached: bool


class ConversationOut(ConversationSummary):
    messages: list[MessageOut]


class SendResult(BaseModel):
    user_message: MessageOut
    bot_message: MessageOut
    question_count: int
    limit_reached: bool


def _cite_out(c: Citation) -> CitationOut:
    p = c.paper
    return CitationOut(number=c.number, paper_id=c.paper_id, title=p.title, authors=p.authors, year=p.year,
                       journal=p.journal, doi=p.doi, page_number=c.page_number, quote=c.quote)


def _msg_out(m: Message) -> MessageOut:
    return MessageOut(id=m.id, sender=m.sender, content=m.content, response_type=m.response_type,
                      created_at=m.created_at, citations=[_cite_out(c) for c in m.citations],
                      emergency_contacts=(m.emergency_contacts or {"phone_national": "119"})
                      if m.response_type == "emergency" else None,
                      rating=m.rating.helpful if m.rating else None)


def _summary(c: Conversation) -> dict:
    return dict(id=c.id, title=c.title, question_count=c.question_count, created_at=c.created_at,
                last_message_at=c.last_message_at, deletion_date=c.last_message_at + RETENTION,
                limit_reached=c.question_count >= MAX_QUESTIONS)


# ---------- answering ----------

def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def verify_page(chunk_text: str, reported: int | None, pages: dict[int, str]) -> int | None:
    """Return the page the chunk actually sits on, by matching 8 consecutive words from its middle against
    our own page text. Token matching instead of raw substrings so whitespace/layout differences don't matter.
    Keeps the reported page when nothing matches (e.g. table chunks, whose text order differs)."""
    toks = _tokens(chunk_text)
    if len(toks) < 8:
        return reported
    probe = " ".join(toks[len(toks) // 2:][:8])
    joined = {n: " ".join(_tokens(t)) for n, t in pages.items()}
    if reported in joined and probe in joined[reported]:
        return reported
    return next((n for n, t in sorted(joined.items()) if probe in t), reported)


_STRAY_REF = re.compile(r" ?\[\d+(?:\s*[,–-]\s*\d+)*\]")  # "[25]", "[3, 4]", "[81–83]"


def insert_markers(result: AnswerResult, numbering: dict[int, int]) -> str:
    """Put [n] after each supported segment. Offsets are UTF-8 bytes, within a part when part_index is set,
    otherwise over all text parts joined. Bracketed numbers the model wrote itself (copied from a paper's own
    reference list, e.g. "[25]") are removed: only our markers may look like citations (NFR-01)."""
    order = sorted(result.parts)
    base, total = {}, 0
    for idx in order:
        base[idx] = total
        total += len(result.parts[idx].encode("utf-8"))
    data = "".join(result.parts[idx] for idx in order).encode("utf-8")
    at: dict[int, set[int]] = {}
    for s in result.supports:
        nums = {numbering[c] for c in s.chunk_indices if c in numbering}
        if nums:
            pos = s.end_byte if s.part_index is None else base.get(s.part_index, 0) + s.end_byte
            at.setdefault(min(pos, len(data)), set()).update(nums)
    # Our markers go in as \x00n\x00 first so the stray-reference strip can't touch them.
    for end in sorted(at, reverse=True):
        data = data[:end] + "".join(f"\x00{n}\x00" for n in sorted(at[end])).encode() + data[end:]
    text = _STRAY_REF.sub("", data.decode("utf-8"))
    return re.sub(r"\x00(\d+)\x00", r"[\1]", text).strip()


def _cite(result: AnswerResult, db: Session) -> tuple[list[Citation], dict[int, int]]:
    """Citations for the chunks that support the answer, and chunk index -> citation number."""
    # FR-12: only chunks from papers that are approved right now count, even if the store lags behind.
    approved = set(db.scalars(select(Paper.id).where(
        Paper.status == "approved", Paper.id.in_({c.paper_id for c in result.chunks}))))
    numbering: dict[int, int] = {}
    seen: dict[tuple, int] = {}
    citations: list[Citation] = []
    for s in result.supports:
        for ci in s.chunk_indices:
            if ci in numbering or ci >= len(result.chunks) or result.chunks[ci].paper_id not in approved:
                continue
            ch = result.chunks[ci]
            key = (ch.paper_id, ch.page, ch.text)
            if key not in seen:
                pages = dict(db.execute(select(PaperPage.page_number, PaperPage.text)
                                        .where(PaperPage.paper_id == ch.paper_id)).all())
                seen[key] = len(citations) + 1
                citations.append(Citation(number=seen[key], paper_id=ch.paper_id,
                                          page_number=verify_page(ch.text, ch.page, pages), quote=ch.text))
            numbering[ci] = seen[key]
    return citations, numbering


ROUTES = {"darurat": "emergency", "di_luar_topik": "off_topic", "diagnosis": "diagnosis"}


def respond(question: str, history: list[tuple[str, str]], db: Session, provider: AnswerProvider, mode: str = "awam"):
    """Returns (content, response_type, citations, trace). Provider errors propagate (caller turns them into FR-05)."""
    def canned(kind):
        return g.canned(db, kind)[0], kind, [], None

    if g.is_emergency(question):  # FR-11: before anything that needs the network
        return canned("emergency")
    safe = mask(question)  # NFR-04: no NIK, phone number, or email leaves for the AI provider
    category = provider.classify(safe)
    if category in ROUTES:
        return canned(ROUTES[category])

    # FR-13 / FR-15: no grounded citation means no medical answer. The model can skip retrieval and answer
    # from its own knowledge (seen in the P2 spike), so this is enforced here, not left to the prompt.
    result = provider.answer(safe, [(role, mask(text)) for role, text in history], mode)
    citations, numbering = ([], {}) if result.refused else _cite(result, db)
    if not citations:
        return canned("no_reference")
    trace = AnswerTrace(paper_ids=sorted({c.paper_id for c in citations}), model=result.model,
                        prompt_version=result.prompt_version)
    return insert_markers(result, numbering), "answer", citations, trace


# ---------- endpoints ----------

def _own(db: Session, conversation_id: int, user: User) -> Conversation:
    conv = db.get(Conversation, conversation_id)
    if conv is None or conv.user_id != user.id:  # 404, not 403: don't reveal that someone else's exists
        raise HTTPException(404, "Percakapan tidak ditemukan")
    return conv


@router.post("", response_model=ConversationSummary, status_code=201)
def create_conversation(user: User = Depends(current_user), db: Session = Depends(get_db)):
    conv = Conversation(user_id=user.id, title="Percakapan baru")
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return _summary(conv)


@router.get("", response_model=list[ConversationSummary])
def list_conversations(user: User = Depends(current_user), db: Session = Depends(get_db)):
    convs = db.scalars(select(Conversation).where(Conversation.user_id == user.id)
                       .order_by(Conversation.last_message_at.desc(), Conversation.id.desc()))
    return [_summary(c) for c in convs]


@router.get("/{conversation_id}", response_model=ConversationOut)
def get_conversation(conversation_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    conv = _own(db, conversation_id, user)
    return ConversationOut(**_summary(conv), messages=[_msg_out(m) for m in conv.messages])


@router.delete("/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    db.delete(_own(db, conversation_id, user))
    db.commit()


@router.delete("", status_code=204)
def delete_all_conversations(user: User = Depends(current_user), db: Session = Depends(get_db)):
    db.execute(delete(Conversation).where(Conversation.user_id == user.id))  # messages etc. go via ON DELETE CASCADE
    db.commit()


@router.get("/{conversation_id}/messages/{message_id}/citations/{number}/page.png")
def citation_page(conversation_id: int, message_id: int, number: int,
                  user: User = Depends(current_user), db: Session = Depends(get_db)):
    """FR-16: the cited page itself with the quote marked, so a reader can check the claim against the paper."""
    conv = _own(db, conversation_id, user)
    c = db.scalar(select(Citation).join(Message, Message.id == Citation.message_id).where(
        Message.conversation_id == conv.id, Message.id == message_id, Citation.number == number))
    if c is None or c.page_number is None or not Path(c.paper.pdf_path).is_file():  # a deleted paper has no PDF
        raise HTTPException(404, "Halaman tidak tersedia")
    png, top = page_png(c.paper.pdf_path, c.page_number, c.quote)
    return Response(png, media_type="image/png", headers={"Cache-Control": "no-store", "X-Quote-Top": str(top)})


@router.post("/{conversation_id}/messages", response_model=SendResult)
def send_message(
    conversation_id: int,
    body: MessageIn,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
    provider: AnswerProvider = Depends(get_provider),
):
    conv = _own(db, conversation_id, user)
    question = body.text.strip()
    if not question:
        raise HTTPException(422, "Pertanyaan tidak boleh kosong")
    if conv.question_count >= MAX_QUESTIONS:
        raise HTTPException(409, "Batas 20 pertanyaan per percakapan telah tercapai. Mulai percakapan baru.")
    if not g.consent_accepted(db, user.id):  # FR-03
        raise HTTPException(403, "Setujui disclaimer dan kebijakan privasi terlebih dahulu.")
    # An emergency message is never blocked by the spending cap: it costs no provider call anyway.
    if questions_today(db, user.id) >= settings.daily_question_limit and not g.is_emergency(question):
        raise HTTPException(429, "Batas pertanyaan harian tercapai. Silakan coba lagi besok.")

    mode = g.language_mode(db, user.id)  # FR-22
    history = [(m.sender, m.content) for m in conv.messages
               if m.sender == "user" or m.response_type == "answer"][-HISTORY_MESSAGES:]
    # Only reads so far: end the transaction so the pooled connection isn't held through the slow provider calls.
    db.commit()
    try:
        content, response_type, citations, trace = respond(question, history, db, provider, mode)
    except Exception as e:
        # FR-05: error + resend, never an uncited answer. Nothing is stored, so a resend doesn't count twice.
        # Only the exception type is logged: chat content never goes into logs (NFR-04).
        log.warning("answer failed: %s", type(e).__name__)
        db.rollback()
        raise HTTPException(503, g.canned(db, "error")[0])

    now = datetime.now(timezone.utc)
    if conv.question_count == 0:
        conv.title = question[:60]
    user_msg = Message(sender="user", content=question, created_at=now)
    bot_msg = Message(sender="bot", content=content, response_type=response_type, citations=citations, created_at=now,
                      trace=trace, emergency_contacts=g.emergency_contacts(db, body.lat, body.lon)
                      if response_type == "emergency" else None)
    conv.messages.extend([user_msg, bot_msg])
    conv.question_count += 1
    conv.last_message_at = now
    bump(db, "questions")
    bump(db, f"type:{response_type}")
    count_question(db, user.id)
    db.commit()
    return SendResult(user_message=_msg_out(user_msg), bot_message=_msg_out(bot_msg),
                      question_count=conv.question_count, limit_reached=conv.question_count >= MAX_QUESTIONS)
