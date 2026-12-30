"""Tables follow the doc's data list (D-02 to D-10, D-12, D-13). Users are not stored: they come from the account module (D-01)."""
from datetime import date, datetime

from sqlalchemy import JSON, REAL, Date, DateTime, ForeignKey, Index, String, Text, UniqueConstraint, func, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base
from app.privacy import EncryptedText


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    authors: Mapped[str] = mapped_column(Text)
    year: Mapped[int]
    journal: Mapped[str] = mapped_column(Text)
    doi: Mapped[str | None] = mapped_column(String(255), index=True)  # not unique: FR-26 only warns on duplicates
    topic: Mapped[str] = mapped_column(String(100))
    pdf_path: Mapped[str] = mapped_column(Text)
    # pending | approved | rejected | inactive | deleted (soft: old citations still need the metadata)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    uploaded_by: Mapped[str] = mapped_column(String(64))
    approved_by: Mapped[str | None] = mapped_column(String(64))
    rejection_reason: Mapped[str | None] = mapped_column(Text)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    filesearch_doc_id: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    pages: Mapped[list["PaperPage"]] = relationship(back_populates="paper", cascade="all, delete-orphan")


class PaperPage(Base):
    """Per-page text, used to verify citation quotes and page numbers."""
    __tablename__ = "paper_pages"
    __table_args__ = (UniqueConstraint("paper_id", "page_number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"))
    page_number: Mapped[int]
    text: Mapped[str] = mapped_column(Text)

    paper: Mapped[Paper] = relationship(back_populates="pages")


class PaperChunk(Base):
    """A passage the built-in search can find. doc_id is the paper's filesearch_doc_id at indexing time, so passages
    left over from an earlier index are never used."""
    __tablename__ = "paper_chunks"
    __table_args__ = (Index("ix_paper_chunks_words", text("to_tsvector('english', text)"), postgresql_using="gin"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    doc_id: Mapped[str] = mapped_column(Text, index=True)
    page_number: Mapped[int]
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(ARRAY(REAL))  # unit length, so a dot product is the cosine


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(EncryptedText)  # taken from the first question, so it is health data too
    question_count: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_message_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", order_by="Message.id"
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    sender: Mapped[str] = mapped_column(String(10))  # user | bot
    content: Mapped[str] = mapped_column(EncryptedText)
    # bot only: answer | off_topic | diagnosis | no_reference | emergency
    response_type: Mapped[str | None] = mapped_column(String(20))
    emergency_contacts: Mapped[dict | None] = mapped_column(JSON)  # emergency only: the branch picked at send time
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
    citations: Mapped[list["Citation"]] = relationship(cascade="all, delete-orphan", order_by="Citation.number")
    trace: Mapped["AnswerTrace | None"] = relationship(cascade="all, delete-orphan")
    rating: Mapped["Rating | None"] = relationship(cascade="all, delete-orphan")


class Citation(Base):
    __tablename__ = "citations"

    id: Mapped[int] = mapped_column(primary_key=True)
    message_id: Mapped[int] = mapped_column(ForeignKey("messages.id", ondelete="CASCADE"), index=True)
    number: Mapped[int]
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id"))
    page_number: Mapped[int | None]
    quote: Mapped[str | None] = mapped_column(Text)

    paper: Mapped[Paper] = relationship()


class AnswerTrace(Base):
    """NFR-11 / D-06: which papers, model, and prompt produced an answer."""
    __tablename__ = "answer_traces"

    id: Mapped[int] = mapped_column(primary_key=True)
    message_id: Mapped[int] = mapped_column(ForeignKey("messages.id", ondelete="CASCADE"), unique=True)
    paper_ids: Mapped[list[int]] = mapped_column(JSON)
    model: Mapped[str] = mapped_column(String(100))
    prompt_version: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Rating(Base):
    """D-07: helpful / not helpful, one per bot message."""
    __tablename__ = "ratings"

    id: Mapped[int] = mapped_column(primary_key=True)
    message_id: Mapped[int] = mapped_column(ForeignKey("messages.id", ondelete="CASCADE"), unique=True)
    helpful: Mapped[bool]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Report(Base):
    """D-08. Deliberately no user id and no foreign key to messages: the masked copy lives apart from the
    user's history, so deleting the conversation (FR-19, FR-32) does not touch a report still under review."""
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    message_id: Mapped[int]
    category: Mapped[str] = mapped_column(String(30))
    note: Mapped[str | None] = mapped_column(EncryptedText)
    snapshot: Mapped[str] = mapped_column(EncryptedText)  # JSON: masked messages in the chosen range
    status: Mapped[str] = mapped_column(String(10), default="baru", index=True)  # baru | ditinjau | selesai
    reviewer: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class UserProfile(Base):
    """D-02: which disclaimer / privacy policy versions the user accepted, and when (FR-03), and the FR-22 mode."""
    __tablename__ = "user_profiles"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    disclaimer_version: Mapped[int]
    privacy_version: Mapped[int]
    accepted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    language_mode: Mapped[str] = mapped_column(String(10), default="awam", server_default="awam")  # awam | teknis


class CannedMessage(Base):
    """D-12: versioned fixed texts. With no row for a kind, the draft default in guardrails.py is version 0."""
    __tablename__ = "canned_messages"
    __table_args__ = (UniqueConstraint("kind", "version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(20))
    text: Mapped[str] = mapped_column(Text)
    version: Mapped[int]
    created_by: Mapped[str] = mapped_column(String(64))
    effective_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Branch(Base):
    """D-10: a local copy of the clinic branch master data, loaded with scripts.load_branches."""
    __tablename__ = "branches"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    address: Mapped[str] = mapped_column(Text, default="")
    lat: Mapped[float]
    lon: Mapped[float]
    phone_clinic: Mapped[str] = mapped_column(String(30))
    phone_igd: Mapped[str] = mapped_column(String(30))


class StatDaily(Base):
    """D-13: counters written when the event happens, so FR-32 deletion never shrinks the statistics."""
    __tablename__ = "stats_daily"

    day: Mapped[date] = mapped_column(Date, primary_key=True)
    metric: Mapped[str] = mapped_column(String(40), primary_key=True)
    count: Mapped[int]


class UserDay(Base):
    """Questions per user per day: the active-user count (FR-29) and the daily question limit. Hashed id, no content."""
    __tablename__ = "user_days"

    day: Mapped[date] = mapped_column(Date, primary_key=True)
    user_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    questions: Mapped[int]
