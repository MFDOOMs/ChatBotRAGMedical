"""Corpus management for Admin Chatbot: upload (FR-26), approval by another admin (FR-30), edit / deactivate /
activate / delete (FR-27), and the 2-year review (FR-31)."""
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pymupdf
from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.answer_provider import AnswerProvider, get_provider
from app.auth import User, require_admin
from app.config import settings
from app.db import get_db
from app.models import Paper, PaperPage

router = APIRouter(prefix="/admin/papers", tags=["admin: papers"])
REVIEW_AFTER = timedelta(days=730)  # FR-31


class PaperOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    authors: str
    year: int
    journal: str
    doi: str | None
    topic: str
    status: str
    uploaded_by: str
    approved_by: str | None
    rejection_reason: str | None
    approved_at: datetime | None
    last_reviewed_at: datetime | None
    created_at: datetime


class UploadResult(BaseModel):
    paper: PaperOut
    warnings: list[str]


class RejectIn(BaseModel):
    reason: str


class PaperEdit(BaseModel):
    title: str | None = Field(None, min_length=1)
    authors: str | None = Field(None, min_length=1)
    year: int | None = Field(None, ge=1900, le=2100)
    journal: str | None = Field(None, min_length=1)
    topic: str | None = Field(None, min_length=1)
    doi: str | None = None


def _get(db: Session, paper_id: int) -> Paper:
    paper = db.get(Paper, paper_id)
    if paper is None or paper.status == "deleted":
        raise HTTPException(404, "Paper tidak ditemukan")
    return paper


def _require_status(paper: Paper, status: str) -> None:
    if paper.status != status:
        raise HTTPException(409, f"Status paper '{paper.status}', harus '{status}'")


def _require_other_admin(paper: Paper, admin: User) -> None:
    if paper.uploaded_by == admin.id:
        raise HTTPException(403, "Paper harus ditinjau Admin Chatbot selain pengunggah")


def store_paper(db: Session, data: bytes, meta: dict, uploader: str) -> tuple[Paper, list[str]]:
    """Validate and save an uploaded PDF as a pending paper. Shared by the upload route and scripts.ingest."""
    if len(data) > settings.max_pdf_bytes:
        raise HTTPException(400, "Ukuran file melebihi 20 MB")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(400, "Hanya file PDF yang diterima")
    try:
        pages = [p.get_text() for p in pymupdf.open(stream=data, filetype="pdf")]
    except Exception:
        raise HTTPException(400, "File PDF rusak atau tidak dapat dibaca")

    doi = (meta.get("doi") or "").strip() or None
    warnings = []
    if doi and db.scalar(select(Paper.id).where(Paper.doi == doi, Paper.status != "deleted")):
        warnings.append(f"DOI {doi} sudah ada di korpus")
    if not any(t.strip() for t in pages):
        # A scanned PDF has no text layer: page checks cannot work and retrieval quality depends on provider OCR.
        warnings.append("PDF tidak memiliki teks yang dapat dibaca (hasil pindai?)")

    path = Path(settings.upload_dir) / f"{uuid.uuid4()}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

    paper = Paper(
        title=meta["title"], authors=meta["authors"], year=int(meta["year"]), journal=meta["journal"], doi=doi,
        topic=meta["topic"], pdf_path=str(path), status="pending", uploaded_by=uploader,
        pages=[PaperPage(page_number=i, text=t) for i, t in enumerate(pages, start=1)],
    )
    db.add(paper)
    db.commit()
    return paper, warnings


def approve(db: Session, paper: Paper, approver: str, provider: AnswerProvider) -> None:
    """FR-30. Shared by the approve route and scripts.ingest."""
    _require_status(paper, "pending")
    if paper.uploaded_by == approver:
        raise HTTPException(403, "Paper harus ditinjau Admin Chatbot selain pengunggah")
    _index(paper, provider)  # first: if the provider fails, the paper stays pending, not "approved but not searchable"
    now = datetime.now(timezone.utc)
    paper.status, paper.approved_by, paper.approved_at, paper.last_reviewed_at = "approved", approver, now, now
    db.commit()


def _index(paper: Paper, provider: AnswerProvider) -> None:
    try:
        paper.filesearch_doc_id = provider.index_paper(paper.id, paper.pdf_path)
    except Exception as e:
        raise HTTPException(502, f"Gagal mengindeks paper: {e}")


def _unindex(paper: Paper, provider: AnswerProvider) -> None:
    try:
        provider.remove_paper(paper.filesearch_doc_id)
    except Exception as e:
        raise HTTPException(502, f"Gagal mengeluarkan paper dari indeks: {e}")
    paper.filesearch_doc_id = None


@router.post("", response_model=UploadResult, status_code=201)
def upload_paper(
    file: UploadFile,
    title: str = Form(min_length=1),
    authors: str = Form(min_length=1),
    year: int = Form(ge=1900, le=2100),
    journal: str = Form(min_length=1),
    topic: str = Form(min_length=1),
    doi: str | None = Form(None),
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    meta = dict(title=title, authors=authors, year=year, journal=journal, topic=topic, doi=doi)
    paper, warnings = store_paper(db, file.file.read(settings.max_pdf_bytes + 1), meta, admin.id)
    return UploadResult(paper=PaperOut.model_validate(paper), warnings=warnings)


@router.get("", response_model=list[PaperOut])
def list_papers(review_due: bool = False, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """review_due=true: approved papers whose last review is 2 or more years ago (FR-31)."""
    q = select(Paper).where(Paper.status != "deleted").order_by(Paper.id.desc())
    if review_due:
        q = q.where(Paper.status == "approved", Paper.last_reviewed_at <= datetime.now(timezone.utc) - REVIEW_AFTER)
    return db.scalars(q).all()


@router.get("/{paper_id}/pdf")
def download_pdf(paper_id: int, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """The reviewing admin has to read the paper before approving it (FR-30)."""
    paper = _get(db, paper_id)
    return FileResponse(paper.pdf_path, media_type="application/pdf", filename=f"paper-{paper.id}.pdf")


@router.patch("/{paper_id}", response_model=PaperOut)
def edit_paper(paper_id: int, body: PaperEdit, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    paper = _get(db, paper_id)
    for field, value in body.model_dump(exclude_unset=True).items():
        if field == "doi":
            value = (value or "").strip() or None
        elif value is None:
            raise HTTPException(422, f"{field} tidak boleh kosong")
        setattr(paper, field, value)
    db.commit()
    return paper


@router.post("/{paper_id}/approve", response_model=PaperOut)
def approve_paper(
    paper_id: int,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
    provider: AnswerProvider = Depends(get_provider),
):
    paper = _get(db, paper_id)
    approve(db, paper, admin.id, provider)
    return paper


@router.post("/{paper_id}/reject", response_model=PaperOut)
def reject_paper(paper_id: int, body: RejectIn, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    if not body.reason.strip():
        raise HTTPException(400, "Alasan penolakan wajib diisi")
    paper = _get(db, paper_id)
    _require_status(paper, "pending")
    _require_other_admin(paper, admin)
    paper.status, paper.rejection_reason, paper.approved_by = "rejected", body.reason.strip(), admin.id
    db.commit()
    return paper


@router.post("/{paper_id}/deactivate", response_model=PaperOut)
def deactivate_paper(
    paper_id: int,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
    provider: AnswerProvider = Depends(get_provider),
):
    paper = _get(db, paper_id)
    _require_status(paper, "approved")
    _unindex(paper, provider)
    paper.status = "inactive"
    db.commit()
    return paper


@router.post("/{paper_id}/activate", response_model=PaperOut)
def activate_paper(
    paper_id: int,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
    provider: AnswerProvider = Depends(get_provider),
):
    paper = _get(db, paper_id)
    _require_status(paper, "inactive")
    _index(paper, provider)
    paper.status = "approved"
    db.commit()
    return paper


@router.post("/{paper_id}/review", response_model=PaperOut)
def mark_reviewed(paper_id: int, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    """FR-31: the paper was re-checked and stays active. Not fit any more: deactivate it instead."""
    paper = _get(db, paper_id)
    _require_status(paper, "approved")
    paper.last_reviewed_at = datetime.now(timezone.utc)
    db.commit()
    return paper


@router.delete("/{paper_id}", status_code=204)
def delete_paper(
    paper_id: int,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
    provider: AnswerProvider = Depends(get_provider),
):
    """FR-27. The PDF, its page text, and its index entry go; the metadata row stays (status "deleted")
    because citations in users' history still point at it."""
    paper = _get(db, paper_id)
    if paper.status == "approved":
        _unindex(paper, provider)
    Path(paper.pdf_path).unlink(missing_ok=True)
    paper.pages.clear()
    paper.status = "deleted"
    db.commit()
