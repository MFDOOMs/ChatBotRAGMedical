import pymupdf
import pytest
from fastapi.testclient import TestClient
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import delete, select, update

from app.answer_provider import get_provider
from app.config import settings
from app.db import SessionLocal
from app.main import app
from app.models import Paper
from scripts import ingest

TITLE = "TEST-paper"


class FakeProvider:
    def __init__(self):
        self.indexed, self.removed = [], []

    def index_paper(self, paper_id, pdf_path):
        self.indexed.append(paper_id)
        return f"fake-doc-{paper_id}"

    def remove_paper(self, doc_id):
        self.removed.append(doc_id)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))
    provider = FakeProvider()
    app.dependency_overrides[get_provider] = lambda: provider
    yield provider
    app.dependency_overrides.clear()
    with SessionLocal() as db:
        db.execute(delete(Paper).where(Paper.title == TITLE))
        db.commit()


client = TestClient(app)
ADMIN1, ADMIN2, USER = ({"X-Dev-User": u} for u in ("admin-1", "admin-2", "user-1"))


def pdf_bytes(pages=2):
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"Halaman {i + 1} tentang hipertensi")
    return doc.tobytes()


def upload(headers=ADMIN1, data=None, doi="10.1/test"):
    form = {"title": TITLE, "authors": "A", "year": "2024", "journal": "J", "topic": "hipertensi", "doi": doi}
    return client.post("/admin/papers", headers=headers, data=form,
                       files={"file": ("p.pdf", pdf_bytes() if data is None else data, "application/pdf")})


def test_upload_stores_pending_paper_with_page_text(fake):
    r = upload()
    assert r.status_code == 201, r.text
    paper = r.json()["paper"]
    assert paper["status"] == "pending" and paper["uploaded_by"] == "admin-1"
    with SessionLocal() as db:
        pages = db.get(Paper, paper["id"]).pages
        assert [p.page_number for p in pages] == [1, 2] and "Halaman 2" in pages[1].text


def test_upload_rejects_non_pdf_and_oversize(fake, monkeypatch):
    assert upload(data=b"not a pdf").status_code == 400
    monkeypatch.setattr(settings, "max_pdf_bytes", 100)
    assert upload().status_code == 400


def test_duplicate_doi_warns_but_accepts(fake):
    upload()
    r = upload()
    assert r.status_code == 201 and r.json()["warnings"]


def test_only_admins_can_manage_papers(fake):
    assert upload(headers=USER).status_code == 403
    assert client.get("/admin/papers", headers=USER).status_code == 403


def test_uploader_cannot_review_own_paper(fake):
    pid = upload().json()["paper"]["id"]
    assert client.post(f"/admin/papers/{pid}/approve", headers=ADMIN1).status_code == 403
    assert client.post(f"/admin/papers/{pid}/reject", headers=ADMIN1, json={"reason": "x"}).status_code == 403
    assert fake.indexed == []


def test_approve_by_other_admin_indexes_then_deactivate_and_activate(fake):
    pid = upload().json()["paper"]["id"]
    r = client.post(f"/admin/papers/{pid}/approve", headers=ADMIN2)
    assert r.json()["status"] == "approved" and r.json()["approved_by"] == "admin-2"
    assert fake.indexed == [pid]

    assert client.post(f"/admin/papers/{pid}/approve", headers=ADMIN2).status_code == 409
    assert client.post(f"/admin/papers/{pid}/deactivate", headers=ADMIN1).json()["status"] == "inactive"
    assert fake.removed == [f"fake-doc-{pid}"]
    assert client.post(f"/admin/papers/{pid}/activate", headers=ADMIN1).json()["status"] == "approved"
    assert fake.indexed == [pid, pid]


def test_indexing_failure_keeps_paper_pending(fake):
    def boom(*_):
        raise RuntimeError("down")
    fake.index_paper = boom
    pid = upload().json()["paper"]["id"]
    assert client.post(f"/admin/papers/{pid}/approve", headers=ADMIN2).status_code == 502
    with SessionLocal() as db:
        assert db.get(Paper, pid).status == "pending"


def test_reject_requires_reason(fake):
    pid = upload().json()["paper"]["id"]
    assert client.post(f"/admin/papers/{pid}/reject", headers=ADMIN2, json={"reason": " "}).status_code == 400
    r = client.post(f"/admin/papers/{pid}/reject", headers=ADMIN2, json={"reason": "Bukan studi manusia"})
    assert r.json()["status"] == "rejected" and r.json()["rejection_reason"] == "Bukan studi manusia"


def approved(fake):
    pid = upload().json()["paper"]["id"]
    assert client.post(f"/admin/papers/{pid}/approve", headers=ADMIN2).status_code == 200
    return pid


def test_edit_metadata(fake):
    pid = upload().json()["paper"]["id"]
    r = client.patch(f"/admin/papers/{pid}", headers=ADMIN1, json={"year": 2020, "doi": " "})
    assert (r.json()["year"], r.json()["doi"], r.json()["title"]) == (2020, None, TITLE)
    assert client.patch(f"/admin/papers/{pid}", headers=ADMIN1, json={"title": None}).status_code == 422
    assert client.patch(f"/admin/papers/{pid}", headers=USER, json={"year": 2021}).status_code == 403


def test_delete_unindexes_removes_the_file_and_hides_the_paper(fake):
    pid = approved(fake)
    with SessionLocal() as db:
        path = Path(db.get(Paper, pid).pdf_path)
    assert path.exists() and client.get(f"/admin/papers/{pid}/pdf", headers=ADMIN1).content.startswith(b"%PDF-")
    assert client.delete(f"/admin/papers/{pid}", headers=ADMIN1).status_code == 204
    assert fake.removed == [f"fake-doc-{pid}"] and not path.exists()
    assert pid not in [p["id"] for p in client.get("/admin/papers", headers=ADMIN1).json()]
    assert client.post(f"/admin/papers/{pid}/activate", headers=ADMIN1).status_code == 404
    with SessionLocal() as db:  # the row stays for old citations
        paper = db.get(Paper, pid)
        assert paper.status == "deleted" and paper.pages == []


def test_review_due_list_and_mark_reviewed(fake):
    pid = approved(fake)
    due = lambda: [p["id"] for p in client.get("/admin/papers", headers=ADMIN1, params={"review_due": True}).json()]
    assert pid not in due()
    with SessionLocal() as db:
        db.execute(update(Paper).where(Paper.id == pid)
                   .values(last_reviewed_at=datetime.now(timezone.utc) - timedelta(days=731)))
        db.commit()
    assert pid in due()
    assert client.post(f"/admin/papers/{pid}/review", headers=ADMIN1).status_code == 200
    assert pid not in due()


def test_ingest_script_loads_approves_and_is_rerunnable(fake, tmp_path, monkeypatch, capsys):
    (tmp_path / "a.pdf").write_bytes(pdf_bytes())
    (tmp_path / "meta.csv").write_text(
        "file,title,authors,year,journal,doi,topic\n"
        f'a.pdf,{TITLE},"A, B",2024,J,10.1/ingest,hipertensi\n'
        f"missing.pdf,{TITLE},A,2024,J,10.1/missing,hipertensi\n", encoding="utf-8")
    monkeypatch.setattr(ingest, "get_provider", lambda: fake)
    args = ["ingest", str(tmp_path / "meta.csv"), str(tmp_path), "--uploader", "admin-1"]

    monkeypatch.setattr(sys, "argv", args)
    assert ingest.main() == 1  # the missing file is reported, the good row still lands
    with SessionLocal() as db:
        papers = db.scalars(select(Paper).where(Paper.doi == "10.1/ingest")).all()
        assert [(p.status, p.authors, p.uploaded_by) for p in papers] == [("pending", "A, B", "admin-1")]

    monkeypatch.setattr(sys, "argv", args + ["--approve-as", "admin-2"])
    ingest.main()
    ingest.main()  # rerun: no duplicate, no second indexing
    with SessionLocal() as db:
        papers = db.scalars(select(Paper).where(Paper.doi == "10.1/ingest")).all()
        assert [(p.status, p.approved_by) for p in papers] == [("approved", "admin-2")]
    assert fake.indexed == [papers[0].id]
    assert "FAILED missing.pdf" in capsys.readouterr().out
