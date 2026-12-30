"""Rebuild the provider's index from our own records. Run this after changing the AI API key or provider:
the File Search store belongs to the key's project, so a new key starts with an empty store, while every
approved paper (PDF + metadata) is still in our database and upload folder.

Usage: .venv/Scripts/python -m scripts.reindex
Calls the AI provider once per approved paper. Safe to rerun; each paper is re-added before its old entry is
dropped, so answers keep working during the run."""
import sys

from sqlalchemy import select

from app.answer_provider import get_provider
from app.db import SessionLocal
from app.models import Paper


def main() -> int:
    provider, failed = get_provider(), 0
    with SessionLocal() as db:
        for paper in db.scalars(select(Paper).where(Paper.status == "approved").order_by(Paper.id)):
            old = paper.filesearch_doc_id
            try:
                paper.filesearch_doc_id = provider.index_paper(paper.id, paper.pdf_path)
                db.commit()
            except Exception as e:
                db.rollback()
                failed += 1
                print(f"FAILED paper {paper.id}: {e!r}")
                continue
            if old:
                try:
                    provider.remove_paper(old)
                except Exception:
                    pass  # expected after a key change: the old entry lives in the previous key's store
            print(f"paper {paper.id} indexed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
