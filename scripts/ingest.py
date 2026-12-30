"""Bulk-load papers into the corpus from a folder of PDFs and a metadata CSV.

Usage:
  .venv/Scripts/python -m scripts.ingest <metadata.csv> <pdf_dir> [--uploader ID] [--approve-as ID]

CSV columns (header row required): file,title,authors,year,journal,doi,topic
  file = the PDF's filename inside <pdf_dir>.

Without --approve-as the papers are stored as "Menunggu persetujuan" and wait for approval in the admin UI.
With it they are approved and indexed right away: that calls the AI provider, and the approver must differ
from the uploader (FR-30). Safe to rerun: a paper already in the corpus (same DOI, or same title when there is
no DOI) is not uploaded twice, and one still pending is picked up where it stopped."""
import argparse
import csv
import sys
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import select

from app.answer_provider import get_provider
from app.db import SessionLocal
from app.models import Paper
from app.papers import approve, store_paper

LIVE = ("pending", "approved", "inactive")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv")
    ap.add_argument("pdf_dir")
    ap.add_argument("--uploader", default="admin-1")
    ap.add_argument("--approve-as", default=None)
    args = ap.parse_args()
    if args.approve_as == args.uploader:
        sys.exit("--approve-as must be a different admin from --uploader (FR-30)")

    failed = 0
    with open(args.csv, newline="", encoding="utf-8-sig") as f, SessionLocal() as db:
        for row in csv.DictReader(f):
            row = {k: (v or "").strip() for k, v in row.items()}
            label = row.get("file") or row.get("title")
            try:
                match = Paper.doi == row["doi"] if row["doi"] else Paper.title == row["title"]
                paper = db.scalar(select(Paper).where(match, Paper.status.in_(LIVE)))
                if paper is None:
                    data = (Path(args.pdf_dir) / row["file"]).read_bytes()
                    paper, warnings = store_paper(db, data, row, args.uploader)
                    for w in warnings:
                        print(f"  warning {label}: {w}")
                if args.approve_as and paper.status == "pending":
                    approve(db, paper, args.approve_as, get_provider())
                print(f"{label} -> paper {paper.id}: {paper.status}")
            except (HTTPException, OSError, KeyError, ValueError) as e:
                db.rollback()
                failed += 1
                print(f"FAILED {label}: {getattr(e, 'detail', None) or repr(e)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
