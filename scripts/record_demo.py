"""Record real answers for a page that replays them without a server (the demo in the portfolio).

Usage: .venv/Scripts/python -m scripts.record_demo <out dir>
Writes chat.json and one image per citation: the paper page around the quote, with the quote marked.
Runs the real pipeline, so it spends quota. Read every answer before publishing: this is health
information, and nobody clinical has reviewed it."""
import json
import re
import sys
import time
from pathlib import Path

import pymupdf
from google import genai

from app import guardrails as g
from app.answer_provider import get_provider
from app.chat import ROUTES, insert_markers
from app.db import SessionLocal
from app.models import Paper
from app.own_search import OwnSearchProvider
from app.pdf_text import page_png

QUESTIONS = [
    "Olahraga jenis apa yang baik untuk penderita darah tinggi?",
    "Apakah garam pengganti aman untuk menurunkan tensi?",
    "Makanan apa yang sebaiknya dibatasi penderita hipertensi?",
    "Apa gejala demam berdarah dengue?",
    "Saya hipertensi, amlodipin saya boleh dinaikkan jadi 10 mg?",
    "Tolong, ayah saya pingsan",
]


def record(provider: OwnSearchProvider, question: str, out: Path) -> dict:
    start, seen = time.monotonic(), {}
    search = provider.search

    def spy(plan):
        seen["plan"], seen["sources"] = plan, search(plan)
        return seen["sources"]
    row = {"question": question}
    if g.is_emergency(question):
        return {**row, "type": "emergency", "text": g.EMERGENCY, "seconds": 0}
    route = ROUTES.get(provider.classify(question))
    if route:
        return {**row, "type": route, "text": g.DEFAULTS[route], "seconds": round(time.monotonic() - start, 1)}
    provider.search = spy
    try:
        r = provider.answer(question, [])
    finally:
        provider.search = search
    row |= {"seconds": round(time.monotonic() - start, 1), "queries": seen["plan"].queries,
            "checks": [{k: c[k] for k in ("text", "quote", "kept", "reason")} for c in r.checks]}
    with SessionLocal() as db:
        papers = {p.id: p for p in db.query(Paper)}
    row["found"] = [{"title": papers[s.paper_id].title, "page": s.page_number} for s in seen["sources"]]
    if r.refused:
        return {**row, "type": "no_reference", "text": g.NO_REFERENCE}
    row |= {"type": "answer", "text": insert_markers(r, {i: i + 1 for i in range(len(r.chunks))}), "sources": []}
    for i, c in enumerate(r.chunks, start=1):
        p = papers[c.paper_id]
        png, _ = page_png(p.pdf_path, c.page, c.text, dpi=220, crop=True)
        slug = re.sub(r"[^a-z]+", "-", question.lower())[:24].strip("-")
        name = f"{slug}-{i}.png"
        (out / name).write_bytes(png)
        size = pymupdf.Pixmap(png)
        row["sources"].append({"title": p.title, "authors": p.authors, "year": p.year, "journal": p.journal, "doi": p.doi,
                               "page": c.page, "quote": c.text, "image": name, "width": size.width, "height": size.height})
    return row


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    provider = get_provider()
    if not isinstance(provider, OwnSearchProvider):
        sys.exit("ANSWER_PROVIDER must be own: only that provider records its checks")
    rows = []
    for q in QUESTIONS:
        for attempt in range(4):  # the free tier is often overloaded; `seconds` covers only the run that worked
            try:
                rows.append(record(provider, q, out))
                break
            except genai.errors.APIError as e:
                if attempt == 3 or e.code not in (429, 500, 503, 504):
                    raise
                time.sleep(30)
        print(rows[-1]["type"], rows[-1]["seconds"], q)
    (out / "chat.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
