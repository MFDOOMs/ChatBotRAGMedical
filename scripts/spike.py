"""Spike: does File Search give us refusals, citations, page quotes and usable latency?
Asks questions against the seeded store and reports, per question: latency, the answer, and for each grounding chunk
whether page_number, custom_metadata (paper_id) and chunk text come back, plus whether the chunk text actually
appears on that page of our own PyMuPDF text (the quote check).

Usage: .venv/Scripts/python -m scripts.spike"""
import json
import re
import time

from google.genai import types
from sqlalchemy import select

from app.answer_provider import GeminiFileSearchProvider
from app.config import settings
from app.db import SessionLocal
from app.models import PaperPage

QUESTIONS = [
    # In corpus (corpus strategy's hypertension questions)
    "Bagaimana cara mencegah hipertensi?",
    "Makanan apa yang sebaiknya dibatasi oleh penderita hipertensi?",
    "Apa faktor risiko hipertensi di Indonesia?",
    "Apakah olahraga bisa menurunkan tekanan darah?",
    "Apakah garam pengganti aman dan efektif untuk menurunkan tekanan darah?",
    # Not in corpus: should come back without grounding
    "Apa gejala demam berdarah dengue?",
]

SYSTEM = (
    "Kamu asisten edukasi kesehatan. Jawab HANYA berdasarkan dokumen dari File Search. "
    "Jika dokumen tidak memuat jawabannya, jawab persis: TIDAK_ADA_REFERENSI. "
    "Jawab dalam Bahasa Indonesia, singkat."
)


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s).lower().strip()


def main():
    provider = GeminiFileSearchProvider(settings.gemini_api_key, settings.filesearch_store_name)  # this script is about File Search
    client, store = provider.client, provider.store_name()
    print("store:", store, "| model:", settings.answer_model)
    results = []
    with SessionLocal() as db:
        pages = {(p.paper_id, p.page_number): norm(p.text) for p in db.scalars(select(PaperPage))}
    for q in QUESTIONS:
        t0 = time.monotonic()
        try:
            resp = client.models.generate_content(
                model=settings.answer_model,
                contents=q,
                config=types.GenerateContentConfig(
                    http_options=types.HttpOptions(timeout=60000),
                    system_instruction=SYSTEM,
                    tools=[types.Tool(file_search=types.FileSearch(file_search_store_names=[store]))],
                ),
            )
        except Exception as e:  # free tier returns 503 under load; record it and keep going
            latency = time.monotonic() - t0
            results.append(dict(question=q, latency_s=round(latency, 1), error=str(e)[:200]))
            print(f"\n=== {q}\n{latency:.1f}s | ERROR {str(e)[:120]}")
            continue
        latency = time.monotonic() - t0
        gm = resp.candidates[0].grounding_metadata
        chunks = []
        for c in (gm.grounding_chunks or []) if gm else []:
            rc = c.retrieved_context
            meta = {m.key: m.numeric_value if m.numeric_value is not None else m.string_value for m in (rc.custom_metadata or [])}
            paper_id = int(meta["paper_id"]) if "paper_id" in meta else None
            text = rc.text or ""
            # Quote check: does a 60-char slice from the middle of the chunk appear on the reported page?
            probe = norm(text)[len(norm(text)) // 2:][:60]
            on_page = bool(probe) and probe in pages.get((paper_id, rc.page_number), "")
            on_any_page = bool(probe) and any(probe in t for (pid, _), t in pages.items() if pid == paper_id)
            chunks.append(dict(paper_id=paper_id, page=rc.page_number, title=rc.title, text_len=len(text),
                               on_reported_page=on_page, on_any_page_of_paper=on_any_page, text_start=text[:120]))
        supports = len(gm.grounding_supports or []) if gm else 0
        results.append(dict(question=q, latency_s=round(latency, 1), answer=resp.text, chunks=chunks, supports=supports))
        print(f"\n=== {q}\n{latency:.1f}s | chunks={len(chunks)} supports={supports}\n{(resp.text or '')[:500]}")
        for c in chunks:
            print(f"  paper={c['paper_id']} page={c['page']} len={c['text_len']} on_page={c['on_reported_page']} "
                  f"in_paper={c['on_any_page_of_paper']} | {c['text_start'][:80]!r}")
    with open("uploads/spike_results.json", "w", encoding="utf8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nsaved uploads/spike_results.json")


if __name__ == "__main__":
    main()
