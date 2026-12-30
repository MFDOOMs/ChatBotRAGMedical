"""Why does the FR-07 follow-up get falsely refused? (Eval 3: "Kalau untuk lansia bagaimana?" -> no_reference.)

Builds the same history the app would (first question answered through chat.respond), then runs the answer step
without the app's retry, TRIALS times per variant, and prints what each attempt came back as:
  A  production path: history + rewritten question
  B  rewritten question alone, no history   (does the history make the model skip retrieval?)
  C  original follow-up + history, no rewrite (does the rewrite help at all?)
Each attempt is one of: token (model said TIDAK_ADA_REFERENSI), no_chunks (skipped retrieval), no_support
(retrieved but grounded nothing), grounded. The rewrites themselves are printed too.

Content is printed and saved on purpose: this is a dev tool on made-up questions, not the app's logs (NFR-04).
Costs about 1 + 1 + 4 * TRIALS Gemini calls (13 at TRIALS=3), nothing is written to the database.
Usage: .venv/Scripts/python -m scripts.diagnose_followup [trials]"""
import json
import sys
import time
from collections import Counter
from datetime import datetime

from google.genai import types

from app.answer_provider import AnswerResult, GeminiFileSearchProvider
from app.chat import respond
from app.config import settings
from app.db import SessionLocal
from app.privacy import mask

FIRST = "Makanan apa yang sebaiknya dibatasi penderita hipertensi?"
FOLLOW_UP = "Kalau untuk lansia bagaimana?"


def kind(r: AnswerResult) -> str:
    if r.refused:
        return "token"
    if not r.chunks:
        return "no_chunks"
    return "grounded" if r.supports else "no_support"


def _selfcheck():
    assert kind(AnswerResult(parts={0: "x"}, chunks=[], refused=True)) == "token"
    assert kind(AnswerResult(parts={0: "x"}, chunks=[])) == "no_chunks"
    assert kind(AnswerResult(parts={0: "x"}, chunks=[object()])) == "no_support"
    assert kind(AnswerResult(parts={0: "x"}, chunks=[object()], supports=[object()])) == "grounded"


def contents(history, question):
    return [types.Content(role="model" if r == "bot" else "user", parts=[types.Part(text=t)]) for r, t in history] + [
        types.Content(role="user", parts=[types.Part(text=question)])]


def attempt(p, label, history, question):
    t0 = time.monotonic()
    try:
        r = p._search(contents(history, question))
        row = dict(variant=label, question=question, kind=kind(r), chunks=len(r.chunks), supports=len(r.supports),
                   papers=sorted({c.paper_id for c in r.chunks}), text="".join(r.parts.values()))
    except Exception as e:  # free tier 503s: record and keep going
        row = dict(variant=label, question=question, kind=f"error:{type(e).__name__}", text=str(e)[:200])
    row["latency_s"] = round(time.monotonic() - t0, 1)
    print(f"  {label} {row['kind']:<12} {row['latency_s']:5.1f}s chunks={row.get('chunks')} papers={row.get('papers')}"
          f" | {row['text'][:120]!r}")
    return row


def main(trials: int):
    _selfcheck()
    p = GeminiFileSearchProvider(settings.gemini_api_key, settings.filesearch_store_name)  # this script is about File Search
    with SessionLocal() as db:
        content, rtype, _, _ = respond(FIRST, [], db, p)
        db.rollback()  # respond only reads, but leave nothing behind
    print(f"first question -> {rtype}\n{content}\n")
    if rtype != "answer":
        sys.exit("The first question was not answered, so there is no follow-up history to test. Run it again.")
    history = [("user", mask(FIRST)), ("bot", mask(content))]  # what send_message + respond pass on

    rows = []
    for i in range(trials):
        rewrite = p._standalone(mask(FOLLOW_UP), history)
        print(f"trial {i + 1}: rewrite -> {rewrite!r}")
        rows.append(dict(variant="rewrite", question=FOLLOW_UP, kind="rewrite", text=rewrite))
        rows.append(attempt(p, "A", history, rewrite))
        rows.append(attempt(p, "B", [], rewrite))
        rows.append(attempt(p, "C", history, mask(FOLLOW_UP)))

    print("\nsummary (of", trials, "per variant):")
    for v, desc in [("A", "history + rewrite (production)"), ("B", "rewrite alone"), ("C", "history, no rewrite")]:
        print(f"  {v} {desc:<32} {dict(Counter(r['kind'] for r in rows if r['variant'] == v))}")
    path = f"uploads/diagnose_followup_{datetime.now():%Y%m%d_%H%M}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(first_answer=content, rows=rows), f, ensure_ascii=False, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
