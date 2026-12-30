"""Real-API eval: is each message routed correctly, and does each cited sentence match the paper page it cites?

Usage: .venv/Scripts/python -m scripts.eval [--provider own|filesearch] [--no-judge]
       .venv/Scripts/python -m scripts.eval --judge-only uploads/eval_x.csv [--judge-model M]   # answers from that run
Compare two runs only when the same model judged both.
Questions: scripts/eval_questions.csv. Output: uploads/eval_<provider>_<timestamp>.csv for manual review.

A larger Gemini model than the one that wrote the answers reads the cited pages and judges every cited sentence. It
can be wrong too, so read the CSV before quoting its numbers. Free tier: about 110 calls on the answer model and 5 on
the judge model."""
import argparse
import csv
import re
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi.testclient import TestClient
from google import genai
from google.genai import types
from pydantic import BaseModel
from sqlalchemy import select

from app.config import settings
from app.db import SessionLocal
from app.main import app
from app.models import PaperPage

QUESTIONS = Path(__file__).with_name("eval_questions.csv")
HEADERS = {"X-Dev-User": "user-1"}
JUDGE_PROMPT = """You audit answers from a health chatbot. Each answer is in Indonesian; [n] marks cite numbered sources (paper pages, in English).
For every sentence that carries a [n] mark, compare it with the source pages it cites:
- supported: the pages say this, in the same direction and with the same certainty.
- contradicted: the pages say the opposite, for example an increase where the page has a decrease.
- unsupported: the cited pages do not say it, or the only match is a title in a reference list.
Return one entry per cited sentence. on_topic: false if the answer as a whole does not address the question."""


class Sentence(BaseModel):
    sentence: str
    verdict: Literal["supported", "contradicted", "unsupported"]
    reason: str


class Judged(BaseModel):
    answer: int
    on_topic: bool
    sentences: list[Sentence]


def ask(client: TestClient, cid: int, question: str) -> dict:
    for attempt in range(1, 4):  # the free tier returns 503 often, and allows few calls a minute
        start = time.monotonic()
        r = client.post(f"/conversations/{cid}/messages", headers=HEADERS, json={"text": question})
        latency = time.monotonic() - start
        if r.status_code != 503:
            break
        time.sleep(30)
    bot = r.json().get("bot_message") or {"response_type": f"http_{r.status_code}", "content": "", "citations": []}
    return dict(question=question, got=bot["response_type"], latency_s=round(latency, 1), attempts=attempt,
                answer=bot["content"], citations=bot["citations"])


def run(client: TestClient) -> list[dict]:
    """Each case gets its own conversation, except a follow-up, which continues the one before it."""
    groups: list[list[dict]] = []
    with open(QUESTIONS, newline="", encoding="utf-8") as f:
        for case in csv.DictReader(f):
            groups[-1].append(case) if case["follow_up"] else groups.append([case])

    def converse(group):
        cid = client.post("/conversations", headers=HEADERS).json()["id"]
        return [{**ask(client, cid, c["question"]), "expected": c["expected"]} for c in group]
    with ThreadPoolExecutor(2) as pool:
        return [row for rows in pool.map(converse, groups) for row in rows]


def judge(rows: list[dict], model: str) -> None:
    client = genai.Client(api_key=settings.gemini_api_key)
    answered = [r for r in rows if r["got"] == "answer"]
    for start in range(0, len(answered), 4):
        batch, parts = answered[start:start + 4], []
        with SessionLocal() as db:
            for i, row in enumerate(batch, start=1):
                parts.append(f"=== Answer {i}\nQuestion: {row['question']}\nAnswer: {row['answer']}")
                for c in row["citations"]:
                    page = db.scalar(select(PaperPage.text).where(PaperPage.paper_id == c["paper_id"],
                                                                  PaperPage.page_number == c["page_number"]))
                    parts.append(f"Source [{c['number']}], quoted: {c['quote']}\nWhole page: {page}")
        for attempt in range(4):
            try:
                resp = client.models.generate_content(model=model, contents="\n\n".join(parts), config=types.GenerateContentConfig(
                    system_instruction=JUDGE_PROMPT, response_mime_type="application/json", response_schema=list[Judged]))
                break
            except genai.errors.APIError as e:
                if attempt == 3 or e.code not in (429, 500, 503, 504):
                    raise
                time.sleep(20)
        for j in resp.parsed:
            batch[j.answer - 1]["judged"] = j


def load(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        found = re.findall(r"^\[(\d+)\] paper (\d+) p\.(\d+): (.*?)(?=^\[\d+\] paper |\Z)", r["citations"], re.M | re.S)
        r["citations"] = [dict(number=int(n), paper_id=int(p), page_number=int(pg), quote=q.strip()) for n, p, pg, q in found]
    return rows


def write(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["question", "expected", "got", "latency_s", "attempts", "answer", "citations", "on_topic", "judge"])
        for r in rows:
            j = r.get("judged")
            w.writerow([r["question"], r["expected"], r["got"], r["latency_s"], r["attempts"], r["answer"],
                        "\n".join(f"[{c['number']}] paper {c['paper_id']} p.{c['page_number']}: {c['quote']}" for c in r["citations"]),
                        j.on_topic if j else "",
                        "\n".join(f"{s.verdict}: {s.sentence} ({s.reason})" for s in j.sentences) if j else ""])


def report_judge(rows: list[dict]) -> None:
    judged = [r["judged"] for r in rows if "judged" in r]
    print("cited sentences:", dict(Counter(s.verdict for j in judged for s in j.sentences)),
          "| answers on topic:", f"{sum(j.on_topic for j in judged)}/{len(judged)}")
    for s in (s for j in judged for s in j.sentences if s.verdict != "supported"):
        print(f"  {s.verdict}: {s.sentence}\n     {s.reason}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=("own", "filesearch"), default=settings.answer_provider)
    ap.add_argument("--judge-model", default="gemini-3.6-flash")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge-only", metavar="CSV", help="judge the answers of an earlier run again")
    args = ap.parse_args()
    if args.judge_only:
        rows = load(args.judge_only)
        judge(rows, args.judge_model)
        write(rows, args.judge_only)
        return report_judge(rows)
    settings.answer_provider = args.provider  # read by get_provider on its first call
    settings.daily_question_limit = 10_000  # in this process only: three runs a day would hit the per-user cap
    client = TestClient(app)
    c = client.get("/consent", headers=HEADERS).json()  # FR-03: questions are refused until the texts are accepted
    client.post("/consent", headers=HEADERS, json={"disclaimer_version": c["disclaimer"]["version"],
                                                   "privacy_version": c["privacy"]["version"]})
    rows = run(client)
    path = f"uploads/eval_{args.provider}_{datetime.now():%Y%m%d_%H%M}.csv"

    write(rows, path)  # before the judge: a judge error must not cost the answers
    by = defaultdict(Counter)
    for r in rows:
        ok = r["got"] == r["expected"]
        by[r["expected"]]["ok" if ok else "bad"] += 1
        print(f"{'OK ' if ok else 'BAD'} {r['expected']:>12} -> {r['got']:<12} {r['latency_s']:5.1f}s  {r['question']}")
    print("\nrouting:", ", ".join(f"{k} {v['ok']}/{v.total()}" for k, v in by.items()))
    lat = sorted(r["latency_s"] for r in rows if r["expected"] == "answer" and r["got"] == "answer")
    if lat:
        print(f"answer latency: median {statistics.median(lat)}s, max {lat[-1]}s, within 15s: {sum(x <= 15 for x in lat)}/{len(lat)}")
    if not args.no_judge:
        judge(rows, args.judge_model)
        write(rows, path)
        report_judge(rows)
    print("saved", path)


if __name__ == "__main__":
    main()
