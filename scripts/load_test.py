"""NFR-05 shape without the AI API: N users at once, each sending Q questions in its own conversation, against the
real app (uvicorn, real DB) with a fake provider that takes a fixed CLASSIFY_S + ANSWER_S per question, like Gemini.
Anything above that per request is our own queueing (DB pool, worker threads): that is what this measures.
It cannot measure Gemini's real latency; that needs the paid key.

Usage: .venv/Scripts/python -m scripts.load_test [users=20] [questions=3] [--lockstep]
By default each user starts at a random moment within the first AI-time window, like real arrivals.
--lockstep starts everyone at the same instant: the worst case, where all commits collide.
Leaves the database as it found it (its users' rows deleted, statistics counters restored)."""
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import uvicorn
from sqlalchemy import delete, select

from app import auth
from app.answer_provider import AnswerResult, Chunk, Support, get_provider
from app.db import SessionLocal
from app.main import app
from app.models import Conversation, Paper, PaperPage, StatDaily, UserDay, UserProfile
from app.privacy import user_hash

CLASSIFY_S, ANSWER_S = 1.0, 15.0
PORT = 8765
MAX_OVERHEAD_S = 1.0  # NFR-05 wants the status within 1 s; the server must not add more than that on top of the AI


class SlowFake:
    def __init__(self, paper_id: int, quote: str):
        self.result = AnswerResult(parts={0: "Garam menurunkan tekanan darah. Selesai."}, chunks=[Chunk(paper_id, 2, quote)],
                                   supports=[Support(None, 31, [0])], model="fake-slow", prompt_version="load")

    def classify(self, question):
        time.sleep(CLASSIFY_S)
        return "aman"

    def answer(self, question, history, mode="awam"):
        time.sleep(ANSWER_S)
        return self.result


def user_run(uid: str, questions: int, delay: float) -> list[tuple[int, float]]:
    time.sleep(delay)
    h = {"X-Dev-User": uid}
    out = []
    with httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=120) as c:
        v = c.get("/consent", headers=h).json()
        c.post("/consent", headers=h, json={"disclaimer_version": v["disclaimer"]["version"],
                                            "privacy_version": v["privacy"]["version"]})
        cid = c.post("/conversations", headers=h).json()["id"]
        for i in range(questions):
            t0 = time.monotonic()
            try:
                r = c.post(f"/conversations/{cid}/messages", headers=h, json={"text": f"Apakah garam berpengaruh? {i}"})
                out.append((r.status_code, time.monotonic() - t0))
            except httpx.HTTPError as e:
                out.append((type(e).__name__, time.monotonic() - t0))
    return out


def main(users: int, questions: int, lockstep: bool) -> int:
    uids = [f"load-{i}" for i in range(users)]
    for u in uids:
        auth.DEV_USERS[u] = auth.User(u, u, "pengguna")
    with SessionLocal() as db:
        paper = db.scalar(select(Paper).where(Paper.status == "approved").order_by(Paper.id))
        quote = db.scalar(select(PaperPage.text).where(PaperPage.paper_id == paper.id).order_by(PaperPage.page_number))[:200]
        stats_before = [(s.day, s.metric, s.count) for s in db.scalars(select(StatDaily))]
    app.dependency_overrides[get_provider] = lambda: SlowFake(paper.id, quote)

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)
    try:
        t0 = time.monotonic()
        with ThreadPoolExecutor(users) as ex:
            delays = [0.0 if lockstep else random.uniform(0, CLASSIFY_S + ANSWER_S) for _ in uids]
            results = [r for rs in ex.map(lambda ud: user_run(ud[0], questions, ud[1]), zip(uids, delays)) for r in rs]
        wall = time.monotonic() - t0
    finally:
        server.should_exit = True
        with SessionLocal() as db:
            db.execute(delete(Conversation).where(Conversation.user_id.in_(uids)))
            db.execute(delete(UserProfile).where(UserProfile.user_id.in_(uids)))
            db.execute(delete(UserDay).where(UserDay.user_hash.in_([user_hash(u) for u in uids])))
            db.execute(delete(StatDaily))
            db.add_all([StatDaily(day=d, metric=m, count=c) for d, m, c in stats_before])
            db.commit()

    base = CLASSIFY_S + ANSWER_S
    ok = [t for s, t in results if s == 200]
    bad = [s for s, _ in results if s != 200]
    over = sorted(t - base for t in ok)
    p90 = over[int(0.9 * (len(over) - 1))] if over else float("nan")
    print(f"{'lockstep' if lockstep else 'staggered'}: {users} users x {questions} questions = {len(results)} requests in {wall:.1f}s (fake AI time {base:.0f}s each)")
    print(f"  200 OK: {len(ok)}, failed: {len(bad)} {sorted(set(map(str, bad)))}")
    if over:
        print(f"  server overhead above the AI time: median {statistics.median(over):.2f}s, p90 {p90:.2f}s, max {over[-1]:.2f}s")
    passed = not bad and over and over[-1] <= MAX_OVERHEAD_S
    print("PASS" if passed else "FAIL", f"(every request 200 and overhead <= {MAX_OVERHEAD_S}s)")
    return 0 if passed else 1


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    sys.exit(main(int(a[0]) if a else 20, int(a[1]) if len(a) > 1 else 3, "--lockstep" in sys.argv))
