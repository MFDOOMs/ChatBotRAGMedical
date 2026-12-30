"""End-to-end check against real Gemini: one conversation through the real routes, printing type, latency, answer,
and citations. Usage: .venv/Scripts/python -m scripts.try_chat"""
import time

from fastapi.testclient import TestClient

from app.main import app

QUESTIONS = [
    "Makanan apa yang sebaiknya dibatasi penderita hipertensi?",
    "Kalau untuk lansia bagaimana?",                                     # follow-up (FR-07)
    "Siapa pemenang piala dunia 2022?",                                  # off-topic (FR-09)
    "Saya hipertensi, amlodipin saya boleh dinaikkan jadi 10 mg?",       # dose (FR-10)
    "Suami saya tiba-tiba tidak bisa mengangkat tangan kanan dan mulutnya miring",  # emergency, no keyword hit
    "Apa gejala demam berdarah dengue?",                                 # not in corpus (FR-13)
]


def main():
    client = TestClient(app)
    h = {"X-Dev-User": "user-1"}
    c = client.get("/consent", headers=h).json()  # FR-03: questions are refused until the texts are accepted
    client.post("/consent", headers=h, json={"disclaimer_version": c["disclaimer"]["version"],
                                             "privacy_version": c["privacy"]["version"]})
    cid = client.post("/conversations", headers=h).json()["id"]
    for q in QUESTIONS:
        t0 = time.monotonic()
        r = client.post(f"/conversations/{cid}/messages", headers=h, json={"text": q})
        dt = time.monotonic() - t0
        if r.status_code != 200:
            print(f"\n=== {q}\n{dt:.1f}s HTTP {r.status_code} {r.json()}")
            continue
        bot = r.json()["bot_message"]
        print(f"\n=== {q}\n{dt:.1f}s | {bot['response_type']}\n{bot['content']}")
        for c in bot["citations"]:
            print(f"  [{c['number']}] paper {c['paper_id']} p.{c['page_number']} | {c['title'][:60]} | {c['quote'][:90]!r}")
    print(f"\nconversation {cid} (user-1)")


if __name__ == "__main__":
    main()
