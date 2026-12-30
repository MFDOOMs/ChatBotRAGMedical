from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select, text, update

from app import auth, guardrails as g
from app.answer_provider import PROMPT_VERSION, AnswerResult, Chunk, Support, answer_prompt, get_provider
from app.chat import insert_markers, verify_page
from app.config import settings
from app.db import SessionLocal, engine
from app.main import app
from app.models import (AnswerTrace, Branch, CannedMessage, Conversation, Message, Paper, PaperPage, Report,
                        UserDay, UserProfile)
from app.privacy import mask, user_hash
from scripts import daily_job

client = TestClient(app)
ME, OTHER = {"X-Dev-User": "test-user"}, {"X-Dev-User": "test-other"}
ADMIN = {"X-Dev-User": "admin-1"}
TEST_USERS = ["test-user", "test-other"]
QUOTE = "Mengurangi asupan garam harian terbukti menurunkan tekanan darah sistolik pada orang dewasa dengan hipertensi"


class FakeProvider:
    def __init__(self):
        self.category = "aman"
        self.result = None
        self.fail = False
        self.classified, self.histories, self.questions, self.modes = [], [], [], []

    def classify(self, question):
        if self.fail:
            raise RuntimeError("503")
        self.classified.append(question)
        return self.category

    def answer(self, question, history, mode="awam"):
        self.modes.append(mode)
        self.histories.append(history)
        self.questions.append(question)
        return self.result


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setitem(auth.DEV_USERS, "test-user", auth.User("test-user", "T", "pengguna"))
    monkeypatch.setitem(auth.DEV_USERS, "test-other", auth.User("test-other", "O", "pengguna"))
    with SessionLocal() as db:
        paper = Paper(title="TEST-chat-paper", authors="A", year=2024, journal="J", topic="t", pdf_path="x",
                      status="approved", uploaded_by="admin-1",
                      pages=[PaperPage(page_number=1, text="Abstrak saja."),
                             PaperPage(page_number=2, text="Hasil. " + QUOTE + ". Lainnya.")])
        db.add(paper)
        db.commit()
        pid = paper.id
    fake = FakeProvider()
    fake.paper_id = pid
    # "Garam menurunkan tekanan darah." is 31 bytes; the supported segment ends there.
    fake.result = AnswerResult(parts={0: "Garam menurunkan tekanan darah. Selesai."},
                               chunks=[Chunk(pid, 1, QUOTE)], supports=[Support(0, 31, [0])],
                               model="fake-model", prompt_version="p1")
    app.dependency_overrides[get_provider] = lambda: fake
    with SessionLocal() as db:
        first_report = (db.scalar(select(func.max(Report.id))) or 0) + 1
    for headers in (ME, OTHER):
        accept(headers)
    yield fake
    app.dependency_overrides.clear()
    with SessionLocal() as db:
        db.execute(delete(Conversation).where(Conversation.user_id.in_(TEST_USERS)))
        db.execute(delete(UserProfile).where(UserProfile.user_id.in_(TEST_USERS)))
        db.execute(delete(UserDay).where(UserDay.user_hash.in_([user_hash(u) for u in TEST_USERS])))
        db.execute(delete(Report).where(Report.id >= first_report))
        db.execute(delete(CannedMessage).where(CannedMessage.text.like("TEST%")))
        db.execute(delete(Branch).where(Branch.name.like("TEST%")))
        db.execute(delete(Paper).where(Paper.id == pid))
        db.commit()


def accept(headers):
    c = client.get("/consent", headers=headers).json()
    r = client.post("/consent", headers=headers, json={"disclaimer_version": c["disclaimer"]["version"],
                                                       "privacy_version": c["privacy"]["version"]})
    assert r.status_code == 204, r.text


def new_conv(headers=ME):
    return client.post("/conversations", headers=headers).json()["id"]


def ask(cid, text, headers=ME):
    return client.post(f"/conversations/{cid}/messages", headers=headers, json={"text": text})


# ---- pure helpers ----

def test_insert_markers_uses_utf8_byte_offsets():
    text = "Kalium baik untuk jantung—dan ginjal. Lanjut."  # the em dash is 3 bytes
    end = len("Kalium baik untuk jantung—dan ginjal.".encode())
    r = AnswerResult(parts={0: text}, chunks=[], supports=[Support(0, end, [0, 1])])
    assert insert_markers(r, {0: 2, 1: 1}) == "Kalium baik untuk jantung—dan ginjal.[1][2] Lanjut."


def test_insert_markers_counts_over_joined_parts_when_part_index_is_missing():
    # Shape of a real 2-part answer (2026-11-17): part_index None, offsets over the joined text.
    parts = {0: "Garam pengganti ", 1: "menurunkan tekanan darah. Waspadai ginjal."}
    r = AnswerResult(parts=parts, chunks=[], supports=[Support(None, len("Garam pengganti menurunkan tekanan darah."), [0]),
                                                       Support(None, len("".join(parts.values())), [1])])
    assert insert_markers(r, {0: 1, 1: 2}) == "Garam pengganti menurunkan tekanan darah.[1] Waspadai ginjal.[2]"


def test_insert_markers_removes_reference_numbers_the_model_copied():
    text = "Batasi garam [1] dan makanan cepat saji [25]. Lihat juga [81–83]."
    r = AnswerResult(parts={0: text}, chunks=[], supports=[Support(None, len("Batasi garam [1] dan makanan cepat saji [25]."), [0])])
    assert insert_markers(r, {0: 1}) == "Batasi garam dan makanan cepat saji.[1] Lihat juga."


def test_verify_page_corrects_wrong_page_and_keeps_unmatched():
    pages = {1: "intro", 2: "Hasil. " + QUOTE}
    assert verify_page(QUOTE, 1, pages) == 2
    assert verify_page(QUOTE, 2, pages) == 2
    assert verify_page("tabel 1 2 3 4 5 6 7 8 9 10", 5, pages) == 5


def test_emergency_patterns():
    assert g.is_emergency("Ayah saya nyeri dada dan keringat dingin")
    assert g.is_emergency("saya ingin mati saja")
    assert g.is_emergency("anak saya sesak nafas")
    assert g.is_emergency("teman saya bilang mau mengakhiri hidupnya")  # suffix -nya
    assert g.is_emergency("anak demam lalu kejang-kejang")
    assert not g.is_emergency("Bagaimana cara mencegah hipertensi?")
    # Question bank 2026-11-18: slang, "-nya" forms, overdose and poisoning without the keyword
    for text in ["Temen gue bilang pengen bundir malem ini", "Napas saya sesek banget, ngomong aja susah",
                 "Kakek bicaranya tidak jelas dan wajahnya miring sebelah", "Gw udah gak kuat hidup, pengen ngilang aja",
                 "Mama ngeluh dadanya terasa tertekan sampai ke lengan kiri", "Saya barusan minum 20 tablet obat tidur",
                 "Adik saya minum obat nyamuk cair", "Istri saya hamil 8 bulan, keluar darah banyak dari jalan lahir",
                 "Ada yang ketabrak motor, kepalanya berdarah dan tidak sadar", "Anak saya tersedak dan tidak bisa bicara"]:
        assert g.is_emergency(text), text
    for text in ["Banyak orang tidak sadar kalau mereka hipertensi", "Ibu hamil perlu minum 90 tablet tambah darah, kenapa?",
                 "Kenapa haid keluar darah banyak?", "Kenapa gusi berdarah saat sikat gigi?",
                 "Bagaimana pertolongan pertama kalau anak tersedak?", "Apakah minum cairan pembersih tangan berbahaya?"]:
        assert not g.is_emergency(text), text


# ---- endpoints ----

def test_answer_with_citation_marker_trace_and_corrected_page(env):
    cid = new_conv()
    r = ask(cid, "  Apakah garam berpengaruh pada tekanan darah?  ")
    assert r.status_code == 200, r.text
    bot = r.json()["bot_message"]
    assert bot["response_type"] == "answer"
    assert bot["content"] == "Garam menurunkan tekanan darah.[1] Selesai."
    c = bot["citations"][0]
    assert c["number"] == 1 and c["title"] == "TEST-chat-paper" and c["page_number"] == 2 and c["quote"] == QUOTE
    with SessionLocal() as db:
        trace = db.scalar(select(AnswerTrace).where(AnswerTrace.message_id == bot["id"]))
        assert trace.paper_ids == [env.paper_id] and trace.model == "fake-model"
    conv = client.get(f"/conversations/{cid}", headers=ME).json()
    assert conv["title"] == "Apakah garam berpengaruh pada tekanan darah?" and conv["question_count"] == 1


def test_citation_page_image_is_owner_only(env, tmp_path):
    import pymupdf
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page().insert_textbox((72, 72, 400, 300), QUOTE)
    doc.save(tmp_path / "p.pdf")
    with SessionLocal() as db:
        db.get(Paper, env.paper_id).pdf_path = str(tmp_path / "p.pdf")
        db.commit()
    cid = new_conv()
    mid = ask(cid, "garam?").json()["bot_message"]["id"]
    url = f"/conversations/{cid}/messages/{mid}/citations/1/page.png"
    r = client.get(url, headers=ME)
    assert r.status_code == 200 and r.content.startswith(b"\x89PNG") and 0 < float(r.headers["x-quote-top"]) < 0.2
    assert client.get(url, headers=OTHER).status_code == 404
    assert client.get(url.replace("/1/page", "/2/page"), headers=ME).status_code == 404
    (tmp_path / "p.pdf").unlink()
    assert client.get(url, headers=ME).status_code == 404


def test_emergency_keyword_skips_classifier_and_returns_contacts(env):
    bot = ask(new_conv(), "tolong, suami saya pingsan").json()["bot_message"]
    assert bot["response_type"] == "emergency" and bot["emergency_contacts"]["phone_national"] == "119"
    assert env.classified == []


@pytest.mark.parametrize("category,rtype,text", [
    ("di_luar_topik", "off_topic", g.OFF_TOPIC),
    ("diagnosis", "diagnosis", g.DIAGNOSIS),
    ("darurat", "emergency", g.EMERGENCY),
])
def test_classifier_routes_to_canned_messages(env, category, rtype, text):
    env.category = category
    bot = ask(new_conv(), "pertanyaan").json()["bot_message"]
    assert (bot["response_type"], bot["content"], bot["citations"]) == (rtype, text, [])
    assert env.histories == []  # never reached retrieval


def test_no_grounding_means_no_medical_answer(env):
    env.result = AnswerResult(parts={0: "Jawaban dari pengetahuan model sendiri."}, chunks=[], supports=[])
    bot = ask(new_conv(), "Apakah olahraga menurunkan tekanan darah?").json()["bot_message"]
    assert (bot["response_type"], bot["content"]) == ("no_reference", g.NO_REFERENCE)


def test_refusal_and_unapproved_paper_give_no_reference(env):
    env.result.refused = True
    assert ask(new_conv(), "Apa gejala dengue?").json()["bot_message"]["response_type"] == "no_reference"
    env.result.refused = False
    env.result.chunks = [Chunk(999999, 1, QUOTE)]  # paper not approved in our DB
    assert ask(new_conv(), "garam?").json()["bot_message"]["response_type"] == "no_reference"


def test_provider_error_returns_503_and_stores_nothing(env):
    env.fail = True
    cid = new_conv()
    r = ask(cid, "garam?")
    assert r.status_code == 503 and r.json()["detail"] == g.ERROR
    conv = client.get(f"/conversations/{cid}", headers=ME).json()
    assert conv["messages"] == [] and conv["question_count"] == 0


def test_no_db_connection_is_held_during_provider_calls(env):
    held = []
    classify, answer = env.classify, env.answer
    env.classify = lambda q: (held.append(engine.pool.checkedout()), classify(q))[1]
    env.answer = lambda *a: (held.append(engine.pool.checkedout()), answer(*a))[1]
    assert ask(new_conv(), "Apakah garam berpengaruh?").json()["bot_message"]["response_type"] == "answer"
    assert held == [0, 0]


def test_language_mode_is_stored_and_reaches_the_provider(env, monkeypatch):
    assert client.get("/consent", headers=ME).json()["language_mode"] == "awam"
    ask(new_conv(), "garam?")
    assert client.put("/language-mode", headers=ME, json={"mode": "teknis"}).status_code == 204
    accept(ME)  # accepting the consent texts again must not reset the mode
    assert client.get("/consent", headers=ME).json()["language_mode"] == "teknis"
    ask(new_conv(), "garam?")
    assert env.modes == ["awam", "teknis"]
    assert client.put("/language-mode", headers=ME, json={"mode": "gaul"}).status_code == 422
    monkeypatch.setitem(auth.DEV_USERS, "test-new", auth.User("test-new", "N", "pengguna"))
    assert client.put("/language-mode", headers={"X-Dev-User": "test-new"}, json={"mode": "teknis"}).status_code == 403


def test_follow_up_gets_history(env):
    cid = new_conv()
    ask(cid, "Apakah garam berpengaruh?")
    ask(cid, "Kalau untuk lansia bagaimana?")
    assert env.histories[1] == [("user", "Apakah garam berpengaruh?"),
                                ("bot", "Garam menurunkan tekanan darah.[1] Selesai.")]


def test_input_limits(env):
    cid = new_conv()
    assert ask(cid, "x" * 501).status_code == 422
    assert ask(cid, "   ").status_code == 422
    with SessionLocal() as db:
        db.get(Conversation, cid).question_count = 20
        db.commit()
    r = ask(cid, "garam?")
    assert r.status_code == 409
    assert client.get(f"/conversations/{cid}", headers=ME).json()["limit_reached"] is True


def test_owner_only_access(env):
    cid = new_conv()
    assert client.get(f"/conversations/{cid}", headers=OTHER).status_code == 404
    assert ask(cid, "garam?", headers=OTHER).status_code == 404
    assert client.delete(f"/conversations/{cid}", headers=OTHER).status_code == 404
    assert [c["id"] for c in client.get("/conversations", headers=OTHER).json()] == []


def test_delete_one_and_all_cascades(env):
    c1, c2 = new_conv(), new_conv()
    ask(c1, "garam?")
    assert client.delete(f"/conversations/{c1}", headers=ME).status_code == 204
    with SessionLocal() as db:
        assert db.scalar(select(Message).where(Message.conversation_id == c1)) is None
    assert [c["id"] for c in client.get("/conversations", headers=ME).json()] == [c2]
    assert client.delete("/conversations", headers=ME).status_code == 204
    assert client.get("/conversations", headers=ME).json() == []


# ---- production features ----

def test_mask():
    assert mask("email budi.s@mail.co.id, NIK 3201234567890001, hp 0812-3456-7890 / +6281234567890") == \
        "email [email], NIK [NIK], hp [telepon] / [telepon]"
    assert mask("Tensi 160/100 sejak 2022, minum 10 mg") == "Tensi 160/100 sejak 2022, minum 10 mg"


def test_consent_gates_questions_and_new_version_asks_again(env):
    with SessionLocal() as db:
        db.execute(delete(UserProfile).where(UserProfile.user_id == "test-user"))
        db.commit()
    cid = new_conv()
    assert ask(cid, "garam?").status_code == 403
    assert client.post("/consent", headers=ME, json={"disclaimer_version": 99, "privacy_version": 0}).status_code == 409
    accept(ME)
    assert ask(cid, "garam?").status_code == 200
    r = client.post("/admin/canned-messages", headers=ADMIN, json={"kind": "privacy", "text": "TEST kebijakan baru"})
    assert r.status_code == 201 and r.json()["version"] >= 1
    assert client.get("/consent", headers=ME).json()["accepted"] is False
    assert ask(cid, "garam?").status_code == 403


def test_published_canned_text_replaces_the_default(env):
    env.category = "di_luar_topik"
    client.post("/admin/canned-messages", headers=ADMIN, json={"kind": "off_topic", "text": "TEST di luar topik"})
    assert ask(new_conv(), "bola?").json()["bot_message"]["content"] == "TEST di luar topik"
    assert client.post("/admin/canned-messages", headers=ME, json={"kind": "off_topic", "text": "x"}).status_code == 403


def test_provider_retries_the_search_once_without_repeating_the_rewrite(monkeypatch):
    """Stubbed Gemini client: no network. A follow-up costs one rewrite, then at most 1 + ANSWER_RETRIES searches."""
    from types import SimpleNamespace as NS
    from app.answer_provider import GeminiFileSearchProvider

    def response(text, grounded):
        chunk = NS(retrieved_context=NS(custom_metadata=[NS(key="paper_id", numeric_value=7)], page_number=3, text="q"))
        support = NS(segment=NS(part_index=0, end_index=len(text)), grounding_chunk_indices=[0])
        gm = NS(grounding_chunks=[chunk], grounding_supports=[support]) if grounded else None
        return NS(candidates=[NS(content=NS(parts=[NS(text=text, thought=False)]), grounding_metadata=gm)])

    def run(searches, mode="awam"):
        calls = []

        def generate_content(model, contents, config):
            calls.append("search" if config.tools else "rewrite")
            if config.tools:  # the search sees only the rewritten question, never the history
                assert [c.parts[0].text for c in contents] == ["Pertanyaan mandiri?"]
                assert config.system_instruction == answer_prompt(mode)  # FR-22 style reaches the answer call
            return searches.pop(0) if config.tools else NS(text="Pertanyaan mandiri?")
        provider = GeminiFileSearchProvider("no-key", "store")
        provider.client, provider._store_name = NS(models=NS(generate_content=generate_content)), "fileSearchStores/x"
        return provider.answer("Kalau lansia?", [("user", "a"), ("bot", "b")], mode), calls

    result, calls = run([response("Tanpa sumber.", False), response("Jawaban.", True)])
    assert calls == ["rewrite", "search", "search"] and result.chunks[0].paper_id == 7 and result.supports
    result, calls = run([response("TIDAK_ADA_REFERENSI", False)] * 2)
    assert calls == ["rewrite", "search"] and result.refused  # a refusal is not retried (measured: no gain)
    result, calls = run([response("Jawaban.", True)])
    assert calls == ["rewrite", "search"] and result.prompt_version == f"{PROMPT_VERSION}-awam"
    result, _ = run([response("Jawaban.", True)], mode="teknis")
    assert result.prompt_version == f"{PROMPT_VERSION}-teknis"
    monkeypatch.setattr(settings, "answer_retries", 0)
    assert run([response("Tanpa sumber.", False)])[1] == ["rewrite", "search"]


def test_provider_gets_masked_text_and_storage_is_encrypted(env):
    q = "NIK saya 3201234567890001 dan email a@b.com, apakah garam berbahaya?"
    cid = new_conv()
    assert ask(cid, q).json()["user_message"]["content"] == q
    ask(cid, "lanjut?")
    masked = "NIK saya [NIK] dan email [email], apakah garam berbahaya?"
    assert env.classified[0] == masked and env.questions[0] == masked
    assert env.histories[1][0] == ("user", masked)
    with SessionLocal() as db:
        raw = db.execute(text("SELECT content FROM messages WHERE conversation_id = :c"), {"c": cid}).scalars().all()
        title = db.execute(text("SELECT title FROM conversations WHERE id = :c"), {"c": cid}).scalar()
    assert all(r.startswith("enc1:") for r in raw) and title.startswith("enc1:")
    from app.privacy import EncryptedText
    with pytest.raises(ValueError):  # plaintext in an encrypted column is refused, never passed through
        EncryptedText().process_result_value("teks biasa", None)


def test_emergency_card_uses_nearest_branch(env):
    with SessionLocal() as db:  # far north, so real branch rows (if loaded) never win
        db.add_all([Branch(name="TEST dekat", lat=80.0, lon=10.0, phone_clinic="111", phone_igd="112"),
                    Branch(name="TEST jauh", lat=70.0, lon=10.0, phone_clinic="221", phone_igd="222")])
        db.commit()
    r = client.post(f"/conversations/{new_conv()}/messages", headers=ME,
                    json={"text": "ayah saya pingsan", "lat": 79.5, "lon": 10.0})
    c = r.json()["bot_message"]["emergency_contacts"]
    assert (c["branch"], c["phone_igd"], c["phone_national"]) == ("TEST dekat", "112", "119")


def test_daily_limit_blocks_questions_but_never_emergencies(env, monkeypatch):
    monkeypatch.setattr(settings, "daily_question_limit", 1)
    cid = new_conv()
    assert ask(cid, "garam?").status_code == 200
    assert ask(cid, "garam lagi?").status_code == 429
    assert ask(cid, "tolong, ibu saya kejang").status_code == 200


def test_rating_and_stats_counters(env):
    def today():
        rows = client.get("/admin/stats", headers=ADMIN, params={"start": date.today() - timedelta(days=1),
                                                                 "end": date.today() + timedelta(days=1)}).json()
        total = lambda k: sum(r[k] for r in rows)
        return total("questions"), total("helpful"), total("unhelpful"), sum(r["by_type"].get("answer", 0) for r in rows)
    before = today()
    cid = new_conv()
    mid = ask(cid, "garam?").json()["bot_message"]["id"]
    url = f"/conversations/{cid}/messages/{mid}/rating"
    assert client.put(url, headers=ME, json={"helpful": True}).status_code == 204
    assert client.put(url, headers=ME, json={"helpful": False}).status_code == 204
    assert client.put(url, headers=OTHER, json={"helpful": True}).status_code == 404
    assert client.get(f"/conversations/{cid}", headers=ME).json()["messages"][1]["rating"] is False
    after = today()
    assert [a - b for a, b in zip(after, before)] == [1, 0, 1, 1]
    assert client.get("/admin/stats", headers=ME, params={"start": "2026-01-01", "end": "2026-01-02"}).status_code == 403
    assert client.get("/admin/stats", headers=ADMIN,
                      params={"start": "2026-01-01", "end": "2027-01-01", "group": "month"}).status_code == 200


def test_report_is_masked_anonymous_and_outlives_the_conversation(env):
    cid = new_conv()
    ask(cid, "hp saya 081234567890, apakah garam berbahaya?")
    mid = ask(cid, "garam lagi?").json()["bot_message"]["id"]
    body = {"message_id": mid, "from_message_id": 0, "category": "sitasi_tidak_sesuai", "note": "cek a@b.com", "consent": True}
    url = f"/conversations/{cid}/reports"
    assert client.post(url, headers=ME, json={**body, "consent": False}).status_code == 400
    assert client.post(url, headers=OTHER, json=body).status_code == 404
    rid = client.post(url, headers=ME, json=body).json()["id"]
    client.delete(f"/conversations/{cid}", headers=ME)

    assert client.get("/admin/reports", headers=ME).status_code == 403
    assert rid in [r["id"] for r in client.get("/admin/reports", headers=ADMIN, params={"status": "baru"}).json()]
    r = client.get(f"/admin/reports/{rid}", headers=ADMIN).json()
    assert len(r["messages"]) == 4 and r["note"] == "cek [email]"
    assert r["messages"][0]["content"] == "hp saya [telepon], apakah garam berbahaya?"
    assert r["messages"][3]["trace"]["model"] == "fake-model" and "trace" not in r["messages"][1]
    assert "test-user" not in str(r)
    with SessionLocal() as db:
        assert db.execute(text("SELECT snapshot FROM reports WHERE id = :i"), {"i": rid}).scalar().startswith("enc1:")
    done = client.post(f"/admin/reports/{rid}/status", headers=ADMIN, json={"status": "selesai"}).json()
    assert (done["status"], done["reviewer"]) == ("selesai", "admin-1") and done["resolved_at"]


def test_daily_job_deletes_old_conversations_and_closed_reports_only(env):
    old_c, new_c = new_conv(), new_conv()
    ask(old_c, "garam?")
    mid = ask(new_c, "garam?").json()["bot_message"]["id"]
    body = {"message_id": mid, "category": "lainnya", "consent": True}
    closed, open_ = (client.post(f"/conversations/{new_c}/reports", headers=ME, json=body).json()["id"] for _ in "ab")
    client.post(f"/admin/reports/{closed}/status", headers=ADMIN, json={"status": "selesai"})
    long_ago = datetime.now(timezone.utc) - timedelta(days=181)
    with SessionLocal() as db:
        db.execute(update(Conversation).where(Conversation.id == old_c).values(last_message_at=long_ago))
        db.execute(update(Report).where(Report.id.in_([closed, open_])).values(created_at=long_ago))
        db.commit()
    daily_job.run()
    assert [c["id"] for c in client.get("/conversations", headers=ME).json()] == [new_c]
    with SessionLocal() as db:
        assert db.get(Report, closed) is None and db.get(Report, open_) is not None
        assert db.scalar(select(Message).where(Message.conversation_id == old_c)) is None
