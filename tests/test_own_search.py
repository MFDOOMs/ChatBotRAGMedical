"""The built-in search and its claim checks. Gemini is replaced by canned responses: no network."""
import pymupdf
import pytest
from sqlalchemy import delete, select

from app import own_search as own
from app.db import SessionLocal
from app.models import Paper, PaperChunk
from app.pdf_text import find_quote, page_png, passages, quote_rects

GOOD = "Combined aerobic and resistance exercise lowered systolic blood pressure by 5.2 mmHg in adults with hypertension."
OTHER = "Salt substitutes with potassium can be risky for people whose kidneys do not clear potassium well enough."


def make_pdf(path, *pages):
    doc = pymupdf.open()
    for blocks in pages:
        page = doc.new_page()
        for i, block in enumerate(blocks):
            page.insert_textbox((72, 72 + i * 130, 400, 200 + i * 130), block, fontsize=11)
    doc.save(path)
    return str(path)


def claim(text="Latihan gabungan menurunkan tekanan darah sistolik 5,2 mmHg.", quote=GOOD, source=1, kind="answer"):
    return own._Claim(text=text, source=source, quote=quote, kind=kind)


def test_passages_keep_pages_apart_and_stop_at_the_references(tmp_path):
    pdf = make_pdf(tmp_path / "p.pdf", [GOOD + " " + GOOD, "Page 1 of 9"], [OTHER + " " + OTHER],
                   ["References", "1. Smith A. " + GOOD + " " + GOOD])
    assert [(n, t.split()[0]) for n, t in passages(pdf)] == [(1, "Combined"), (2, "Salt")]


def test_reference_entries_without_a_heading_are_skipped(tmp_path):
    entries = "Smith A, Jones B. A trial of salt and pressure in adults. Lancet. 2021;16:100. Lee C. Another trial of salt. BMJ. 2019;4:22-30 and more words"
    assert [t[:4] for _, t in passages(make_pdf(tmp_path / "p.pdf", [GOOD + " " + GOOD, entries]))] == ["Comb"]


def test_quote_is_found_across_line_breaks_and_marked(tmp_path):
    pdf = make_pdf(tmp_path / "p.pdf", [OTHER, GOOD])
    with pymupdf.open(pdf) as doc:
        assert len(quote_rects(doc[0], GOOD)) >= 2  # wraps, so one box per line
        assert quote_rects(doc[0], "This sentence is not on the page at all") == []
    marked, top = page_png(pdf, 1, GOOD)
    assert pymupdf.Pixmap(page_png(pdf, 1, GOOD, crop=True)[0]).width < pymupdf.Pixmap(marked).width
    assert marked.startswith(b"\x89PNG") and marked != page_png(pdf, 1, None)[0] and 0.2 < top < 0.35


def test_reject_reason():
    sources = [PaperChunk(text=f"Results. {GOOD} More text.")]
    assert own.reject_reason(claim(), sources) is None  # 5,2 in Indonesian is 5.2 in the paper
    assert "not in the paper" in own.reject_reason(claim(quote=GOOD.replace("lowered", "raised")), sources)
    assert "number" in own.reject_reason(claim(text="Turun 7,5 mmHg."), sources)
    assert "does not exist" in own.reject_reason(claim(source=2), sources)
    sbp = "The use of salt substitutes in all trials showed a significant reduction in SBP compared to controls."
    both = claim(text="Angka atas dan angka bawah turun.", quote=sbp)
    assert "diastolic" in own.reject_reason(both, [PaperChunk(text=sbp)])
    assert own.reject_reason(claim(text="Angka atas turun.", quote=sbp), [PaperChunk(text=sbp)]) is None
    assert "not in the paper" in own.reject_reason(claim(quote="by 5.2 mmHg"), sources)  # too short to prove anything


def test_quote_becomes_the_papers_own_words():
    passage = "Intro [2]. Diets were linked to it, including low fruit intake [19\u201321], fatty foods [22, 23] and sugar [26]. Next one."
    c = claim(text="Makanan berlemak berkaitan.", quote="diets were linked to it, including low fruit intake, fatty foods and sugar.")
    assert own.reject_reason(c, [PaperChunk(text=passage)]) is None
    assert c.quote == "Diets were linked to it, including low fruit intake [19\u201321], fatty foods [22, 23] and sugar [26]."
    assert find_quote("linked to it, including fatty foods", passage) is None  # words may not be skipped


def test_merge_prefers_agreement_between_lists():
    assert own.merge([[1, 2, 3], [9, 2, 8]], 2)[0] == 2


@pytest.fixture
def corpus(monkeypatch):
    """One approved paper with two passages. Vectors: the first axis is exercise, the second is salt."""
    unit = lambda axis: [1.0 if i == axis else 0.0 for i in range(own.DIMENSIONS)]
    with SessionLocal() as db:
        paper = Paper(title="TEST-own", authors="A", year=2024, journal="J", topic="t", pdf_path="x", status="approved",
                      uploaded_by="admin-1", filesearch_doc_id="own-test")
        db.add(paper)
        db.flush()
        db.add_all([PaperChunk(paper_id=paper.id, doc_id="own-test", page_number=3, text=GOOD, embedding=unit(0)),
                    PaperChunk(paper_id=paper.id, doc_id="own-test", page_number=4, text=OTHER, embedding=unit(1)),
                    PaperChunk(paper_id=paper.id, doc_id="own-old", page_number=9, text=GOOD, embedding=unit(0))])
        db.commit()
        pid = paper.id
    provider = own.OwnSearchProvider("no-key")
    provider.paper_id, provider.calls = pid, []
    provider.replies = {"plan": own._Plan(question="Olahraga apa?", queries=["exercise", "salt risk"], keywords=["exercise"])}
    monkeypatch.setattr(provider, "_embed", lambda texts, task: [unit(0), unit(1)][:len(texts)])

    def fake_json(call, model, prompt, contents, schema, timeout_ms=0):
        provider.calls.append(call)
        reply = provider.replies[call]
        return (reply(contents) if callable(reply) else reply), "fake"
    monkeypatch.setattr(provider, "_json", fake_json)
    monkeypatch.setattr(provider, "_off_page", lambda claim, sources: None)  # these papers have no PDF
    yield provider
    with SessionLocal() as db:
        db.execute(delete(Paper).where(Paper.title == "TEST-own"))
        db.commit()


def test_search_uses_only_the_current_index_of_approved_papers(corpus):
    mine = lambda: [c.page_number for c in corpus.search(corpus.replies["plan"]) if c.paper_id == corpus.paper_id]
    assert sorted(mine()) == [3, 4]  # page 9 belongs to an older index
    with SessionLocal() as db:
        db.get(Paper, corpus.paper_id).status = "inactive"
        db.commit()
    assert mine() == []


def test_a_quote_stitched_from_two_places_is_cut(corpus, tmp_path):
    with SessionLocal() as db:
        db.get(Paper, corpus.paper_id).pdf_path = make_pdf(tmp_path / "p.pdf", [GOOD, "a table cell", OTHER])
        db.commit()
    source = [PaperChunk(paper_id=corpus.paper_id, page_number=1, text=f"{GOOD} {OTHER}")]
    off_page = lambda quote: own.OwnSearchProvider._off_page(corpus, claim(quote=quote), source)
    assert off_page(GOOD) is None and "one piece" in off_page(f"{GOOD} {OTHER}")


def test_only_claims_that_pass_every_check_reach_the_answer(corpus, monkeypatch):
    sources = [PaperChunk(paper_id=1, page_number=3, text=GOOD), PaperChunk(paper_id=2, page_number=4, text=OTHER)]
    monkeypatch.setattr(corpus, "search", lambda plan: sources)
    corpus.replies["answer"] = own._Draft(covered=True, claims=[
        claim(), claim(text="Garam kalium berisiko untuk orang dengan gangguan ginjal.", quote=OTHER, source=2, kind="warning"),
        claim(text="Latihan gabungan meningkatkan tekanan darah."), claim(quote="An invented sentence that no paper contains.")])
    corpus.replies["check"] = [own._Verdict(item=1, reason="", verdict="supported", answers_question=True), own._Verdict(item=2, reason="", verdict="supported", answers_question=True),
                               own._Verdict(item=3, reason="opposite direction", verdict="contradicted", answers_question=True)]
    r = corpus.answer("Olahraga apa?", [])
    assert "meningkatkan" not in r.parts[0] and [(c.paper_id, c.page) for c in r.chunks] == [(1, 3), (2, 4)]
    assert [c["kept"] for c in r.checks] == [True, True, False, False] and "opposite" in r.checks[2]["reason"]
    from app.chat import insert_markers
    assert insert_markers(r, {0: 1, 1: 2}) == ("Latihan gabungan menurunkan tekanan darah sistolik 5,2 mmHg.[1]\n\n"
                                               "* **Perhatian:** Garam kalium berisiko untuk orang dengan gangguan ginjal.[2]")


def test_an_answer_that_lost_its_warning_is_redrafted_then_refused(corpus, monkeypatch):
    monkeypatch.setattr(corpus, "search", lambda plan: [PaperChunk(paper_id=1, page_number=3, text=GOOD),
                                                        PaperChunk(paper_id=2, page_number=4, text=OTHER)])
    warning = claim(text="Berisiko untuk gangguan ginjal.", quote=OTHER, source=2, kind="warning")
    drafts, seen = [], []
    corpus.replies["answer"] = lambda contents: (seen.append(contents), drafts.pop(0))[1]
    ok = [own._Verdict(item=i, reason="", verdict="supported", answers_question=True) for i in (1, 2)]
    bad = [ok[0], own._Verdict(item=2, reason="too strong", verdict="unsupported", answers_question=True)]
    checks = []
    corpus.replies["check"] = lambda contents: checks.pop(0)

    drafts[:], checks[:] = [own._Draft(covered=True, claims=[claim(), warning.model_copy()]) for _ in "ab"], [bad, ok]
    r = corpus.answer("Aman?", [])
    assert not r.refused and "**Perhatian:**" in r.parts[0] and "too strong" in seen[1]
    assert len(r.chunks) == 2  # the redraft replaces the first draft, it does not repeat it
    drafts[:], checks[:] = [own._Draft(covered=True, claims=[claim(), warning.model_copy()]) for _ in "ab"], [bad, bad]
    assert corpus.answer("Aman?", []).refused
    # True statements that never answer the question are not an answer either.
    drafts[:] = [own._Draft(covered=True, claims=[claim()]) for _ in "ab"]
    checks[:] = [[own._Verdict(item=1, reason="", verdict="supported", answers_question=False)]] * 2
    assert corpus.answer("Aman?", []).refused


def test_nothing_verified_means_no_answer(corpus):
    corpus.replies["answer"] = own._Draft(covered=True, claims=[claim(quote="An invented sentence that no paper contains.")])
    r = corpus.answer("Olahraga apa?", [])
    assert r.refused and corpus.calls.count("answer") == 2  # one more try, then the no-reference message
    corpus.replies["answer"] = own._Draft(covered=False, claims=[])
    corpus.calls.clear()
    assert corpus.answer("Dengue?", []).refused and corpus.calls == ["plan", "answer"]


def test_a_claim_the_checker_skipped_is_not_shown(corpus):
    source = {}

    def draft(contents):
        source["n"] = next(i for i in range(1, 11) if f"Passage {i}\n{GOOD}" in contents)
        return own._Draft(covered=True, claims=[claim(source=source["n"])])
    corpus.replies.update(answer=draft, check=[])
    r = corpus.answer("Olahraga apa?", [])
    assert r.refused and r.checks[0]["reason"] == "not checked"


def test_index_and_remove(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "_embed", lambda texts, task: [[1.0] + [0.0] * (own.DIMENSIONS - 1)] * len(texts))
    doc_id = corpus.index_paper(corpus.paper_id, make_pdf(tmp_path / "p.pdf", [GOOD + " " + GOOD]))
    count = lambda: len(SessionLocal().scalars(select(PaperChunk.id).where(PaperChunk.doc_id == doc_id)).all())
    assert count() == 1
    corpus.remove_paper(doc_id)
    assert count() == 0


def test_fallback_model_is_used_once_when_the_first_is_overloaded():
    from types import SimpleNamespace as NS
    from google.genai import errors
    from app.config import settings
    provider, used = own.OwnSearchProvider("no-key"), []

    def generate(model, contents, config):
        used.append(model)
        if model != settings.fallback_model:
            raise errors.ServerError(503, {"error": {"message": "busy"}})
        return NS(parsed="ok")
    provider.client = NS(models=NS(generate_content=generate))
    assert provider._json("plan", "main-model", "p", "c", own._Plan) == ("ok", settings.fallback_model)
    assert used == ["main-model", settings.fallback_model]
