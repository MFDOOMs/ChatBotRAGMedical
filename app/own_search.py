"""The default answer provider: our own search over the approved papers, then an answer built claim by claim.

Every question searches (File Search let the model skip it). The model may only return claims that quote a passage,
and a claim reaches the user only if the quote is really in that passage, its numbers are in the quote, and a second
call agrees the quote says the same thing in the same direction."""
import logging
import math
import re
import time
import uuid
from typing import Literal

import pymupdf
from google.genai import errors, types
from pydantic import BaseModel, Field
from sqlalchemy import text

from app.answer_provider import AnswerResult, Chunk, GeminiClassifier, Support
from app.config import settings
from app.db import SessionLocal
from app.models import Paper, PaperChunk
from app.pdf_text import find_quote, passages, quote_rects, tokens

log = logging.getLogger(__name__)

PROMPT_VERSION = "own1"
DIMENSIONS = 768
CANDIDATES = 20   # per ranked list, before merging
PASSAGES = 10     # what the model gets to read
RRF_K = 60        # usual constant for reciprocal rank fusion

PLAN_PROMPT = """You prepare a search over English medical papers for a health education chatbot. The user writes Indonesian.
- question: the user's last message as one complete Indonesian question. Use the conversation to fill in what a follow-up leaves out. If it is already complete, copy it unchanged.
- queries: exactly 2 English search sentences. The first says what the question asks. The second asks about the risks, side effects or groups of people who should be careful with the same thing.
- keywords: 3 to 8 English words or short terms a paper on this would use."""

ANSWER_PROMPT = """You write answers for a health education chatbot. You get an Indonesian question and numbered passages from approved papers. Use only the passages, never your own knowledge.

Return covered=false and no claims if the passages do not discuss the topic of the question. If they discuss the topic but not exactly the group or situation asked about, still answer from them and say in the claim who was studied.

Otherwise return 2 to 6 claims, in reading order. The first one answers the question directly. Each claim:
- text: one sentence in Bahasa Indonesia, {style}. It must make sense on its own, to someone who cannot see the passages or the other claims (no "penelitian lain", "selain itu", "juga"). State only what the quote says, with the same direction (menurunkan or meningkatkan), the same certainty, and the same group of people. An association is not a cause: write "berkaitan dengan". "Significant" is a statistical word: write "signifikan", never "jauh" or "banyak". Do not turn a finding into advice: report it, and write "sebaiknya" only when the quote recommends something. Never mention "passage", "kutipan" or "dokumen".
- source: the number of the passage.
- quote: the sentence or two from that passage that support the text, copied exactly, in English. Copy a full sentence, not a fragment. It must report a finding or a fact: a sentence that only says what a study looked at, or what should be investigated, supports nothing. Use each quote once.
- kind: "warning" only when it says who should be careful with something the answer recommends, or what can go wrong with it. Everything else is "answer", including risk factors and statistics.

Do not repeat a point, also not in other words. Leave out points that do not help answer the question, and an isolated finding that could be read as a reason to keep a harmful habit such as smoking. If a passage says that something you recommend is risky for some people, include that as a warning. No diagnosis, prescription or drug dose."""

STYLE = {
    "awam": "in everyday words for a reader with no medical training. Say latihan beban, not latihan resistensi; "
            "explain sistolik as angka atas and diastolik as angka bawah when the quote uses them. Write mmHg as it is. Leave out mechanisms and p-values",
    "teknis": "with the correct medical terms and, where the passage has them, the study's figures",
}

FEEDBACK = """

A checker rejected parts of your previous draft:
{rejected}
Write the complete answer again. For each rejected point, either pick a quote that states it directly or say only what the quote says. Keep the direct answer first, and keep every warning you can support."""

CHECK_PROMPT = """You check a health chatbot before its answer is shown. For each numbered item you get an Indonesian claim, the English quote it cites, and the passage around the quote. Judge the claim only against the quote and its passage.
- supported: everything the claim says is in the quote. The passage may be used to see what words like "this intervention" or "these patients" refer to.
- contradicted: the claim says the opposite of the quote, for example an increase where the quote has a decrease, or the better option swapped with the worse one.
- unsupported: the claim adds something, is more certain, states a cause where the quote only reports an association, or is about another group of people. Also unsupported: the quote only says what a study examined or what needs research, not what was found.
Work out the direction of every effect in the quote before you decide. For the claim, "peningkatan" is an increase and "penurunan" is a decrease. When in doubt choose unsupported.
answers_question: true if the claim gives the user at least part of what they asked for, also when it is worded as a finding: "fast food is associated with hypertension" answers "which foods should be limited". False if it is only background, how something works in the body, or a warning about something else. A question about whether something is safe is answered by its harms or its safety, not by how well it works.
reason: at most 20 English words."""


class _Plan(BaseModel):
    question: str
    queries: list[str] = Field(min_length=1, max_length=3)
    keywords: list[str]


class _Claim(BaseModel):
    text: str
    source: int
    quote: str
    kind: Literal["answer", "warning"]


class _Draft(BaseModel):
    covered: bool
    claims: list[_Claim]


class _Verdict(BaseModel):
    item: int
    reason: str
    verdict: Literal["supported", "contradicted", "unsupported"]
    answers_question: bool


# Newest index of each approved paper only: the join drops passages of papers that were deactivated or reindexed.
_LIVE = "FROM paper_chunks c JOIN papers p ON p.id = c.paper_id AND p.status = 'approved' AND p.filesearch_doc_id = c.doc_id"
# shortcut: compares against every passage, fine to roughly 10,000 of them; move to a pgvector index after that.
_BY_MEANING = text(f"""SELECT c.id, (SELECT sum(a * b) FROM unnest(c.embedding, CAST(:q AS real[])) AS t(a, b)) AS score
    {_LIVE} ORDER BY score DESC LIMIT {CANDIDATES}""")
_BY_WORDS = text(f"""SELECT c.id {_LIVE}, websearch_to_tsquery('english', :q) query
    WHERE to_tsvector('english', c.text) @@ query
    ORDER BY ts_rank_cd(to_tsvector('english', c.text), query, 1) DESC LIMIT {CANDIDATES}""")


def merge(rankings: list[list[int]], limit: int) -> list[int]:
    """Reciprocal rank fusion: a passage near the top of several lists beats one that tops a single list."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            score[item] = score.get(item, 0) + 1 / (RRF_K + rank + 1)
    return sorted(score, key=lambda i: -score[i])[:limit]


def _numbers(s: str) -> set[str]:
    # A comma is the decimal mark in Indonesian and a point in the papers; both become a point.
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)*", s)}


# The second reader passes "both numbers fell" on a quote about one of them, so code checks it.
PRESSURES = {"systolic": (r"sistolik|angka atas|tekanan darah atas", r"systolic|\bSBP\b"),
             "diastolic": (r"diastolik|angka bawah|tekanan darah bawah", r"diastolic|\bDBP\b")}


def reject_reason(claim: _Claim, sources: list[PaperChunk]) -> str | None:
    """The checks that need no model. None means the claim can go to the second reader."""
    if not 1 <= claim.source <= len(sources):
        return "cites a passage that does not exist"
    if len(tokens(claim.quote)) < 5 or not (found := find_quote(claim.quote, sources[claim.source - 1].text)):
        return "the quote is not in the paper"
    claim.quote = found  # from here on the paper's own words, never the model's copy of them
    if missing := _numbers(claim.text) - _numbers(claim.quote):
        return f"number not in the quote: {', '.join(sorted(missing))}"
    for name, (said, quoted) in PRESSURES.items():
        if re.search(said, claim.text, re.I) and not re.search(quoted, claim.quote, re.I):
            return f"the quote does not mention {name} pressure"
    return None


def compose(claims: list[_Claim], sources: list[PaperChunk], **kw) -> AnswerResult:
    """The answer text with a support at the end of every claim, in the shape chat.insert_markers expects."""
    out, supports, chunks = "", [], []
    for i, c in enumerate(claims):
        sentence = c.text.strip()
        if c.kind == "warning" and "**Perhatian:**" not in out:
            sentence = f"**Perhatian:** {sentence}"
        out += sentence if i == 0 else ("\n\n* " if i == 1 else "\n* ") + sentence
        source = sources[c.source - 1]
        chunks.append(Chunk(source.paper_id, source.page_number, c.quote.strip()))
        supports.append(Support(None, len(out.encode()), [i]))
    return AnswerResult(parts={0: out}, chunks=chunks, supports=supports, **kw)


class OwnSearchProvider(GeminiClassifier):
    # ---------- index ----------

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        vectors = []
        for i in range(0, len(texts), 50):
            for waits_left in (2, 1, 0) if task == "RETRIEVAL_DOCUMENT" else (0,):
                try:
                    resp = self.client.models.embed_content(
                        model=settings.embedding_model, contents=texts[i:i + 50],
                        config=types.EmbedContentConfig(task_type=task, output_dimensionality=DIMENSIONS,
                                                        http_options=types.HttpOptions(timeout=30000)))
                    break
                except errors.ClientError as e:
                    if e.code != 429 or not waits_left:
                        raise
                    time.sleep(60)  # free tier: 100 passages a minute, about two papers. A question never waits here.
            for e in resp.embeddings:  # only the full 3072 dimensions come back at unit length
                size = math.sqrt(sum(v * v for v in e.values))
                vectors.append([v / size for v in e.values])
        return vectors

    def index_paper(self, paper_id: int, pdf_path: str) -> str:
        found = passages(pdf_path)
        if not found:
            raise ValueError("PDF tidak memiliki teks yang dapat dicari")
        vectors = self._embed([t for _, t in found], "RETRIEVAL_DOCUMENT")
        doc_id = f"own-{paper_id}-{uuid.uuid4().hex[:8]}"
        with SessionLocal() as db:
            db.add_all([PaperChunk(paper_id=paper_id, doc_id=doc_id, page_number=page, text=t, embedding=v)
                        for (page, t), v in zip(found, vectors, strict=True)])
            db.commit()
        return doc_id

    def remove_paper(self, doc_id: str) -> None:
        with SessionLocal() as db:
            db.execute(text("DELETE FROM paper_chunks WHERE doc_id = :d"), {"d": doc_id})
            db.commit()

    # ---------- answer ----------

    def plan(self, question: str, history: list[tuple[str, str]]) -> _Plan:
        lines = [f"{'Pengguna' if role == 'user' else 'Chatbot'}: {t}" for role, t in history]
        contents = "\n".join(["Percakapan:", *lines, "", f"Pesan terakhir pengguna: {question}"])
        return self._json("plan", settings.classifier_model, PLAN_PROMPT, contents, _Plan)[0]

    def search(self, plan: _Plan) -> list[PaperChunk]:
        vectors = self._embed(plan.queries, "RETRIEVAL_QUERY")
        words = " or ".join(f'"{" ".join(tokens(k))}"' for k in plan.keywords if tokens(k))
        with SessionLocal() as db:
            rankings = [[r.id for r in db.execute(_BY_MEANING, {"q": v})] for v in vectors]
            rankings.append([r.id for r in db.execute(_BY_WORDS, {"q": words})] if words else [])
            order = merge(rankings, PASSAGES)
            # The caution query's best hit always gets in, or a warning loses to ten passages that say "it works".
            for ranking in rankings[1:len(vectors)]:
                if ranking and ranking[0] not in order:
                    order[-1] = ranking[0]
            found = {c.id: c for c in db.query(PaperChunk).where(PaperChunk.id.in_(order))}
            return [found[i] for i in order]

    def _check(self, question: str, claims: list[_Claim], sources: list[PaperChunk]) -> dict[int, _Verdict]:
        items = f"Question: {question}\n\n" + "\n\n".join(f"Item {i}\nClaim: {c.text}\nQuote: {c.quote}\nPassage: {sources[c.source - 1].text}"
                            for i, c in enumerate(claims, start=1))
        verdicts, _ = self._json("check", settings.answer_model, CHECK_PROMPT, items, list[_Verdict])
        return {v.item: v for v in verdicts}

    def answer(self, question: str, history: list[tuple[str, str]], mode: str = "awam") -> AnswerResult:
        plan = self.plan(question, history)
        sources = self.search(plan)
        meta = dict(model=settings.answer_model, prompt_version=f"{PROMPT_VERSION}-{mode}")
        if not sources:
            return AnswerResult(parts={}, chunks=[], refused=True, **meta)
        contents = f"Question: {plan.question}\n\n" + "\n\n".join(f"Passage {i}\n{s.text}" for i, s in enumerate(sources, 1))
        prompt, feedback, checks = ANSWER_PROMPT.replace("{style}", STYLE[mode]), "", []
        good: list[tuple[_Claim, bool]] = []  # claims that passed, and whether each one answers the question
        for _ in range(1 + settings.answer_retries):
            draft, meta["model"] = self._json("answer", settings.answer_model, prompt, contents + feedback, _Draft)
            if not draft.covered or not draft.claims:
                break
            kept, rejected = self._review(plan.question, draft.claims, sources)
            checks += [{**c.model_dump(), "kept": why is None, "reason": why}
                       for c, why in [(c, None) for c, _ in kept] + rejected]
            log.info("claims kept %d of %d", len(kept), len(draft.claims))
            # Keep from an earlier draft only what this one lost: a warning, or any claim that answers the question.
            answered, warned = any(a for _, a in kept), any(c.kind == "warning" for c, _ in kept)
            good = kept + [(c, a) for c, a in good if (not warned if c.kind == "warning" else a and not answered)]
            # Losing a detail is fine. Losing the answer leaves a reply that dodges the question, and losing the
            # warning leaves one that is worse than no answer: draft again, and refuse if it happens twice.
            lost_warning = (any(c.kind == "warning" for c, _ in rejected)
                            and not any(c.kind == "warning" for c, _ in good))
            if any(answers for _, answers in good) and not lost_warning:
                good.sort(key=lambda g: (g[0].kind == "warning", not g[1]))  # answers, background, warnings
                return compose([c for c, _ in good], sources, checks=checks, **meta)
            feedback = FEEDBACK.replace("{rejected}", "\n".join(f'- "{c.text}" ({why})' for c, why in rejected))
        return AnswerResult(parts={}, chunks=[], refused=True, checks=checks, **meta)

    def _off_page(self, claim: _Claim, sources: list[PaperChunk]) -> str | None:
        """A passage leaves table cells out, so text from two table rows can read as one sentence no page contains."""
        source = sources[claim.source - 1]
        with SessionLocal() as db:
            path = db.get(Paper, source.paper_id).pdf_path
        with pymupdf.open(path) as doc:
            return None if quote_rects(doc[source.page_number - 1], claim.quote) else "the quote is not in one piece on the page"

    def _review(self, question: str, claims: list[_Claim], sources: list[PaperChunk]):
        """([(claim that passed every check, whether it answers the question)], [(other claim, why it was cut)])."""
        kept, rejected = [], []
        reasons = [reject_reason(c, sources) or self._off_page(c, sources) for c in claims]
        readable = [c for c, why in zip(claims, reasons) if why is None]
        verdicts = self._check(question, readable, sources) if readable else {}
        item = 0
        for claim, why in zip(claims, reasons):
            v = None
            if why is None:
                item += 1
                v = verdicts.get(item)  # an item the checker skipped does not count as checked
                why = "not checked" if v is None else None if v.verdict == "supported" else f"{v.verdict}: {v.reason}"
            if why is None:
                kept.append((claim, v.answers_question))
            else:
                rejected.append((claim, why))
        return kept, rejected
