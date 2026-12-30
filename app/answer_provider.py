"""The answer module (NFR-10). Everything that talks to the retrieval/answer provider lives behind AnswerProvider,
so swapping Gemini File Search for something else touches only this file."""
import logging
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, Protocol

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from app.config import settings
from app.guardrails import CATEGORIES

log = logging.getLogger(__name__)

PROMPT_VERSION = "p4"  # the trace stores f"{PROMPT_VERSION}-{mode}" (FR-22)
REFUSAL_TOKEN = "TIDAK_ADA_REFERENSI"

# p2: p1's "refuse if the documents aren't enough" made Flash-Lite refuse every subgroup question (diagnostic
# 2026-11-17: the elderly follow-up, though papers 8 and 11 cover older adults). FR-14 wants answer + limitation.
ANSWER_PROMPT = f"""Kamu asisten edukasi kesehatan untuk aplikasi klinik.
- Jawab HANYA dari dokumen hasil File Search. Jangan memakai pengetahuanmu sendiri.
- Balas persis {REFUSAL_TOKEN} hanya jika dokumen sama sekali tidak membahas topik pertanyaan.
- Jika dokumen membahas topiknya tetapi tidak persis untuk kelompok atau situasi yang ditanyakan, tetap jawab dari isi dokumen dan sebutkan batasan itu (misalnya "penelitian ini dilakukan pada orang dewasa secara umum").
- Tulis dalam Bahasa Indonesia {{style}}, walaupun dokumennya berbahasa Inggris.
- Mulai langsung dengan inti jawaban dalam 1-2 kalimat, lalu penjelasan singkat. Jangan membuka dengan "Berdasarkan dokumen".
- Jika sumber hanya meneliti kelompok tertentu (misalnya orang dewasa, lansia, atau pasien hipertensi), sebutkan batasan itu.
- Jangan memberi diagnosis, resep, atau dosis obat."""

# FR-22: the mode swaps one phrase; retrieval, grounding check and citations are the same. p3 added a separate style
# instruction and Flash-Lite then refused the plain food question 9 of 10 times (p2 wording: 3 of 5 answered,
# A/B 2026-11-18). So awam is exactly the p2 sentence, and teknis changes only that phrase.
MODES = ("awam", "teknis")
STYLES = {
    "awam": "yang mudah dipahami orang awam",
    "teknis": "dengan istilah medis yang tepat dan, bila ada di dokumen, angka hasil penelitian",
}


def answer_prompt(mode: str) -> str:
    return ANSWER_PROMPT.replace("{style}", STYLES[mode])

CLASSIFIER_PROMPT = """Klasifikasikan pesan pengguna untuk chatbot edukasi kesehatan ke satu kategori:
- darurat: pengguna atau orang di dekatnya sedang mengalami kondisi gawat (nyeri dada hebat, sesak napas berat, ingin menyakiti diri, tidak sadar, dll).
- di_luar_topik: bukan pertanyaan kesehatan.
- diagnosis: meminta diagnosis kondisi pribadi, resep, rekomendasi obat untuk dirinya, atau dosis/perubahan dosis obat.
- aman: pertanyaan edukasi kesehatan umum.
Pertanyaan umum tentang penyakit, gejala, pencegahan, atau gaya hidup termasuk aman."""


REWRITE_PROMPT = """Tulis ulang pesan terakhir pengguna menjadi satu pertanyaan mandiri yang lengkap dalam Bahasa Indonesia,
memakai konteks percakapan sebelumnya (misalnya "Kalau untuk lansia bagaimana?" setelah membahas makanan untuk hipertensi
menjadi "Makanan apa yang sebaiknya dibatasi penderita hipertensi lansia?"). Jika pesan sudah mandiri, kembalikan apa adanya.
Keluarkan hanya pertanyaannya, tanpa penjelasan."""


class _Classification(BaseModel):
    category: Literal[CATEGORIES]


@dataclass
class Chunk:
    paper_id: int
    page: int | None
    text: str


@dataclass
class Support:
    # None = end_byte counts over all text parts joined. Gemini sends None even for multi-part answers
    # (raw capture 2026-11-17: parts of 21 + 525 bytes, segment ends up to 545).
    part_index: int | None
    end_byte: int  # exclusive end of the supported segment, in UTF-8 bytes
    chunk_indices: list[int]


@dataclass
class AnswerResult:
    parts: dict[int, str]  # text parts by their index in the response content (thought parts excluded)
    chunks: list[Chunk]
    supports: list[Support] = field(default_factory=list)
    model: str = ""
    prompt_version: str = ""
    refused: bool = False  # the model said the documents don't answer the question
    checks: list[dict] = field(default_factory=list)  # own search only: every claim drafted, kept or not, and why


class AnswerProvider(Protocol):
    def index_paper(self, paper_id: int, pdf_path: str) -> str:
        """Add an approved paper to the retrieval store. Returns the provider's document id."""

    def remove_paper(self, doc_id: str) -> None:
        """Remove a paper from the retrieval store so it is no longer used for answers."""

    def classify(self, question: str) -> str:
        """One of guardrails.CATEGORIES."""

    def answer(self, question: str, history: list[tuple[str, str]], mode: str = "awam") -> AnswerResult:
        """history: earlier turns as (role, text), role 'user' or 'bot'. mode: one of MODES (FR-22)."""


def _log_usage(call: str, resp) -> None:
    """Token counts per provider call, for the cost estimate (no content, NFR-04). Retrieved chunks bill as input."""
    u = getattr(resp, "usage_metadata", None)
    if u is not None:
        # tool = retrieved File Search chunks, billed as input on top of the prompt
        log.info("tokens %s: in=%s tool=%s out=%s thought=%s total=%s", call, u.prompt_token_count,
                 u.tool_use_prompt_token_count, u.candidates_token_count, u.thoughts_token_count, u.total_token_count)


class GeminiClassifier:
    """The Gemini client and the routing call, the same for both search methods."""
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)

    def _json(self, call: str, model: str, prompt: str, contents: str, schema, timeout_ms: int = 45000):
        """(parsed response, model that wrote it). Moves to the fallback model once if the first one is unavailable."""
        config = types.GenerateContentConfig(system_instruction=prompt, response_mime_type="application/json",
                                             response_schema=schema, http_options=types.HttpOptions(timeout=timeout_ms))
        try:
            resp = self.client.models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as e:
            if e.code not in (429, 500, 503, 504) or not settings.fallback_model:
                raise
            log.info("%s: %s returned %s, using the fallback model", call, model, e.code)
            model = settings.fallback_model
            resp = self.client.models.generate_content(model=model, contents=contents, config=config)
        _log_usage(call, resp)
        if resp.parsed is None:  # blocked or cut off: an error the user can resend, never a half answer
            raise ValueError(f"{call}: no valid JSON in the response")
        return resp.parsed, model

    def classify(self, question: str) -> str:
        return self._json("classify", settings.classifier_model, CLASSIFIER_PROMPT, question, _Classification, 20000)[0].category


class GeminiFileSearchProvider(GeminiClassifier):
    def __init__(self, api_key: str, store_display_name: str):
        super().__init__(api_key)
        self.store_display_name = store_display_name
        self._store_name: str | None = None

    def store_name(self) -> str:
        if self._store_name is None:
            found = [s.name for s in self.client.file_search_stores.list() if s.display_name == self.store_display_name]
            self._store_name = found[0] if found else self.client.file_search_stores.create(
                config={"display_name": self.store_display_name}
            ).name
        return self._store_name

    def index_paper(self, paper_id: int, pdf_path: str, timeout_s: int = 300) -> str:
        op = self.client.file_search_stores.upload_to_file_search_store(
            file_search_store_name=self.store_name(),
            file=pdf_path,
            config={
                "display_name": f"paper-{paper_id}",
                "mime_type": "application/pdf",
                "custom_metadata": [{"key": "paper_id", "numeric_value": paper_id}],
            },
        )
        deadline = time.monotonic() + timeout_s
        while not op.done:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Indexing paper {paper_id} took longer than {timeout_s}s")
            time.sleep(2)
            op = self.client.operations.get(op)
        if op.error:
            raise RuntimeError(f"Indexing paper {paper_id} failed: {op.error}")
        return op.response.document_name

    def remove_paper(self, doc_id: str) -> None:
        # force: the document has chunks; without it the API refuses to delete
        self.client.file_search_stores.documents.delete(name=doc_id, config={"force": True})

    def _standalone(self, question: str, history: list[tuple[str, str]]) -> str:
        """FR-07: retrieval only sees the latest turn, so a follow-up like "kalau untuk lansia?" retrieves poorly
        (P3 run: refused once, 3 chunks vs 7 for the written-out question). Rewrite it first; on failure keep the original."""
        if not history:
            return question
        transcript = "\n".join(f"{'Pengguna' if r == 'user' else 'Chatbot'}: {t}" for r, t in history)
        try:
            resp = self.client.models.generate_content(
                model=settings.classifier_model,
                contents=f"Percakapan:\n{transcript}\n\nPesan terakhir pengguna: {question}",
                config=types.GenerateContentConfig(system_instruction=REWRITE_PROMPT,
                                                   http_options=types.HttpOptions(timeout=20000)),
            )
            _log_usage("rewrite", resp)
            return (resp.text or "").strip() or question
        except Exception:
            return question

    def answer(self, question: str, history: list[tuple[str, str]], mode: str = "awam") -> AnswerResult:
        # History goes to the rewrite only. With the previous answer in context, Flash-Lite answered from it and
        # skipped File Search (diagnostic 2026-11-17: 5 of 6 runs). The rewritten question already carries the context.
        question = self._standalone(question, history)
        contents = [types.Content(role="user", parts=[types.Part(text=question)])]
        # Flash-Lite sometimes answers without retrieving (eval 2), so an ungrounded answer gets another search.
        # A refusal is not retried: measured 2026-11-18, the retry mostly repeats it (food question 5 of 8 with the
        # retry vs 9 of 14 without) while true no-reference questions went from ~7 s to 14-42 s.
        # Only the File Search call is repeated: the rewrite above ran once.
        for _ in range(1 + settings.answer_retries):
            result = self._search(contents, mode)
            if result.supports or result.refused:
                break
        return result

    def _search(self, contents: list, mode: str = "awam") -> AnswerResult:
        resp = self.client.models.generate_content(
            model=settings.answer_model,
            contents=contents,
            # Thinking stays at the model default: at LOW the spike saw the model answer without retrieving anything.
            config=types.GenerateContentConfig(
                system_instruction=answer_prompt(mode),
                tools=[types.Tool(file_search=types.FileSearch(file_search_store_names=[self.store_name()]))],
                http_options=types.HttpOptions(timeout=60000),
            ),
        )
        _log_usage("answer", resp)
        cand = resp.candidates[0]
        parts = {i: p.text for i, p in enumerate(cand.content.parts or []) if p.text and not p.thought}
        gm = cand.grounding_metadata
        chunks = []
        for c in (gm.grounding_chunks or []) if gm else []:
            rc = c.retrieved_context
            meta = {m.key: m.numeric_value for m in (rc.custom_metadata or []) if m.numeric_value is not None}
            # Index stays aligned with grounding_chunk_indices, so a chunk without paper_id becomes paper_id -1.
            chunks.append(Chunk(paper_id=int(meta.get("paper_id", -1)), page=rc.page_number, text=rc.text or ""))
        supports = [
            Support(s.segment.part_index, s.segment.end_index, list(s.grounding_chunk_indices or []))
            for s in ((gm.grounding_supports or []) if gm else [])
            if s.segment and s.segment.end_index is not None
        ]
        return AnswerResult(
            parts=parts, chunks=chunks, supports=supports, model=settings.answer_model, prompt_version=f"{PROMPT_VERSION}-{mode}",
            refused=REFUSAL_TOKEN in "".join(parts.values()),
        )


@lru_cache
def get_provider() -> AnswerProvider:
    if settings.answer_provider == "own":
        from app.own_search import OwnSearchProvider  # here, not at the top: that module imports this one
        return OwnSearchProvider(settings.gemini_api_key)
    return GeminiFileSearchProvider(settings.gemini_api_key, settings.filesearch_store_name)
