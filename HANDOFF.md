# Handoff: Health Education Chatbot Backend

Everything needed to pick up this project: what it is, how to run it on your machine, where it stands, and what comes next. Run commands and API details are also in `README.md`; this file is the bigger picture.

## 1. What this is

The backend for the health-education chatbot ("Chatbot Edukasi Kesehatan") module of a clinic app. Logged-in users ask general health questions in Indonesian. Answers come **only** from an approved corpus of health papers, with numbered citations [n]. No web search and no general model knowledge. No diagnosis, prescriptions, or dosage advice.

- **Requirement codes:** codes like FR-13, NFR-05, K-08 and D-01 in this file and in the code refer to the project's requirements document, which is not in this repo.
- **Clients:** 2 mobile apps + 1 website, all talking to this one backend. The backend is a single HTTP API; it has no UI of its own beyond the demo pages.
- **AI:** Gemini API **free tier**. Since 2026-12-30 retrieval is our own search in Postgres (`app/own_search.py`), because File Search refused answerable questions at random and cited reference lists. This departs from K-02; `ANSWER_PROVIDER=filesearch` brings File Search back.

## 2. Architecture in one page

- **Stack:** Python 3.12, FastAPI, SQLAlchemy 2 + Alembic, PostgreSQL 16 (Docker), `google-genai` SDK, PyMuPDF, PyJWT.
- **Source of truth for the corpus:** our Postgres + the PDF upload folder. The search index (the `paper_chunks` table: passages and their embeddings) is built from them, and `scripts.reindex` rebuilds it. With `ANSWER_PROVIDER=filesearch` the index is a Gemini File Search store instead, which belongs to the API key's Google project, so a new key starts empty.
- **Swappable AI (NFR-10):** everything provider-specific is in `app/answer_provider.py` and `app/own_search.py` plus the first block of `.env`. A different provider = one new class with `index_paper`, `remove_paper`, `classify`, `answer`, then `scripts.reindex`.
- **Auth:** no accounts of our own (K-08). The API verifies the clinic app's JWT against `JWT_JWKS_URL` and reads the role from a claim. In dev, `DEV_LOGIN=true` accepts an `X-Dev-User` header (`user-1` = Pengguna, `admin-1` / `admin-2` = Admin Chatbot).
- **Multiple clients:** all three use the same token and the same endpoints. Put the website's origin in `CORS_ORIGINS` (comma-separated). Apps that wrap the website share its origin; native app HTTP calls are not subject to CORS.

### Answer pipeline (`POST /conversations/{id}/messages`, in order)
1. Consent check (FR-03), 500-character limit (FR-04), 20 questions per conversation (FR-08), 100 questions per user per day.
2. Emergency keyword list (`app/guardrails.py`), no network call -> red emergency card with the nearest branch's IGD/clinic numbers and 119 (FR-11).
3. Masking: phone numbers, emails, NIK are removed before anything goes to the AI (NFR-04).
4. Classifier (Flash-Lite) -> emergency / off-topic / diagnosis-dose -> canned replies (FR-09, FR-10).
5. Search, draft, check (`app/own_search.py`): the question becomes two English searches (the answer, and its risks) plus keywords; embeddings and Postgres full-text rankings are merged; the model drafts claims that each quote a passage; a claim is cut unless the quote is on the page in one piece, its numbers are in the quote, a systolic or diastolic claim cites a quote that mentions it, and a second call agrees with the meaning and direction. If no claim answers the question, or every warning got cut, it drafts once more and then refuses with "Referensi untuk pertanyaan ini belum tersedia" (FR-13).
6. [n] markers, a trace row per answer (NFR-11: paper IDs, time, model, prompt version `own1-awam` / `own1-teknis`), statistics counters. The cited page can be opened with the quote marked (FR-16).

Any provider error returns 503 with a resend message and stores nothing (FR-05).

### Privacy
- Message text, conversation titles and report copies are AES-256-GCM encrypted in the DB with `MESSAGE_KEY`. In dev (no `MESSAGE_KEY` set) a fixed built-in dev key is used.
- Conversations are owner-only (tested cross-account). Admins see chat text only inside a report: a masked copy without a user id.
- Chat content is never written to logs. Token counts are logged, content never.
- `scripts.daily_job` deletes conversations 6 months after their last message (FR-32).

### Code layout
| Path | What |
|---|---|
| `app/config.py` | settings from `.env` |
| `app/answer_provider.py` | the answer interface, the classifier, and the File Search version |
| `app/own_search.py` | the default: search in Postgres, drafting claim by claim, checking each claim |
| `app/pdf_text.py` | passages from a PDF, quote matching, page images with the quote marked |
| `app/guardrails.py` | emergency keywords, canned message defaults, consent check, branch lookup |
| `app/chat.py` | conversations and the answer pipeline |
| `app/feedback.py` | consent, lay/technical mode (FR-22), ratings, user reports |
| `app/papers.py` | admin corpus endpoints (upload, approve, edit, deactivate, review) |
| `app/admin.py` | admin reports, canned messages, statistics |
| `app/privacy.py` | masking + encryption |
| `app/auth.py` | JWT + dev login |
| `app/static/` | demo chat page and admin page (plain HTML/JS, dev only) |
| `scripts/` | ingest, reindex, daily job, branch loader, eval and diagnostic scripts |
| `alembic/versions/` | migrations: `624c0916399c` initial, `f808e2a33027` production, `a3c51f0e7b22` FR-22 mode, `c7e2b91d4f30` passages |
| `tests/` | 64 tests, fake AI provider, need the Docker Postgres running |

Full API list: run the server and open http://localhost:8000/docs.

## 3. Reproduce it on your machine

### Prerequisites
- Python 3.12, Git, Docker Desktop (open and running).
- Your **own** Gemini API key from Google AI Studio (free). Don't reuse someone else's key: it burns their quota, and with `ANSWER_PROVIDER=filesearch` it also puts duplicate papers in their store.

### Steps (Windows, Git Bash)
```bash
git clone https://github.com/MFDOOMs/ChatBotRAGMedical.git
cd ChatBotRAGMedical
cp .env.example .env                       # open .env, fill GEMINI_API_KEY with your key
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
docker compose up -d                       # Postgres 16 on localhost:5433
.venv/Scripts/alembic upgrade head         # creates the tables
.venv/Scripts/python -m pytest -q          # expect 64 passed, no API calls
```
Postgres is on **5433**, not 5432, so it doesn't clash with a native Postgres install.

### Load the corpus (6 CC BY papers, the prototype corpus)
```bash
mkdir -p uploads/seed
for id in PMC9728935 PMC10456469 PMC12399580 PMC13350103 PMC6106720 PMC8955286; do
  curl -s -o uploads/seed/$id.pdf "https://pmc-oa-opendata.s3.amazonaws.com/$id.1/$id.1.pdf"
done
.venv/Scripts/python -m scripts.ingest scripts/seed_metadata.csv uploads/seed --uploader admin-1 --approve-as admin-2
```
Approving embeds each PDF's passages (this one costs API calls; the free tier takes about 3 minutes for the six). The script is safe to rerun.

### Run and check
```bash
.venv/Scripts/uvicorn app.main:app --reload
```
- Chat demo: http://localhost:8000/ (pick the dev user in the sidebar, accept consent)
- Admin demo: http://localhost:8000/static/admin.html
- API docs: http://localhost:8000/docs

Free smoke test: send "ayah saya pingsan". It hits the emergency keyword list and never calls Gemini. Then ask "Makanan apa yang sebaiknya dibatasi penderita hipertensi?" for a real cited answer (about 10-20 s on the free tier).

Real-API checks (they spend quota): `python -m scripts.try_chat` (one conversation), `python -m scripts.eval` (32 labelled cases, about 110 calls, CSV in `uploads/`).

### Optional: an exact copy of the original dev database
Not needed. The fresh setup above gives you the same corpus. If you want the original test conversations anyway, the owner exports and you import:
```bash
docker compose exec -T db pg_dump -U chatbot chatbot > dump.sql        # on the owner's machine
docker compose exec -T db psql -U chatbot chatbot < dump.sql           # on yours, into an empty DB (skip alembic upgrade)
```
Also copy the owner's `uploads/papers/` folder, then run `python -m scripts.reindex` with your key: that rebuilds the search index from the PDFs. Chats decrypt as long as both sides run in dev mode without `MESSAGE_KEY`.

## 4. Where it stands

- **Built:** the full backend: auth, encryption, consent with versioned canned texts, chat + guardrails, citations, follow-ups, history and deletion, ratings, reports with masking, admin corpus workflow with two-admin approval (FR-30), 2-year review (FR-31), statistics, retention job, lay/technical mode (FR-22), Dockerfile.
- **Tested:** 64/64 automated tests (fake provider). Demo pages clicked through in Chrome. Every script has run against the real API.
- **Latest eval (2026-12-30, 32 questions, free tier):** own search answers 16 of 18 answerable questions and routes 14 of 14 others correctly. 49 of 50 cited sentences were supported by their page, against 43 of 55 for File Search. The checks were tightened after that judgement; the table and its limits are in README "Results".
- **Load test (server only, fake 16 s AI):** 20 simultaneous users add at most 0.33 s of server overhead. Ceiling is about 40 simultaneous questions per container (single uvicorn process).
- **Emergency keywords:** catch 20/20 of the drafted emergency phrasings (incl. slang), with no new triggers on 203 general questions. The classifier is the backup.

## 5. Known issues

- **False refusals.** The last three complete eval runs refused 0, 0 and 1 of the 18 answerable questions. File Search refused the food question about 5 in 14 times; own search answered it in each of the last four eval runs.
- **Answers that sidestep the question.** Every claim is checked against its quote, but "is it safe?" can still get "it lowers blood pressure" plus a warning. The check asks for this and misses some.
- **The claim checker is a model.** It can pass a claim that goes slightly further than its quote.
- **Latency.** On the free tier, answers took 4 to 48 s in the last eval runs, median 8 to 14 s. NFR-05 wants 90% within 15 s; the last three complete runs got 56% to 75%.
- **Free-tier quota is shared.** The quota is per Google project, and all three clients use one key. One answered question costs 4 generate calls (classifier, search plan, draft, check), 6 when it drafts twice, plus 1 embedding call. The free tier allows 15 calls a minute per model, so about 3 questions a minute before calls move to `FALLBACK_MODEL`. Emergency keyword hits cost 0. Expect 429/503 errors at peaks. Users see a resend message and nothing gets stored.
- **Free-tier terms.** Google may use free-tier content to improve its products, and human reviewers may read it. Masking removes name, email, phone and NIK but not the health question itself. The Gemini terms also bar use "in clinical practice, to provide medical advice". Both have to be settled before real patients use it.
- **Over-triage.** "Tensi 160/100 dan kepala pusing, saya sakit apa?" once got the emergency card instead of the diagnosis refusal. That's the safe direction.
- **Known race.** Two simultaneous requests on the same conversation can both pass the 20-question check.
- **Corpus is a prototype.** 6 hypertension papers, none clinically reviewed. Paper 754 (PMC8955286) covers processed foods in adults and older people.

## 6. Not built yet

- **Production admin page for Admin Chatbot.** `app/static/admin.html` is a dev demo: it only works with `DEV_LOGIN=true`, so with production settings the clinic's admins have no screen at all. Until one exists, adding papers in production means a developer runs `scripts.ingest`. The backend is done; this is UI only, inside the clinic's app or website (or a standalone page), using the real Bearer token with the Admin Chatbot role. It has to cover every `/admin` endpoint (see `/docs`):
  - Papers (`/admin/papers`): upload PDF + metadata with the duplicate-DOI and no-text warnings shown; list (the API returns every non-deleted paper with its status; filter in the UI); download the PDF to review; approve / reject with a reason (the uploader can't approve their own paper, the API returns 403); edit metadata; deactivate / activate; delete; the 2-year review list (`?review_due=true`) with "mark reviewed".
  - Reports (`/admin/reports`): list, open the masked copy, filter by status, set baru / ditinjau / selesai.
  - Canned messages (`/admin/canned-messages`): view the text in force for every kind in `guardrails.DEFAULTS` and publish a new version. Warn the admin first: a new disclaimer or privacy version makes every user accept again (FR-03).
  - Statistics (`/admin/stats?start=&end=&group=day|week|month`): users, questions, refusal %, reports, ratings, counts by answer type.
  - `admin.html` is a working reference for every call.
- **Staging server so other people can test without installing anything.** The demo pages (`/` and `/static/admin.html`) already cover the whole flow; they just only run on a developer's laptop today. Deploy the same Docker image a second time, separate from production:
  - `DEV_LOGIN=true`, so testers pick `user-1` / `admin-1` / `admin-2` on the demo pages. That header login has no password, so the whole URL **must** sit behind access control in front of the app (reverse-proxy basic auth, VPN, or an IP allowlist), plus HTTPS. Never expose it open.
  - Its own Gemini key in its own Google project: the File Search store and the free-tier quota are per project, so a shared key would mix test papers into production's store and eat its quota.
  - Its own Postgres and upload volume, loaded with `scripts.ingest` (seed corpus or the Tahap 1 batch).
  - Test data only, never real patients: without `MESSAGE_KEY` the app encrypts with a fixed built-in dev key, so set a real `MESSAGE_KEY` anyway and still tell testers not to type personal health details.
  - Done when a tester outside the dev team opens the URL, logs in through the access control, gets a cited answer, and approves a paper as `admin-2` that `admin-1` uploaded.
- **FAQ box in the chat.** A tappable list of fixed questions with instant answers and no Gemini call. Two kinds:
  - `info` (non-medical: how to use the app, opening hours, what the chatbot is): the admin writes the answer by hand. No sign-off needed.
  - `medical`: the admin types the question, the normal answer pipeline (classifier, search, claim checks) generates the answer once with its [n] citations, a **different** admin approves it (same rule as FR-30), and from then on it is served frozen. No grounded answer = the entry can't be created. Medical answers are not hand-editable (that breaks the markers); regenerate instead. **This contradicts K-01 ("no FAQ"): don't approve any medical entry until K-01 is changed**. Overlaps FR-21 (example questions).
  - Data: a `faq_entries` table (kind, question, answer, citations as JSON, paper_ids, model, prompt version, status draft / approved / hidden, created_by, approved_by) + an Alembic migration.
  - Admin endpoints (`app/faq.py`): create info, create medical (generates), edit info only, approve, hide, delete.
  - User endpoints: `GET /faq` (approved only); `POST /conversations/{id}/faq/{faq_id}` stores the question and the frozen answer as normal messages, copying the citations into `citations` and writing an `answer_traces` row, so rating, reports, history, deletion and NFR-11 work unchanged. Info answers get a new `response_type` `info`. A tap counts toward the 20-question limit, not the daily cap (no AI call).
  - Auto-hide: in `app/papers.py`, deactivating or deleting a paper hides every medical entry whose `paper_ids` include it.
  - Demo pages: FAQ box above the input in `index.html`, an FAQ section in `admin.html`.
  - Tests: info entry listed and creates a message; medical entry copies its citations; the creator can't approve; deactivating a paper hides its entries; drafts and hidden entries stay out of `GET /faq`.
  - Left out on purpose: a separate frozen answer per awam / teknis mode (medical entries are generated in awam).
- Telemedicine summary + real "Konsultasi dengan dokter" link (FR-24, FR-25).
- IGD opening hours (K-06) and the user's "cabang utama" fallback (D-01). Right now the first branch is used when GPS is denied.
- Live branch feed. Today it's a local table loaded with `scripts.load_branches cabang.csv`.
- Full NFR-01 (50 questions) and NFR-02 (100 scenarios) test sets wired into `scripts.eval`. The questions are drafted but not reviewed.
- Cloud deploy over HTTPS, monitoring (NFR-06), DB + upload backups, key rotation.
- Could items mostly for the frontend: example questions, copy-answer (FR-21, FR-23).

## 7. What to do next, in order

1. **Get it running** with section 3 and confirm 64 tests pass and one cited answer comes back.
2. **Read** `README.md`, then `app/chat.py`, `app/answer_provider.py` and `app/own_search.py`: that's the whole answer path.
3. **Integrate the 3 clients**: hand the frontend `/docs` (OpenAPI), set `CORS_ORIGINS` to the website domain, agree on the auth contract, then switch to `DEV_LOGIN=false` with `JWT_JWKS_URL` set.
4. **Grow the corpus** for Tahap 1 (about 50-80 guidelines and systematic reviews across 8 topic categories, CC BY, retraction-checked), via `scripts.ingest`. Working method: search the Europe PMC REST API with `OPEN_ACCESS:y AND LICENSE:"cc by" AND HAS_PDF:y`, then download from `https://pmc-oa-opendata.s3.amazonaws.com/PMCID.1/PMCID.1.pdf` (`.json` alongside gives license, DOI, `is_retracted`). Dead ends: `europepmc.org/...?pdf=render` (Cloudflare challenge) and NCBI `oa.fcgi` (404).
5. **Wire the NFR-01/NFR-02 test sets** into `scripts.eval` and measure false refusals at a real sample size. That settles the model choice and whether NFR-02's 10% false-refusal cap holds.
6. **Deploy:** `docker build` + `docker run` (see README "Production"), HTTPS in front, schedule `scripts.daily_job` once a day, back up the DB and the upload volume together (they are the corpus). Before going live: `DEV_LOGIN=false`, `JWT_JWKS_URL`, `MESSAGE_KEY` (32 random bytes base64, kept in a secret manager, never in git; losing it makes every stored chat unreadable), branch CSV loaded, reviewed canned texts published.

## 8. Gotchas

- Docker Desktop must be open, or the DB and the tests fail.
- After editing a file in `app/static/`, hard-reload the browser: Chrome serves the cached copy.
- Alembic autogenerate writes encrypted columns as `app.privacy.EncryptedText()`, which the migration can't import. Change them to `sa.Text()`.
- In Git Bash, commands with `/c` arguments get rewritten to `C:/`; prefix with `MSYS_NO_PATHCONV=1` if that bites.
- `.env` and `uploads/` are gitignored. Never commit a key, and pass secrets through a password manager, not chat.
