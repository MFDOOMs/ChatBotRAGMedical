# Medical RAG Chatbot

A chatbot that answers health questions in Indonesian. Answers come only from approved papers. Every sentence quotes its source, is checked against that quote before it is shown, and links to the paper page with the quote marked. No diagnosis, prescriptions, or dosage advice.

![The chat page: an answer with numbered sources on the left, and the cited paper page with the quote highlighted on the right](docs/chat.png)

It is a personal project that started as a prototype during my internship. The corpus is six open-access papers on hypertension, no clinician has reviewed the answers, and it is not deployed.

Our Postgres and the upload folder are the source of truth for the corpus. The search index is built from them and can be rebuilt at any time (`scripts.reindex`), so the AI API key or provider can change without losing papers.

## How an answer is made
`POST /conversations/{id}/messages` runs, in order:
1. Consent check, the 20-question cap per conversation, the daily cap per user. The user's mode (`awam` for lay, `teknis` for technical) picks the style line of the answer prompt; retrieval and citations are the same in both.
2. Emergency keywords (no network) -> emergency card with the nearest branch's numbers and 119.
3. Phone numbers, emails, and NIK are masked; nothing identifying goes to the provider.
4. Classifier -> emergency / off-topic / diagnosis-dose canned replies.
5. **Search** (`app/own_search.py`). The question is rewritten into two English searches, one for the answer and one for its risks, plus keywords. Embeddings and Postgres full-text search each rank the passages, and the rankings are merged. Passages never cross a page, and reference lists are left out.
6. **Draft.** The model gets ten passages and returns claims, each with the passage number and an exact quote.
7. **Check.** A claim is cut unless its quote is really on the page in one piece, its numbers are in the quote, a claim about systolic or diastolic pressure cites a quote that mentions it, and a second model call agrees that the quote says the same thing in the same direction. If no remaining claim answers the question, or every warning was cut, the model drafts once more (`ANSWER_RETRIES`); if it happens again, the user gets "Referensi untuk pertanyaan ini belum tersedia".
8. `[n]` markers, page numbers, a trace row per answer, statistics counters. `GET /conversations/{id}/messages/{id}/citations/{n}/page.png` returns the cited page with the quote marked, for the owner of the conversation only.

If a model is overloaded or out of quota, the call moves to `FALLBACK_MODEL` once.

Any provider error returns 503 with a resend message and stores nothing.

## Results
32 labelled questions (`scripts/eval_questions.csv`), run on 2026-12-30 on the Gemini free tier. A larger model, Gemini 3.6 Flash, read every cited page and judged every cited sentence.

| | File Search, the first version | Own search, earlier run | Own search, current code |
|---|---|---|---|
| Answerable questions answered | 16 of 18 | 16 of 18 | 18 of 18 |
| Off-topic, diagnosis, emergency and no-reference routed correctly | 13 of 14 | 14 of 14 | 14 of 14 |
| Cited sentences their page supports | 43 of 55 | 49 of 50 | 54 of 55 |
| Median answer time | 8.8 s | 12.4 s | 16.8 s |
| Slowest answer | 22.6 s | 26.7 s | 35.7 s |

- Own search is slower. The run on the current code often hit the free tier's limits: many calls moved to the fallback model, and one question needed a second try after a 503. Times count the successful try only.
- The judge is a model, not a person, and it only checks sentences against their page. It does not notice what an answer leaves out (see Known issues).
- The one unsupported sentence in the last run recommends the DASH diet to older people, where the paper recommends it in general.
- A second judge, Gemini 3.7 Flash, gave File Search 45 of 57. Most of its unsupported sentences cited a page of the reference list.

## Known issues
- **It can sidestep the question.** Every claim is checked against its quote, but "is it safe?" can still get "it lowers blood pressure" plus a warning.
- **It can leave something out.** The checks cut wrong claims; they don't notice missing ones. In the last run the smoking answer called smoking a risk factor without saying that the same paper found less hypertension among men who currently smoke, the answer on foods to limit never mentioned salt, and the question about symptoms and risk factors got no symptoms.
- **The claim checker is a model.** It can pass a claim that goes slightly further than its quote.
- **It can refuse a question it could answer.** The last four complete eval runs refused 0, 0, 1 and 0 of the 18 answerable questions.
- **It is slow on the free tier.** Answers took 4 to 48 s in the last eval runs, with a median of 8 to 17 s.
- **The free quota is small.** One answer costs 4 to 6 generate calls and 1 embedding call. At 15 calls a minute per model that is about 3 questions a minute before calls move to `FALLBACK_MODEL`.
- **It is not for real patients.** Google may use free-tier content, and human reviewers may read it. Masking removes phone numbers, emails and national ID numbers, not the health question itself. The Gemini terms also bar use in clinical practice.
- **Known race.** Two simultaneous requests on the same conversation can both pass the 20-question check.

## Requirements
- Python 3.12
- Docker Desktop (running)

## Setup (Windows, Git Bash)
```bash
cp .env.example .env              # then fill GEMINI_API_KEY
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
docker compose up -d              # Postgres 16 on localhost:5433
.venv/Scripts/alembic upgrade head
```

Postgres is mapped to port **5433**, not 5432, so it doesn't clash with a natively installed Postgres.

## Run
```bash
.venv/Scripts/uvicorn app.main:app --reload
```
- Chat demo: http://localhost:8000/ (pick the dev user in the sidebar)
- Admin demo: http://localhost:8000/static/admin.html
- API docs: http://localhost:8000/docs

The demo UI is plain HTML/JS in `app/static/` with no build step and only works with `DEV_LOGIN=true`.

## Adding papers
One at a time: the admin page (upload as one admin, approve as another).

Many at once: put the PDFs in a folder, write a CSV with the header `file,title,authors,year,journal,doi,topic`, then:
```bash
.venv/Scripts/python -m scripts.ingest papers.csv path/to/pdfs --uploader admin-1                        # stored, waiting for approval
.venv/Scripts/python -m scripts.ingest papers.csv path/to/pdfs --uploader admin-1 --approve-as admin-2   # also approved + indexed
```
Storing a paper needs no AI call. Approving does: it splits the PDF into passages and embeds them (the free tier embeds 100 passages a minute, about two papers; the script waits). The script is safe to rerun; a paper already in the corpus is skipped and one still pending is picked up.

The six CC BY hypertension seed papers (metadata in `scripts/seed_metadata.csv`):
```bash
mkdir -p uploads/seed
for id in PMC9728935 PMC10456469 PMC12399580 PMC13350103 PMC6106720 PMC8955286; do
  curl -s -o uploads/seed/$id.pdf "https://pmc-oa-opendata.s3.amazonaws.com/$id.1/$id.1.pdf"
done
.venv/Scripts/python -m scripts.ingest scripts/seed_metadata.csv uploads/seed --approve-as admin-2
```

## Changing the AI API
Everything provider-specific is in `app/answer_provider.py`, `app/own_search.py` and the first block of `.env`.

- **Search method:** `ANSWER_PROVIDER=own` (default) or `filesearch` for Gemini API File Search, the first version. Run `scripts.reindex` after switching.

- **New key or new model, still Gemini:** edit `GEMINI_API_KEY` / `ANSWER_MODEL` / `CLASSIFIER_MODEL` in `.env` and restart. A new `EMBEDDING_MODEL`, or a new key with `filesearch` (its store belongs to the key's project), also needs a rebuilt index:
  ```bash
  .venv/Scripts/python -m scripts.reindex
  ```
- **Different provider:** write a class with the four methods of `AnswerProvider` (`index_paper`, `remove_paper`, `classify`, `answer`), return it from `get_provider()`, then run `scripts.reindex`. Nothing else changes. `answer` must return the retrieved chunks with `paper_id`, page, and text, plus which answer segments they support: the app refuses any answer without them.

Checks against the real API (run these yourself, they spend quota):
```bash
.venv/Scripts/python -m scripts.spike         # File Search: latency, citations, page numbers, quotes
.venv/Scripts/python -m scripts.try_chat      # one real conversation through the chat API
.venv/Scripts/python -m scripts.eval          # 32 labelled cases: routing, latency, and every cited sentence judged against its page
.venv/Scripts/python -m scripts.diagnose_followup  # why a follow-up gets refused: variants x trials, JSON in uploads/
.venv/Scripts/python -m scripts.load_test 20 3  # 20 users at once with a fake 16 s AI: server overhead per request, no API calls
```

## Auth
With `DEV_LOGIN=true` (the default, for local work) the header `X-Dev-User` picks one of three users:

| ID | Role |
|---|---|
| `user-1` | User |
| `admin-1` | Admin |
| `admin-2` | Admin |

Two admins exist so a paper can be approved by an admin other than its uploader.

With `DEV_LOGIN=false` it only accepts a JWT in `Authorization: Bearer ...`, verified against `JWT_JWKS_URL`. There are no accounts in this service: the user id comes from `JWT_USER_CLAIM`, and a `JWT_ROLE_CLAIM` equal to `JWT_ADMIN_ROLE` means admin.

## Privacy
- Message text, conversation titles, and report copies are AES-256-GCM encrypted in the database with `MESSAGE_KEY`.
- Conversations are owner-only. Admins see chat text only inside a report: a masked copy with no user id.
- Chat text is never logged.
- `scripts.daily_job` deletes conversations 6 months after their last message.

## Operations
```bash
.venv/Scripts/python -m scripts.daily_job                 # schedule once a day: retention
.venv/Scripts/python -m scripts.load_branches cabang.csv  # branch data for the emergency card: name,address,lat,lon,phone_clinic,phone_igd
```

## Docker
```bash
docker build -t klinik-chatbot .
docker run -p 8000:8000 --env-file .env -v chatbot-uploads:/srv/uploads klinik-chatbot
```
The container runs the migrations, then the API on port 8000. With `DEV_LOGIN=false` the app refuses to start unless `GEMINI_API_KEY`, `JWT_JWKS_URL` and `MESSAGE_KEY` are set. Set `DATABASE_URL` too, or it looks for the local Postgres; see `.env.example`. Never expose it with `DEV_LOGIN=true`: that login has no password.

## Tests
```bash
.venv/Scripts/python -m pytest -q
```
Tests use the running Postgres from `docker compose` and a fake provider. They never call the AI API.

## Database changes
Edit `app/models.py`, then:
```bash
.venv/Scripts/alembic revision --autogenerate -m "describe change"
.venv/Scripts/alembic upgrade head
```
Autogenerate writes encrypted columns as `app.privacy.EncryptedText()`; change those to `sa.Text()` in the migration file.

## Layout
- `app/config.py`: settings from `.env`
- `app/db.py`: engine, session, `get_db`
- `app/models.py`: tables
- `app/auth.py`: JWT verification, dev login
- `app/privacy.py`: masking and encryption at rest
- `app/answer_provider.py`: the answer interface, the classifier, and the Gemini File Search version
- `app/own_search.py`: the default search, the drafting, and the claim checks
- `app/pdf_text.py`: passages from a PDF, quote matching, page images
- `app/guardrails.py`: emergency keywords, canned message defaults, consent check, branch lookup
- `app/chat.py`: conversations and the answer pipeline
- `app/feedback.py`: consent, the lay/technical mode (`PUT /language-mode`), ratings, reports (user side)
- `app/papers.py`: admin corpus endpoints
- `app/admin.py`: admin reports, canned messages, statistics
- `app/stats.py`: counters
- `scripts/`: ingest, reindex, daily job, branch loader, the real-API checks, and `record_demo` (real answers saved for a static replay)
- `alembic/`: migrations
