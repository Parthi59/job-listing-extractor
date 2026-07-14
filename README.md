# Job Listing Extractor

Assignment 3 — one real AI feature: paste raw job posting text, get back
schema-validated JSON (`title`, `company`, `salary_range`, `remote`, `skills`,
`employment_type`). Backend calls Groq (swappable to Gemini or Ollama by
changing one env var).

## Project layout

| File               | Role                                                                                                                                    |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------- |
| `ai_provider.py`   | **The seam.** Only file that knows about Groq/Gemini/Ollama. Handles timeouts, retries (429/5xx yes, 400 never), token/cost accounting. |
| `schemas.py`       | Pydantic schema the model's output must validate against.                                                                               |
| `main.py`          | FastAPI app — `POST /extract-job`, prompt building, validate-or-retry-once, cost logging, in-memory cache.                              |
| `.env.example`     | Documents required env vars. Copy to `.env` and fill in.                                                                                |
| `requirements.txt` | Dependencies.                                                                                                                           |

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
```

Get a free Groq key (no card) at https://console.groq.com/keys, put it in
`.env` as `GROQ_API_KEY`. `AI_PROVIDER=groq` is already set by default.

## Run

```bash
uvicorn main:app --reload --port 8000
```

## Test

```bash
curl -X POST http://localhost:8000/extract-job \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Senior Backend Engineer at Acme Corp. Fully remote. $140k-$170k. Must know Python, PostgreSQL, and Docker. Full-time."
  }'
```

Expected response (fields will vary slightly by model run):

```json
{
  "title": "Senior Backend Engineer",
  "company": "Acme Corp",
  "salary_range": "$140k-$170k",
  "remote": true,
  "skills": ["Python", "PostgreSQL", "Docker"],
  "employment_type": "Full-time"
}
```

Run the exact same request twice — the second call logs `event=cache_hit`
and returns instantly with no AI call (stretch goal: cache).

Check your terminal logs after each call — you'll see a line like:

## Switching providers (stretch goal: prove the seam)

Change one line in `.env`:

```bash
AI_PROVIDER=gemini   # or: groq, ollama
```

Set the matching key (`GEMINI_API_KEY`) or, for Ollama, run `ollama serve`
locally and set `OLLAMA_MODEL`. No other file changes needed — that's the
seam.

## Reliability notes

- **Timeout**: every provider call has a 15s timeout (configurable in
  `complete()`).
- **Retries**: 429 and 5xx responses are retried up to 2 times with
  exponential backoff (0.5s, 1s). 400s raise immediately — retrying a bad
  request just wastes calls.
- **Malformed JSON**: if the model's output doesn't parse or doesn't match
  the `JobListing` schema, we re-prompt once with a stricter instruction. If
  that also fails, the endpoint returns a clean `422` instead of crashing.
- **Cost logging**: every call logs input/output tokens and an estimated
  cost using Groq's public per-token pricing (see `PRICING` in
  `ai_provider.py`).

## Privacy

Groq's free tier may use inputs for training/abuse-monitoring per their
terms — don't paste real people's PII (this demo uses synthetic job posts).
For sensitive data, switch to `AI_PROVIDER=ollama` to keep everything local.
