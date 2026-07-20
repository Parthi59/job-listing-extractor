## Background jobs (async pattern)

The AI call above is synchronous — the request blocks until Groq responds.
This section adds the professional pattern for slow operations: accept
instantly, work in the background, report status separately.

### Endpoints

| Endpoint             | Method | Behavior                                                                                                     |
| -------------------- | ------ | ------------------------------------------------------------------------------------------------------------ |
| `/extract-job-async` | POST   | Returns `202` **instantly** with a `job_id` and `status: queued`. The actual AI call runs in the background. |
| `/jobs/{job_id}`     | GET    | Poll this for progress: `queued` → `running` → `done`/`failed`, plus the result once done.                   |

### Try it

```bash
curl -X POST http://localhost:8000/extract-job-async \
  -H "Content-Type: application/json" \
  -d '{"text": "Senior Backend Engineer at Acme Corp. Remote OK. $120k-$150k. Python, PostgreSQL. Full-time."}'
```

Returns immediately:

```json
{ "job_id": "4e0c9f7e-109f-41e8-ae3a-f791f5c72a5f", "status": "queued" }
```

Poll for the result:

```bash
curl http://localhost:8000/jobs/4e0c9f7e-109f-41e8-ae3a-f791f5c72a5f
```

A moment later:

```json
{
  "job_id": "4e0c9f7e-109f-41e8-ae3a-f791f5c72a5f",
  "status": "done",
  "result": {
    "title": "Senior Backend Engineer",
    "company": "Acme Corp",
    "salary_range": "$120k-$150k",
    "remote": true,
    "skills": ["Python", "PostgreSQL"],
    "employment_type": "Full-time"
  },
  "error": null,
  "attempts": 1,
  "created_at": 1784530089.68,
  "updated_at": 1784530090.58
}
```

### The three non-negotiables

- **Idempotency** — identical input text maps to the same `job_id`
  (`jobs.py`'s `get_or_create_job`, keyed by a hash of the text). Sending
  the exact same request twice returns the _same_ job, already `done`, with
  no duplicate AI call and no duplicate cost. A per-job `asyncio.Lock` also
  guards against the job's own worker being triggered twice concurrently —
  the second run sees `status == done` and skips.

  Verified: posting identical text a second time after the first job
  completed returned `job_id: 4e0c9f7e-...` (same ID) with `status: done`
  immediately, instead of creating a new job.

- **Retries** — `run_job` in `jobs.py` retries the work function up to 2
  additional times with exponential backoff (0.5s, 1s) if it raises. This
  is separate from `ai_provider.py`'s own retry logic for transient
  HTTP errors (429/5xx) — this layer catches the job failing for any
  reason, not just HTTP status codes.

- **Alerts** — once retries are exhausted, `run_job` logs a critical,
  `ALERT`-tagged line (`event=job_failed_permanently`) with the job ID,
  attempt count, and error. In a real system this is where a Slack
  webhook or PagerDuty call would go; the log line is the seam for that.

### Design note: why in-memory, not Redis/Celery

Jobs and their status live in a plain Python dict inside `jobs.py`, and the
"worker" is FastAPI's built-in `BackgroundTasks` running in the same
process. This proves the accept-fast/work-in-background/report-status
pattern without extra infrastructure. It does **not** survive a server
restart or scale across multiple processes — a real deployment would swap
the in-memory dict for Redis/a DB and the `BackgroundTasks` call for a real
queue (Celery, RQ, etc.), but the endpoints, the idempotency key, the retry
logic, and the alert log line would all stay exactly the same.
