"""
In-memory background job store + worker.

This proves the pattern without needing Redis/Celery: a job is created,
work runs in the background via FastAPI's BackgroundTasks, and a status
endpoint reports progress. Three non-negotiables baked in:

- Idempotency: identical input text maps to the same job. If the same job
  somehow gets run twice (e.g. duplicate background task scheduled), a lock
  ensures the second run sees "already done" and skips the work instead of
  redoing it.
- Retries: if the work function raises, the job retries with backoff before
  giving up.
- Alerts: once retries are exhausted, a clear ALERT-tagged log line fires â€”
  the "someone must find out" requirement.
"""

import asyncio
import hashlib
import logging
import time
import uuid
from enum import Enum
from typing import Dict, Optional, Callable

logger = logging.getLogger("jobs")

MAX_JOB_RETRIES = 2


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Job:
    def __init__(self, job_id: str, idempotency_key: str, input_text: str):
        self.job_id = job_id
        self.idempotency_key = idempotency_key
        self.input_text = input_text
        self.status = JobStatus.QUEUED
        self.result = None
        self.error = None
        self.attempts = 0
        self.created_at = time.time()
        self.updated_at = time.time()
        self.lock = asyncio.Lock()  # guards against double-processing

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "attempts": self.attempts,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


# In-memory stores. A real system would use Redis/a DB; this proves the pattern.
_jobs: Dict[str, Job] = {}
_idempotency_index: Dict[str, str] = {}  # idempotency_key -> job_id


def get_or_create_job(input_text: str) -> Job:
    """
    Idempotency: identical input text maps to the same job_id. If a job for
    this exact input already exists (queued, running, or done), that same
    job is returned instead of creating a duplicate. This is what makes it
    safe if the client's request arrives/retries twice.
    """
    idempotency_key = hashlib.sha256(input_text.strip().encode("utf-8")).hexdigest()

    existing_job_id = _idempotency_index.get(idempotency_key)
    if existing_job_id and existing_job_id in _jobs:
        logger.info(f"event=idempotent_hit idempotency_key={idempotency_key[:10]}")
        return _jobs[existing_job_id]

    job_id = str(uuid.uuid4())
    job = Job(job_id, idempotency_key, input_text)
    _jobs[job_id] = job
    _idempotency_index[idempotency_key] = job_id
    return job


def get_job(job_id: str) -> Optional[Job]:
    return _jobs.get(job_id)


async def run_job(job: Job, work_fn: Callable[[str], dict]) -> None:
    """
    Executes work_fn(job.input_text) -> dict, with retries and a lock that
    makes re-running this coroutine for the same job a no-op if it already
    finished. work_fn is a normal (blocking) function; it's run in a thread
    so it doesn't block the event loop.
    """
    async with job.lock:
        if job.status == JobStatus.DONE:
            logger.info(f"job_id={job.job_id} event=already_done skipping_duplicate_run")
            return

        job.status = JobStatus.RUNNING
        job.updated_at = time.time()

        last_error = None
        while job.attempts <= MAX_JOB_RETRIES:
            job.attempts += 1
            try:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, work_fn, job.input_text)
                job.status = JobStatus.DONE
                job.result = result
                job.updated_at = time.time()
                logger.info(f"job_id={job.job_id} event=job_succeeded attempts={job.attempts}")
                return
            except Exception as e:
                last_error = e
                logger.warning(
                    f"job_id={job.job_id} event=job_attempt_failed "
                    f"attempt={job.attempts} error={e}"
                )
                if job.attempts <= MAX_JOB_RETRIES:
                    await asyncio.sleep(0.5 * (2 ** (job.attempts - 1)))

        job.status = JobStatus.FAILED
        job.error = str(last_error)
        job.updated_at = time.time()
        logger.error(
            f"ALERT job_id={job.job_id} event=job_failed_permanently "
            f"attempts={job.attempts} error={last_error}"
        )