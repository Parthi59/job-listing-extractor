import hashlib
import json
import logging
import time
from typing import Dict

from dotenv import load_dotenv

load_dotenv()  # must run before ai_provider reads os.environ for API keys

from fastapi import FastAPI, HTTPException, BackgroundTasks, status
from pydantic import ValidationError

from ai_provider import complete, AIError
from schemas import JobListing, ExtractRequest
import jobs as jobs_module
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("job_extract")

app = FastAPI(title="Job Listing Extractor")

FEATURE_NAME = "extract-job"

SYSTEM_PROMPT = """You are a job-post parser. Given raw job posting text, extract \
structured fields and output ONLY a single valid JSON object matching this schema \
— no prose, no markdown fences, no explanation:

{
  "title": string,
  "company": string or null,
  "salary_range": string or null,
  "remote": boolean or null,
  "skills": array of strings,
  "employment_type": string or null
}

Rules:
- If a field is not present in the text, use null (or an empty array for skills).
- Do not invent facts that are not present in the text.
- "remote" is true only if the text explicitly says remote/work from home."""


def _build_user_prompt(text: str) -> str:
    return f'Job posting text:\n"""\n{text}\n"""\n\nReturn only the JSON object.'


def _parse_and_validate(raw_text: str) -> JobListing:
    """Strip common model wrapping (```json fences) then parse + validate."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()
    data = json.loads(cleaned)  # raises json.JSONDecodeError on malformed JSON
    return JobListing(**data)  # raises ValidationError on schema mismatch


# --- Stretch goal: in-memory cache for identical prompts -------------------
# Simple dict keyed by a hash of the input text. Not persisted, not shared
# across processes — just proves the seam/caching idea for this assignment.
_cache: Dict[str, JobListing] = {}


def _cache_key(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


@app.post("/extract-job", response_model=JobListing)
def extract_job(req: ExtractRequest):
    start = time.time()
    key = _cache_key(req.text)

    if key in _cache:
        logger.info(f"feature={FEATURE_NAME} event=cache_hit key={key[:10]} elapsed_s=0.0")
        return _cache[key]

    user_prompt = _build_user_prompt(req.text)

    # --- Call the model (timeouts/retries handled inside ai_provider) -----
    try:
        raw_text, usage = complete(user_prompt, SYSTEM_PROMPT)

    except AIError as e:
        logger.error(
            f"feature={FEATURE_NAME} event=ai_call_failed error={e}"
        )
        raise HTTPException(
            status_code=502,
            detail=str(e)
        )

    except Exception as e:
        logger.exception("Unexpected AI error")
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    # --- Validate; retry once on malformed output before giving up --------
    try:
        listing = _parse_and_validate(raw_text)
    except (json.JSONDecodeError, ValidationError) as e:
        logger.warning(
            f"feature={FEATURE_NAME} event=malformed_output error={e} "
            f"raw_preview={raw_text[:200]!r}"
        )
        retry_prompt = (
            user_prompt
            + "\n\nYour previous response was not valid JSON matching the schema. "
              "Return ONLY the JSON object, with no extra text."
        )
        try:
            raw_text, usage = complete(retry_prompt, SYSTEM_PROMPT)
            listing = _parse_and_validate(raw_text)
        except (json.JSONDecodeError, ValidationError, AIError) as e2:
            logger.error(f"feature={FEATURE_NAME} event=malformed_output_retry_failed error={e2}")
            raise HTTPException(
                status_code=422, detail="Model did not return valid structured data"
            )

    # --- Cost/token logging (always logs, even on cache misses only) ------
    elapsed = round(time.time() - start, 2)
    logger.info(
        f"feature={FEATURE_NAME} provider={usage.get('provider')} model={usage.get('model')} "
        f"input_tokens={usage.get('input_tokens')} output_tokens={usage.get('output_tokens')} "
        f"estimated_cost_usd={usage.get('estimated_cost_usd')} elapsed_s={elapsed}"
    )

    _cache[key] = listing
    return listing


@app.get("/health")
def health():
    return {"status": "ok"}

def _extract_job_work(text: str) -> dict:
    """
    Synchronous worker function: does the actual AI call + validation.
    Same logic as the existing /extract-job route, refactored so the
    background job runner can call it. Raises on failure so run_job's
    retry logic can catch it.
    """
    user_prompt = _build_user_prompt(text)
    raw_text, usage = complete(user_prompt, SYSTEM_PROMPT)

    try:
        listing = _parse_and_validate(raw_text)
    except (json.JSONDecodeError, ValidationError):
        retry_prompt = (
            user_prompt
            + "\n\nYour previous response was not valid JSON matching the schema. "
              "Return ONLY the JSON object, with no extra text."
        )
        raw_text, usage = complete(retry_prompt, SYSTEM_PROMPT)
        listing = _parse_and_validate(raw_text)

    logger.info(
        f"feature={FEATURE_NAME}-async provider={usage.get('provider')} model={usage.get('model')} "
        f"input_tokens={usage.get('input_tokens')} output_tokens={usage.get('output_tokens')} "
        f"estimated_cost_usd={usage.get('estimated_cost_usd')}"
    )

    return listing.model_dump()


@app.post("/extract-job-async", status_code=status.HTTP_202_ACCEPTED)
def extract_job_async(req: ExtractRequest, background_tasks: BackgroundTasks):
    """
    Returns instantly with a job_id. The actual AI call happens in the
    background via jobs.run_job. Poll GET /jobs/{job_id} for the result.
    """
    job = jobs_module.get_or_create_job(req.text)

    if job.status == jobs_module.JobStatus.QUEUED:
        background_tasks.add_task(jobs_module.run_job, job, _extract_job_work)

    return {"job_id": job.job_id, "status": job.status.value}


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    job = jobs_module.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()