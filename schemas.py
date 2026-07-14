from typing import List, Optional
from pydantic import BaseModel, Field


class JobListing(BaseModel):
    """Schema the model's JSON output must validate against."""

    title: str
    company: Optional[str] = None
    salary_range: Optional[str] = None
    remote: Optional[bool] = None
    skills: List[str] = Field(default_factory=list)
    employment_type: Optional[str] = None  # e.g. full-time, part-time, contract


class ExtractRequest(BaseModel):
    text: str