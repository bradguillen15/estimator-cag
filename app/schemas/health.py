"""Readiness probe payload."""

from typing import Literal

from pydantic import BaseModel, Field


class DependencyCheck(BaseModel):
    ok: bool
    required: bool = Field(description="False: the service still works without it, only slower (the response caches).")
    detail: str = Field(description='"ok" or the error type, never its message.')


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, DependencyCheck]
