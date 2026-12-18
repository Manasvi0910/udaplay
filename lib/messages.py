from typing import Any, Literal

from pydantic import BaseModel, Field


class TraceStep(BaseModel):
    """One step of the agent's state machine, surfaced for transparency."""

    state: str
    detail: str
    data: dict[str, Any] | None = None


class AgentResponse(BaseModel):
    query: str
    answer: str
    confidence: str
    source: Literal["internal", "web", "internal+web"]
    citations: list[str] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
